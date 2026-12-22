use crate::data::valid;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    io::{self, Read},
    path::PathBuf,
    time::Duration,
};
pub async fn run() -> Result<()> {
    let mut args = std::env::args().skip(2);
    let state = PathBuf::from(args.next().context("client STATE COMMAND")?);
    let cmd = args.next().unwrap_or_else(|| "health".into());
    let http = reqwest::Client::builder()
        .no_proxy()
        .unix_socket(state.join("api.sock"))
        .timeout(Duration::from_secs(200))
        .build()?;
    let base = "http://localhost/api";
    let text = |arg: Option<String>| -> Result<String> {
        let s = arg.context("missing argument")?;
        ensure!(valid(&s), "invalid argument");
        Ok(s)
    };
    let request = match cmd.as_str() {
        "web" => {
            let data: Value = http
                .post(format!("{base}/web/ticket"))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            let url = data["url"].as_str().context("no URL")?;
            ensure!(url.starts_with("http://127.0.0.1:"), "invalid origin");
            ensure!(
                std::process::Command::new(if cfg!(target_os = "macos") {
                    "open"
                } else {
                    "xdg-open"
                })
                .arg(url)
                .status()?
                .success(),
                "open browser failed"
            );
            return Ok(());
        }
        "public-probe" => http.get(format!("{base}/public-probe/{}", text(args.next())?)),
        "probe" => {
            let owner = text(args.next())?;
            let service = text(args.next())?;
            http.post(format!("{base}/probe/{owner}/{service}"))
        }
        "health" => http.get(format!("{base}/system/health")),
        "animas" | "tasks" | "events" => http.get(format!("{base}/{cmd}")),
        "scheduler" => http.get(format!("{base}/system/scheduler")),
        "event" => {
            let id = args.next().context("missing event ID")?;
            ensure!(id.split(':').all(valid), "invalid event id");
            http.get(format!("{base}/events/{id}"))
        }
        "history" => {
            let name = text(args.next())?;
            let thread = text(Some(args.next().unwrap_or_else(|| "default".into())))?;
            http.get(format!(
                "{base}/animas/{name}/conversation/history?thread_id={thread}"
            ))
        }
        "chat" | "task" | "dm" | "heartbeat" | "cron" => {
            let name = text(args.next())?;
            let thread = text(Some(args.next().unwrap_or_else(|| "default".into())))?;
            let mut msg = String::new();
            io::stdin().take(64001).read_to_string(&mut msg)?;
            ensure!(
                msg.len() <= 64000 && !msg.trim().is_empty(),
                "read a nonempty message of at most 64000 bytes from stdin"
            );
            http.post(format!("{base}/animas/{name}/{cmd}"))
                .json(&json!({"message":msg,"thread_id":thread,"request_id":args.next()}))
        }
        _ => bail!(
            "commands: health, animas, tasks, scheduler, events, event ID, history NAME [THREAD], chat|task|dm|heartbeat|cron NAME [THREAD [REQUEST_ID]] < message"
        ),
    };
    let response: Value = request.send().await?.error_for_status()?.json().await?;
    println!("{}", serde_json::to_string_pretty(&response)?);
    ensure!(
        !matches!(
            response["status"].as_str(),
            Some("failed" | "uncertain" | "needs_review")
        ),
        "event not completed"
    );
    Ok(())
}
