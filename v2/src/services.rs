// Fixed, read-only operator actions. Never expose an owner's CLI to agent-generated tool calls.
use crate::{Api, BAD, ERR, Shared, policy};
use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
};
use serde_json::json;
use std::{process::Stdio, time::Duration};
use tokio::{io::AsyncReadExt, process::Command};
fn read(service: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match service {
        "github" => (
            "issues",
            &["--repo", "xuiltul/animaworks", "issues", "--limit", "1"],
        ),
        "slack" => ("channels", &["channels"]),
        "chatwork" => ("me", &["me"]),
        "discord" => ("guilds", &["guilds"]),
        "google_calendar" => ("list", &["list", "-n", "1", "-d", "1", "-j"]),
        "gmail" => ("unread", &["unread", "-n", "1"]),
        "google_tasks" => ("tasklists", &["tasklists"]),
        _ => return None,
    })
}
pub async fn probe(State(a): State<Shared>, Path((name, service)): Path<(String, String)>) -> Api {
    let p = a.people.get(&name).ok_or(BAD)?;
    let (action, args) = read(&service).ok_or(BAD)?;
    let profile = p.clone();
    let svc = service.clone();
    if !p.enabled
        || tokio::task::spawn_blocking(move || policy::external(&profile, &svc, action, false))
            .await
            .map_err(|_| ERR)?
            .is_err()
    {
        return Err(StatusCode::FORBIDDEN);
    }
    let bin = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.venv/bin/animaworks-tool");
    let mut cmd = Command::new(&bin);
    if service == "chatwork"
        && let Ok(reference) = std::env::var("AW_V2_CHATWORK_REF")
    {
        if !reference.starts_with("op://") {
            return Err(BAD);
        }
        cmd = Command::new("opsa");
        cmd.args(["run", "--"])
            .arg(&bin)
            .env("CHATWORK_API_TOKEN__owner", reference);
    }
    let mut child = cmd
        .arg(&service)
        .args(args)
        .env("ANIMAWORKS_DATA_DIR", &a.root)
        .process_group(0)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| ERR)?;
    let _group = crate::harness::Children(child.id().unwrap() as i32);
    let mut out = child.stdout.take().unwrap().take(2_000_000);
    let mut err = child.stderr.take().unwrap().take(1_000_000);
    let mut data = Vec::new();
    let mut errors = Vec::new();
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        tokio::try_join!(out.read_to_end(&mut data), err.read_to_end(&mut errors))?;
        child.wait().await
    })
    .await;
    let ok = matches!(result,Ok(Ok(s)) if s.success())
        && !data.is_empty()
        && !data.starts_with(b"Error")
        && !data.starts_with(b"{\"error\"");
    let status = if ok {
        "done"
    } else if result.is_err() {
        "timeout"
    } else {
        "failed"
    };
    Ok(Json(
        json!({"service":service,"action":action,"identity":"operator","status":status,"exit":result.ok().and_then(Result::ok).and_then(|s|s.code())}),
    ))
}

// Public metadata and a deliberately anonymous GET. Never load a user identity.
pub async fn public(Path(service): Path<String>) -> Api {
    let (discovery, private, expected) = match service.as_str() {
        "discord" => (
            "https://discord.com/api/v10/gateway",
            "https://discord.com/api/v10/users/@me/guilds",
            "wss://gateway.discord.gg",
        ),
        "google_calendar" => (
            "https://www.googleapis.com/discovery/v1/apis/calendar/v3/rest",
            "https://www.googleapis.com/calendar/v3/users/me/calendarList",
            "calendar:v3",
        ),
        "google_tasks" => (
            "https://www.googleapis.com/discovery/v1/apis/tasks/v1/rest",
            "https://tasks.googleapis.com/tasks/v1/users/@me/lists",
            "tasks:v1",
        ),
        _ => return Err(BAD),
    };
    let http = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|_| ERR)?;
    let (meta, restricted) = tokio::join!(http.get(discovery).send(), http.get(private).send());
    let public_status = meta.as_ref().ok().map(|r| r.status().as_u16());
    let protected_status = restricted.ok().map(|r| r.status().as_u16());
    let valid = match meta {
        Ok(r) if r.status().is_success() => r
            .json::<serde_json::Value>()
            .await
            .is_ok_and(|v| v[if service == "discord" { "url" } else { "id" }] == expected),
        _ => false,
    };
    Ok(Json(
        json!({"service":service,"identity":"anonymous","public":public_status,"metadata_valid":valid,
        "protected":protected_status,"status":if valid&&protected_status==Some(401){"done"}else{"failed"}}),
    ))
}
