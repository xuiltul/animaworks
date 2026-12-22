// v1 supplies the sole wakeup and the existing privileged integration workers.
// The Rust dispatcher validates the live definition and binds one claim to one scheduled minute.
use crate::{commands, data};
use anyhow::{Context, Result, bail, ensure};
use chrono::{Local, Timelike};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::{fs, io::BufRead, os::unix::process::CommandExt, path::Path, time::Duration};
fn db(dir: &Path) -> Result<Connection> {
    let c = Connection::open(dir.join("dispatch.sqlite3"))?;
    c.busy_timeout(Duration::from_secs(5))?;
    c.execute_batch("CREATE TABLE IF NOT EXISTS runs(owner TEXT,job TEXT,minute INTEGER,digest TEXT,claim TEXT UNIQUE,status TEXT,started TEXT,ended TEXT, PRIMARY KEY(owner,job,minute));")?;
    Ok(c)
}
fn claim(c: &Connection, owner: &str, j: &data::Job, minute: i64) -> Result<Option<String>> {
    let id = uuid::Uuid::new_v4().simple().to_string();
    let state = if j.kind == "command" {
        "reserved"
    } else {
        "running"
    };
    let n = c.execute(
        "INSERT OR IGNORE INTO runs VALUES(?,?,?,?,?,?,?,NULL)",
        params![
            owner,
            j.name,
            minute,
            commands::digest(owner, j),
            id,
            state,
            Local::now().to_rfc3339()
        ],
    )?;
    Ok((n == 1).then_some(id))
}
fn history(p: &data::Profile, jobs: &[data::Job]) -> Result<Vec<Value>> {
    let mut rows = vec![Value::Null; jobs.len()];
    for offset in 0..35 {
        if rows.iter().all(|v| !v.is_null()) {
            break;
        }
        let day = (Local::now() - chrono::Duration::days(offset)).format("%Y-%m-%d");
        let path = p.dir.join(format!("activity_log/{day}.jsonl"));
        if !path.is_file() {
            continue;
        }
        let mut today = vec![Value::Null; jobs.len()];
        for line in std::io::BufReader::new(fs::File::open(path)?).lines() {
            let line = line?;
            if !line.contains("cron_executed") {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if v["type"] != "cron_executed" {
                continue;
            }
            let meta = &v["meta"];
            let Some(i) = jobs.iter().position(|j| meta["task_name"] == j.name) else {
                continue;
            };
            let j = &jobs[i];
            if j.kind == "command" && meta["command"] != j.command {
                continue;
            }
            if j.kind == "llm" && !meta["status"].is_string() {
                continue;
            }
            today[i] = json!({"ts":v["ts"],"ok":if j.kind=="command"{meta["exit_code"]==0}else{meta["status"]=="completed"}});
        }
        for (v, t) in rows.iter_mut().zip(today) {
            if v.is_null() {
                *v = t
            }
        }
    }
    Ok(rows)
}
pub fn main() -> Result<()> {
    let mut args = std::env::args().skip(2);
    let action = args.next().context("action")?;
    let root = fs::canonicalize(args.next().context("data directory")?)?;
    let dir = root.join("run/cron-v2");
    let profiles = data::profiles(&root)?;
    if action == "audit" || action == "plan" {
        let mut out = vec![];
        let plans = profiles
            .values()
            .map(|p| Ok((p, data::jobs(p)?)))
            .collect::<Result<Vec<_>>>()?;
        std::thread::scope(|scope| -> Result<()> {
            let mut checks = vec![];
            for (p, jobs) in &plans {
                let cmds = jobs
                    .iter()
                    .filter(|j| j.kind == "command")
                    .map(|j| j.command.as_str())
                    .collect::<Vec<_>>();
                if cmds.is_empty() {
                    continue;
                }
                if crate::policy::compatibility() || dir.join("enabled").join(&p.name).is_file() {
                    checks.push(scope.spawn(move || -> Result<()> {
                        ensure!(
                            crate::policy::worker(
                                p,
                                &json!({"kind":"command_batch","value":cmds})
                            )?,
                            "policy denied for {}",
                            p.name
                        );
                        Ok(())
                    }));
                } else {
                    for cmd in cmds {
                        crate::policy::command(p, cmd)?;
                    }
                }
            }
            for check in checks {
                check
                    .join()
                    .map_err(|_| anyhow::anyhow!("policy worker failed"))??;
            }
            Ok(())
        })?;
        for (p, jobs) in plans {
            let past = if action == "audit" {
                history(p, &jobs)?
            } else {
                vec![Value::Null; jobs.len()]
            };
            for (i, j) in jobs.iter().enumerate() {
                let timer = j.timer()?;
                let next = timer.upcoming(Local).next().context("no next run")?;
                ensure!(timer.includes(next), "schedule mismatch");
                let id = commands::digest(&p.name, j);
                let live = if dir.join("dispatch.sqlite3").exists() {
                    use rusqlite::OptionalExtension;
                    db(&dir)?.query_row("SELECT status,started,ended FROM runs WHERE digest=? ORDER BY minute DESC LIMIT 1",[&id],|r|Ok(json!({"status":r.get::<_,String>(0)?,"started":r.get::<_,String>(1)?,"ended":r.get::<_,Option<String>>(2)?}))).optional()?
                } else {
                    None
                };
                out.push(json!({"owner":p.name,"number":i+1,"name":j.name,"kind":j.kind,"schedule":j.schedule,"digest":id,"next":next.to_rfc3339(),"previous_v1":past[i],"v2":live}));
            }
        }
        println!("{}", serde_json::to_string(&out)?);
        return Ok(());
    }
    ensure!(dir.canonicalize()? == dir, "invalid state");
    let c = db(&dir)?;
    if action == "finish" {
        let id = args.next().context("claim")?;
        let state = args.next().context("result")?;
        ensure!(
            matches!(state.as_str(), "done" | "failed" | "uncertain"),
            "bad outcome"
        );
        ensure!(c.execute("UPDATE runs SET status=?,ended=? WHERE claim=? AND status IN ('reserved','running')",params![state,Local::now().to_rfc3339(),id])?==1,"claim inactive");
        return Ok(());
    }
    let name = args.next().context("owner")?;
    let p = profiles.get(&name).context("unknown owner")?;
    ensure!(p.enabled, "disabled");
    let jobs = data::jobs(p)?;
    let allow = fs::read_to_string(dir.join("approved"))?;
    let permitted = |j: &data::Job| allow.lines().any(|s| s == commands::digest(&name, j));
    let minute = Local::now().timestamp() / 60;
    if action == "exec" {
        let id = args.next().context("claim")?;
        let digest:String=c.query_row("SELECT digest FROM runs WHERE claim=? AND owner=? AND status='reserved' AND minute BETWEEN ? AND ?",params![id,name,minute-1,minute],|r|r.get(0))?;
        let j = jobs
            .iter()
            .find(|j| j.kind == "command" && commands::digest(&name, j) == digest && permitted(j))
            .context("definition changed")?;
        crate::policy::command(p, &j.command)?;
        ensure!(
            c.execute(
                "UPDATE runs SET status='running' WHERE claim=? AND status='reserved'",
                [id]
            )? == 1,
            "already executed"
        );
        drop(c);
        return Err(std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(&j.command)
            .exec()
            .into());
    }
    if action != "claim" && action != "check" {
        bail!("unknown operation")
    }
    let request: Value = serde_json::from_reader(std::io::stdin())?;
    let j = jobs
        .iter()
        .find(|j| {
            j.name == request["name"]
                && j.schedule == request["schedule"]
                && j.kind == request["type"]
                && request["command"].as_str().unwrap_or_default() == j.command
        })
        .context("invalid cron definition")?;
    ensure!(permitted(j), "not enrolled");
    if action == "check" {
        return Ok(());
    }
    let now = Local::now()
        .with_second(0)
        .unwrap()
        .with_nanosecond(0)
        .unwrap();
    ensure!(
        j.timer()?.includes(now) && now.timestamp() / 60 == minute,
        "outside scheduled minute"
    );
    if let Some(id) = claim(&c, &name, j, minute)? {
        println!("{id}")
    } else {
        println!("duplicate")
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn once_per_slot() -> Result<()> {
        let d = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&d)?;
        let c = db(&d)?;
        let j = data::Job {
            name: "job".into(),
            schedule: "* * * * *".into(),
            kind: "llm".into(),
            body: "test".into(),
            command: String::new(),
            skip: String::new(),
            trigger: true,
        };
        assert!(claim(&c, "a", &j, 10)?.is_some());
        assert!(claim(&c, "a", &j, 10)?.is_none());
        assert!(claim(&c, "b", &j, 10)?.is_some());
        assert!(claim(&c, "a", &j, 11)?.is_some());
        drop(c);
        fs::remove_file(d.join("dispatch.sqlite3"))?;
        fs::remove_dir(d)?;
        Ok(())
    }
}
