// Only commands whose full definition was approved locally may leave the harness sandbox.
use crate::data::{Job, Profile};
use anyhow::{Result, ensure};
use fancy_regex::Regex;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::Path, process::Stdio, time::Duration};
use tokio::{io::AsyncReadExt, process::Command};
pub fn digest(name: &str, j: &Job) -> String {
    let mut h = Sha256::new();
    for field in [
        name,
        &j.name,
        &j.kind,
        &j.schedule,
        &j.command,
        &j.body,
        &j.skip,
        if j.trigger { "1" } else { "0" },
    ] {
        h.update(field.as_bytes());
        h.update([0]);
    }
    format!("{:x}", h.finalize())
}
pub fn approved(state: &Path, name: &str, j: &Job) -> bool {
    let id = digest(name, j);
    !j.command.is_empty()
        && j.kind == "command"
        && std::fs::read_to_string(state.join("commands.allow"))
            .is_ok_and(|s| s.lines().any(|line| line.trim() == id))
}
pub fn followup(j: &Job, code: i32, stdout: &str, stderr: &str) -> Option<String> {
    if !j.trigger {
        return None;
    }
    let stdout = stdout.trim();
    let stderr = stderr.trim();
    if code != 0 || !stderr.is_empty() {
        return Some(json!({"exit_code":code,"stdout":stdout,"stderr":stderr}).to_string());
    }
    if stdout.is_empty()
        || (!j.skip.is_empty()
            && Regex::new(&j.skip).is_ok_and(|r| r.is_match(stdout).unwrap_or(false)))
    {
        return None;
    }
    Some(stdout.into())
}
pub async fn run(root: &Path, p: &Profile, j: &Job) -> Result<(i32, String, String)> {
    crate::policy::command(p, &j.command)?;
    let mut c = Command::new("/bin/sh");
    c.arg("-c").arg(&j.command).env_clear();
    for k in ["PATH", "HOME", "LANG", "USER", "TMPDIR"] {
        if let Some(v) = std::env::var_os(k) {
            c.env(k, v);
        }
    }
    let mut child = c
        .env("ANIMAWORKS_DATA_DIR", root)
        .env("ANIMAWORKS_ANIMA_NAME", &p.name)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .process_group(0)
        .spawn()?;
    let _group = crate::harness::Children(child.id().unwrap() as i32);
    let mut out = child.stdout.take().unwrap().take(1048576);
    let mut err = child.stderr.take().unwrap().take(1048576);
    let (mut a, mut b) = (vec![], vec![]);
    tokio::time::timeout(Duration::from_secs(300), async {
        tokio::try_join!(out.read_to_end(&mut a), err.read_to_end(&mut b))?;
        ensure!(
            a.len() < 1048576 && b.len() < 1048576,
            "command output limit"
        );
        Ok((
            child.wait().await?.code().unwrap_or(-1),
            String::from_utf8_lossy(&a).into_owned(),
            String::from_utf8_lossy(&b).into_owned(),
        ))
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn command_followup_contract() -> Result<()> {
        let mut j = Job {
            name: "check".into(),
            kind: "command".into(),
            schedule: "* * * * *".into(),
            command: "printf quiet".into(),
            body: "Review".into(),
            skip: "^quiet$".into(),
            trigger: true,
        };
        let mut p: Profile = serde_json::from_str(r#"{"model":"codex/test","name":"a"}"#)?;
        let temp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&temp)?;
        p.dir = temp.join("animas/a");
        assert!(!approved(&temp, "a", &j));
        std::fs::write(temp.join("commands.allow"), digest("a", &j))?;
        assert!(approved(&temp, "a", &j));
        let (code, out, err) = run(&temp, &p, &j).await?;
        assert_eq!(out, "quiet");
        assert_eq!(code, 0);
        assert!(followup(&j, code, &out, &err).is_none());
        assert!(followup(&j, 0, "quiet", "warning").is_some());
        assert!(followup(&j, 2, "quiet", "").is_some());
        assert_eq!(followup(&j, 0, "changed", "").as_deref(), Some("changed"));
        j.trigger = false;
        assert!(!approved(&temp, "a", &j));
        assert!(followup(&j, 1, "", "failed").is_none());
        std::fs::remove_file(temp.join("commands.allow"))?;
        std::fs::remove_dir(temp)?;
        Ok(())
    }
}
