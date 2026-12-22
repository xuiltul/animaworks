// A user's explicit cron approval is an additional gate, never an override.
use crate::data::{self, Profile};
use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;
use serde::Deserialize;
use std::path::Path;
#[derive(Deserialize, Default)]
pub struct Rules {
    #[serde(default)]
    allow_all: bool,
    #[serde(default)]
    allow: Vec<String>,
    #[serde(default)]
    deny: Vec<String>,
}
#[derive(Deserialize)]
pub struct Policy {
    commands: Rules,
    external_tools: Rules,
    #[serde(default)]
    file_roots: Vec<String>,
    #[serde(default)]
    file_roots_denied: Vec<String>,
    #[serde(default)]
    file_roots_readonly: Vec<String>,
}
fn rules(p: &Profile) -> Result<Option<Policy>> {
    let f = p.dir.join("permissions.json");
    if !f.try_exists()? {
        ensure!(
            !p.dir
                .parent()
                .and_then(Path::parent)
                .context("root")?
                .join("permissions.global.json")
                .exists(),
            "missing policy"
        );
        return Ok(None);
    }
    Ok(Some(serde_json::from_str(&data::read(
        &p.dir,
        "permissions.json",
    )?)?))
}
pub fn external(p: &Profile, service: &str, action: &str, write: bool) -> Result<()> {
    if compatibility() {
        ensure!(
            worker(
                p,
                &serde_json::json!({"kind":"external","value":service,"action":action})
            )?,
            "denied"
        );
        return Ok(());
    }
    let pol = rules(p)?.context("missing external policy")?;
    let r = pol.external_tools;
    let key = format!("{service}_{action}");
    ensure!(!r.deny.iter().any(|d| d == service || d == &key), "denied");
    ensure!(
        r.allow.contains(&key) || (!write && (r.allow_all || r.allow.iter().any(|k| k == service))),
        "not granted"
    );
    Ok(())
}
fn pattern(expr: &str, s: &str) -> Result<bool> {
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};
    static CACHE: LazyLock<Mutex<HashMap<String, Regex>>> = LazyLock::new(Default::default);
    let mut c = CACHE.lock().unwrap();
    if !c.contains_key(expr) {
        if c.len() > 512 {
            c.clear()
        }
        c.insert(expr.into(), Regex::new(expr)?);
    }
    Ok(c[expr].is_match(s)?)
}
fn matches(s: &str, pattern: &str) -> Result<bool> {
    if let Some(re) = pattern.strip_prefix("re:") {
        return self::pattern(re, s);
    }
    Ok(s == pattern
        || s.starts_with(&format!("{pattern} "))
        || s.contains(&format!(" {pattern} "))
        || s.ends_with(&format!(" {pattern}")))
}
pub fn command(p: &Profile, cmd: &str) -> Result<()> {
    ensure!(!cmd.trim().is_empty(), "empty");
    if p.dir.as_os_str().is_empty() {
        anyhow::bail!("profile missing")
    }
    let root = p.dir.parent().and_then(Path::parent).context("root")?;
    if compatibility() || root.join("run/cron-v2/enabled").join(&p.name).is_file() {
        ensure!(
            worker(p, &serde_json::json!({"kind":"command","value":cmd}))?,
            "worker policy denied"
        );
        return Ok(());
    }
    if root.join("permissions.global.json").try_exists()? {
        let v: serde_json::Value =
            serde_json::from_str(&data::read(root, "permissions.global.json")?)?;
        for r in v["commands"]["deny"]
            .as_array()
            .context("bad global rules")?
        {
            ensure!(
                !pattern(r["pattern"].as_str().context("bad pattern")?, cmd)?,
                "global deny"
            );
        }
    }
    if let Some(policy) = rules(p)? {
        let c = policy.commands;
        for part in cmd
            .split([';', '|', '&', '\n', '`', '(', ')'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            for d in &c.deny {
                ensure!(!matches(part, d)?, "command denied")
            }
            if !c.allow_all {
                let mut ok = false;
                for k in &c.allow {
                    ok |= matches(part, k)?
                }
                ensure!(ok, "not allowed");
            }
        }
    }
    Ok(())
}
pub fn check_work(p: &Profile, dir: &Path) -> Result<bool> {
    let Some(pol) = rules(p)? else {
        return Ok(false);
    };
    for path in pol
        .file_roots_denied
        .iter()
        .chain(pol.file_roots_readonly.iter())
    {
        let path = Path::new(path);
        if path.is_absolute() {
            ensure!(
                !dir.starts_with(path.canonicalize().unwrap_or(path.into())),
                "workspace denied"
            )
        }
    }
    Ok(true)
}
pub fn readable(p: &Profile, file: &Path) -> Result<()> {
    let policy = rules(p)?.context("missing permissions")?;
    let f = file.canonicalize()?;
    let inside = |s: &String| {
        Path::new(s).is_absolute() && Path::new(s).canonicalize().is_ok_and(|r| f.starts_with(r))
    };
    ensure!(!policy.file_roots_denied.iter().any(inside), "denied");
    ensure!(
        policy
            .file_roots
            .iter()
            .chain(policy.file_roots_readonly.iter())
            .any(inside),
        "outside allowed root"
    );
    Ok(())
}
// The adapter runs outside the model's workspace. Inputs never appear in argv.
pub fn worker(p: &Profile, request: &serde_json::Value) -> Result<bool> {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let base = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = p.dir.parent().and_then(Path::parent).context("data root")?;
    ensure!(p.enabled && data::valid(&p.name), "inactive");
    let mut proc = Command::new(base.join("../.venv/bin/python"))
        .args(["-I", "-B"])
        .arg(base.join("permissions.py"))
        .arg(&p.dir)
        .current_dir(base)
        .env("ANIMAWORKS_DATA_DIR", root)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let sent = proc
        .stdin
        .take()
        .context("input")?
        .write_all(&serde_json::to_vec(request)?);
    let status = proc.wait()?;
    sent?;
    match status.code() {
        Some(0) => Ok(true),
        Some(3) => Ok(false),
        _ => anyhow::bail!("permission service unavailable"),
    }
}
pub fn compatibility() -> bool {
    std::env::var("AW_V2_COMPAT").as_deref() == Ok("1")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layers() -> Result<()> {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let d = root.join("animas/a");
        std::fs::create_dir_all(&d)?;
        let mut p: Profile = serde_json::from_str(r#"{"model":"test"}"#)?;
        p.dir = d.clone();
        std::fs::write(d.join("permissions.json"),serde_json::json!({"commands":{"allow_all":true,"deny":["stop","re:blocked"]},"external_tools":{"allow_all":true,"allow":["slack_send"],"deny":["slack_send"]},"file_roots":[root],"file_roots_denied":[d]}).to_string())?;
        assert!(command(&p, "printf ok").is_ok());
        assert!(command(&p, "printf ok && stop").is_err());
        assert!(command(&p, "blocked").is_err());
        assert!(external(&p, "slack", "send", true).is_err());
        assert!(external(&p, "github", "create-issue", true).is_err());
        external(&p, "github", "issues", false)?;
        assert!(readable(&p, &d.join("permissions.json")).is_err());
        std::fs::write(d.join("permissions.json"), "broken")?;
        assert!(command(&p, "printf ok").is_err());
        std::fs::remove_file(d.join("permissions.json"))?;
        std::fs::remove_dir(d)?;
        std::fs::remove_dir(root.join("animas"))?;
        std::fs::remove_dir(root)?;
        Ok(())
    }
}
