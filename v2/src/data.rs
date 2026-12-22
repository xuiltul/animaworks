use anyhow::{Context, Result, ensure};
use chrono::Local;
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

#[derive(Deserialize, Serialize, Clone)]
pub struct Profile {
    #[serde(skip)]
    pub dir: PathBuf,
    #[serde(default)]
    pub name: String,
    pub model: String,
    #[serde(default)]
    pub execution_mode: String,
    pub supervisor: Option<String>,
    pub role: Option<String>,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub heartbeat_interval_minutes: Option<u32>,
    pub background_model: Option<String>,
    #[serde(skip_serializing)]
    pub credential: Option<String>,
    #[serde(skip_serializing)]
    pub background_credential: Option<String>,
}
fn yes() -> bool {
    true
}
pub fn valid(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 80
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
pub fn profiles(root: &Path) -> Result<BTreeMap<String, Profile>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(root.join("animas"))? {
        let entry = entry?;
        let dir = entry.path();
        if !entry.file_type()?.is_dir() || !dir.join("status.json").is_file() {
            continue;
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("invalid name"))?;
        ensure!(valid(&name), "invalid anima directory");
        let mut p: Profile =
            serde_json::from_str(&read(&dir, "status.json")?).context("invalid status")?;
        p.name = name.clone();
        p.dir = dir;
        out.insert(name, p);
    }
    ensure!(!out.is_empty(), "no profiles");
    Ok(out)
}
pub fn read(dir: &Path, file: &str) -> Result<String> {
    let path = dir.join(file);
    ensure!(
        path.canonicalize()?.starts_with(dir.canonicalize()?),
        "outside profile"
    );
    ensure!(
        path.is_file() && path.metadata()?.len() <= 4_000_000,
        "invalid file"
    );
    Ok(fs::read_to_string(path)?)
}
pub fn task_counts(root: &Path) -> Result<Value> {
    let path = root.join("shared/taskboard.sqlite3");
    if !path.exists() {
        return Ok(Value::Null);
    }
    let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut stmt=db.prepare("SELECT anima,json_extract(entry_json,'$.status'),count(*),sum(ready) FROM tasks WHERE archived=0 GROUP BY 1,2")?;
    let rows=stmt.query_map([],|r|Ok(json!({"anima":r.get::<_,String>(0)?,"status":r.get::<_,Option<String>>(1)?,"count":r.get::<_,i64>(2)?,"ready":r.get::<_,i64>(3)?})))?;
    Ok(Value::Array(rows.collect::<rusqlite::Result<_>>()?))
}
pub fn history(p: &Profile, thread: &str) -> Result<Vec<Value>> {
    ensure!(valid(thread), "invalid thread");
    let file = if thread == "default" {
        "state/conversation.json".to_owned()
    } else {
        format!("state/conversations/{thread}.json")
    };
    if p.dir.join(&file).exists() {
        let doc: Value = serde_json::from_str(&read(&p.dir, &file)?)?;
        if let Some(turns) = doc["turns"].as_array()
            && !turns.is_empty()
        {
            return Ok(turns[turns.len().saturating_sub(20)..].iter()
                .filter(|t| matches!(t["role"].as_str(),Some("assistant"|"human"|"user")))
                .map(|t|json!({"ts":t["timestamp"],"role":t["role"],"content":t["content"],"thread_id":thread})).collect());
        }
    }
    let dir = p.dir.join("transcripts");
    if !dir.exists() {
        return Ok(vec![]);
    }
    let mut dates = fs::read_dir(dir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|s| chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d.jsonl").is_ok())
        .collect::<Vec<_>>();
    dates.sort();
    let mut out = vec![];
    for f in dates.iter().rev().take(30) {
        let content = read(&p.dir, &format!("transcripts/{f}"))?;
        for l in content.lines().rev() {
            let Ok(v) = serde_json::from_str::<Value>(l) else {
                continue;
            };
            if v["thread_id"].as_str().unwrap_or("default") == thread {
                out.push(json!({"ts":v["ts"],"role":v["role"],"content":v["content"],"thread_id":thread}));
                if out.len() == 20 {
                    break;
                }
            }
        }
        if out.len() == 20 {
            break;
        }
    }
    out.reverse();
    Ok(out)
}

#[derive(Serialize)]
pub struct Job {
    pub name: String,
    pub kind: String,
    pub schedule: String,
    #[serde(skip)]
    pub body: String,
    #[serde(skip)]
    pub command: String,
    #[serde(skip)]
    pub skip: String,
    pub trigger: bool,
}
impl Job {
    pub fn timer(&self) -> Result<cron::Schedule> {
        let mut parts = self.schedule.split_whitespace().collect::<Vec<_>>();
        ensure!(parts.len() == 5, "expected five fields");
        // POSIX starts at Sunday=0, cron crate at Sunday=1.
        let day = parts
            .pop()
            .unwrap()
            .split(',')
            .map(|range| {
                range
                    .split('-')
                    .map(|n| match n.parse::<u8>() {
                        Ok(v) if v <= 7 => ((v % 7) + 1).to_string(),
                        _ => n.to_owned(),
                    })
                    .collect::<Vec<_>>()
                    .join("-")
            })
            .collect::<Vec<_>>()
            .join(",");
        Ok(cron::Schedule::from_str(&format!(
            "0 {} {day}",
            parts.join(" ")
        ))?)
    }
    pub fn next(&self) -> Option<String> {
        self.timer()
            .ok()?
            .upcoming(Local)
            .next()
            .map(|d| d.to_rfc3339())
    }
}
pub fn jobs(p: &Profile) -> Result<Vec<Job>> {
    if !p.dir.join("cron.md").exists() {
        return Ok(vec![]);
    }
    let mut out = vec![];
    let source = read(&p.dir, "cron.md")?;
    for part in format!("\n{source}").split("\n## ").skip(1) {
        let mut lines = part.lines();
        let mut j = Job {
            name: lines.next().unwrap_or("").trim().into(),
            kind: "llm".into(),
            schedule: String::new(),
            body: String::new(),
            command: String::new(),
            skip: String::new(),
            trigger: true,
        };
        for line in lines {
            let l = line.trim().trim_start_matches("- ");
            if let Some(expr) = l.strip_prefix("schedule:") {
                j.schedule = expr
                    .split('#')
                    .next()
                    .unwrap()
                    .trim()
                    .trim_matches(['\'', '"'])
                    .into()
            } else if let Some(k) = l.strip_prefix("type:") {
                j.kind = k.trim().into()
            } else if let Some(k) = l.strip_prefix("command:") {
                j.command = k.trim().into()
            } else if let Some(k) = l.strip_prefix("skip_pattern:") {
                j.skip = k.trim().trim_matches(['\'', '"']).into()
            } else if let Some(k) = l.strip_prefix("trigger_heartbeat:") {
                j.trigger = !matches!(k.trim(), "false" | "no" | "0")
            } else {
                j.body.push_str(line);
                j.body.push('\n')
            }
        }
        if !j.schedule.is_empty() {
            out.push(j)
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names() {
        for s in ["", "..", "../a", "a/b", "a\0", "a:b"] {
            assert!(!valid(s))
        }
        assert!(valid("a-12_b"))
    }
    #[test]
    fn weekday_conversion() -> Result<()> {
        let job = Job {
            name: "job".into(),
            kind: "llm".into(),
            schedule: "0 12 * * 1-5".into(),
            body: String::new(),
            command: String::new(),
            skip: String::new(),
            trigger: true,
        };
        let t = job.timer()?;
        assert!(t.includes(
            "2026-12-18T12:00:00+09:00".parse::<chrono::DateTime<chrono::FixedOffset>>()?
        ));
        assert!(!t.includes(
            "2026-12-19T12:00:00+09:00".parse::<chrono::DateTime<chrono::FixedOffset>>()?
        ));
        Ok(())
    }
}
