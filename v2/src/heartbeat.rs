use crate::{
    App,
    data::{self, Profile},
};
use anyhow::Result;
use chrono::{DateTime, Local, Timelike};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
#[derive(Default, Deserialize)]
struct Global {
    heartbeat: Option<Heartbeat>,
    activity_level: Option<f64>,
}
#[derive(Deserialize)]
struct Heartbeat {
    interval_minutes: Option<u32>,
}
fn active(text: &str, hour: u32) -> bool {
    let range = fancy_regex::Regex::new(r"(\d{1,2}):\d{0,2}\s*-\s*(\d{1,2})").unwrap();
    let mut section = false;
    for line in text.lines() {
        let label = line.trim().trim_start_matches('#').trim().to_lowercase();
        if line.trim().starts_with('#') {
            section = false
        }
        let heading = label.split([':', '：']).next().unwrap_or("").trim();
        if matches!(
            heading,
            "活動時間" | "稼働時間" | "active hours" | "활동 시간" | "활동시간"
        ) {
            section = true
        }
        if section && let Ok(Some(c)) = range.captures(line) {
            let (start, end) = (c[1].parse::<u32>().unwrap(), c[2].parse::<u32>().unwrap());
            if start > 23 || end > 24 {
                continue;
            }
            return if start < end {
                (start..end).contains(&hour)
            } else {
                hour >= start || hour < end
            };
        }
    }
    true
}
fn timestamp(v: &Value) -> Option<i64> {
    Some(DateTime::parse_from_rfc3339(v.as_str()?).ok()?.timestamp())
}
fn prior(p: &Profile, now: DateTime<Local>) -> Option<i64> {
    for offset in 0..=2 {
        let day = (now - chrono::Duration::days(offset)).format("%Y-%m-%d");
        let Ok(log) = data::read(&p.dir, &format!("activity_log/{day}.jsonl")) else {
            continue;
        };
        for line in log.lines().rev().filter(|s| s.contains("heartbeat_start")) {
            if let Ok(v) = serde_json::from_str::<Value>(line)
                && v["type"] == "heartbeat_start"
            {
                return timestamp(&v["ts"]);
            }
        }
    }
    None
}
pub fn due(a: &App, p: &Profile, now: DateTime<Local>) -> Result<Option<String>> {
    if !p.dir.join("HEARTBEAT.md").exists() {
        return Ok(None);
    }
    let text = data::read(&p.dir, "HEARTBEAT.md")?;
    if text.trim().is_empty() || !active(&text, now.hour()) {
        return Ok(None);
    }
    let path = a.root.join("config.json");
    let cfg: Global = if path.exists() {
        serde_json::from_reader(fs::File::open(path)?)?
    } else {
        Global::default()
    };
    let minutes = p
        .heartbeat_interval_minutes
        .filter(|n| (1..=1440).contains(n))
        .or(cfg.heartbeat.and_then(|h| h.interval_minutes))
        .unwrap_or(30);
    let interval = ((minutes as f64 * 100. / cfg.activity_level.unwrap_or(100.).clamp(10., 400.))
        .round() as i64)
        .max(5)
        * 60;
    let (last,busy):(Option<i64>,bool)=a.db.lock().unwrap().query_row("SELECT max(unixepoch(created)),COALESCE(max(status IN ('queued','running','uncertain')),0) FROM events WHERE name=? AND kind='heartbeat'",[&p.name],|r|Ok((r.get(0)?,r.get(1)?)))?;
    if busy {
        return Ok(None);
    }
    if let Some(last) = last.or_else(|| prior(p, now)) {
        let mut due = last + interval;
        if let Ok(s) = data::read(&p.dir, "state/heartbeat_next.json")
            && let Ok(v) = serde_json::from_str::<Value>(&s)
            && let (Some(set), Some(next)) = (timestamp(&v["set_at"]), timestamp(&v["due_at"]))
            && set >= last
            && next >= set
        {
            due = due.min(next.max(last + 300));
        }
        if now.timestamp() < due {
            return Ok(None);
        }
    }
    Ok(Some(text))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hours() {
        let t = "## 活動時間\n23:00 - 7:00";
        assert!(active(t, 0));
        assert!(active(t, 23));
        assert!(!active(t, 7));
        assert!(active("Active hours: 0:00 - 24:00", 13));
    }
}
