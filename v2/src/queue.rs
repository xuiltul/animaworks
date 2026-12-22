use anyhow::{Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use std::path::Path;
pub struct Event {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub message: String,
    pub thread: String,
}

pub fn open(path: &Path) -> Result<Connection> {
    let db = Connection::open(path)?;
    db.execute_batch(
        "PRAGMA journal_mode=WAL;
 CREATE TABLE IF NOT EXISTS events(
 id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, message TEXT NOT NULL,
 thread TEXT NOT NULL, status TEXT DEFAULT 'queued', reply TEXT, commands INTEGER,
 created TEXT DEFAULT CURRENT_TIMESTAMP, finished TEXT);
 CREATE TABLE IF NOT EXISTS followups(job TEXT PRIMARY KEY, fingerprint TEXT, notified INTEGER);
 CREATE INDEX IF NOT EXISTS by_status ON events(status,name);
 UPDATE events SET status='uncertain' WHERE status='running';",
    )?;
    Ok(db)
}
pub fn add(db: &Connection, e: &Event) -> Result<bool> {
    ensure!(
        !e.message.trim().is_empty() && e.message.len() <= 64000,
        "invalid message"
    );
    Ok(db.execute("INSERT INTO events(id,name,kind,message,thread) VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING",params![e.id,e.name,e.kind,e.message,e.thread])?==1)
}
pub fn add_followup(
    db: &mut Connection,
    event: &Event,
    job: &str,
    output: &str,
    window: i64,
) -> Result<bool> {
    use sha2::{Digest, Sha256};
    let fp = format!("{:x}", Sha256::digest(output.as_bytes()));
    let tx = db.transaction()?;
    let changed = tx.execute(
        "INSERT INTO followups(job,fingerprint,notified) VALUES(?1,?2,unixepoch())
 ON CONFLICT(job) DO UPDATE SET fingerprint=?2,notified=unixepoch()
 WHERE fingerprint<>?2 OR notified<=unixepoch()-?3",
        params![job, fp, window],
    )?;
    if changed == 0 || !add(&tx, event)? {
        return Ok(false);
    }
    tx.commit()?;
    Ok(true)
}
pub fn claim(db: &Connection) -> Result<Option<Event>> {
    Ok(db
        .query_row(
            "UPDATE events SET status='running' WHERE rowid=(
 SELECT rowid FROM events WHERE status='queued' AND (name,thread) NOT IN
 (SELECT name,thread FROM events WHERE status IN ('running','uncertain')) ORDER BY rowid LIMIT 1)
 RETURNING id,name,kind,message,thread",
            [],
            |r| {
                Ok(Event {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    kind: r.get(2)?,
                    message: r.get(3)?,
                    thread: r.get(4)?,
                })
            },
        )
        .optional()?)
}
pub fn finish(db: &Connection, id: &str, status: &str, reply: &str, n: usize) -> Result<()> {
    ensure!(db.execute("UPDATE events SET status=?,reply=?,commands=?,finished=CURRENT_TIMESTAMP WHERE id=? AND status='running'",params![status,reply,n,id])?==1,"unexpected event state");
    Ok(())
}
pub fn get(db: &Connection, id: &str) -> Result<Value> {
    Ok(db.query_row("SELECT name,status,reply,commands,kind,thread FROM events WHERE id=?",[id],|r|Ok(json!({"id":id,"anima":r.get::<_,String>(0)?,"status":r.get::<_,String>(1)?,"response":r.get::<_,Option<String>>(2)?,"commands":r.get::<_,Option<usize>>(3)?,"kind":r.get::<_,String>(4)?,"thread_id":r.get::<_,String>(5)?})))?)
}
pub fn history(db: &Connection, name: &str, thread: &str) -> Result<Vec<Value>> {
    let mut stmt=db.prepare("SELECT message,reply,created,finished FROM events WHERE name=? AND thread=? AND status='done' ORDER BY rowid DESC LIMIT 10")?;
    let mut out = vec![];
    for r in stmt.query_map([name, thread], |r| {
        Ok([r.get::<_, String>(0)?, r.get(1)?, r.get(2)?, r.get(3)?])
    })? {
        let [m, a, t, u] = r?;
        out.push(json!({"role":"assistant","content":a,"ts":u,"thread_id":thread}));
        out.push(json!({"role":"user","content":m,"ts":t,"thread_id":thread}));
    }
    out.reverse();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn event(id: &str, name: &str) -> Event {
        Event {
            id: id.into(),
            name: name.into(),
            thread: "t".into(),
            kind: "chat".into(),
            message: "hello".into(),
        }
    }
    #[test]
    fn suppress_only_repeat_output() -> Result<()> {
        let mut db = open(Path::new(":memory:"))?;
        assert!(add_followup(
            &mut db,
            &event("one", "a"),
            "job",
            "alarm",
            21600
        )?);
        assert!(!add_followup(
            &mut db,
            &event("two", "a"),
            "job",
            "alarm",
            21600
        )?);
        assert!(add_followup(
            &mut db,
            &event("three", "a"),
            "job",
            "other",
            21600
        )?);
        assert!(add_followup(
            &mut db,
            &event("four", "a"),
            "job",
            "other",
            0
        )?);
        Ok(())
    }
    #[test]
    fn ordering_and_replay() -> Result<()> {
        let db = open(Path::new(":memory:"))?;
        assert!(add(&db, &event("1", "a"))?);
        assert!(!add(&db, &event("1", "a"))?);
        add(&db, &event("2", "a"))?;
        add(&db, &event("3", "b"))?;
        let mut other = event("4", "a");
        other.thread = "other".into();
        add(&db, &other)?;
        assert_eq!(claim(&db)?.unwrap().id, "1");
        assert_eq!(claim(&db)?.unwrap().id, "3");
        assert_eq!(claim(&db)?.unwrap().id, "4");
        assert!(claim(&db)?.is_none());
        finish(&db, "1", "done", "ok", 1)?;
        assert_eq!(claim(&db)?.unwrap().id, "2");
        assert!(finish(&db, "1", "done", "twice", 2).is_err());
        assert_eq!(history(&db, "a", "t")?.len(), 2);
        assert!(history(&db, "a", "other")?.is_empty());
        Ok(())
    }
    #[test]
    fn interrupted_work_is_not_retried() -> Result<()> {
        let path = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        {
            let db = open(&path)?;
            add(&db, &event("1", "a"))?;
            add(&db, &event("2", "a"))?;
            claim(&db)?;
        }
        let db = open(&path)?;
        assert_eq!(get(&db, "1")?["status"], "uncertain");
        assert!(claim(&db)?.is_none());
        drop(db);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
