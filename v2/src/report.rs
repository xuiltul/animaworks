// Metadata only. Never export command lines, inbox content or model output.
use crate::{commands, data};
use anyhow::{Context, Result};
use chrono::{DateTime, Local};
use rusqlite::{Connection, OpenFlags};
use std::{fmt::Write, fs, path::Path};
fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
pub fn refresh(root: &Path, out: &Path) -> Result<()> {
    let dir = root.join("run/cron-v2");
    let db = Connection::open_with_flags(
        dir.join("dispatch.sqlite3"),
        OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?;
    let approved = fs::read_to_string(dir.join("approved"))?;
    let now = Local::now();
    let mut body = String::new();
    let (mut total, mut completed, mut attention, mut running, mut waiting) = (0, 0, 0, 0, 0);
    let mut max_next = now;
    for p in data::profiles(root)?.values() {
        let marker = dir.join("enabled").join(&p.name);
        let since = fs::metadata(marker)
            .and_then(|m| m.modified())
            .map(DateTime::<Local>::from)
            .ok();
        for j in data::jobs(p)? {
            total += 1;
            let timer = j.timer()?;
            let next = timer.after(&now).next().context("missing next run")?;
            let digest = commands::digest(&p.name, &j);
            let mut q = db.prepare(
                "SELECT minute,status,started FROM runs WHERE digest=? ORDER BY minute DESC",
            )?;
            let runs = q
                .query_map([&digest], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            let ok = runs.iter().filter(|(_, s, _)| s == "done").count();
            let failed = runs
                .iter()
                .filter(|(_, s, _)| s == "failed" || s == "uncertain")
                .count();
            let stale = runs.iter().any(|(m, s, _)| {
                matches!(s.as_str(), "reserved" | "running") && m + 60 < now.timestamp() / 60
            });
            let times = runs
                .iter()
                .map(|r| r.0)
                .collect::<std::collections::HashSet<_>>();
            let missed = since
                .map(|start| {
                    timer
                        .after(&start)
                        .take_while(|t| t.timestamp() + 90 < now.timestamp())
                        .filter(|t| !times.contains(&(t.timestamp() / 60)))
                        .count()
                })
                .unwrap_or(0);
            let pending = runs
                .iter()
                .any(|(_, s, _)| matches!(s.as_str(), "reserved" | "running"));
            let (state, label) =
                if since.is_none() || !p.enabled || !approved.lines().any(|x| x == digest) {
                    ("bad", "登録確認")
                } else if failed > 0 || missed > 0 || stale {
                    ("bad", "要確認")
                } else if pending {
                    ("active", "実行中")
                } else if ok > 0 {
                    ("good", "完了")
                } else {
                    ("wait", "未到来")
                };
            match state {
                "good" => completed += 1,
                "active" => running += 1,
                "bad" => attention += 1,
                _ => {
                    waiting += 1;
                    max_next = max_next.max(next)
                }
            }
            let last = runs
                .first()
                .map(|(_, _, ts)| ts.chars().take(19).collect::<String>().replace('T', " "))
                .unwrap_or_else(|| "—".into());
            write!(
                body,
                "<tr class='{state}'><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td><td>{label}</td><td>{ok}</td><td>{failed}</td><td>{missed}</td><td>{}</td><td>{}</td></tr>",
                esc(&p.name),
                esc(&j.name),
                esc(&j.kind),
                esc(&j.schedule),
                esc(&last),
                next.format("%m/%d %H:%M")
            )?;
        }
    }
    let page = format!(
        r#"<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AnimaWorks v2 定期業務</title><style>
body{{font:14px system-ui;color:#21354b;margin:3vw;background:#f6f8fc}}h1{{font-size:24px}}section{{display:flex;gap:12px;flex-wrap:wrap}}b{{background:white;border:1px solid #dce6ef;padding:14px;border-radius:10px}}.good td:nth-child(5){{color:#117054}}.bad{{background:#ffebe4;color:#a23913}}.active{{background:#e3f1ff}}table{{background:white;border-collapse:collapse;width:100%;white-space:nowrap}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #e0e6ed}}th{{background:#244260;color:white;position:sticky;top:0}}div{{overflow:auto;max-height:70vh}}button{{padding:6px;margin:5px}}</style>
<h1>AnimaWorks v2　定期業務の実行状況</h1><p>更新日時　{} JST　全{total}件</p>
<section><b>完了　{completed}</b><b>実行中　{running}</b><b>未到来　{waiting}</b><b>要確認　{attention}</b></section>
<p>Python版の定刻通知をRust版が受け付けた後の記録です。完了はコマンドと必要な後続処理、またはLLMワーカーが成功を返したことを示します。送信先での受領や成果の内容は別途確認が必要です。未記録は予定時刻から90秒以上経ったものです。実行中の重複抑止も含みます。</p>
<p>未到来の最終予定　{} JST　ファイルを開き直すと更新結果を確認できます。</p>
<button onclick="document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.classList.contains('bad'))">要確認のみ</button><button onclick="document.querySelectorAll('tbody tr').forEach(r=>r.hidden=false)">すべて</button>
<div><table><thead><tr><th>担当</th><th>業務</th><th>種別</th><th>cron</th><th>状態</th><th>成功</th><th>失敗・不明</th><th>未記録</th><th>直近の開始</th><th>次回</th></tr></thead><tbody>{body}</tbody></table></div></html>"#,
        now.format("%Y-%m-%d %H:%M"),
        max_next.format("%Y-%m-%d %H:%M")
    );
    let tmp = out.with_extension("tmp");
    fs::write(&tmp, page)?;
    fs::rename(tmp, out)?;
    Ok(())
}
