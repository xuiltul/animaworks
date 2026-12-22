// Browser sessions are minted only on the owner-only Unix socket.
use super::*;
use axum::{
    body::Body,
    extract::{
        Request,
        ws::{Message, WebSocketUpgrade},
    },
    http::{Method, header},
    middleware::{self, Next},
    response::{
        Html, IntoResponse, Response, Sse,
        sse::{Event as Frame, KeepAlive},
    },
};
use std::{convert::Infallible, time::Instant};

#[derive(Clone)]
struct Browser {
    host: String,
    tickets: Arc<Mutex<BTreeMap<String, Instant>>>,
    sessions: Arc<Mutex<BTreeMap<String, Instant>>>,
}
impl Browser {
    fn mint(&self) -> String {
        let mut map = self.tickets.lock().unwrap();
        map.retain(|_, t| t.elapsed().as_secs() < 60);
        let key = Uuid::new_v4().simple().to_string();
        map.insert(key.clone(), Instant::now());
        format!("http://{}/_login#{}", self.host, key)
    }
}
async fn guard(State(b): State<Browser>, req: Request, next: Next) -> Response {
    let h = req.headers();
    let origin = format!("http://{}", b.host);
    if h.get("host").and_then(|v| v.to_str().ok()) != Some(&b.host)
        || h.get("sec-fetch-site")
            .is_some_and(|s| s != "same-origin" && s != "none")
        || (!matches!(*req.method(), Method::GET | Method::HEAD)
            || h.contains_key(header::UPGRADE)
            || h.get(header::ORIGIN).is_some_and(|v| v != "null"))
            && h.get(header::ORIGIN).and_then(|v| v.to_str().ok()) != Some(&origin)
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let path = req.uri().path();
    if path == "/_login" && req.method() == Method::GET {
        return Html(r#"<!doctype html><meta charset=utf-8><title>AnimaWorks</title><body><script>
const ticket=location.hash.slice(1);history.replaceState(null,"","/_login");
fetch("/_login",{method:"POST",headers:{"X-AW-Ticket":ticket}}).then(r=>{if(r.ok)location.replace("/");else document.body.textContent="このリンクは失効しました。CLIから開き直してください。"})
</script>"#).into_response();
    }
    if path == "/_login" && req.method() == Method::POST {
        let ticket = h
            .get("x-aw-ticket")
            .and_then(|s| s.to_str().ok())
            .unwrap_or_default();
        if b.tickets
            .lock()
            .unwrap()
            .remove(ticket)
            .is_none_or(|t| t.elapsed().as_secs() >= 60)
        {
            return StatusCode::UNAUTHORIZED.into_response();
        }
        let id = Uuid::new_v4().simple().to_string();
        let mut sessions = b.sessions.lock().unwrap();
        sessions.retain(|_, t| t.elapsed().as_secs() < 3600);
        sessions.insert(id.clone(), Instant::now());
        return (
            [(
                header::SET_COOKIE,
                format!("aw_v2={id}; Path=/; HttpOnly; SameSite=Strict; Max-Age=3600"),
            )],
            StatusCode::NO_CONTENT,
        )
            .into_response();
    }
    let session = h
        .get(header::COOKIE)
        .and_then(|s| s.to_str().ok())
        .and_then(|s| s.split(';').find_map(|s| s.trim().strip_prefix("aw_v2=")))
        .unwrap_or_default();
    if b.sessions
        .lock()
        .unwrap()
        .get(session)
        .is_none_or(|t| t.elapsed().as_secs() >= 3600)
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if path == "/api/auth/logout" && req.method() == Method::POST {
        b.sessions.lock().unwrap().remove(session);
        return Json(json!({"ok":true})).into_response();
    }
    let mut res = next.run(req).await;
    for (k, v) in [
        ("x-content-type-options", "nosniff"),
        ("referrer-policy", "no-referrer"),
        ("cache-control", "no-store"),
        ("x-frame-options", "DENY"),
    ] {
        res.headers_mut().insert(k, v.parse().unwrap());
    }
    res
}

async fn file(root: PathBuf, rel: &str, template: bool) -> Result<Response, StatusCode> {
    let missing = StatusCode::NOT_FOUND;
    let root = tokio::fs::canonicalize(root).await.map_err(|_| missing)?;
    let path = tokio::fs::canonicalize(root.join(rel))
        .await
        .map_err(|_| missing)?;
    if !path.starts_with(root) || !path.is_file() {
        return Err(missing);
    }
    let bytes = tokio::fs::read(&path).await.map_err(|_| missing)?;
    if template {
        return Ok(Html(
            String::from_utf8(bytes)
                .map_err(|_| ERR)?
                .replace("__AW_BASE__", "")
                .replace("__AW_VERSION__", "v2")
                .replace(
                    "https://cdn.jsdelivr.net/npm/marked/marked.min.js",
                    "/v2-marked.js",
                ),
        )
        .into_response());
    }
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    Ok(([(header::CONTENT_TYPE, mime.as_ref())], Body::from(bytes)).into_response())
}
async fn fallback(State(a): State<Shared>, req: Request) -> Result<Response, StatusCode> {
    let path = req.uri().path();
    if path == "/api/system/frontend-logs" && req.method() == Method::POST {
        return Ok(StatusCode::NO_CONTENT.into_response());
    }
    if req.method() != Method::GET {
        return Err(StatusCode::METHOD_NOT_ALLOWED);
    }
    if let Some(api) = path.strip_prefix("/api/") {
        if std::env::var("AW_V2_COMPAT").as_deref() == Ok("1")
            && legacy_view(api)
            && python_live(&a.root)
        {
            return view(req.uri()).await;
        }
        let v = match api {
            "auth/me" => json!({"username":"owner","role":"owner","auth_mode":"local_session"}),
            "system/config" => {
                json!({"locale":"ja","setup_complete":true,"version":"v2","anima_defaults":{}})
            }
            "activity/recent" | "channels" | "dm" | "hub/members" => json!([]),
            "timeline" | "task-board/outcomes" => json!({"items":[],"has_more":false}),
            "task-board" => {
                let Json(rows) = events(State(a.clone())).await?;
                json!({"tasks":rows.as_array().ok_or(ERR)?.iter().filter(|v|v["kind"]=="task").collect::<Vec<_>>()})
            }
            "users" => json!([{"username":"owner","role":"owner"}]),
            "hub/info" => json!({"enabled":false}),
            "notifications/awaiting" => json!({"animas":{},"items":{}}),
            "system/available-models" => {
                json!({"models":a.people.values().map(|p|&p.model).collect::<std::collections::BTreeSet<_>>(),"groups":[]})
            }
            "activity/running-tasks" => {
                let Json(rows) = events(State(a.clone())).await?;
                let rows = rows.as_array().ok_or(ERR)?;
                json!({"animas":a.people.keys().map(|n|json!({"name":n,"tasks":rows.iter().filter(|r|r["name"]==*n && r["status"]=="running").collect::<Vec<_>>() })).collect::<Vec<_>>()})
            }
            "system/status" => {
                json!({"status":"running","version":"v2","animas":a.people.len(),"scheduler_running":!a.auto.is_empty()})
            }
            "system/health" => return health(State(a)).await.map(IntoResponse::into_response),
            _ => return Err(StatusCode::NOT_FOUND),
        };
        return Ok(Json(v).into_response());
    }
    let path = path
        .strip_prefix("/_v/v2/")
        .unwrap_or_else(|| path.trim_start_matches('/'));
    let rel = match path {
        "" => "index.html",
        "workspace" | "workspace/" => "workspace/index.html",
        "workspace/pixel" | "workspace/pixel/" => "workspace/pixel/index.html",
        "battle" | "battle/" => "battle/index.html",
        s => s,
    };
    file(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../server/static"),
        rel,
        rel.ends_with(".html"),
    )
    .await
}
async fn face(
    a: State<Shared>,
    Path((name, _)): Path<(String, String)>,
) -> Result<Response, StatusCode> {
    asset(a, Path((name, "avatar_bustup.png".into()))).await
}
async fn asset(
    State(a): State<Shared>,
    Path((name, f)): Path<(String, String)>,
) -> Result<Response, StatusCode> {
    let p = a.people.get(&name).ok_or(StatusCode::NOT_FOUND)?;
    if f == "metadata" {
        if std::env::var("AW_V2_COMPAT").as_deref() == Ok("1")
            && python_live(&a.root)
            && data::valid(&name)
        {
            return view(
                &format!("/api/animas/{name}/assets/metadata")
                    .parse()
                    .map_err(|_| BAD)?,
            )
            .await;
        }
        let mut meta = json!({"name":name,"assets":{},"assets_realistic":{},"animations":{},"expressions":{},"expressions_realistic":{},"colors":null,"display_mode":"anime"});
        for entry in std::fs::read_dir(p.dir.join("assets"))
            .into_iter()
            .flatten()
            .flatten()
        {
            let filename = entry.file_name();
            let Some(file) = filename.to_str() else {
                continue;
            };
            let Some((stem, ext)) = file.rsplit_once('.') else {
                continue;
            };
            if !data::valid(stem) {
                continue;
            }
            let (group, key) = match (stem, ext) {
                ("avatar_chibi", "glb") => ("assets", "model_chibi"),
                ("avatar_chibi_rigged", "glb") => ("assets", "model_rigged"),
                (s, "glb") if s.starts_with("anim_") => ("animations", &s[5..]),
                ("icon", "png") => ("assets", "avatar_icon"),
                ("icon_realistic", "png") => ("assets_realistic", "avatar_icon_realistic"),
                ("avatar_chibi" | "avatar_fullbody" | "avatar_bustup", "png") => ("assets", stem),
                ("avatar_fullbody_realistic" | "avatar_bustup_realistic", "png") => {
                    ("assets_realistic", stem)
                }
                (s, "png") if s.starts_with("avatar_bustup_") => {
                    let e = &s["avatar_bustup_".len()..];
                    e.strip_suffix("_realistic")
                        .map_or(("expressions", e), |k| ("expressions_realistic", k))
                }
                _ => continue,
            };
            let Ok(info) = entry.metadata() else { continue };
            if info.is_file() {
                meta[group][key] = json!({"filename":file,"url":format!("/api/animas/{name}/assets/{file}"),"size":info.len()});
            }
        }
        return Ok(Json(meta).into_response());
    }
    if f.starts_with('.')
        || f.contains('/')
        || !matches!(
            f.rsplit('.').next(),
            Some("png" | "jpg" | "webp" | "glb" | "gif")
        )
    {
        return Err(BAD);
    }
    let dir = p.dir.join("assets");
    let f = if dir.join(&f).is_file() {
        f
    } else if f.starts_with("icon") {
        "icon.png".into()
    } else {
        "avatar_bustup.png".into()
    };
    file(dir, &f, false).await
}
async fn feed(State(a): State<Shared>, Path(name): Path<String>, Query(t): Query<Thread>) -> Api {
    let Json(v) = history(State(a), Path(name), Query(t)).await?;
    let items = v["messages"]
        .as_array()
        .ok_or(ERR)?
        .iter()
        .cloned()
        .map(|mut m| {
            if m["role"] == "user" {
                m["role"] = json!("human")
            }
            m["text"] = m["content"].clone();
            json!({"kind":"message","message":m})
        })
        .collect::<Vec<_>>();
    Ok(Json(
        json!({"items":items,"has_more":false,"next_before":null}),
    ))
}
async fn prefs(State(a): State<Shared>) -> Api {
    let path = a.state.join("ui.json");
    Ok(Json(if path.exists() {
        serde_json::from_slice(&fs::read(path).map_err(|_| ERR)?).map_err(|_| ERR)?
    } else {
        json!({"state":null})
    }))
}
async fn save(State(a): State<Shared>, Json(v): Json<Value>) -> Api {
    if !v["state"].is_object() {
        return Err(BAD);
    }
    let tmp = a.state.join(Uuid::new_v4().to_string());
    fs::write(&tmp, v.to_string()).map_err(|_| ERR)?;
    fs::rename(tmp, a.state.join("ui.json")).map_err(|_| ERR)?;
    Ok(Json(json!({"ok":true})))
}
async fn detail(State(a): State<Shared>, Path(name): Path<String>) -> Api {
    let p = a.people.get(&name).ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(json!(p)))
}
async fn chat(
    State(a): State<Shared>,
    Path(name): Path<String>,
    Json(v): Json<Value>,
) -> Result<Response, StatusCode> {
    if ["images", "files"]
        .iter()
        .any(|k| v[k].as_array().is_some_and(|l| !l.is_empty()))
        || v["model"].as_str().is_some_and(|s| !s.is_empty())
    {
        return Err(StatusCode::UNPROCESSABLE_ENTITY);
    }
    let id = v["request_id"]
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let input = Input {
        message: v["message"].as_str().ok_or(BAD)?.into(),
        thread_id: v["thread_id"].as_str().unwrap_or("default").into(),
        request_id: Some(id.clone()),
    };
    let response = submit(State(a), Path((name, "chat".into())), Json(input));
    // Keep the SSE transport alive while the CLI is working.
    let stream = async_stream::stream! {
    yield Ok::<Frame,Infallible>(Frame::default().event("stream_start").data(json!({"response_id":id}).to_string()));
    match response.await{
    Ok(Json(r)) if r["status"]=="done"=>{
    yield Ok(Frame::default().event("text_delta").data(json!({"text":r["response"]}).to_string()));
    yield Ok(Frame::default().event("done").data(json!({"summary":r["response"],"emotion":"neutral","images":[],"files":[]}).to_string()));
    }
    _=>yield Ok(Frame::default().event("error").data(json!({"message":"実行結果を確認できません。イベント履歴で状態を確認してください。"}).to_string()))
    }
    };
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}
async fn ws(State(a): State<Shared>, upgrade: WebSocketUpgrade) -> Response {
    if policy::compatibility() {
        return compat::events(&a, upgrade);
    }
    upgrade.on_upgrade(move |mut socket|async move{
 let mut last=BTreeMap::new();
 let mut interval=tokio::time::interval(Duration::from_secs(1));
 loop{tokio::select!{
 frame=socket.recv()=>{match frame{None|Some(Err(_))|Some(Ok(Message::Close(_)))=>break,_=>{}}}
 _=interval.tick()=>{
 for name in a.people.keys(){
 let busy:bool=a.db.lock().unwrap().query_row("SELECT EXISTS(SELECT 1 FROM events WHERE name=? AND status='running')",[name],|r|r.get(0)).unwrap_or(false);
 if last.insert(name.clone(),busy)!=Some(busy){
 let data=json!({"type":"anima.status","data":{"name":name,"status":if busy{"working"}else{"idle"}}});
 if socket.send(Message::Text(data.to_string().into())).await.is_err(){return}
 }
 }
 }
 }}
 })
}
pub fn routers(a: Shared, port: u16, private: Router) -> (Router, Router) {
    let b = Browser {
        host: format!("127.0.0.1:{port}"),
        tickets: Default::default(),
        sessions: Default::default(),
    };
    let session = b.clone();
    let private = private.route(
        "/api/web/ticket",
        post(move || async move { Json(json!({"url":session.mint()})) }),
    );
    let browser = Router::new()
        .route(
            "/v2-marked.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript")],
                    include_str!("../vendor/marked/marked.min.js"),
                )
            }),
        )
        .route("/api/animas", get(list))
        .route("/api/animas/{name}/conversation/history", get(history))
        .route("/api/animas/{name}/chat/stream", post(chat))
        .route("/api/animas/{name}/assets/{file}", get(asset))
        .route("/api/chat/ui-state", get(prefs).put(save))
        .route("/api/animas/{name}/summary", get(detail))
        .route("/api/animas/{name}", get(detail))
        .route("/api/animas/{name}/conversation/feed", get(feed))
        .route("/api/animas/{name}/sessions", get(sessions))
        .route("/api/animas/{name}/stream/active", get(active))
        .route("/api/animas/{name}/assets/face/{emotion}", get(face))
        .route("/ws", get(ws))
        .route("/ws/voice/{name}", get(compat::voice))
        .fallback(fallback)
        .with_state(a.clone())
        .layer(middleware::from_fn_with_state(a, compat::dispatch))
        .layer(middleware::from_fn_with_state(b, guard));
    (browser, private)
}

// Only the owner's authenticated dashboard can read this closed set of v1 views.
// No client credentials, forwarded headers, arbitrary backends or mutations.
fn legacy_view(path: &str) -> bool {
    if path.contains('%') || path.contains("..") || path.contains('\\') {
        return false;
    }
    matches!(
        path,
        "timeline"
            | "channels"
            | "dm"
            | "task-board"
            | "task-board/summary"
            | "task-board/outcomes"
            | "system/scheduler"
            | "system/status"
            | "system/available-models"
            | "system/connections"
            | "activity/recent"
            | "activity/group"
            | "activity/running-tasks"
            | "notifications/awaiting"
            | "hub/info"
            | "hub/members"
            | "users"
            | "settings/activity-level"
            | "settings/activity-schedule"
            | "external-tasks"
            | "usage"
            | "org/chart"
            | "usage/summary"
            | "usage/providers"
            | "flows"
    ) || matches!(path.split('/').collect::<Vec<_>>().as_slice(),["channels"|"dm",id]|["channels",id,"reads"|"info"] if data::valid(id))
}
async fn view(uri: &axum::http::Uri) -> Result<Response, StatusCode> {
    let url = format!(
        "http://127.0.0.1:{}{}",
        compat::port(),
        uri.path_and_query().ok_or(BAD)?
    );
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(15))
        .build()
        .map_err(|_| ERR)?;
    let r = client
        .get(url)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let status = r.status();
    if !status.is_success() {
        return Err(status);
    }
    let data = r
        .json::<Value>()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(Json(data).into_response())
}
async fn sessions(State(a): State<Shared>, Path(name): Path<String>) -> Api {
    if !a.people.contains_key(&name) {
        return Err(StatusCode::NOT_FOUND);
    }
    let db = a.db.lock().unwrap();
    let mut q=db.prepare("SELECT thread,max(created),count(*) FROM events WHERE name=? AND kind='chat' GROUP BY thread ORDER BY max(created) DESC LIMIT 100").map_err(|_|ERR)?;
    let rows=q.query_map([name],|r|Ok(json!({"thread_id":r.get::<_,String>(0)?,"last_ts":r.get::<_,String>(1)?,"message_count":r.get::<_,u32>(2)?}))).map_err(|_|ERR)?;
    Ok(Json(
        json!({"sessions":rows.collect::<rusqlite::Result<Vec<_>>>().map_err(|_|ERR)?}),
    ))
}
async fn active(State(a): State<Shared>, Path(name): Path<String>) -> Api {
    let active: bool = a
        .db
        .lock()
        .unwrap()
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM events WHERE name=? AND kind='chat' AND status='running')",
            [name],
            |r| r.get(0),
        )
        .map_err(|_| ERR)?;
    Ok(Json(json!({"active":active})))
}
