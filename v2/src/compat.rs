// The owner session is authenticated by web::guard before this middleware runs.
// Never forward cookies, bearer credentials, arbitrary paths or redirects.
use super::*;
use axum::{
    body::Body,
    extract::{
        OriginalUri, Request,
        ws::{Message, WebSocketUpgrade},
    },
    http::{Method, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::tungstenite::Message as Wire;

pub fn port() -> u16 {
    #[cfg(debug_assertions)]
    if let Ok(port) = std::env::var("AW_V2_TEST_PORT") {
        return port.parse().expect("test port");
    }
    18500
}
fn enabled(a: &App) -> bool {
    policy::compatibility() && python_live(&a.root) && a.auto.is_empty()
}
fn route(method: &Method, path: &str) -> bool {
    let Some(path) = path.strip_prefix("/api/") else {
        return false;
    };
    let parts: Vec<_> = path.split('/').collect();
    let clean = |s: &str| data::valid(s);
    match parts.as_slice() {
        ["animas", "reload-all"] if method == Method::POST => true,
        ["voice", "meeting-profile", name] => method == Method::GET && clean(name),
        ["animas", name, tail @ ..] if clean(name) => match *method {
            Method::GET | Method::HEAD => {
                matches!(
                    tail,
                    [] | ["summary"
                        | "state"
                        | "heartbeat"
                        | "cron"
                        | "config"
                        | "permissions"
                        | "aliases"
                        | "background-tasks"
                        | "sessions"
                        | "conversation"
                        | "assets"]
                        | ["conversation", "history" | "feed" | "bg" | "tool-calls"]
                        | ["stream", "active"]
                ) || matches!(tail,["sessions"|"background-tasks",id]|["stream",id,"progress"] if clean(id))
                    || matches!(tail,["attachments",f]|["attachments",f,"preview"] if !f.starts_with('.') && !f.contains("..") && !f.contains('\\') && !f.to_ascii_lowercase().contains("%2f") && !f.to_ascii_lowercase().contains("%5c") && !f.to_ascii_lowercase().contains("%2e") && !f.contains("%25"))
            }
            Method::PUT => matches!(
                tail,
                ["permissions"
                    | "identity"
                    | "injection"
                    | "model"
                    | "background-model"
                    | "role"
                    | "aliases"]
            ),
            Method::POST => matches!(
                tail,
                ["start"
                    | "stop"
                    | "restart"
                    | "reload"
                    | "enable"
                    | "disable"
                    | "interrupt"
                    | "rename"
                    | "chat"
                    | "greet"]
                    | ["chat", "stream" | "compact"]
                    | ["bootstrap", "repair"]
                    | ["conversation", "compress" | "calls"]
            ),
            Method::DELETE => tail.is_empty() || tail == ["conversation"],
            _ => false,
        },
        _ => match *method {
            Method::GET => matches!(
                path,
                "animas"
                    | "system/config"
                    | "system/available-tools"
                    | "system/log-level"
                    | "system/token-budget"
                    | "shared/users"
                    | "discord/channels"
                    | "discord/channel-members"
            ),
            Method::POST => matches!(
                path,
                "system/reload"
                    | "system/log-level"
                    | "settings/display-mode"
                    | "animas/reload-all"
                    | "users"
            ),
            Method::PUT => {
                matches!(
                    path,
                    "settings/activity-level"
                        | "settings/activity-schedule"
                        | "system/config/value"
                        | "users/me/password"
                ) || matches!(parts.as_slice(),["discord","channel-members",id] if clean(id))
            }
            Method::DELETE => matches!(parts.as_slice(),["users",id] if clean(id)),
            _ => false,
        },
    }
}
pub async fn dispatch(State(a): State<Shared>, req: Request, next: Next) -> Response {
    if policy::compatibility()
        && req.uri().path().starts_with("/api/animas/")
        && req
            .uri()
            .path()
            .split('/')
            .nth(3)
            .is_some_and(|s| !data::valid(s))
    {
        return StatusCode::BAD_REQUEST.into_response();
    }
    if !policy::compatibility() || !route(req.method(), req.uri().path()) {
        return next.run(req).await;
    }
    if !enabled(&a) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    relay(req)
        .await
        .unwrap_or_else(|status| status.into_response())
}
async fn relay(req: Request) -> Result<Response, StatusCode> {
    let (parts, body) = req.into_parts();
    let url = format!(
        "http://127.0.0.1:{}{}",
        port(),
        parts.uri.path_and_query().ok_or(BAD)?
    );
    let fail = StatusCode::BAD_GATEWAY;
    let c = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(4))
        .read_timeout(Duration::from_secs(300))
        .build()
        .map_err(|_| fail)?;
    let mut r = c.request(parts.method.clone(), url);
    for h in [
        header::CONTENT_TYPE,
        header::ACCEPT,
        header::RANGE,
        header::IF_NONE_MATCH,
        header::HeaderName::from_static("last-event-id"),
    ] {
        if let Some(v) = parts.headers.get(&h) {
            r = r.header(h, v)
        }
    }
    if !matches!(parts.method, Method::GET | Method::HEAD) {
        let limit =
            if parts.uri.path().ends_with("/chat") || parts.uri.path().ends_with("/chat/stream") {
                100 << 20
            } else {
                4 << 20
            };
        let bytes = axum::body::to_bytes(body, limit)
            .await
            .map_err(|_| StatusCode::PAYLOAD_TOO_LARGE)?;
        if !bytes.is_empty()
            && !parts
                .headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|s| s.split(';').next() == Some("application/json"))
        {
            return Err(StatusCode::UNSUPPORTED_MEDIA_TYPE);
        }
        r = r.body(bytes);
    }
    let upstream = r.send().await.map_err(|_| fail)?;
    let mut out = Response::builder().status(upstream.status());
    for k in [
        header::CONTENT_TYPE,
        header::CONTENT_DISPOSITION,
        header::CONTENT_RANGE,
        header::ACCEPT_RANGES,
        header::ETAG,
        header::HeaderName::from_static("x-response-id"),
    ] {
        if let Some(v) = upstream.headers().get(&k) {
            out = out.header(k, v);
        }
    }
    if parts.uri.path().contains("/attachments/")
        && upstream
            .headers()
            .get(header::CONTENT_TYPE)
            .is_none_or(|v| v != "application/pdf")
    {
        out = out.header(
            header::CONTENT_SECURITY_POLICY,
            "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:",
        );
    }
    out.body(Body::from_stream(upstream.bytes_stream()))
        .map_err(|_| fail)
}
pub async fn voice(
    State(a): State<Shared>,
    Path(name): Path<String>,
    OriginalUri(uri): OriginalUri,
    upgrade: WebSocketUpgrade,
) -> Result<Response, StatusCode> {
    if !enabled(&a) || !data::valid(&name) || !a.people.contains_key(&name) {
        return Err(StatusCode::NOT_FOUND);
    }
    let url = format!(
        "ws://127.0.0.1:{}/ws/voice/{name}{}",
        port(),
        uri.query().map(|s| format!("?{s}")).unwrap_or_default()
    );
    Ok(socket(upgrade, url))
}
pub fn events(a: &App, upgrade: WebSocketUpgrade) -> Response {
    if !enabled(a) {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    socket(upgrade, format!("ws://127.0.0.1:{}/ws", port()))
}
fn socket(upgrade: WebSocketUpgrade, url: String) -> Response {
    upgrade.on_upgrade(move |mut ui|async move{
        let Ok(Ok((mut worker,_)))=tokio::time::timeout(Duration::from_secs(5),tokio_tungstenite::connect_async(url)).await else{
            let _=ui.send(Message::Close(Some(axum::extract::ws::CloseFrame{code:1011,reason:"worker unavailable".into()}))).await;return;
        };
        loop{
            tokio::select!{
                frame=ui.recv()=>{
                    let msg=match frame{
                        Some(Ok(Message::Text(t)))=>Wire::Text(t.to_string().into()),
                        Some(Ok(Message::Binary(b)))=>Wire::Binary(b),
                        Some(Ok(Message::Ping(_)|Message::Pong(_)))=>continue,
                        _=>break,
                    };
                    if worker.send(msg).await.is_err(){break}
                }
                frame=worker.next()=>{
                    let msg=match frame{
                        Some(Ok(Wire::Text(t)))=>Message::Text(t.to_string().into()),
                        Some(Ok(Wire::Binary(b)))=>Message::Binary(b),
                        Some(Ok(Wire::Close(c)))=>{
                            let _=ui.send(Message::Close(c.map(|c|axum::extract::ws::CloseFrame{code:c.code.into(),reason:c.reason.to_string().into()}))).await;break
                        }
                        Some(Ok(_))=>continue,
                        _=>break,
                    };
                    if ui.send(msg).await.is_err(){break}
                }
            }
        }
        let _=worker.close(None).await;
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scope() {
        assert!(route(&Method::POST, "/api/animas/a/chat/stream"));
        assert!(route(&Method::PUT, "/api/animas/a/permissions"));
        assert!(!route(&Method::GET, "/api/animas/a/attachments/%2e%2e"));
        assert!(!route(&Method::POST, "/api/internal/reload"));
        assert!(!route(&Method::GET, "/api/vault"));
        assert!(!route(&Method::PUT, "/api/animas/a/cron"));
    }
}
