mod agent;
mod auth;
mod continuity;
mod identity;
mod proc_supervisor;
mod shell;
mod signal;
mod skydive;
mod social;
mod store;
mod vad;
mod voice;

use agent::{AgentHarness, ToolTrace};
use auth::AuthGate;
use continuity::ContinuityStore;
use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Path as AxumPath, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures_util::{stream, StreamExt};
use identity::NodeIdentity;
use serde::{Deserialize, Serialize};
use shell::ShellManager;
use signal::{SignalEnvelope, SignalHub};
use social::SocialPublisher;
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use store::CasStore;
use tower_http::cors::CorsLayer;
use tracing::info;
use vad::NeuralVad;
use voice::{OutOfCreditsFlag, VoiceCapabilities, VoiceEngine};

const INDEX_HTML: &str = include_str!("../web/index.html");
const DASHBOARD_HTML: &str = include_str!("../web/dashboard.html");
const TRANSCRIPTIONS_HTML: &str = include_str!("../web/transcriptions.html");
const HARNESS_HTML: &str = include_str!("../web/harness.html");
const XTERM_JS: &str = include_str!("../web/vendor/xterm.min.js");
const XTERM_CSS: &str = include_str!("../web/vendor/xterm.min.css");
const XTERM_FIT_JS: &str = include_str!("../web/vendor/addon-fit.min.js");
const INVITE_HTML: &str = include_str!("../web/invite.html");

struct AppState {
    store: Arc<CasStore>,
    voice: VoiceEngine,
    vad: NeuralVad,
    agent: AgentHarness,
    shell: Arc<ShellManager>,
    continuity: Arc<ContinuityStore>,
    signal: SignalHub,
    social: SocialPublisher,
    auth: AuthGate,
    http: reqwest::Client,
}

#[derive(Serialize)]
struct NodeInfo {
    node_id: String,
    version: &'static str,
    data_dir: String,
    workspace_root: String,
    signal_url: Option<String>,
    entries_count: usize,
    total_bytes: u64,
    neural_vad_ducking: bool,
    agent_harness_enabled: bool,
    agent_tool_count: usize,
    deepseek_configured: bool,
    agy_available: bool,
    out_of_credits: OutOfCreditsFlag,
    voice: VoiceCapabilities,
}

#[derive(Deserialize)]
struct CreditsFlagReq {
    active: bool,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    reason: Option<String>,
}

#[derive(Deserialize)]
struct SignAndSendReq {
    to_id: String,
    call_id: String,
    kind: String,
    payload: serde_json::Value,
    #[serde(default)]
    relay_url: Option<String>,
}

#[derive(Deserialize)]
struct PollQuery {
    #[serde(default)]
    relay: Option<String>,
}

#[derive(Deserialize)]
struct SetRelayReq {
    #[serde(default)]
    relay_url: Option<String>,
}

#[derive(Deserialize)]
struct AddPeerReq {
    node_id: String,
    #[serde(default)]
    signal_url: Option<String>,
}

#[derive(Deserialize)]
struct AgentRunReq {
    prompt: String,
}

#[derive(Deserialize)]
struct AgentToolReq {
    tool: String,
    #[serde(default)]
    args: serde_json::Value,
}

#[derive(Deserialize)]
struct RealtimeLogReq {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    reply: String,
    #[serde(default)]
    tools_used: Vec<ToolTrace>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Deserialize)]
struct MemoryUpsertReq {
    key: String,
    value: String,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Deserialize)]
struct CreateEntryReq {
    #[serde(default = "default_mime")]
    mime_type: String,
    #[serde(default)]
    audio_mode: Option<String>,
    #[serde(default)]
    audio_sources: Vec<String>,
}

fn default_mime() -> String {
    "video/webm".to_string()
}

#[derive(Deserialize)]
struct SyncQuery {
    #[serde(default)]
    since: u64,
}

fn load_local_env_file() {
    if let Ok(home) = env::var("HOME") {
        let env_path = PathBuf::from(home).join(".config/fieldlog/env");
        if let Ok(content) = std::fs::read_to_string(&env_path) {
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = line.split_once('=') {
                    let key = k.trim();
                    let val = v.trim().trim_matches('"').trim_matches('\'');
                    if !key.is_empty() && env::var_os(key).is_none() {
                        env::set_var(key, val);
                    }
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    load_local_env_file();
    tracing_subscriber::fmt()
        .with_env_filter(
            env::var("RUST_LOG").unwrap_or_else(|_| "fieldlog_node=info,tower_http=warn".into()),
        )
        .init();

    let data_dir = PathBuf::from(env::var("FIELDLOG_DATA_DIR").unwrap_or_else(|_| "./data".into()));
    let bind_addr: SocketAddr = env::var("FIELDLOG_BIND")
        .unwrap_or_else(|_| {
            env::var("PORT")
                .map(|p| format!("0.0.0.0:{}", p.trim()))
                .unwrap_or_else(|_| "0.0.0.0:8787".into())
        })
        .parse()?;

    let identity = NodeIdentity::load_or_create(&data_dir.join("identity.key"))?;
    let auth = AuthGate::from_env(&data_dir, identity.node_id().as_bytes());
    let default_signal_url = match env::var("FIELDLOG_SIGNAL_URL") {
        Ok(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "local" | "off") => None,
        Ok(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => {
            // When running on a local Mac (not the cloud relay itself), default to the shared
            // Ed25519-verified FieldLog Signal Relay so two Local nodes can dial each other out of the box.
            if env::var("RAILWAY_PUBLIC_DOMAIN").is_ok() {
                None
            } else {
                Some("https://fieldlog-web-production.up.railway.app".to_string())
            }
        }
    };
    let signal = SignalHub::new(&data_dir, identity.clone(), default_signal_url);
    let store = Arc::new(CasStore::open(&data_dir, identity)?);
    let voice = VoiceEngine::from_env(&data_dir);
    let vad = NeuralVad::from_env();
    let workspace_root = env::var("FIELDLOG_WORKSPACE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(format!("{}/dev", env::var("HOME").unwrap_or_else(|_| ".".into())))
        });
    let shell = Arc::new(ShellManager::new(workspace_root));
    let continuity = Arc::new(ContinuityStore::new(&data_dir));
    let agent = AgentHarness::from_env(
        &data_dir,
        Arc::clone(&store),
        Arc::clone(&shell),
        Arc::clone(&continuity),
    );
    let social = SocialPublisher::from_env();
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()?;

    info!(
        node_id = %store.node_id(),
        data_dir = %data_dir.display(),
        workspace = %agent.workspace_root().display(),
        bind = %bind_addr,
        neural_vad = vad.is_enabled(),
        agent_harness = agent.is_enabled(),
        allowlist_auth = auth.is_enabled(),
        "FieldLog IoT node starting"
    );

    let _processes = proc_supervisor::ProcessSupervisor::init_global(&data_dir);

    let state = Arc::new(AppState {
        store,
        voice,
        vad,
        agent,
        shell,
        continuity,
        signal,
        social,
        auth,
        http,
    });

    let app = Router::new()
        .route("/", get(serve_ui))
        .route("/favicon.ico", get(serve_favicon))
        .route("/signal-bloom.png", get(serve_favicon))
        .route("/dashboard", get(serve_dashboard))
        .route("/transcriptions", get(serve_transcriptions))
        .route("/harness", get(serve_harness))
        .route("/vendor/xterm.min.js", get(serve_xterm_js))
        .route("/vendor/xterm.min.css", get(serve_xterm_css))
        .route("/vendor/addon-fit.min.js", get(serve_xterm_fit_js))
        .route("/invite", get(serve_invite))
        .route("/epk", get(serve_epk))
        .route("/api/brand/{*path}", get(serve_brand_asset))
        .route("/api/auth/me", get(auth_me))
        .route("/api/auth/login", post(auth_login))
        .route("/api/auth/logout", post(auth_logout))
        .route("/api/invites/claim", post(invite_claim))
        .route("/api/invites", get(list_invites))
        .route("/api/node/info", get(node_info))
        .route("/api/credits/flag", get(get_credits_flag).post(set_credits_flag))
        .route("/api/entries", get(list_entries).post(create_entry))
        .route("/api/entries/transcribe-all", post(transcribe_all_entries))
        .route("/api/entries/{id}", get(get_entry))
        .route("/api/entries/{id}/chunks", post(append_chunk))
        .route("/api/entries/{id}/poster", post(set_poster))
        .route("/api/entries/{id}/finalize", post(finalize_entry))
        .route("/api/entries/{id}/transcribe", post(transcribe_entry))
        .route("/api/entries/{id}/stream", get(stream_entry))
        .route("/api/entries/{id}/export.mp4", get(export_entry_mp4))
        .route("/api/entries/{id}/export-vertical.mp4", get(export_entry_vertical_mp4))
        .route("/api/entries/{id}/reveal-vertical", post(reveal_entry_vertical_mp4))
        .route("/api/social/status", get(social_status))
        .route("/api/social/tiktok/publish", post(social_publish_tiktok))
        .route("/api/social/instagram/publish", post(social_publish_instagram))
        .route("/api/blocks/{sha256}", get(get_block))
        .route("/api/sync/log", get(sync_log))
        .route("/api/transcripts", get(list_transcripts))
        .route("/api/transcriptions/export", get(export_transcriptions))
        .route("/api/agent/run", post(agent_run))
        .route("/api/agent/runs", get(agent_runs))
        .route("/api/agent/stream", get(agent_work_stream))
        .route("/api/agent/tools", get(agent_tools_list))
        .route("/api/agent/tool", post(agent_exec_tool))
        .route("/api/agent/realtime-log", post(agent_realtime_log))
        .route("/api/agent/memory", get(agent_memory_list).post(agent_memory_upsert))
        .route("/api/agent/memory/{key}", delete(agent_memory_delete))
        .route("/api/continuity/brief", get(continuity_brief))
        .route("/api/continuity/reviewed", post(continuity_reviewed))
        .route("/api/continuity/checkpoints", get(continuity_list_checkpoints).post(continuity_create_checkpoint))
        .route("/api/continuity/checkpoints/{id}/resume", post(continuity_resume_checkpoint))
        .route("/api/continuity/checkpoints/{id}/done", post(continuity_done_checkpoint))
        .route("/api/continuity/checkpoints/{id}", delete(continuity_delete_checkpoint))
        .route("/api/shell/sessions", get(shell_list).post(shell_create))
        .route("/api/shell/sessions/{id}/stream", get(shell_stream))
        .route("/api/shell/sessions/{id}/input", post(shell_input))
        .route("/api/shell/sessions/{id}/resize", post(shell_resize))
        .route("/api/shell/sessions/{id}", delete(shell_kill))
        .route("/api/processes", get(processes_list))
        .route("/api/processes/stream", get(processes_stream))
        .route("/api/processes/kill-all", post(processes_kill_all))
        .route("/api/processes/{id}/kill", post(processes_kill))
        .route("/api/signal/sign", post(signal_sign_and_send))
        .route("/api/signal/send", post(signal_receive))
        .route("/api/signal/poll/{node_id}", get(signal_poll))
        .route("/api/signal/relay", post(signal_set_relay))
        .route("/api/peers", get(list_peers).post(add_peer))
        .route("/api/voice/turn", post(voice_turn))
        .route("/api/voice/turn/stream", post(voice_turn_stream))
        .route("/api/voice/transcribe-caller", post(voice_transcribe_caller))
        .route("/api/voice/realtime-session", post(voice_realtime_session))
        .route("/api/voice/reset", post(voice_reset))
        .route("/api/voice/vad", post(voice_vad))
        .route("/api/voice/vad/reset", post(voice_vad_reset))
        // Allow up to 64 MiB per individual video chunk (long recordings split into many chunks)
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn serve_ui() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn serve_favicon() -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "image/png")
        .header(header::CACHE_CONTROL, "public, max-age=3600")
        .body(Body::from(&include_bytes!("../web/signal-bloom.png")[..]))
        .unwrap()
}

async fn serve_dashboard() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn serve_transcriptions() -> Html<&'static str> {
    Html(TRANSCRIPTIONS_HTML)
}

fn resolve_brand_path(rel: &str) -> PathBuf {
    let cwd_brand = PathBuf::from("brand").join(rel);
    if cwd_brand.exists() {
        return cwd_brand;
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("brand")
        .join(rel)
}

async fn serve_epk() -> Result<Html<String>, (StatusCode, String)> {
    let epk_path = resolve_brand_path("epk/index.html");
    let html = tokio::fs::read_to_string(&epk_path)
        .await
        .map_err(not_found_err)?;
    Ok(Html(html))
}

async fn serve_brand_asset(
    AxumPath(rel): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    if rel.contains("..") {
        return Err((StatusCode::BAD_REQUEST, "invalid path".to_string()));
    }
    let full = resolve_brand_path(&rel);
    let bytes = tokio::fs::read(&full).await.map_err(not_found_err)?;
    let ct = if rel.ends_with(".jpg") || rel.ends_with(".jpeg") {
        "image/jpeg"
    } else if rel.ends_with(".png") {
        "image/png"
    } else if rel.ends_with(".svg") {
        "image/svg+xml"
    } else if rel.ends_with(".json") {
        "application/json"
    } else if rel.ends_with(".html") {
        "text/html; charset=utf-8"
    } else {
        "application/octet-stream"
    };
    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ct)
        .body(Body::from(bytes))
        .map_err(internal_err)?;
    Ok(resp)
}

#[derive(Deserialize)]
struct ExportQuery {
    #[serde(default)]
    format: Option<String>,
}

async fn export_transcriptions(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ExportQuery>,
) -> Result<Response, (StatusCode, String)> {
    let entries = state.store.list_entries().await.map_err(internal_err)?;
    let path = state.store.data_dir().join("transcripts.jsonl");
    let mut voice_turns: Vec<serde_json::Value> = Vec::new();
    if let Ok(content) = tokio::fs::read_to_string(&path).await {
        for line in content.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                voice_turns.push(v);
            }
        }
    }

    let fmt = q.format.as_deref().unwrap_or("md").to_lowercase();
    if fmt == "json" {
        let payload = serde_json::json!({
            "node_id": state.store.node_id(),
            "video_entries": entries,
            "voice_turns": voice_turns,
        });
        let body = serde_json::to_string_pretty(&payload).map_err(internal_err)?;
        return Ok((
            [
                (header::CONTENT_TYPE, "application/json; charset=utf-8"),
                (
                    header::CONTENT_DISPOSITION,
                    "attachment; filename=\"fieldlog-transcriptions.json\"",
                ),
            ],
            body,
        )
            .into_response());
    }

    let mut out = String::new();
    let is_txt = fmt == "txt";
    if is_txt {
        out.push_str("FIELDLOG TRANSCRIPTIONS ARCHIVE\n");
        out.push_str(&format!("Node: {}\n\n", state.store.node_id()));
        out.push_str("=== VIDEO FIELD LOG TRANSCRIPTS ===\n\n");
    } else {
        out.push_str("# FieldLog Transcriptions Archive\n\n");
        out.push_str(&format!("- **Node ID:** `{}`\n\n", state.store.node_id()));
        out.push_str("## Video Field Log Transcripts\n\n");
    }

    for e in &entries {
        if let Some(tx) = e.transcript.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let secs = e.total_duration_ms / 1000;
            if is_txt {
                out.push_str(&format!("[{}] ({} | {}s)\n{}\n\n", e.entry_id, e.created_at, secs, tx));
            } else {
                out.push_str(&format!("### `{}`\n*Recorded: {} · Duration: {}s*\n\n{}\n\n", e.entry_id, e.created_at, secs, tx));
            }
        }
    }

    if is_txt {
        out.push_str("=== VOICE COMPANION TRANSCRIPTS ===\n\n");
    } else {
        out.push_str("## Voice Companion Transcripts\n\n");
    }

    for t in &voice_turns {
        let ts = t.get("timestamp").and_then(|v| v.as_str()).unwrap_or("");
        let user = t.get("user").and_then(|v| v.as_str()).unwrap_or("");
        let ai = t.get("assistant").and_then(|v| v.as_str()).unwrap_or("");
        if is_txt {
            out.push_str(&format!("[{}]\nYou: {}\nAI: {}\n\n", ts, user, ai));
        } else {
            out.push_str(&format!("- **{}**\n  - **You:** {}\n  - **AI:** {}\n\n", ts, user, ai));
        }
    }

    let (ct, disp) = if is_txt {
        (
            "text/plain; charset=utf-8",
            "attachment; filename=\"fieldlog-transcriptions.txt\"",
        )
    } else {
        (
            "text/markdown; charset=utf-8",
            "attachment; filename=\"fieldlog-transcriptions.md\"",
        )
    };
    Ok(([(header::CONTENT_TYPE, ct), (header::CONTENT_DISPOSITION, disp)], out).into_response())
}

async fn list_transcripts(
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    let path = state.store.data_dir().join("transcripts.jsonl");
    let mut items: Vec<serde_json::Value> = Vec::new();
    if let Ok(content) = tokio::fs::read_to_string(&path).await {
        for line in content.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                items.push(v);
            }
        }
    }
    Json(items)
}

async fn node_info(State(state): State<Arc<AppState>>) -> Result<Json<NodeInfo>, (StatusCode, String)> {
    let entries = state.store.list_entries().await.map_err(internal_err)?;
    let total_bytes = entries.iter().map(|e| e.total_bytes).sum();
    Ok(Json(NodeInfo {
        node_id: state.store.node_id(),
        version: env!("CARGO_PKG_VERSION"),
        data_dir: state.store.data_dir().display().to_string(),
        workspace_root: state.agent.workspace_root().display().to_string(),
        signal_url: state.signal.default_signal_url(),
        entries_count: entries.len(),
        total_bytes,
        neural_vad_ducking: state.vad.is_enabled(),
        agent_harness_enabled: state.agent.is_enabled(),
        agent_tool_count: state.agent.tool_count(),
        deepseek_configured: state.agent.deepseek_configured(),
        agy_available: state.agent.agy_available(),
        out_of_credits: state.voice.out_of_credits(),
        voice: state.voice.capabilities(),
    }))
}

async fn get_credits_flag(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.voice.out_of_credits())
}

async fn set_credits_flag(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreditsFlagReq>,
) -> impl IntoResponse {
    let flag = state
        .voice
        .set_out_of_credits(req.active, req.provider, req.reason);
    Json(flag)
}

async fn list_entries(State(state): State<Arc<AppState>>) -> Result<impl IntoResponse, (StatusCode, String)> {
    let entries = state.store.list_entries().await.map_err(internal_err)?;
    Ok(Json(entries))
}

async fn create_entry(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateEntryReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let manifest = state
        .store
        .create_entry(req.mime_type, req.audio_mode, req.audio_sources)
        .await
        .map_err(internal_err)?;
    Ok((StatusCode::CREATED, Json(manifest)))
}

async fn get_entry(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    Ok(Json(manifest))
}

async fn append_chunk(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    if body.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty chunk".to_string()));
    }
    let duration_ms = headers
        .get("x-duration-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(5000);

    let (manifest, chunk) = state
        .store
        .append_chunk(&id, &body, duration_ms)
        .await
        .map_err(internal_err)?;

    Ok(Json(serde_json::json!({
        "entry_id": manifest.entry_id,
        "chunk": chunk,
        "total_bytes": manifest.total_bytes,
        "total_duration_ms": manifest.total_duration_ms,
        "merkle_root": manifest.merkle_root
    })))
}

async fn set_poster(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    if body.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty poster".to_string()));
    }
    let manifest = state
        .store
        .set_poster(&id, &body)
        .await
        .map_err(internal_err)?;
    Ok(Json(manifest))
}

#[derive(Deserialize)]
struct TranscribeQuery {
    #[serde(default)]
    model: Option<String>,
}

fn spawn_entry_transcription(state: Arc<AppState>, entry_id: String, model: Option<String>) {
    tokio::spawn(async move {
        let _ = state.store.set_transcript(&entry_id, "pending", None).await;
        let manifest = match state.store.get_entry(&entry_id).await {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!(entry_id = %entry_id, error = %e, "transcription load failed");
                return;
            }
        };
        let mut paths = Vec::with_capacity(manifest.chunks.len());
        for c in &manifest.chunks {
            if let Ok(p) = state.store.block_path(&c.sha256) {
                paths.push(p);
            }
        }
        let dual_channel = matches!(manifest.audio_mode.as_deref(), Some("mic+headphones" | "mic+caller"));
        let caller = manifest.audio_mode.as_deref() == Some("mic+caller");
        let requested = if caller { Some("local") } else { model.as_deref() };
        match state
            .voice
            .transcribe_video_chunks(&paths, requested, dual_channel)
            .await
        {
            Ok(text) if text.is_empty() && manifest.transcript.as_ref().is_some_and(|t| !t.is_empty()) => {
                let _ = state.store.set_transcript(&entry_id, "failed", None).await;
            }
            Ok(text) => {
                let text = if caller { text.replace("[Headphones]", "[Phone input]") } else { text };
                info!(
                    entry_id = %entry_id,
                    model = model.as_deref().unwrap_or("auto"),
                    chars = text.len(),
                    "video field log transcribed"
                );
                let _ = state.store.set_transcript(&entry_id, "ready", Some(text)).await;
            }
            Err(e) => {
                tracing::warn!(entry_id = %entry_id, error = %e, "video transcription failed");
                let _ = state.store.set_transcript(&entry_id, "failed", None).await;
            }
        }
    });
}

async fn finalize_entry(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let manifest = state
        .store
        .finalize_entry(&id)
        .await
        .map_err(internal_err)?;
    if !manifest.chunks.is_empty() {
        spawn_entry_transcription(Arc::clone(&state), id, None);
    }
    Ok(Json(manifest))
}

async fn transcribe_entry(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<TranscribeQuery>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if manifest.chunks.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "entry has no chunks".to_string()));
    }
    if let Some(mode) = q.model.as_deref().filter(|s| s.starts_with("speakers")) {
        if mode != "speakers" && (matches!(manifest.audio_mode.as_deref(), Some("mic+headphones" | "mic+caller"))
            || !matches!(mode, "speakers-2" | "speakers-3" | "speakers-4" | "speakers-5" | "speakers-6" | "speakers-7" | "speakers-8")) {
            return Err((StatusCode::BAD_REQUEST, "Choose Auto for separate audio channels or 2–8 speakers for a mixed recording".into()));
        }
        if !state.voice.speakers_available() {
            return Err((StatusCode::SERVICE_UNAVAILABLE, "Local speaker models unavailable".into()));
        }
        if !manifest.finalized || manifest.transcript_status.as_deref() == Some("pending") {
            return Err((StatusCode::CONFLICT, "Finish recording or wait for transcription".into()));
        }
    }
    let updated = state
        .store
        .set_transcript(&id, "pending", None)
        .await
        .map_err(internal_err)?;
    spawn_entry_transcription(Arc::clone(&state), id, q.model);
    Ok((StatusCode::ACCEPTED, Json(updated)))
}

async fn transcribe_all_entries(
    State(state): State<Arc<AppState>>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let entries = state.store.list_entries().await.map_err(internal_err)?;
    let mut queued = Vec::new();
    let mut skipped = 0usize;
    for e in entries {
        let status = e.transcript_status.as_deref().unwrap_or("");
        let has_tx = e.transcript.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
        if !e.chunks.is_empty() && !has_tx && status != "pending" {
            let _ = state.store.set_transcript(&e.entry_id, "pending", None).await;
            spawn_entry_transcription(Arc::clone(&state), e.entry_id.clone(), None);
            queued.push(e.entry_id);
        } else {
            skipped += 1;
        }
    }
    Ok((
        StatusCode::ACCEPTED,
        Json(serde_json::json!({
            "queued": queued,
            "queued_count": queued.len(),
            "skipped": skipped,
        })),
    ))
}

/// Stream concatenated content-addressed chunks directly from disk with HTTP Range support
/// so browsers can play and scrub multi-hour recordings without buffering the whole file in RAM.
async fn stream_entry(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Response, (StatusCode, String)> {
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    let mime = manifest.mime_type.clone();
    let total_bytes = manifest.total_bytes;

    if total_bytes == 0 {
        return Err((StatusCode::NOT_FOUND, "entry has no media chunks".to_string()));
    }

    let range_header = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| parse_byte_range(s, total_bytes));

    let (status, start, end) = match range_header {
        Some((s, e)) => (StatusCode::PARTIAL_CONTENT, s, e),
        None => (StatusCode::OK, 0, total_bytes - 1),
    };

    // Build slice plan across only the chunks overlapping [start, end]
    let mut slices: Vec<(PathBuf, usize, usize)> = Vec::new();
    let mut cursor: u64 = 0;
    for chunk in &manifest.chunks {
        let chunk_start = cursor;
        let chunk_end = cursor + chunk.bytes;
        cursor = chunk_end;

        if chunk_end <= start {
            continue;
        }
        if chunk_start > end {
            break;
        }

        let local_start = start.saturating_sub(chunk_start) as usize;
        let local_end = ((end + 1).min(chunk_end) - chunk_start) as usize;
        let p = state.store.block_path(&chunk.sha256).map_err(internal_err)?;
        slices.push((p, local_start, local_end));
    }

    let chunk_stream = stream::iter(slices).then(|(path, local_start, local_end)| async move {
        let data = tokio::fs::read(path).await?;
        let end_clamped = local_end.min(data.len());
        let start_clamped = local_start.min(end_clamped);
        Ok::<Bytes, std::io::Error>(Bytes::copy_from_slice(&data[start_clamped..end_clamped]))
    });

    let content_len = end - start + 1;
    let body = Body::from_stream(chunk_stream);
    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, mime)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, content_len.to_string())
        .header(header::CACHE_CONTROL, "no-store");

    if status == StatusCode::PARTIAL_CONTENT {
        builder = builder.header(
            header::CONTENT_RANGE,
            format!("bytes {}-{}/{}", start, end, total_bytes),
        );
    }

    let resp = builder.body(body).map_err(internal_err)?;
    Ok(resp)
}

/// Export an entry as a YouTube-ready H.264/AAC MP4 clip with +faststart.
async fn export_entry_mp4(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if manifest.chunks.is_empty() {
        return Err((StatusCode::NOT_FOUND, "entry has no media chunks".to_string()));
    }

    let tmp_dir = env::temp_dir().join(format!("fieldlog_mp4_{}", uuid::Uuid::new_v4()));
    tokio::fs::create_dir_all(&tmp_dir)
        .await
        .map_err(internal_err)?;
    let raw_in = tmp_dir.join("input.webm");
    let mp4_out = tmp_dir.join("clip.mp4");

    let mut f = tokio::fs::File::create(&raw_in).await.map_err(internal_err)?;
    for chunk in &manifest.chunks {
        let p = state.store.block_path(&chunk.sha256).map_err(internal_err)?;
        let bytes = tokio::fs::read(&p).await.map_err(internal_err)?;
        tokio::io::AsyncWriteExt::write_all(&mut f, &bytes)
            .await
            .map_err(internal_err)?;
    }
    drop(f);

    let ffmpeg_bin = env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());
    let out = proc_supervisor::ProcessSupervisor::global()
        .command(
            proc_supervisor::ProcessCategory::Media,
            "ffmpeg-export-mp4",
            &ffmpeg_bin,
        )
        .args([
            "-y",
            "-i",
            raw_in.to_str().unwrap(),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            mp4_out.to_str().unwrap(),
        ])
        .output()
        .await
        .map_err(internal_err)?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).to_string();
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("ffmpeg mp4 export failed: {}", err),
        ));
    }

    let mp4_bytes = tokio::fs::read(&mp4_out).await.map_err(internal_err)?;
    let _ = tokio::fs::remove_dir_all(&tmp_dir).await;

    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "video/mp4")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{}-youtube.mp4\"", id),
        )
        .header(header::CONTENT_LENGTH, mp4_bytes.len().to_string())
        .body(Body::from(mp4_bytes))
        .map_err(internal_err)?;
    Ok(resp)
}

/// Export an entry as a 1080x1920 9:16 TikTok & Instagram Reels-ready MP4 (H.264/AAC + loudnorm).
async fn export_entry_vertical_mp4(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let tmp_mp4 = env::temp_dir().join(format!("fieldlog_v916_{}.mp4", uuid::Uuid::new_v4()));
    state
        .social
        .render_vertical_mp4(&state.store, &id, &tmp_mp4)
        .await
        .map_err(internal_err)?;
    let mp4_bytes = tokio::fs::read(&tmp_mp4).await.map_err(internal_err)?;
    let _ = tokio::fs::remove_file(&tmp_mp4).await;

    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "video/mp4")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{}-tiktok-reels-9x16.mp4\"", id),
        )
        .header(header::CONTENT_LENGTH, mp4_bytes.len().to_string())
        .body(Body::from(mp4_bytes))
        .map_err(internal_err)?;
    Ok(resp)
}

/// Render 9:16 MP4 into ~/Downloads/FieldLog-Social/ and reveal in Finder for instant AirDrop to iPhone.
async fn reveal_entry_vertical_mp4(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let (path, size) = state
        .social
        .export_vertical_to_downloads(&state.store, &id, true)
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({
        "ok": true,
        "entry_id": id,
        "path": path.display().to_string(),
        "bytes": size
    })))
}

async fn social_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.social.status())
}

#[derive(Deserialize)]
struct SocialPublishReq {
    entry_id: String,
    #[serde(default)]
    caption: Option<String>,
    #[serde(default)]
    public_base_url: Option<String>,
}

async fn social_publish_tiktok(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SocialPublishReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let manifest = state.store.get_entry(&req.entry_id).await.map_err(not_found_err)?;
    let cap = req
        .caption
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| SocialPublisher::build_caption(manifest.transcript.as_deref(), &req.entry_id));
    let res = state
        .social
        .publish_tiktok_draft(&state.store, &req.entry_id, Some(&cap))
        .await
        .map_err(internal_err)?;
    Ok(Json(res))
}

async fn social_publish_instagram(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SocialPublishReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let manifest = state.store.get_entry(&req.entry_id).await.map_err(not_found_err)?;
    let cap = req
        .caption
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| SocialPublisher::build_caption(manifest.transcript.as_deref(), &req.entry_id));
    let res = state
        .social
        .publish_instagram_reel(&req.entry_id, &cap, req.public_base_url.as_deref())
        .await
        .map_err(internal_err)?;
    Ok(Json(res))
}

fn parse_byte_range(header_val: &str, total: u64) -> Option<(u64, u64)> {
    let spec = header_val.strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (s_str, e_str) = first.split_once('-')?;
    if s_str.is_empty() {
        let suffix: u64 = e_str.parse().ok()?;
        let start = total.saturating_sub(suffix);
        return Some((start, total - 1));
    }
    let start: u64 = s_str.parse().ok()?;
    if start >= total {
        return None;
    }
    let end = if e_str.is_empty() {
        total - 1
    } else {
        e_str.parse::<u64>().ok()?.min(total - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}

/// Fetch a raw content-addressed SHA-256 block (used for poster thumbnails and P2P sync).
async fn get_block(
    State(state): State<Arc<AppState>>,
    AxumPath(sha256): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let bytes = state.store.get_block(&sha256).await.map_err(not_found_err)?;
    let content_type = if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.starts_with(b"RIFF") {
        "image/webp"
    } else {
        "application/octet-stream"
    };

    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "public, max-age=31536000, immutable")
        .body(Body::from(bytes))
        .map_err(internal_err)?;
    Ok(resp)
}

async fn sync_log(
    State(state): State<Arc<AppState>>,
    Query(q): Query<SyncQuery>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let events = state.store.read_sync_log(q.since).await.map_err(internal_err)?;
    Ok(Json(events))
}

async fn agent_run(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AgentRunReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if req.prompt.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty prompt".to_string()));
    }
    let run = state.agent.run_turn(req.prompt.trim()).await.map_err(|e| {
        let msg = e.to_string();
        if VoiceEngine::is_out_of_credits_error_str(&msg) {
            state.voice.trip_out_of_credits("agent", &msg);
        }
        internal_err(e)
    })?;
    Ok(Json(run))
}

async fn agent_runs(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.agent.list_runs().await)
}

async fn agent_tools_list(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(serde_json::json!({
        "count": state.agent.tool_count(),
        "deepseek_configured": state.agent.deepseek_configured(),
        "agy_available": state.agent.agy_available(),
        "tools": AgentHarness::realtime_tool_definitions(),
    }))
}

async fn agent_exec_tool(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AgentToolReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if req.tool.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty tool name".to_string()));
    }
    let res = state.agent.execute_single_tool(req.tool.trim(), &req.args).await;
    Ok(Json(res))
}

async fn agent_realtime_log(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RealtimeLogReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let prompt = req.prompt.trim();
    let reply = req.reply.trim();
    if !prompt.is_empty() || !reply.is_empty() {
        state.voice.archive_turn(prompt, reply);
    }
    let model = req.model.unwrap_or_else(|| "gpt-realtime".to_string());
    let run = state.agent.record_realtime_turn(
        if prompt.is_empty() { "(voice)" } else { prompt },
        reply,
        req.tools_used,
        &model,
    );
    Ok(Json(run))
}

async fn agent_memory_list(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.agent.list_memories().await)
}

async fn agent_memory_upsert(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MemoryUpsertReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let fact = state
        .agent
        .upsert_memory(&req.key, &req.value, req.tags)
        .await
        .map_err(internal_err)?;
    Ok(Json(fact))
}

async fn agent_memory_delete(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(key): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let removed = state.agent.delete_memory(&key).await.map_err(internal_err)?;
    Ok(Json(serde_json::json!({ "removed": removed, "key": key })))
}

/// Sign an outgoing WebRTC signaling envelope with this node's Ed25519 key and deliver it
/// either to a remote signaling relay URL or to this node's built-in relay mailbox.
async fn signal_sign_and_send(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SignAndSendReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let to_id = req.to_id.trim().trim_start_matches("fl:").to_string();
    let env = state
        .signal
        .sign_envelope(to_id, req.call_id, req.kind, req.payload);

    let relay = req
        .relay_url
        .filter(|s| !s.trim().is_empty())
        .or_else(|| state.signal.default_signal_url());

    if let Some(relay_base) = relay {
        let url = format!("{}/api/signal/send", relay_base.trim_end_matches('/'));
        info!(kind = %env.kind, to = %env.to_id, relay = %url, "forwarding signed signal to remote relay");
        let resp = state
            .http
            .post(&url)
            .json(&env)
            .send()
            .await
            .map_err(internal_err)?;
        if !resp.status().is_success() {
            tracing::warn!(status = %resp.status(), relay = %url, "remote signal relay rejected envelope");
            return Err((
                StatusCode::BAD_GATEWAY,
                format!("remote signal relay returned {}", resp.status()),
            ));
        }
    } else {
        info!(kind = %env.kind, to = %env.to_id, "enqueuing signed signal in local mailbox");
        state.signal.enqueue(env.clone()).await;
    }

    Ok(Json(env))
}

async fn signal_set_relay(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SetRelayReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let updated = state
        .signal
        .set_default_signal_url(req.relay_url)
        .map_err(internal_err)?;
    info!(relay = ?updated, "updated default signal relay URL");
    Ok(Json(serde_json::json!({ "ok": true, "signal_url": updated })))
}

/// Blind signaling relay endpoint: verifies Ed25519 signature against `from_id` and queues for `to_id`.
async fn signal_receive(
    State(state): State<Arc<AppState>>,
    Json(env): Json<SignalEnvelope>,
) -> Result<StatusCode, (StatusCode, String)> {
    if !SignalHub::verify_envelope(&env) {
        return Err((StatusCode::UNAUTHORIZED, "invalid ed25519 signal signature".to_string()));
    }
    state.signal.enqueue(env).await;
    Ok(StatusCode::ACCEPTED)
}

/// Drain incoming signed signaling envelopes for `node_id` (locally and optionally from a remote relay).
async fn signal_poll(
    State(state): State<Arc<AppState>>,
    AxumPath(node_id): AxumPath<String>,
    Query(q): Query<PollQuery>,
) -> impl IntoResponse {
    let clean_id = node_id.trim().trim_start_matches("fl:").to_string();
    let mut envelopes = state.signal.drain(&clean_id).await;

    let relay = q
        .relay
        .filter(|s| !s.trim().is_empty())
        .or_else(|| state.signal.default_signal_url());

    if let Some(relay_base) = relay {
        let url = format!(
            "{}/api/signal/poll/{}",
            relay_base.trim_end_matches('/'),
            clean_id
        );
        if let Ok(resp) = state.http.get(&url).send().await {
            if let Ok(remote_envs) = resp.json::<Vec<SignalEnvelope>>().await {
                for env in remote_envs {
                    if SignalHub::verify_envelope(&env) {
                        envelopes.push(env);
                    }
                }
            }
        }
    }

    Json(envelopes)
}

async fn list_peers(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.signal.list_peers().await)
}

async fn add_peer(
    State(state): State<Arc<AppState>>,
    Json(req): Json<AddPeerReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let clean_id = req.node_id.trim().trim_start_matches("fl:").to_string();
    if clean_id.len() != 64 {
        return Err((StatusCode::BAD_REQUEST, "node_id must be 64-char hex Ed25519 key".to_string()));
    }
    let list = state
        .signal
        .upsert_peer(clean_id, req.signal_url)
        .await
        .map_err(internal_err)?;
    Ok(Json(list))
}

async fn voice_turn(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if body.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty audio".to_string()));
    }

    // Route through the agentic coding harness when enabled; fall back to plain voice chat offline
    let wav = if state.agent.is_enabled() {
        let transcript = state
            .voice
            .transcribe_audio_bytes(&body)
            .await
            .map_err(internal_err)?;
        info!(transcript = %transcript, "voice-agent turn transcribed");

        if transcript.trim().is_empty() {
            return Ok(StatusCode::NO_CONTENT.into_response());
        }

        let reply_text = if voice::new_session_command(&transcript) {
            reset_conversation(&state).await;
            "New session started.".to_string()
        } else {
            match state.agent.run_turn(&transcript).await {
                Ok(run) => {
                    info!(
                        tools = run.tools_used.len(),
                        reply = %run.reply,
                        "voice-agent turn completed"
                    );
                    state.voice.archive_turn(&transcript, &run.reply);
                    run.reply
                }
                Err(e) => {
                    tracing::warn!(error = %e, "agent turn failed, falling back to local voice");
                    let fallback_wav = state
                        .voice
                        .process_voice_turn(&body)
                        .await
                        .map_err(internal_err)?;
                    if fallback_wav.is_empty() {
                        return Ok(StatusCode::NO_CONTENT.into_response());
                    }
                    return Ok(Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "audio/wav")
                        .header(header::CACHE_CONTROL, "no-store")
                        .body(Body::from(fallback_wav))
                        .map_err(internal_err)?);
                }
            }
        };

        state
            .voice
            .synthesize_reply_wav(&reply_text)
            .await
            .map_err(internal_err)?
    } else {
        state
            .voice
            .process_voice_turn(&body)
            .await
            .map_err(internal_err)?
    };

    if wav.is_empty() {
        return Ok(StatusCode::NO_CONTENT.into_response());
    }

    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(wav))
        .map_err(internal_err)?;
    Ok(resp)
}

#[derive(Deserialize, Default)]
struct VoiceQuery {
    #[serde(default)]
    voice: Option<String>,
}

async fn voice_turn_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<VoiceQuery>,
    body: Bytes,
) -> Result<Response, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if body.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty audio".to_string()));
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let state_clone = Arc::clone(&state);
    let voice_opt = q.voice;
    tokio::spawn(async move {
        if state_clone.agent.is_enabled() {
            match state_clone.voice.transcribe_audio_bytes(&body).await {
                Ok(transcript) if voice::new_session_command(&transcript) => {
                    reset_conversation(&state_clone).await;
                    VoiceEngine::notify_new_session(&tx).await;
                    return;
                }
                Ok(transcript) if !transcript.trim().is_empty() => {
                    match state_clone.agent.run_turn(&transcript).await {
                        Ok(run) => {
                            info!(
                                tools = run.tools_used.len(),
                                "streaming voice-agent turn completed"
                            );
                            if let Err(e) = state_clone
                                .voice
                                .stream_text_reply_pcm(&transcript, &run.reply, voice_opt.as_deref(), &tx)
                                .await
                            {
                                tracing::warn!(error = %e, "streaming agent PCM reply failed");
                            }
                            return;
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "agent turn failed in stream, falling back to plain voice");
                        }
                    }
                }
                Ok(_) => {
                    let done = serde_json::json!({"type":"empty"}).to_string();
                    let mut pkt = Vec::with_capacity(5 + done.len());
                    pkt.push(3u8);
                    pkt.extend_from_slice(&(done.len() as u32).to_be_bytes());
                    pkt.extend_from_slice(done.as_bytes());
                    let _ = tx.send(Ok(Bytes::from(pkt))).await;
                    return;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "streaming STT failed before agent turn");
                }
            }
        }
        if let Err(e) = state_clone
            .voice
            .run_streaming_voice_turn(&body, voice_opt.as_deref(), &tx)
            .await
        {
            tracing::warn!(error = %e, "streaming voice turn failed");
        }
    });

    let byte_stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });

    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CACHE_CONTROL, "no-store")
        .header("X-FieldLog-Audio-Format", "pcm_s16le_24000_mono")
        .body(Body::from_stream(byte_stream))
        .map_err(internal_err)?;
    Ok(resp)
}

async fn voice_realtime_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<VoiceQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let (instructions, tools) = if state.agent.is_enabled() {
        (
            Some(state.agent.system_prompt_with_context().await),
            Some(AgentHarness::realtime_tool_definitions()),
        )
    } else {
        (None, None)
    };
    let session = state
        .voice
        .create_realtime_session(q.voice.as_deref(), instructions.as_deref(), tools)
        .await
        .map_err(internal_err)?;
    Ok(Json(session))
}

#[derive(Deserialize)]
struct LoginReq {
    email: String,
    #[serde(default)]
    passcode: String,
}

async fn auth_me(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Json<serde_json::Value> {
    let email = state.auth.authenticated_email(&headers);
    Json(serde_json::json!({
        "auth_required": state.auth.is_enabled(),
        "authenticated": email.is_some(),
        "email": email
    }))
}

async fn auth_login(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<LoginReq>,
) -> Result<Response, (StatusCode, String)> {
    if !state.auth.verify_credentials(&req.email, &req.passcode) {
        return Err((StatusCode::UNAUTHORIZED, "Email not on allowlist or invalid passcode".to_string()));
    }
    let is_https = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("https"))
        .unwrap_or(false);
    let cookie = state.auth.issue_session_cookie(&req.email, is_https);
    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::SET_COOKIE, cookie)
        .body(Body::from(serde_json::json!({"ok": true, "email": req.email.trim().to_ascii_lowercase()}).to_string()))
        .map_err(internal_err)?;
    Ok(resp)
}

async fn auth_logout(State(state): State<Arc<AppState>>) -> Result<Response, (StatusCode, String)> {
    let resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::SET_COOKIE, state.auth.clear_session_cookie())
        .body(Body::from(r#"{"ok":true}"#))
        .map_err(internal_err)?;
    Ok(resp)
}

async fn serve_invite() -> Html<&'static str> {
    Html(INVITE_HTML)
}

#[derive(Deserialize)]
struct InviteClaimReq {
    name: String,
    email: String,
    #[serde(default)]
    use_case: String,
    #[serde(default)]
    arch: String,
    #[serde(default)]
    code: String,
}

async fn invite_claim(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<InviteClaimReq>,
) -> Result<Response, (StatusCode, String)> {
    let email = req.email.trim().to_ascii_lowercase();
    let name = req.name.trim().to_string();
    if email.is_empty() || !email.contains('@') || name.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "valid name and email required".to_string()));
    }

    let arch_target = if req.arch.eq_ignore_ascii_case("x86_64") || req.arch.eq_ignore_ascii_case("intel") {
        "x86_64-apple-darwin"
    } else {
        "aarch64-apple-darwin"
    };

    let code_ok = state.auth.verify_invite_code(&req.code);
    let already_allowed = state.auth.is_email_allowed(&email);
    let approved = !state.auth.is_enabled() || code_ok || already_allowed;

    if approved && code_ok {
        state.auth.add_to_allowlist(&email);
    }

    let record = serde_json::json!({
        "ts": chrono::Utc::now().to_rfc3339(),
        "name": name,
        "email": email,
        "use_case": req.use_case.trim(),
        "arch": arch_target,
        "status": if approved { "approved" } else { "pending" }
    });
    let invites_path = state.store.data_dir().join("invites.jsonl");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&invites_path)
    {
        use std::io::Write;
        let _ = writeln!(f, "{}", record);
    }

    let version = env::var("FIELDLOG_RELEASE_VERSION").unwrap_or_else(|_| "v0.1.2".to_string());
    let download_url = format!(
        "https://github.com/NoJuanNobody/fieldlog-node/releases/download/{}/FieldLog-{}-{}.dmg",
        version, version, arch_target
    );

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json");

    if approved {
        let is_https = headers
            .get("x-forwarded-proto")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.eq_ignore_ascii_case("https"))
            .unwrap_or(false);
        builder = builder.header(header::SET_COOKIE, state.auth.issue_session_cookie(&email, is_https));
    }

    let payload = if approved {
        serde_json::json!({
            "approved": true,
            "email": email,
            "download_url": download_url
        })
    } else {
        serde_json::json!({
            "approved": false,
            "status": "pending"
        })
    };

    builder
        .body(Body::from(payload.to_string()))
        .map_err(internal_err)
}

async fn list_invites(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Vec<serde_json::Value>>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let invites_path = state.store.data_dir().join("invites.jsonl");
    let mut rows = Vec::new();
    if let Ok(contents) = std::fs::read_to_string(&invites_path) {
        for line in contents.lines() {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                rows.push(v);
            }
        }
    }
    Ok(Json(rows))
}

async fn voice_reset(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<StatusCode, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    reset_conversation(&state).await;
    Ok(StatusCode::NO_CONTENT)
}

async fn reset_conversation(state: &AppState) {
    state.voice.reset_history().await;
    state.agent.reset().await;
    state.vad.reset().await;
}

async fn voice_transcribe_caller(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if body.len() < 1000 {
        return Ok(Json(serde_json::json!({ "text": "", "speaker": "caller" })));
    }
    let text = state
        .voice
        .transcribe_audio_bytes(&body)
        .await
        .map_err(internal_err)?;
    let trimmed = text.trim().to_string();
    if !trimmed.is_empty() {
        state.voice.record_caller_transcript(&trimmed);
        info!(caller_transcript = %trimmed, "live caller utterance transcribed");
    }
    Ok(Json(serde_json::json!({ "text": trimmed, "speaker": "caller" })))
}

async fn voice_vad(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> impl IntoResponse {
    let prob = state.vad.score_pcm_f32(&body).await;
    Json(serde_json::json!({
        "prob": prob,
        "speech": prob >= 0.55,
        "duck": prob >= 0.62
    }))
}

async fn voice_vad_reset(State(state): State<Arc<AppState>>) -> StatusCode {
    state.vad.reset().await;
    StatusCode::NO_CONTENT
}

#[derive(Deserialize)]
struct CreateCheckpointReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
}

async fn continuity_brief(
    State(state): State<Arc<AppState>>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let entries_count = state.store.list_entries().await.map(|v| v.len()).unwrap_or(0);
    let brief = state.continuity.build_return_brief(entries_count).await;
    Ok(Json(brief))
}

async fn continuity_reviewed(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let entries_count = state.store.list_entries().await.map(|v| v.len()).unwrap_or(0);
    state
        .continuity
        .mark_reviewed(entries_count)
        .await
        .map_err(internal_err)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn continuity_list_checkpoints(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.continuity.list_checkpoints().await)
}

async fn continuity_create_checkpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateCheckpointReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let cp = state
        .continuity
        .save_checkpoint(req.title, req.summary, req.cwd, req.tags)
        .await
        .map_err(internal_err)?;
    state
        .agent
        .emit_work(
            "thought",
            format!("Checkpoint Saved: {}", cp.title),
            cp.summary.clone(),
            Some("save_checkpoint".to_string()),
            Some(true),
            None,
        )
        .await;
    Ok(Json(cp))
}

async fn continuity_resume_checkpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let Some(cp) = state
        .continuity
        .set_status(&id, "resumed")
        .await
        .map_err(internal_err)?
    else {
        return Err((StatusCode::NOT_FOUND, "checkpoint not found".to_string()));
    };
    state
        .agent
        .emit_work(
            "thought",
            format!("Resumed Checkpoint: {}", cp.title),
            format!(
                "{}\nLast prompt: {}\nWorking dir: {}",
                cp.summary, cp.last_prompt, cp.cwd
            ),
            Some("resume_checkpoint".to_string()),
            Some(true),
            None,
        )
        .await;
    Ok(Json(cp))
}

async fn continuity_done_checkpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let Some(cp) = state
        .continuity
        .set_status(&id, "done")
        .await
        .map_err(internal_err)?
    else {
        return Err((StatusCode::NOT_FOUND, "checkpoint not found".to_string()));
    };
    Ok(Json(cp))
}

async fn continuity_delete_checkpoint(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let deleted = state
        .continuity
        .delete_checkpoint(&id)
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({ "deleted": deleted })))
}

async fn agent_work_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<
    Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>>,
    (StatusCode, String),
> {
    state.auth.require_auth(&headers)?;
    let (snapshot, rx) = state.agent.subscribe_work().await;
    let initial = stream::iter(snapshot.into_iter().map(|ev| {
        let json_str = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
        Ok::<Event, std::convert::Infallible>(Event::default().data(json_str))
    }));
    let live = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let json_str = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                    return Some((
                        Ok::<Event, std::convert::Infallible>(Event::default().data(json_str)),
                        rx,
                    ));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Ok(Sse::new(initial.chain(live)).keep_alive(KeepAlive::default()))
}

async fn processes_list(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let sup = proc_supervisor::ProcessSupervisor::global();
    let processes = sup.list().await;
    let active_count = sup.active_count().await;
    Ok(Json(serde_json::json!({
        "active_count": active_count,
        "processes": processes,
    })))
}

async fn processes_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<
    Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>>,
    (StatusCode, String),
> {
    state.auth.require_auth(&headers)?;
    let sup = proc_supervisor::ProcessSupervisor::global();
    let (snapshot, rx) = sup.subscribe().await;
    let snap_json = serde_json::json!({ "processes": snapshot }).to_string();
    let initial = stream::once(async move {
        Ok::<Event, std::convert::Infallible>(
            Event::default().event("snapshot").data(snap_json),
        )
    });
    let live = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let json_str = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                    return Some((
                        Ok::<Event, std::convert::Infallible>(
                            Event::default().event("process").data(json_str),
                        ),
                        rx,
                    ));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Ok(Sse::new(initial.chain(live)).keep_alive(KeepAlive::default()))
}

async fn processes_kill(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let killed = proc_supervisor::ProcessSupervisor::global()
        .kill(&id)
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({ "killed": killed })))
}

async fn processes_kill_all(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let killed_count = proc_supervisor::ProcessSupervisor::global().kill_all().await;
    Ok(Json(serde_json::json!({ "killed_count": killed_count })))
}

async fn serve_harness() -> Html<&'static str> {
    Html(HARNESS_HTML)
}

async fn serve_xterm_js() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        XTERM_JS,
    )
}

async fn serve_xterm_css() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/css; charset=utf-8"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        XTERM_CSS,
    )
}

async fn serve_xterm_fit_js() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "application/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        XTERM_FIT_JS,
    )
}

#[derive(Deserialize)]
struct ShellCreateReq {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    initial_cmd: Option<String>,
}

#[derive(Deserialize)]
struct ShellInputReq {
    data: String,
}

#[derive(Deserialize)]
struct ShellResizeReq {
    cols: u16,
    rows: u16,
}

async fn shell_list(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    Ok(Json(state.shell.list_sessions().await))
}

async fn shell_create(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ShellCreateReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let info = state
        .shell
        .create_session(req.title, req.cwd, req.initial_cmd)
        .await
        .map_err(internal_err)?;
    Ok(Json(info))
}

async fn shell_input(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ShellInputReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    state
        .shell
        .send_input(&id, &req.data)
        .await
        .map_err(not_found_err)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn shell_resize(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<ShellResizeReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    state
        .shell
        .resize(&id, req.cols, req.rows)
        .await
        .map_err(not_found_err)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn shell_kill(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let killed = state.shell.kill_session(&id).await.map_err(internal_err)?;
    Ok(Json(serde_json::json!({ "killed": killed })))
}

async fn shell_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<
    Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>>,
    (StatusCode, String),
> {
    state.auth.require_auth(&headers)?;
    let (snapshot, alive, rx) = state.shell.subscribe(&id).await.map_err(not_found_err)?;
    let initial = stream::once(async move {
        let payload = serde_json::json!({ "data": snapshot, "eof": !alive, "snapshot": true });
        Ok::<Event, std::convert::Infallible>(Event::default().data(payload.to_string()))
    });
    let live = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(chunk) => {
                    let payload = serde_json::json!({ "data": chunk.data, "eof": chunk.eof });
                    let ev = Ok::<Event, std::convert::Infallible>(
                        Event::default().data(payload.to_string()),
                    );
                    return Some((ev, rx));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Ok(Sse::new(initial.chain(live)).keep_alive(KeepAlive::default()))
}

fn internal_err<E: std::fmt::Display>(err: E) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
}

fn not_found_err<E: std::fmt::Display>(err: E) -> (StatusCode, String) {
    (StatusCode::NOT_FOUND, err.to_string())
}
