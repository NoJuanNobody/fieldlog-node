mod agent;
mod audio_routing;
mod auth;
mod continuity;
mod identity;
mod listening_context;
mod pair_invite;
mod proc_supervisor;
mod permission_gate;
mod plugins;
mod updater;
mod agy_watchdog;
mod shell;
mod signal;
mod skydive;
mod social;
mod store;
mod streamclip;
mod telemetry;
mod vad;
mod voice;
mod voice_identity;

use agent::{AgentHarness, ToolTrace};
use audio_routing::{
    build_node, check_fieldlog_update, new_shared_audio_router, SharedAudioRouter, VirtualBus,
    SUPPORTED_CHANNELS, SUPPORTED_SAMPLE_RATES,
};
use auth::AuthGate;
use permission_gate::PermissionGate;
use plugins::{
    MarketplaceConfig, PluginInstallReq, PluginManager, PluginOpError, PluginUiError,
    FIELDLOG_VERSION,
};
use continuity::ContinuityStore;
use axum::{
    body::{Body, Bytes},
    extract::{
        ws::{Message as AxumWsMsg, WebSocket, WebSocketUpgrade},
        DefaultBodyLimit, MatchedPath, Path as AxumPath, Query, Request, State,
    },
    middleware::{self, Next},
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{delete, get, patch, post},
    Json, Router,
};
use futures_util::{stream, SinkExt, StreamExt};
use identity::NodeIdentity;
use listening_context::{
    IngestResult, ListeningContext, ListeningIngestReq, ListeningSettingsPatch, ListeningSource,
};
use pair_invite::{
    canonical_invite_bytes, canonical_turn_bytes, format_short_code, mint_turn_credentials,
    verify_pair_invite_record, CreatePairInviteReq, PairInviteRecord, PairInviteStore,
    TurnCredentialsReq,
};
use serde::{Deserialize, Serialize};
use shell::ShellManager;
use signal::{SignalEnvelope, SignalHub};
use social::SocialPublisher;
use streamclip::{types as sc_types, StreamClipService};
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use store::CasStore;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tracing::info;
use vad::NeuralVad;
use voice::{OutOfCreditsFlag, VoiceCapabilities, VoiceEngine};

const INDEX_HTML: &str = include_str!("../web/index.html");
const DASHBOARD_HTML: &str = include_str!("../web/dashboard.html");
const TRANSCRIPTIONS_HTML: &str = include_str!("../web/transcriptions.html");
const HARNESS_HTML: &str = include_str!("../web/harness.html");
const PLUGINS_HTML: &str = include_str!("../web/plugins.html");
const XTERM_JS: &str = include_str!("../web/vendor/xterm.min.js");
const XTERM_CSS: &str = include_str!("../web/vendor/xterm.min.css");
const XTERM_FIT_JS: &str = include_str!("../web/vendor/addon-fit.min.js");
const INVITE_HTML: &str = include_str!("../web/invite.html");
const PAIR_HTML: &str = include_str!("../web/pair.html");
const AUDIO_HTML: &str = include_str!("../web/audio.html");
const TELEMETRY_HTML: &str = include_str!("../web/telemetry.html");
const SKYDIVE_HTML: &str = include_str!("../web/skydive.html");
const SETTINGS_HTML: &str = include_str!("../web/settings.html");

struct AppState {
    store: Arc<CasStore>,
    voice: VoiceEngine,
    voice_identity: Arc<voice_identity::VoiceIdentityEngine>,
    vad: NeuralVad,
    agent: AgentHarness,
    shell: Arc<ShellManager>,
    continuity: Arc<ContinuityStore>,
    signal: SignalHub,
    pair_invites: PairInviteStore,
    social: SocialPublisher,
    auth: AuthGate,
    http: reqwest::Client,
    local_token: Option<String>,
    public_url: String,
    is_cloud_server: bool,
    audio_router: SharedAudioRouter,
    listening: Arc<ListeningContext>,
    telemetry: Arc<telemetry::Telemetry>,
    skydive: Arc<skydive::service::SkydiveService>,
    plugins: Arc<PluginManager>,
    #[allow(dead_code)]
    permission_gate: Arc<PermissionGate>,
    streamclip: Arc<StreamClipService>,
}

impl AppState {
    /// Enforce per-boot `X-FieldLog-Local-Token` when running as a local Mac node with a token configured.
    fn require_local_token(
        &self,
        headers: &HeaderMap,
        query_token: Option<&str>,
    ) -> Result<(), (StatusCode, String)> {
        let Some(expected) = self.local_token.as_deref() else {
            return Ok(());
        };
        let provided = headers
            .get("x-fieldlog-local-token")
            .and_then(|v| v.to_str().ok())
            .or(query_token)
            .unwrap_or("");
        if provided == expected {
            Ok(())
        } else {
            Err((
                StatusCode::UNAUTHORIZED,
                "missing or invalid X-FieldLog-Local-Token".to_string(),
            ))
        }
    }

    /// Return `Some(email)` when Cloud allowlist auth is enabled (multi-user Cloud server),
    /// or `None` when running locally as a single-user Mac node.
    fn cloud_owner(&self, headers: &HeaderMap) -> Result<Option<String>, (StatusCode, String)> {
        if !self.auth.is_enabled() {
            return Ok(None);
        }
        let email = self.auth.require_auth(headers)?;
        Ok(Some(email))
    }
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
    agent_provider: String,
    agent_model: String,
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
    #[serde(default)]
    peek: Option<u8>,
}

#[derive(Deserialize)]
struct SignalAckReq {
    node_id: String,
    ids: Vec<String>,
    timestamp: chrono::DateTime<chrono::Utc>,
    signature: String,
}

#[derive(Deserialize)]
struct ProfileUpdateReq {
    display_name: String,
}

#[derive(Deserialize)]
struct LocalCreateInviteReq {
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    ttl_secs: Option<i64>,
}

#[derive(Deserialize)]
struct LocalResolveInviteReq {
    token_or_code: String,
}

#[derive(Deserialize)]
struct PeerRequestReq {
    node_id: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    invite_token: Option<String>,
    #[serde(default)]
    relay_url: Option<String>,
}

#[derive(Deserialize)]
struct PeerRespondReq {
    action: String, // "accept" | "decline" | "remove" | "block" | "rename"
    #[serde(default)]
    display_name: Option<String>,
}

#[derive(Deserialize)]
struct ActiveCallReq {
    #[serde(default)]
    call_id: Option<String>,
}

#[derive(Deserialize)]
struct DeepLinkReq {
    token: String,
}

#[derive(Deserialize)]
struct LocalEventsQuery {
    #[serde(default)]
    local_token: Option<String>,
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
    let is_cloud_server = env::var("RAILWAY_PUBLIC_DOMAIN").is_ok() || env::var("PORT").is_ok();
    let bind_addr: SocketAddr = env::var("FIELDLOG_BIND")
        .unwrap_or_else(|_| {
            env::var("PORT")
                .map(|p| format!("0.0.0.0:{}", p.trim()))
                .unwrap_or_else(|_| "127.0.0.1:8787".into())
        })
        .parse()?;

    let identity = NodeIdentity::load_or_create(&data_dir.join("identity.key"))?;
    let auth = AuthGate::from_env(&data_dir, identity.node_id().as_bytes());
    let public_url = env::var("FIELDLOG_PUBLIC_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://fieldlog-web-production.up.railway.app".to_string());
    let default_signal_url = match env::var("FIELDLOG_SIGNAL_URL") {
        Ok(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "local" | "off") => None,
        Ok(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => {
            if is_cloud_server {
                None
            } else {
                Some(public_url.clone())
            }
        }
    };
    let local_token = env::var("FIELDLOG_LOCAL_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let signal = SignalHub::new(&data_dir, identity.clone(), default_signal_url);
    let pair_invites = PairInviteStore::open(&data_dir);
    let store = Arc::new(CasStore::open(&data_dir, identity)?);

    // Operator migration CLI: `fieldlog-node --assign-unowned-owner alice@example.com`
    let args: Vec<String> = env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--assign-unowned-owner") {
        if let Some(email) = args.get(pos + 1) {
            let migrated = store.assign_unowned_entries(email).await?;
            info!(email = %email, migrated, "assigned legacy unowned Cloud entries");
            println!("Assigned {} unowned entries to {}", migrated, email);
            return Ok(());
        } else {
            anyhow::bail!("--assign-unowned-owner requires an email argument");
        }
    }
    if let Ok(migrate_email) = env::var("FIELDLOG_ASSIGN_UNOWNED_OWNER") {
        if !migrate_email.trim().is_empty() {
            let migrated = store.assign_unowned_entries(migrate_email.trim()).await?;
            if migrated > 0 {
                info!(email = %migrate_email.trim(), migrated, "assigned legacy unowned Cloud entries via env");
            }
        }
    }
    let voice = VoiceEngine::from_env(&data_dir);
    let voice_identity = Arc::new(voice_identity::VoiceIdentityEngine::open(&data_dir)?);
    let vad = NeuralVad::from_env();
    let workspace_root = env::var("FIELDLOG_WORKSPACE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(format!("{}/dev", env::var("HOME").unwrap_or_else(|_| ".".into())))
        });
    let shell = Arc::new(ShellManager::new(workspace_root));
    let continuity = Arc::new(ContinuityStore::new(&data_dir));
    let plugins = Arc::new(PluginManager::load(&data_dir));
    let permission_gate = Arc::new(PermissionGate::new(&data_dir));
    let agent = AgentHarness::from_env(
        &data_dir,
        Arc::clone(&store),
        Arc::clone(&shell),
        Arc::clone(&continuity),
    )
    .with_plugins(Arc::clone(&plugins))
    .with_permission_gate(Arc::clone(&permission_gate));
    let listening = Arc::new(ListeningContext::open(&data_dir));
    agent.attach_listening_context(Arc::clone(&listening));
    agent.attach_voice_identity(Arc::clone(&voice_identity));
    voice.attach_listening_context(Arc::clone(&listening));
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

    // Local-first telemetry: OFF unless opted in (dashboard toggle or
    // FIELDLOG_TELEMETRY=local); FIELDLOG_TELEMETRY=off is a kill switch.
    let telemetry = Arc::new(telemetry::Telemetry::open(&data_dir));
    telemetry.record_app_start();

    // Skydive control: dry-run by default; live stays armed across sessions
    // once enabled (FIELDLOG_SKYDIVE=live or persisted dashboard setting).
    // Never available on the cloud server.
    let skydive = Arc::new(skydive::service::SkydiveService::open(
        &data_dir,
        !is_cloud_server,
    ));
    let streamclip = Arc::new(StreamClipService::open(
        &data_dir,
        agent.workspace_root(),
    ));
    if skydive.mode() == skydive::service::SkydiveMode::Live {
        tracing::warn!(
            "skydive live execution is ARMED (persistent setting); SafetyGate \
             confirmations, double-Escape kill switch, and human-input takeover apply"
        );
    }

    let audio_router = new_shared_audio_router();
    voice.attach_audio_router(Arc::clone(&audio_router));

    let state = Arc::new(AppState {
        store,
        voice,
        voice_identity,
        vad,
        agent,
        shell,
        continuity,
        signal,
        pair_invites,
        social,
        auth,
        http,
        local_token,
        public_url: public_url.clone(),
        is_cloud_server,
        audio_router: new_shared_audio_router(),
        listening,
        telemetry,
        skydive,
        plugins,
        permission_gate,
        streamclip,
    });

    // Bridge plugin_panel agent events to local_events_sse so server-side agent tool calls
    // immediately open/close plugin UI panels in the zero-text UI.
    {
        let bridge_state = Arc::clone(&state);
        tokio::spawn(async move {
            let (_, mut rx) = bridge_state.agent.subscribe_work().await;
            while let Ok(ev) = rx.recv().await {
                if ev.kind == "plugin_panel" {
                    if let Some(name) = ev.title.strip_prefix("open:") {
                        bridge_state.signal.emit_local_event(
                            "plugin_panel",
                            serde_json::json!({
                                "action": "open",
                                "name": name,
                                "url": ev.detail,
                            }),
                        );
                    } else if ev.title == "close" {
                        bridge_state.signal.emit_local_event(
                            "plugin_panel",
                            serde_json::json!({
                                "action": "close",
                                "name": if ev.detail.is_empty() { serde_json::Value::Null } else { serde_json::Value::String(ev.detail) },
                            }),
                        );
                    }
                }
            }
        });
    }

    // Local Mac node: spawn single authoritative background signal poller (eliminates duplicate-pane mailbox stealing)
    if !is_cloud_server {
        spawn_local_signal_poller(Arc::clone(&state));
        let warm_state = Arc::clone(&state);
        tokio::spawn(async move {
            warm_state.voice.warm_kokoro().await;
        });
    }

    let cors_layer = if is_cloud_server {
        CorsLayer::permissive()
    } else {
        let allowed_public = public_url.clone();
        CorsLayer::new()
            .allow_origin(AllowOrigin::predicate(move |origin: &HeaderValue, _| {
                let s = origin.to_str().unwrap_or("");
                s == "http://127.0.0.1:8787"
                    || s == "http://localhost:8787"
                    || s == allowed_public
            }))
            .allow_methods([
                Method::GET,
                Method::POST,
                Method::PUT,
                Method::PATCH,
                Method::DELETE,
                Method::OPTIONS,
            ])
            .allow_headers(Any)
    };

    let app = Router::new()
        .route("/", get(serve_root))
        .route("/camera", get(serve_ui))
        .route("/favicon.ico", get(serve_favicon))
        .route("/signal-bloom.png", get(serve_favicon))
        .route("/dashboard", get(serve_dashboard))
        .route("/telemetry", get(serve_telemetry))
        .route("/api/telemetry/summary", get(telemetry_summary))
        .route("/api/telemetry/settings", post(telemetry_settings))
        .route("/api/telemetry/export", get(telemetry_export))
        .route("/api/telemetry/events", delete(telemetry_purge))
        .route("/skydive", get(serve_skydive))
        .route("/settings", get(serve_settings))
        .route("/brain", get(serve_settings))
        .route("/sources", get(serve_settings))
        .route("/api/skydive/status", get(skydive_status))
        .route("/api/skydive/command", post(skydive_command))
        .route("/api/skydive/mode", post(skydive_mode))
        .route("/api/skydive/approvals", get(skydive_approvals))
        .route("/api/skydive/approvals/{id}/approve", post(skydive_approve))
        .route("/api/skydive/approvals/{id}/deny", post(skydive_deny))
        .route("/api/skydive/reset", post(skydive_reset))
        .route("/audio", get(serve_audio_studio))
        .route("/api/audio/state", get(audio_get_state))
        .route("/api/audio/presets/load", post(audio_load_preset))
        .route("/api/audio/nodes", post(audio_add_node))
        .route("/api/audio/nodes/{id}", patch(audio_patch_node).delete(audio_delete_node))
        .route("/api/audio/connections", post(audio_add_connection))
        .route("/api/audio/connections/{id}", delete(audio_delete_connection))
        .route("/api/audio/buses", post(audio_create_bus))
        .route("/api/audio/buses/{id}", delete(audio_delete_bus))
        .route("/api/audio/adaptive/context", post(audio_update_adaptive))
        .route("/api/audio/adaptive/override", post(audio_adaptive_override))
        .route("/api/app/update/check", get(app_update_check))
        .route("/api/app/update/apply", post(app_update_apply))
        .route("/transcriptions", get(serve_transcriptions))
        .route("/harness", get(serve_harness))
        .route("/plugins", get(serve_plugins))
        // Deprecated for direct zero-text embedded panel injection; retained as iframe source for /plugins?open={name}
        .route("/plugins/{name}/ui", get(serve_plugin_ui))
        .route("/api/plugins", get(plugins_list))
        .route("/api/plugins/marketplace", get(plugins_marketplace))
        .route(
            "/api/plugins/marketplace/config",
            get(plugins_marketplace_config_get).post(plugins_marketplace_config_set),
        )
        .route("/api/plugins/install", post(plugins_install))
        .route("/api/plugins/{name}/enable", post(plugins_enable))
        .route("/api/plugins/{name}/disable", post(plugins_disable))
        .route("/api/plugins/{name}", delete(plugins_delete))
        .route("/vendor/xterm.min.js", get(serve_xterm_js))
        .route("/vendor/xterm.min.css", get(serve_xterm_css))
        .route("/vendor/addon-fit.min.js", get(serve_xterm_fit_js))
        .route("/invite", get(serve_invite))
        .route("/p/{token}", get(serve_pair_page))
        .route("/epk", get(serve_epk))
        .route("/api/brand/{*path}", get(serve_brand_asset))
        .route("/api/auth/me", get(auth_me))
        .route("/api/auth/login", post(auth_login))
        .route("/api/auth/logout", post(auth_logout))
        .route("/api/invites/claim", post(invite_claim))
        .route("/api/invites", get(list_invites))
        .route("/api/pair-invites", post(relay_create_pair_invite))
        .route("/api/pair-invites/create", post(local_create_pair_invite))
        .route("/api/pair-invites/resolve", post(local_resolve_pair_invite))
        .route("/api/pair-invites/{token_or_code}", get(relay_resolve_pair_invite))
        .route("/api/turn/credentials", post(relay_turn_credentials))
        .route("/api/local/turn", post(local_get_turn_credentials))
        .route("/api/local/events", get(local_events_sse))
        .route("/api/local/deep-link", post(local_receive_deep_link))
        .route("/api/profile", get(get_profile).put(put_profile))
        .route("/api/call/active", post(local_set_active_call))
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
        .route("/api/streamclip/status", get(streamclip_status))
        .route("/api/streamclip/events", get(streamclip_events))
        .route("/api/streamclip/monitor/start", post(streamclip_start_monitor))
        .route("/api/streamclip/monitor/stop", post(streamclip_stop_monitor))
        .route("/api/streamclip/trigger", post(streamclip_trigger))
        .route("/api/streamclip/chat-signal", post(streamclip_chat_signal))
        .route("/api/streamclip/voice-command", post(streamclip_voice_command))
        .route("/api/streamclip/queue", get(streamclip_get_queue))
        .route("/api/streamclip/clips/{id}/approve", post(streamclip_approve_clip))
        .route("/api/streamclip/clips/{id}/reject", post(streamclip_reject_clip))
        .route("/api/streamclip/clips/{id}/publish", post(streamclip_publish_clip))
        .route("/api/streamclip/clips/{id}/video.mp4", get(streamclip_serve_video))
        .route("/api/streamclip/published", get(streamclip_list_published))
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
        .route(
            "/api/agent/listening-context",
            get(listening_context_get).post(listening_context_ingest),
        )
        .route(
            "/api/agent/listening-context/settings",
            get(listening_context_settings_get).post(listening_context_settings_set),
        )
        .route("/api/agent/memory", get(agent_memory_list).post(agent_memory_upsert))
        .route("/api/agent/memory/{key}", delete(agent_memory_delete))
        .route("/api/llm/config", get(get_llm_config).post(set_llm_config))
        .route("/api/llm/models", get(get_llm_models))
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
        .route("/api/signal/ack", post(signal_ack))
        .route("/api/signal/relay", post(signal_set_relay))
        .route("/api/peers", get(list_peers).post(add_peer))
        .route("/api/peers/request", post(local_peer_request))
        .route("/api/peers/{node_id}/respond", post(local_peer_respond))
        .route("/api/voice/turn", post(voice_turn))
        .route("/api/voice/turn/stream", post(voice_turn_stream))
        .route("/api/voice/tts/stream", post(voice_tts_stream))
        .route("/api/voice/transcribe-caller", post(voice_transcribe_caller))
        .route("/api/voice/realtime-session", post(voice_realtime_session))
        .route("/api/voice/xai-ws", get(voice_xai_ws))
        .route("/api/voice/reset", post(voice_reset))
        .route("/api/voice/vad", post(voice_vad))
        .route("/api/voice/vad/reset", post(voice_vad_reset))
        .route("/api/speakers", get(api_list_speakers))
        .route("/api/speakers/enroll", post(api_enroll_speaker))
        .route("/api/speakers/identify", post(api_identify_speaker))
        .route("/api/speakers/promote-guest", post(api_promote_guest_speaker))
        .route("/api/speakers/{id}", patch(api_update_speaker).delete(api_delete_speaker))
        // Telemetry middleware (route_layer so MatchedPath is available):
        // records route template + status + duration only, never query
        // strings, bodies, headers, or arguments. No-op unless opted in.
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            telemetry_middleware,
        ))
        // Allow up to 64 MiB per individual video chunk (long recordings split into many chunks)
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(cors_layer)
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn serve_root(
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> impl IntoResponse {
    let body = if params.contains_key("call") {
        Html(INDEX_HTML)
    } else {
        Html(HARNESS_HTML)
    };
    ([(header::CACHE_CONTROL, "no-store")], body)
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

async fn serve_telemetry() -> Html<&'static str> {
    Html(TELEMETRY_HTML)
}

async fn serve_skydive() -> Html<&'static str> {
    Html(SKYDIVE_HTML)
}

/// Settings page: brain/model/voice configuration + source inventory.
/// `/brain` and `/sources` are kept as aliases for earlier names.
async fn serve_settings() -> impl IntoResponse {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Html(SETTINGS_HTML),
    )
}

/// Records allowlisted telemetry per request: method + matched route
/// template, response status, duration. Query strings, bodies, headers,
/// and arguments are never read here.
async fn telemetry_middleware(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    let method = req.method().as_str().to_string();
    let route_template = req
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| "unmatched".to_string());
    let started = std::time::Instant::now();
    let response = next.run(req).await;
    let skip = route_template.starts_with("/api/telemetry")
        || route_template == "/telemetry"
        || route_template.starts_with("/vendor/")
        || route_template == "/favicon.ico"
        || route_template == "/signal-bloom.png";
    if !skip {
        state.telemetry.record_http(
            &method,
            &route_template,
            response.status().as_u16(),
            started.elapsed().as_millis() as u64,
        );
    }
    response
}

async fn telemetry_summary(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<telemetry::Summary>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    Ok(Json(state.telemetry.summary()))
}

#[derive(Deserialize)]
struct TelemetrySettingsReq {
    enabled: bool,
}

async fn telemetry_settings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<TelemetrySettingsReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let effective = state
        .telemetry
        .set_enabled(req.enabled)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({
        "enabled": effective,
        "env_override": state.telemetry.env_override(),
    })))
}

async fn telemetry_export(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Response, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(
            header::CONTENT_DISPOSITION,
            "attachment; filename=\"fieldlog-telemetry.jsonl\"",
        )
        .body(Body::from(state.telemetry.export_jsonl()))
        .unwrap())
}

/// Manual delete only. Telemetry retention is permanent — nothing in the
/// node rotates or expires this data automatically.
async fn telemetry_purge(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    state
        .telemetry
        .purge()
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(serde_json::json!({ "purged": true })))
}

// --- Skydive control slice -------------------------------------------------
// Command execution is sensitive: every API handler requires the local token
// when one is configured. Responses and telemetry audits carry verb/outcome
// only — never raw command text, arguments, or user content (PHI rule).

fn skydive_audit(state: &AppState, outcome: &skydive::service::CommandOutcome, started: std::time::Instant) {
    state.telemetry.record_audit_command(
        &outcome.audit_command,
        outcome.audit_success,
        outcome.verified,
        started.elapsed().as_millis() as u64,
    );
}

async fn skydive_status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<skydive::service::SkydiveStatus>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    Ok(Json(state.skydive.status()))
}

async fn skydive_command(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<skydive::service::CommandRequest>,
) -> Result<Json<skydive::service::CommandOutcome>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let started = std::time::Instant::now();
    let outcome = state.skydive.submit(&req);
    skydive_audit(&state, &outcome, started);
    Ok(Json(outcome))
}

#[derive(Deserialize)]
struct SkydiveModeReq {
    mode: String,
}

/// Persistently arm/disarm live execution. Once armed it stays armed across
/// sessions until disarmed here or via FIELDLOG_SKYDIVE.
async fn skydive_mode(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SkydiveModeReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let mode = skydive::service::SkydiveMode::parse(&req.mode).ok_or((
        StatusCode::BAD_REQUEST,
        "mode must be live, dry_run, or off".to_string(),
    ))?;
    let effective = state
        .skydive
        .set_mode(mode)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    state.telemetry.record_audit_command(
        &format!("skydive.mode.{}", effective.as_str()),
        true,
        true,
        0,
    );
    Ok(Json(serde_json::json!({
        "mode": effective.as_str(),
        "armed": effective == skydive::service::SkydiveMode::Live,
        "status": state.skydive.status(),
    })))
}

async fn skydive_approvals(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    Ok(Json(serde_json::json!({ "pending": state.skydive.list_pending() })))
}

async fn skydive_approve(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<skydive::service::CommandOutcome>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let started = std::time::Instant::now();
    let outcome = state.skydive.approve(&id);
    skydive_audit(&state, &outcome, started);
    Ok(Json(outcome))
}

async fn skydive_deny(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<skydive::service::CommandOutcome>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let started = std::time::Instant::now();
    let outcome = state.skydive.deny(&id);
    skydive_audit(&state, &outcome, started);
    Ok(Json(outcome))
}

async fn skydive_reset(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let dropped = state.skydive.reset();
    state
        .telemetry
        .record_audit_command("skydive.reset", true, true, 0);
    Ok(Json(serde_json::json!({
        "reset": true,
        "dropped_approvals": dropped,
        "status": state.skydive.status(),
    })))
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
    headers: HeaderMap,
    Query(q): Query<ExportQuery>,
) -> Result<Response, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let entries = state
        .store
        .list_entries_for_owner(owner.as_deref())
        .await
        .map_err(internal_err)?;
    let mut voice_turns: Vec<serde_json::Value> = Vec::new();
    // Only include local voice companion log in local single-user mode (not shared across Cloud users)
    if owner.is_none() {
        let path = state.store.data_dir().join("transcripts.jsonl");
        if let Ok(content) = tokio::fs::read_to_string(&path).await {
            for line in content.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    voice_turns.push(v);
                }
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
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let mut items: Vec<serde_json::Value> = Vec::new();
    if owner.is_none() {
        let path = state.store.data_dir().join("transcripts.jsonl");
        if let Ok(content) = tokio::fs::read_to_string(&path).await {
            for line in content.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    items.push(v);
                }
            }
        }
    }
    Ok(Json(items))
}

async fn node_info(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<NodeInfo>, (StatusCode, String)> {
    let owner = if state.auth.is_enabled() {
        state.auth.authenticated_email(&headers)
    } else {
        None
    };
    let entries = if state.auth.is_enabled() {
        match owner.as_deref() {
            Some(email) => state
                .store
                .list_entries_for_owner(Some(email))
                .await
                .map_err(internal_err)?,
            None => Vec::new(),
        }
    } else {
        state.store.list_entries().await.map_err(internal_err)?
    };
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
        agent_provider: state.agent.active_provider(),
        agent_model: state.agent.active_model(),
        agent_tool_count: state.agent.tool_count(),
        deepseek_configured: state.agent.deepseek_configured(),
        agy_available: state.agent.agy_available(),
        out_of_credits: state.voice.out_of_credits(),
        voice: state.voice.capabilities(),
    }))
}

#[derive(Deserialize)]
struct LlmConfigUpdateReq {
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    openai_model: Option<String>,
    #[serde(default)]
    openrouter_model: Option<String>,
    #[serde(default)]
    nanogpt_model: Option<String>,
    #[serde(default)]
    xai_model: Option<String>,
    #[serde(default)]
    ollama_model: Option<String>,
    #[serde(default)]
    openai_api_key: Option<String>,
    #[serde(default)]
    openrouter_api_key: Option<String>,
    #[serde(default)]
    nanogpt_api_key: Option<String>,
    #[serde(default)]
    xai_api_key: Option<String>,
}

fn upsert_fieldlog_env_key(var_name: &str, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
        return;
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    let dir = PathBuf::from(&home).join(".config").join("fieldlog");
    let _ = std::fs::create_dir_all(&dir);
    let env_path = dir.join("env");
    let existing = std::fs::read_to_string(&env_path).unwrap_or_default();
    let prefix_export = format!("export {}=", var_name);
    let prefix_plain = format!("{}=", var_name);
    let mut lines: Vec<String> = existing
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            !t.starts_with(&prefix_export) && !t.starts_with(&prefix_plain)
        })
        .map(String::from)
        .collect();
    // Single-quote safely for POSIX shell
    let escaped = trimmed.replace('\'', "'\\''");
    lines.push(format!("export {}='{}'", var_name, escaped));
    let content = format!("{}\n", lines.join("\n"));
    if std::fs::write(&env_path, content).is_ok() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&env_path, std::fs::Permissions::from_mode(0o600));
        }
    }
}

async fn get_llm_config(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<agent::LlmConfigStatus>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    Ok(Json(state.agent.llm_config_status()))
}

#[derive(Deserialize, Default)]
struct LlmModelsQuery {
    #[serde(default)]
    provider: Option<String>,
}

async fn get_llm_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<LlmModelsQuery>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let provider = q.provider.unwrap_or_else(|| state.agent.llm_config_status().provider);
    let models = state
        .agent
        .list_provider_models(&provider)
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({
        "provider": provider,
        "count": models.len(),
        "models": models
    })))
}

async fn set_llm_config(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<LlmConfigUpdateReq>,
) -> Result<Json<agent::LlmConfigStatus>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if let Some(ref k) = req.openai_api_key {
        if !k.trim().is_empty() {
            upsert_fieldlog_env_key("OPENAI_API_KEY", k);
        }
    }
    if let Some(ref k) = req.openrouter_api_key {
        if !k.trim().is_empty() {
            upsert_fieldlog_env_key("OPENROUTER_API_KEY", k);
        }
    }
    if let Some(ref k) = req.nanogpt_api_key {
        if !k.trim().is_empty() {
            upsert_fieldlog_env_key("NANOGPT_API_KEY", k);
        }
    }
    if let Some(ref k) = req.xai_api_key {
        if !k.trim().is_empty() {
            upsert_fieldlog_env_key("XAI_API_KEY", k);
        }
    }
    state.voice.update_llm_config(
        req.provider.clone(),
        req.openai_model.clone(),
        req.openrouter_model.clone(),
        req.nanogpt_model.clone(),
        req.ollama_model.clone(),
        req.openai_api_key.clone(),
        req.openrouter_api_key.clone(),
        req.nanogpt_api_key.clone(),
    );
    let status = state
        .agent
        .update_llm_config(
            req.provider,
            req.openai_model,
            req.openrouter_model,
            req.nanogpt_model,
            req.xai_model,
            req.ollama_model,
            req.openai_api_key,
            req.openrouter_api_key,
            req.nanogpt_api_key,
            req.xai_api_key,
        )
        .map_err(internal_err)?;
    Ok(Json(status))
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

async fn list_entries(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let entries = state
        .store
        .list_entries_for_owner(owner.as_deref())
        .await
        .map_err(internal_err)?;
    Ok(Json(entries))
}

async fn create_entry(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateEntryReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let manifest = state
        .store
        .create_entry(req.mime_type, req.audio_mode, req.audio_sources, owner)
        .await
        .map_err(internal_err)?;
    Ok((StatusCode::CREATED, Json(manifest)))
}

async fn get_entry(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
    Ok(Json(manifest))
}

async fn append_chunk(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let existing = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&existing, owner.as_deref()) {
        return Err((StatusCode::FORBIDDEN, "forbidden".to_string()));
    }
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
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let existing = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&existing, owner.as_deref()) {
        return Err((StatusCode::FORBIDDEN, "forbidden".to_string()));
    }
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
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let existing = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&existing, owner.as_deref()) {
        return Err((StatusCode::FORBIDDEN, "forbidden".to_string()));
    }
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
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<TranscribeQuery>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let entries = state
        .store
        .list_entries_for_owner(owner.as_deref())
        .await
        .map_err(internal_err)?;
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
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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
    headers: HeaderMap,
    Json(req): Json<SocialPublishReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&req.entry_id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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
    headers: HeaderMap,
    Json(req): Json<SocialPublishReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let manifest = state.store.get_entry(&req.entry_id).await.map_err(not_found_err)?;
    if !store::CasStore::is_entry_accessible(&manifest, owner.as_deref()) {
        return Err((StatusCode::NOT_FOUND, "entry not found".to_string()));
    }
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

// ── StreamClip Live AI Clipping Pipeline (issue #76) ─────────────────────────

async fn streamclip_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.streamclip.status().await)
}

async fn streamclip_events(
    State(state): State<Arc<AppState>>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>> {
    let rx = state.streamclip.subscribe();
    let stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    if let Ok(data) = serde_json::to_string(&ev) {
                        return Some((Ok(Event::default().data(data)), rx));
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn streamclip_start_monitor(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(config): Json<sc_types::StreamMonitorConfig>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let status = state
        .streamclip
        .start_monitor(config)
        .await
        .map_err(internal_err)?;
    Ok(Json(status))
}

async fn streamclip_stop_monitor(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let status = state
        .streamclip
        .stop_monitor()
        .await
        .map_err(internal_err)?;
    Ok(Json(status))
}

#[derive(Deserialize)]
struct StreamClipTriggerReq {
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    caption: Option<String>,
}

async fn streamclip_trigger(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<StreamClipTriggerReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let clip = state
        .streamclip
        .trigger_manual_clip(req.reason.as_deref(), req.caption.as_deref())
        .await
        .map_err(internal_err)?;
    Ok(Json(clip))
}

#[derive(Deserialize)]
struct StreamClipChatSignalReq {
    msgs_per_min: f32,
}

async fn streamclip_chat_signal(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<StreamClipChatSignalReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    state.streamclip.ingest_chat_signal(req.msgs_per_min).await;
    Ok(Json(serde_json::json!({ "ok": true, "msgs_per_min": req.msgs_per_min })))
}

#[derive(Deserialize)]
struct StreamClipVoiceCmdReq {
    utterance: String,
}

async fn streamclip_voice_command(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<StreamClipVoiceCmdReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let handled = state
        .streamclip
        .handle_voice_command(&req.utterance)
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({
        "matched": handled.is_some(),
        "result": handled,
    })))
}

#[derive(Deserialize)]
struct StreamClipQueueQuery {
    #[serde(default)]
    status: Option<sc_types::ClipStatus>,
}

async fn streamclip_get_queue(
    State(state): State<Arc<AppState>>,
    Query(q): Query<StreamClipQueueQuery>,
) -> impl IntoResponse {
    let clips = state.streamclip.get_clip_queue(q.status).await;
    Json(serde_json::json!({
        "count": clips.len(),
        "clips": clips,
        "review_dir": state.streamclip.review_dir().display().to_string(),
    }))
}

#[derive(Deserialize, Default)]
struct StreamClipApproveReq {
    #[serde(default)]
    caption: Option<String>,
}

async fn streamclip_approve_clip(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<StreamClipApproveReq>>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let req = body.map(|b| b.0).unwrap_or_default();
    let clip = state
        .streamclip
        .approve_clip(&id, req.caption.as_deref())
        .await
        .map_err(not_found_err)?;
    Ok(Json(clip))
}

async fn streamclip_reject_clip(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let clip = state
        .streamclip
        .reject_clip(&id)
        .await
        .map_err(not_found_err)?;
    Ok(Json(clip))
}

#[derive(Deserialize)]
struct StreamClipPublishReq {
    #[serde(default = "default_tiktok_platform")]
    platform: String,
    #[serde(default)]
    caption: Option<String>,
    #[serde(default)]
    privacy_level: Option<String>,
    #[serde(default)]
    direct_post: bool,
    #[serde(default)]
    public_base_url: Option<String>,
}

fn default_tiktok_platform() -> String {
    "tiktok".to_string()
}

async fn streamclip_publish_clip(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<StreamClipPublishReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let public_base = req
        .public_base_url
        .or_else(|| Some(state.public_url.clone()).filter(|u| u.starts_with("https://")));
    let receipts = state
        .streamclip
        .publish_clip(
            &id,
            &req.platform,
            req.caption.as_deref(),
            req.privacy_level.as_deref(),
            req.direct_post,
            public_base.as_deref(),
        )
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({
        "clip_id": id,
        "platform": req.platform,
        "receipts": receipts,
    })))
}

async fn streamclip_serve_video(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    let clip = state
        .streamclip
        .get_clip(&id)
        .await
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("clip '{}' not found", id)))?;
    let mp4_path = clip
        .rendered_mp4_path
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("clip '{}' not rendered yet", id)))?;
    let bytes = tokio::fs::read(&mp4_path)
        .await
        .map_err(not_found_err)?;
    let mut resp = Response::new(Body::from(bytes));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("video/mp4"),
    );
    Ok(resp)
}

async fn streamclip_list_published(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let clips = state.streamclip.list_published().await;
    Json(serde_json::json!({
        "count": clips.len(),
        "clips": clips,
    }))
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
    headers: HeaderMap,
    AxumPath(sha256): AxumPath<String>,
) -> Result<Response, (StatusCode, String)> {
    if let Some(owner) = state.cloud_owner(&headers)? {
        let allowed = state
            .store
            .owner_has_block(&owner, &sha256)
            .await
            .map_err(internal_err)?;
        if !allowed {
            return Err((StatusCode::NOT_FOUND, "block not found".to_string()));
        }
    }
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
    headers: HeaderMap,
    Query(q): Query<SyncQuery>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let owner = state.cloud_owner(&headers)?;
    let mut events = state.store.read_sync_log(q.since).await.map_err(internal_err)?;
    if let Some(email) = owner.as_deref() {
        let allowed_ids: std::collections::HashSet<String> = state
            .store
            .list_entries_for_owner(Some(email))
            .await
            .map_err(internal_err)?
            .into_iter()
            .map(|e| e.entry_id)
            .collect();
        events.retain(|ev| allowed_ids.contains(&ev.entry_id));
    }
    Ok(Json(events))
}

fn sync_voice_llm(state: &AppState) {
    let st = state.agent.llm_config_status();
    state.voice.update_llm_config(
        Some(st.provider),
        Some(st.openai_model),
        Some(st.openrouter_model),
        Some(st.nanogpt_model),
        Some(st.ollama_model),
        None,
        None,
        None,
    );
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
    sync_voice_llm(&state);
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
        "tools": state.agent.realtime_tools(),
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
    sync_voice_llm(&state);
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

async fn listening_context_get(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.listening.snapshot())
}

async fn listening_context_settings_get(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.listening.settings())
}

async fn listening_context_settings_set(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ListeningSettingsPatch>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    Ok(Json(state.listening.update_settings(req)))
}

async fn listening_context_ingest(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ListeningIngestReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let source_raw = req.source.as_deref().unwrap_or("system");
    if matches!(source_raw.trim().to_ascii_lowercase().as_str(), "tts" | "assistant" | "ai") {
        state.listening.remember_assistant_speech(&req.text);
        return Ok(Json(serde_json::json!({
            "accepted": false,
            "result": "TtsRemembered",
            "snapshot": state.listening.snapshot(),
        })));
    }
    let source = ListeningSource::parse(source_raw);
    let result = state.listening.ingest(source, &req.text);
    let accepted = result == IngestResult::Accepted;
    if accepted {
        info!(
            source = ?source,
            chars = req.text.trim().len(),
            "listening context ingested"
        );
    }
    Ok(Json(serde_json::json!({
        "accepted": accepted,
        "result": format!("{:?}", result),
        "snapshot": state.listening.snapshot(),
    })))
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
    headers: HeaderMap,
    Json(req): Json<SignAndSendReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let to_id = req.to_id.trim().trim_start_matches("fl:").to_ascii_lowercase();
    if to_id.len() != 64 || !to_id.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err((
            StatusCode::BAD_REQUEST,
            "Invalid peer Node ID (must be 64-character hex).".to_string(),
        ));
    }
    if to_id == state.signal.node_id() {
        return Err((StatusCode::BAD_REQUEST, "That's your own Mac.".to_string()));
    }
    let kind_for_recent = req.kind.clone();
    let to_id_for_recent = to_id.clone();
    let env = state
        .signal
        .send_signed(
            &state.http,
            to_id,
            req.call_id,
            req.kind,
            req.payload,
            req.relay_url,
        )
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;

    if kind_for_recent == "offer" || kind_for_recent == "answer" {
        let _ = state.signal.mark_peer_called(&to_id_for_recent).await;
    }

    Ok(Json(env))
}

async fn signal_set_relay(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SetRelayReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let updated = state
        .signal
        .set_default_signal_url(req.relay_url)
        .map_err(internal_err)?;
    info!(relay = ?updated, "updated default signal relay URL");
    Ok(Json(serde_json::json!({ "ok": true, "signal_url": updated })))
}

/// Blind signaling relay endpoint: verifies Ed25519 signature against `from_id`,
/// checks timestamp clock skew, and queues for `to_id`.
async fn signal_receive(
    State(state): State<Arc<AppState>>,
    Json(env): Json<SignalEnvelope>,
) -> Result<StatusCode, (StatusCode, String)> {
    if !SignalHub::is_fresh_timestamp(&env.timestamp) {
        return Err((
            StatusCode::BAD_REQUEST,
            "signal envelope timestamp outside allowed clock-skew window".to_string(),
        ));
    }
    if !SignalHub::verify_envelope(&env) {
        return Err((StatusCode::UNAUTHORIZED, "invalid ed25519 signal signature".to_string()));
    }
    state.signal.enqueue(env).await;
    Ok(StatusCode::ACCEPTED)
}

/// Poll incoming signed signaling envelopes for `node_id`.
/// Supports `?peek=1` for non-destructive ACK-based polling (v0.2.0) while preserving
/// destructive drain for legacy v0.1.2 clients.
async fn signal_poll(
    State(state): State<Arc<AppState>>,
    AxumPath(node_id): AxumPath<String>,
    Query(q): Query<PollQuery>,
) -> impl IntoResponse {
    let clean_id = node_id.trim().trim_start_matches("fl:").to_ascii_lowercase();
    let peek = q.peek.unwrap_or(0) == 1;
    let mut envelopes = if peek {
        state.signal.peek(&clean_id).await
    } else {
        state.signal.drain(&clean_id).await
    };

    let relay = q
        .relay
        .filter(|s| !s.trim().is_empty())
        .or_else(|| state.signal.default_signal_url());

    if let Some(relay_base) = relay {
        let url = format!(
            "{}/api/signal/poll/{}{}",
            relay_base.trim_end_matches('/'),
            clean_id,
            if peek { "?peek=1" } else { "" }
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

/// Signed ACK endpoint to remove delivered envelopes from the relay mailbox.
async fn signal_ack(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SignalAckReq>,
) -> Result<StatusCode, (StatusCode, String)> {
    let clean_id = req.node_id.trim().to_ascii_lowercase();
    if !SignalHub::is_fresh_timestamp(&req.timestamp) {
        return Err((StatusCode::BAD_REQUEST, "ack timestamp expired".to_string()));
    }
    let canonical = format!(
        "ack|{}|{}|{}",
        clean_id,
        req.ids.join(","),
        req.timestamp.to_rfc3339()
    );
    if !NodeIdentity::verify_hex(&clean_id, canonical.as_bytes(), &req.signature).unwrap_or(false) {
        return Err((StatusCode::UNAUTHORIZED, "invalid ed25519 ack signature".to_string()));
    }
    state.signal.ack(&clean_id, &req.ids).await;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_peers(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    Ok(Json(state.signal.list_peers().await))
}

async fn add_peer(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<AddPeerReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let clean_id = req.node_id.trim().trim_start_matches("fl:").to_ascii_lowercase();
    if clean_id.len() != 64 || !clean_id.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err((StatusCode::BAD_REQUEST, "node_id must be 64-char hex Ed25519 key".to_string()));
    }
    if clean_id == state.signal.node_id() {
        return Err((StatusCode::BAD_REQUEST, "That's your own Mac.".to_string()));
    }
    let list = state
        .signal
        .upsert_peer(clean_id, req.signal_url)
        .await
        .map_err(internal_err)?;
    Ok(Json(list))
}

async fn get_profile(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let profile = state.signal.get_profile().await;
    Ok(Json(serde_json::json!({
        "node_id": state.signal.node_id(),
        "display_name": profile.display_name,
        "fingerprint": state.signal.fingerprint(),
        "relay_online": state.signal.is_relay_online(),
        "signal_url": state.signal.default_signal_url(),
    })))
}

async fn put_profile(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ProfileUpdateReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let profile = state
        .signal
        .set_profile(req.display_name)
        .await
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({
        "node_id": state.signal.node_id(),
        "display_name": profile.display_name,
        "fingerprint": state.signal.fingerprint(),
    })))
}

async fn serve_pair_page() -> Html<&'static str> {
    Html(PAIR_HTML)
}

fn client_rate_key(headers: &HeaderMap) -> String {
    headers
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "direct".to_string())
}

fn release_download_urls() -> serde_json::Value {
    let version = env::var("FIELDLOG_RELEASE_VERSION").unwrap_or_else(|_| "v0.3.0".to_string());
    serde_json::json!({
        "version": version,
        "arm64": format!("https://github.com/NoJuanNobody/fieldlog-node/releases/download/{}/FieldLog-{}-aarch64-apple-darwin.dmg", version, version),
        "x86_64": format!("https://github.com/NoJuanNobody/fieldlog-node/releases/download/{}/FieldLog-{}-x86_64-apple-darwin.dmg", version, version),
    })
}

/// Hosted Relay Role A: register a signed 24-hour peer invite.
async fn relay_create_pair_invite(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreatePairInviteReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let rec = state.pair_invites.create(req).await?;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "token": rec.token,
            "short_code": rec.short_code,
            "short_code_formatted": format_short_code(&rec.short_code),
            "inviter_node_id": rec.inviter_node_id,
            "inviter_display_name": rec.inviter_display_name,
            "inviter_fingerprint": rec.inviter_fingerprint,
            "expires_at": rec.expires_at,
            "url": format!("{}/p/{}", state.public_url, rec.token),
        })),
    ))
}

/// Hosted Relay Role A: resolve a peer invite by token or 6-character code.
async fn relay_resolve_pair_invite(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(token_or_code): AxumPath<String>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let key = client_rate_key(&headers);
    let rec = state.pair_invites.resolve(&token_or_code, &key).await?;
    Ok(Json(serde_json::json!({
        "token": rec.token,
        "short_code": rec.short_code,
        "short_code_formatted": format_short_code(&rec.short_code),
        "inviter_node_id": rec.inviter_node_id,
        "inviter_display_name": rec.inviter_display_name,
        "inviter_fingerprint": rec.inviter_fingerprint,
        "timestamp": rec.timestamp,
        "ttl_secs": rec.ttl_secs,
        "expires_at": rec.expires_at,
        "signature": rec.signature,
        "download_urls": release_download_urls(),
    })))
}

/// Hosted Relay Role A: mint short-lived TURN credentials (signed by node_id).
async fn relay_turn_credentials(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TurnCredentialsReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    let creds = mint_turn_credentials(&state.http, &req).await?;
    Ok(Json(creds))
}

/// Local node: sign a new 24h peer invite with local `identity.key` and register it on the relay.
async fn local_create_pair_invite(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<LocalCreateInviteReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let profile = state.signal.get_profile().await;
    let display_name = req
        .display_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or(profile.display_name);
    if display_name.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "Please set your display name first.".to_string(),
        ));
    }
    // Persist display name if updated
    let _ = state.signal.set_profile(display_name.clone()).await;

    let node_id = state.signal.node_id();
    let timestamp = chrono::Utc::now();
    let ttl_secs = req.ttl_secs.unwrap_or(86_400).clamp(60, 86_400);
    let canonical = canonical_invite_bytes(&node_id, &display_name, &timestamp, ttl_secs);
    let signature = state.signal.sign_bytes_hex(&canonical);
    let payload = CreatePairInviteReq {
        inviter_node_id: node_id,
        display_name: display_name.clone(),
        timestamp,
        ttl_secs,
        signature,
    };

    let relay_base = state
        .signal
        .default_signal_url()
        .unwrap_or_else(|| state.public_url.clone());

    let (token, short_code, expires_at, url) = if state.is_cloud_server {
        let rec = state.pair_invites.create(payload).await?;
        let url = format!("{}/p/{}", state.public_url, rec.token);
        (rec.token, rec.short_code, rec.expires_at.to_rfc3339(), url)
    } else {
        let endpoint = format!("{}/api/pair-invites", relay_base.trim_end_matches('/'));
        let resp = state
            .http
            .post(&endpoint)
            .json(&payload)
            .send()
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Could not reach calling service: {}", e)))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err((
                StatusCode::BAD_GATEWAY,
                format!("Relay rejected invite ({}): {}", status, txt),
            ));
        }
        let body: serde_json::Value = resp.json().await.map_err(internal_err)?;
        let token = body["token"].as_str().unwrap_or("").to_string();
        let short_code = body["short_code"].as_str().unwrap_or("").to_string();
        let expires_at = body["expires_at"].as_str().unwrap_or("").to_string();
        let url = body["url"]
            .as_str()
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("{}/p/{}", relay_base.trim_end_matches('/'), token));
        (token, short_code, expires_at, url)
    };

    let formatted = format_short_code(&short_code);
    let share_text = format!(
        "{} invited you to connect on FieldLog: {} (Code: {} — expires in 24 hours)",
        display_name, url, formatted
    );
    Ok(Json(serde_json::json!({
        "token": token,
        "short_code": short_code,
        "short_code_formatted": formatted,
        "url": url,
        "share_text": share_text,
        "expires_at": expires_at,
    })))
}

fn extract_invite_token_or_code(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(idx) = trimmed.find("/p/") {
        let after = &trimmed[idx + 3..];
        let tok: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if !tok.is_empty() {
            return tok;
        }
    }
    if let Some(idx) = trimmed.to_ascii_lowercase().find("code:") {
        let after = trimmed[idx + 5..].trim_start();
        let code: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        if !code.is_empty() {
            return code;
        }
    }
    trimmed.to_string()
}

/// Local node: resolve an invite token or 6-char code from the relay and cryptographically verify
/// the inviter's Ed25519 signature before showing the Consent Sheet.
async fn local_resolve_pair_invite(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<LocalResolveInviteReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let extracted = extract_invite_token_or_code(&req.token_or_code);
    let query = extracted.trim();
    if query.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "Enter an invite code or token".to_string()));
    }

    let rec: PairInviteRecord = if state.is_cloud_server {
        state.pair_invites.resolve(query, "local").await?
    } else {
        let relay_base = state
            .signal
            .default_signal_url()
            .unwrap_or_else(|| state.public_url.clone());
        let endpoint = format!(
            "{}/api/pair-invites/{}",
            relay_base.trim_end_matches('/'),
            query
        );
        let resp = state
            .http
            .get(&endpoint)
            .send()
            .await
            .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Could not reach calling service: {}", e)))?;
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Err((
                StatusCode::NOT_FOUND,
                "Invite code not found or expired.".to_string(),
            ));
        }
        if !resp.status().is_success() {
            return Err((
                StatusCode::BAD_GATEWAY,
                format!("Relay returned {}", resp.status()),
            ));
        }
        resp.json::<PairInviteRecord>()
            .await
            .map_err(internal_err)?
    };

    if !verify_pair_invite_record(&rec) {
        return Err((
            StatusCode::UNAUTHORIZED,
            "Invite signature verification failed.".to_string(),
        ));
    }
    if rec.inviter_node_id == state.signal.node_id() {
        return Err((
            StatusCode::BAD_REQUEST,
            "That invite was created by this Mac.".to_string(),
        ));
    }

    Ok(Json(serde_json::json!({
        "token": rec.token,
        "short_code": rec.short_code,
        "short_code_formatted": format_short_code(&rec.short_code),
        "inviter_node_id": rec.inviter_node_id,
        "inviter_display_name": rec.inviter_display_name,
        "inviter_fingerprint": rec.inviter_fingerprint,
        "expires_at": rec.expires_at,
        "valid": true,
    })))
}

/// Local node: send a signed `pair_request` to a peer (after explicit recipient consent).
async fn local_peer_request(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PeerRequestReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let target_id = req.node_id.trim().trim_start_matches("fl:").to_ascii_lowercase();
    if target_id.len() != 64 || !target_id.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err((StatusCode::BAD_REQUEST, "node_id must be 64-char hex Ed25519 key".to_string()));
    }
    if target_id == state.signal.node_id() {
        return Err((StatusCode::BAD_REQUEST, "That's your own Mac.".to_string()));
    }

    let my_profile = state.signal.get_profile().await;
    let my_name = if my_profile.display_name.trim().is_empty() {
        "FieldLog User".to_string()
    } else {
        my_profile.display_name
    };

    let peers = state
        .signal
        .upsert_peer_full(
            target_id.clone(),
            req.display_name.clone(),
            Some("pending_out".to_string()),
            req.relay_url.clone(),
        )
        .await
        .map_err(internal_err)?;

    let payload = serde_json::json!({
        "display_name": my_name,
        "invite_token": req.invite_token,
    });
    state
        .signal
        .send_signed(
            &state.http,
            target_id,
            format!("pair_{}", uuid::Uuid::new_v4().simple()),
            "pair_request".to_string(),
            payload,
            req.relay_url,
        )
        .await
        .map_err(|e| (StatusCode::BAD_GATEWAY, e.to_string()))?;

    Ok(Json(serde_json::json!({ "ok": true, "peers": peers })))
}

/// Local node: accept, decline, remove, block, or rename a peer contact.
async fn local_peer_respond(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(node_id): AxumPath<String>,
    Json(req): Json<PeerRespondReq>,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let target_id = node_id.trim().trim_start_matches("fl:").to_ascii_lowercase();
    let my_profile = state.signal.get_profile().await;
    let my_name = if my_profile.display_name.trim().is_empty() {
        "FieldLog User".to_string()
    } else {
        my_profile.display_name
    };

    let peers = match req.action.as_str() {
        "accept" => {
            let list = state
                .signal
                .upsert_peer_full(
                    target_id.clone(),
                    req.display_name,
                    Some("accepted".to_string()),
                    None,
                )
                .await
                .map_err(internal_err)?;
            let _ = state
                .signal
                .send_signed(
                    &state.http,
                    target_id,
                    format!("pair_{}", uuid::Uuid::new_v4().simple()),
                    "pair_accept".to_string(),
                    serde_json::json!({ "display_name": my_name }),
                    None,
                )
                .await;
            list
        }
        "decline" => {
            let list = state
                .signal
                .remove_peer(&target_id)
                .await
                .map_err(internal_err)?;
            let _ = state
                .signal
                .send_signed(
                    &state.http,
                    target_id,
                    format!("pair_{}", uuid::Uuid::new_v4().simple()),
                    "pair_reject".to_string(),
                    serde_json::json!({}),
                    None,
                )
                .await;
            list
        }
        "remove" => {
            let list = state
                .signal
                .remove_peer(&target_id)
                .await
                .map_err(internal_err)?;
            let _ = state
                .signal
                .send_signed(
                    &state.http,
                    target_id,
                    format!("pair_{}", uuid::Uuid::new_v4().simple()),
                    "pair_revoke".to_string(),
                    serde_json::json!({}),
                    None,
                )
                .await;
            list
        }
        "block" => {
            // Silent on block: persist blocked status and never notify the sender
            state
                .signal
                .upsert_peer_full(target_id, None, Some("blocked".to_string()), None)
                .await
                .map_err(internal_err)?
        }
        "rename" => {
            state
                .signal
                .upsert_peer_full(target_id, req.display_name, None, None)
                .await
                .map_err(internal_err)?
        }
        _ => {
            return Err((
                StatusCode::BAD_REQUEST,
                "action must be accept | decline | remove | block | rename".to_string(),
            ));
        }
    };

    Ok(Json(serde_json::json!({ "ok": true, "peers": peers })))
}

async fn local_set_active_call(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ActiveCallReq>,
) -> Result<StatusCode, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    state.signal.set_active_call(req.call_id);
    Ok(StatusCode::NO_CONTENT)
}

async fn local_receive_deep_link(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<DeepLinkReq>,
) -> Result<StatusCode, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let tok = req.token.trim().to_string();
    if !tok.is_empty() {
        state
            .signal
            .emit_local_event("deep_link_pair", serde_json::json!({ "token": tok }));
    }
    Ok(StatusCode::ACCEPTED)
}

/// Local node: sign a TURN credentials request with `identity.key` and fetch ephemeral ICE servers from relay.
async fn local_get_turn_credentials(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    state.require_local_token(&headers, None)?;
    let node_id = state.signal.node_id();
    let timestamp = chrono::Utc::now();
    let canonical = canonical_turn_bytes(&node_id, &timestamp);
    let signature = state.signal.sign_bytes_hex(&canonical);
    let req_body = serde_json::json!({
        "node_id": node_id,
        "timestamp": timestamp,
        "signature": signature,
    });

    if let Some(relay_base) = state.signal.default_signal_url() {
        let url = format!("{}/api/turn/credentials", relay_base.trim_end_matches('/'));
        if let Ok(resp) = state.http.post(&url).json(&req_body).send().await {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<serde_json::Value>().await {
                    return Ok(Json(val));
                }
            }
        }
    }

    Ok(Json(serde_json::json!({
        "iceServers": pair_invite::default_stun_servers(),
        "turn_enabled": false,
        "ttl": 600,
    })))
}

/// Local node SSE stream: fans out verified signals, peer updates, relay status, and deep links
/// to all open UI panes without duplicate relay polling.
async fn local_events_sse(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<LocalEventsQuery>,
) -> Result<
    Sse<impl futures_util::Stream<Item = Result<Event, std::convert::Infallible>>>,
    (StatusCode, String),
> {
    state.require_local_token(&headers, q.local_token.as_deref())?;
    let rx = state.signal.subscribe_events();
    let initial_status = serde_json::json!({
        "event_type": "relay_status",
        "data": { "online": state.signal.is_relay_online() },
        "timestamp": chrono::Utc::now(),
    });
    let initial = stream::once(async move {
        Ok::<Event, std::convert::Infallible>(Event::default().data(initial_status.to_string()))
    });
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

/// Single authoritative background signal poller for local Mac nodes.
fn spawn_local_signal_poller(state: Arc<AppState>) {
    tokio::spawn(async move {
        let mut consecutive_failures: u32 = 0;
        let my_id = state.signal.node_id();
        loop {
            // 1. Drain any local mailbox envelopes
            let local_envs = state.signal.drain(&my_id).await;
            for env in local_envs {
                state.signal.process_incoming_envelope(&state.http, env).await;
            }

            // 2. Poll hosted relay with non-destructive peek + signed ACK
            if let Some(relay_base) = state.signal.default_signal_url() {
                let base = relay_base.trim_end_matches('/');
                let poll_url = format!("{}/api/signal/poll/{}?peek=1", base, my_id);
                match state.http.get(&poll_url).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        consecutive_failures = 0;
                        state.signal.set_relay_online(true);
                        if let Ok(envs) = resp.json::<Vec<SignalEnvelope>>().await {
                            if !envs.is_empty() {
                                let mut ack_ids = Vec::with_capacity(envs.len());
                                for env in envs {
                                    ack_ids.push(env.id.clone());
                                    state.signal.process_incoming_envelope(&state.http, env).await;
                                }
                                let ts = chrono::Utc::now();
                                let canonical = format!(
                                    "ack|{}|{}|{}",
                                    my_id,
                                    ack_ids.join(","),
                                    ts.to_rfc3339()
                                );
                                let sig = state.signal.sign_bytes_hex(canonical.as_bytes());
                                let ack_url = format!("{}/api/signal/ack", base);
                                let _ = state
                                    .http
                                    .post(&ack_url)
                                    .json(&serde_json::json!({
                                        "node_id": my_id,
                                        "ids": ack_ids,
                                        "timestamp": ts,
                                        "signature": sig,
                                    }))
                                    .send()
                                    .await;
                            }
                        }
                    }
                    _ => {
                        consecutive_failures = consecutive_failures.saturating_add(1);
                        if consecutive_failures >= 3 {
                            state.signal.set_relay_online(false);
                        }
                    }
                }
            }

            tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
        }
    });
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
    info!(bytes = body.len(), "voice turn received");

    // Route through the agentic coding harness when enabled; fall back to plain voice chat offline
    let wav = if state.agent.is_enabled() {
        let (stt_res, spk_res) = tokio::join!(
            state.voice.transcribe_audio_bytes(&body),
            state.voice_identity.identify_audio_bytes(&body)
        );
        let transcript = stt_res.map_err(internal_err)?;
        let speaker_match = spk_res.ok().flatten();
        info!(
            transcript = %transcript,
            speaker = ?speaker_match.as_ref().map(|s| &s.speaker_name),
            "voice-agent turn transcribed"
        );

        if transcript.trim().is_empty() {
            return Ok(StatusCode::NO_CONTENT.into_response());
        }

        let reply_text = if voice::new_session_command(&transcript) {
            reset_conversation(&state).await;
            "New session started.".to_string()
        } else {
            match state
                .agent
                .run_turn_with_speaker(&transcript, speaker_match.as_ref())
                .await
            {
                Ok(run) => {
                    sync_voice_llm(&state);
                    info!(
                        tools = run.tools_used.len(),
                        reply = %run.reply,
                        "voice-agent turn completed"
                    );
                    state.voice.archive_turn_with_speaker(
                        &transcript,
                        &run.reply,
                        speaker_match.as_ref().map(|s| s.speaker_id.as_str()),
                        speaker_match.as_ref().map(|s| s.speaker_name.as_str()),
                    );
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
    info!(bytes = body.len(), voice = ?q.voice, "voice turn stream received");

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let state_clone = Arc::clone(&state);
    let voice_opt = q.voice;
    tokio::spawn(async move {
        if state_clone.agent.is_enabled() {
            let (stt_res, spk_res) = tokio::join!(
                state_clone.voice.transcribe_audio_bytes(&body),
                state_clone.voice_identity.identify_audio_bytes(&body)
            );
            let speaker_match = spk_res.ok().flatten();
            match stt_res {
                Ok(transcript) if voice::new_session_command(&transcript) => {
                    reset_conversation(&state_clone).await;
                    VoiceEngine::notify_new_session(&tx).await;
                    return;
                }
                Ok(transcript) if !transcript.trim().is_empty() => {
                    // Emit transcript + speaker metadata immediately after STT so client captions update without waiting for LLM+TTS
                    let mut tr_json = serde_json::json!({"type":"transcript","text":transcript});
                    if let Some(ref s) = speaker_match {
                        tr_json["speaker_id"] = serde_json::json!(s.speaker_id);
                        tr_json["speaker_name"] = serde_json::json!(s.speaker_name);
                        tr_json["speaker_confidence"] = serde_json::json!(s.confidence);
                        tr_json["is_enrolled"] = serde_json::json!(s.is_enrolled);
                        tr_json["is_uncertain"] = serde_json::json!(s.is_uncertain);
                    }
                    let tr_meta = tr_json.to_string();
                    let mut tr_pkt = Vec::with_capacity(5 + tr_meta.len());
                    tr_pkt.push(1u8);
                    tr_pkt.extend_from_slice(&(tr_meta.len() as u32).to_be_bytes());
                    tr_pkt.extend_from_slice(tr_meta.as_bytes());
                    let _ = tx.send(Ok(Bytes::from(tr_pkt))).await;

                    match state_clone
                        .agent
                        .run_turn_with_speaker(&transcript, speaker_match.as_ref())
                        .await
                    {
                        Ok(run) => {
                            sync_voice_llm(&state_clone);
                            info!(
                                tools = run.tools_used.len(),
                                speaker = ?speaker_match.as_ref().map(|s| &s.speaker_name),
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

#[derive(Deserialize)]
struct VoiceTtsStreamReq {
    text: String,
    #[serde(default)]
    transcript: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    pace_realtime: bool,
}

async fn voice_tts_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<VoiceTtsStreamReq>,
) -> Result<Response, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty text".to_string()));
    }
    let transcript = req.transcript.unwrap_or_default();
    let pace_ms = if req.pace_realtime { Some(40u64) } else { None };
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);
    let state_clone = Arc::clone(&state);
    let voice_opt = req.voice;
    tokio::spawn(async move {
        if let Err(e) = state_clone
            .voice
            .stream_text_reply_pcm_with_pacing(&transcript, &text, voice_opt.as_deref(), &tx, pace_ms)
            .await
        {
            tracing::warn!(error = %e, "streaming scripted TTS failed");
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
        let mut prompt = state.agent.system_prompt_with_context().await;
        let block = state.listening.prompt_block();
        if !block.is_empty() && !prompt.contains("[System Audio / Listening]") && !prompt.contains("[Music / Listening]") && !prompt.contains("[Caller / Listening]") {
            prompt.push_str("\n\n");
            prompt.push_str(&block);
        }
        (
            Some(prompt),
            Some(state.agent.realtime_tools()),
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

fn map_xai_voice(requested: Option<&str>) -> &'static str {
    match requested.unwrap_or("Eve").trim().to_ascii_lowercase().as_str() {
        "ara" | "coral" | "shimmer" | "nova" => "Ara",
        "rex" | "onyx" | "echo" | "ash" => "Rex",
        "sal" | "sage" | "alloy" => "Sal",
        "leo" | "ballad" | "verse" | "fable" => "Leo",
        _ => "Eve",
    }
}

async fn voice_xai_ws(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<VoiceQuery>,
    ws: WebSocketUpgrade,
) -> Result<Response, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let api_key = state
        .agent
        .xai_api_key()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "XAI_API_KEY not configured".to_string()))?;
    let xai_voice = map_xai_voice(q.voice.as_deref());
    let instructions = state.agent.system_prompt_with_context().await;
    let tools = state.agent.realtime_tools();
    Ok(ws.on_upgrade(move |socket| {
        handle_xai_voice_bridge(socket, api_key, xai_voice, instructions, tools)
    }))
}

async fn handle_xai_voice_bridge(
    client_ws: WebSocket,
    api_key: String,
    xai_voice: &'static str,
    instructions: String,
    tools: serde_json::Value,
) {
    use tokio_tungstenite::tungstenite::{client::IntoClientRequest, Message as TungMsg};

    let mut req = match "wss://api.x.ai/v1/realtime".into_client_request() {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(error = %e, "xAI WS request build failed");
            return;
        }
    };
    if let Ok(val) = format!("Bearer {}", api_key).parse() {
        req.headers_mut().insert("Authorization", val);
    }

    let (upstream, _) = match tokio_tungstenite::connect_async(req).await {
        Ok(pair) => pair,
        Err(e) => {
            tracing::warn!(error = %e, "failed connecting to xAI Realtime WS");
            let (mut c_tx, _) = client_ws.split();
            let err_json = serde_json::json!({"type":"error","error":{"message":format!("xAI connect failed: {}", e)}}).to_string();
            let _ = c_tx.send(AxumWsMsg::Text(err_json.into())).await;
            return;
        }
    };

    info!(voice = xai_voice, "connected to xAI Grok Voice Realtime WS");
    let (mut u_tx, mut u_rx) = upstream.split();
    let (mut c_tx, mut c_rx) = client_ws.split();

    let session_update = serde_json::json!({
        "type": "session.update",
        "session": {
            "voice": xai_voice,
            "instructions": instructions,
            "tools": tools,
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.45,
                "silence_duration_ms": 500,
                "prefix_padding_ms": 300
            },
            "audio": {
                "input": { "format": { "type": "audio/pcm", "rate": 16000 } },
                "output": { "format": { "type": "audio/pcm", "rate": 24000 } }
            }
        }
    })
    .to_string();
    let _ = u_tx.send(TungMsg::Text(session_update.into())).await;

    let c_to_u = async move {
        while let Some(Ok(msg)) = c_rx.next().await {
            match msg {
                AxumWsMsg::Text(t) => {
                    if u_tx.send(TungMsg::Text(t.to_string().into())).await.is_err() {
                        break;
                    }
                }
                AxumWsMsg::Close(_) => break,
                _ => {}
            }
        }
    };

    let u_to_c = async move {
        while let Some(Ok(msg)) = u_rx.next().await {
            match msg {
                TungMsg::Text(t) => {
                    let s = t.to_string();
                    if s.contains("\"type\":\"error\"") || s.contains("\"type\": \"error\"") {
                        tracing::warn!(payload = %s, "xAI Grok Voice upstream error");
                    }
                    if c_tx.send(AxumWsMsg::Text(s.into())).await.is_err() {
                        break;
                    }
                }
                TungMsg::Close(_) => break,
                _ => {}
            }
        }
    };

    tokio::select! {
        _ = c_to_u => {}
        _ = u_to_c => {}
    }
    info!("xAI Grok Voice Realtime WS closed");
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

    let version = env::var("FIELDLOG_RELEASE_VERSION").unwrap_or_else(|_| "v0.3.0".to_string());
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
    state.voice_identity.reset_session();
}

#[derive(Deserialize)]
struct EnrollSpeakerQuery {
    name: String,
    #[serde(default)]
    speaker_id: Option<String>,
    #[serde(default)]
    is_owner: Option<bool>,
    #[serde(default)]
    preferred_voice: Option<String>,
}

#[derive(Deserialize)]
struct PromoteGuestReq {
    #[serde(default)]
    guest_id: Option<String>,
    name: String,
    #[serde(default)]
    is_owner: bool,
}

#[derive(Deserialize)]
struct UpdateSpeakerReq {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    is_owner: Option<bool>,
    #[serde(default)]
    preferred_voice: Option<String>,
}

async fn api_list_speakers(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let (enrolled, guests) = state.voice_identity.list_speakers();
    Ok(Json(serde_json::json!({
        "enabled": state.voice_identity.is_enabled(),
        "enrolled": enrolled,
        "guests": guests,
    })))
}

async fn api_enroll_speaker(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<EnrollSpeakerQuery>,
    body: Bytes,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if body.len() < 500 {
        return Err((StatusCode::BAD_REQUEST, "audio sample too short".to_string()));
    }
    let profile = state
        .voice_identity
        .enroll_audio_bytes(
            &q.name,
            q.speaker_id.as_deref(),
            q.is_owner.unwrap_or(false),
            q.preferred_voice,
            &body,
        )
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::json!({ "ok": true, "speaker": profile })))
}

async fn api_identify_speaker(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    if body.len() < 500 {
        return Err((StatusCode::BAD_REQUEST, "audio sample too short".to_string()));
    }
    let (top, scores) = state
        .voice_identity
        .score_audio_bytes(&body)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::json!({
        "match": top,
        "scores": scores,
    })))
}

async fn api_promote_guest_speaker(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PromoteGuestReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let profile = state
        .voice_identity
        .promote_guest(req.guest_id.as_deref(), &req.name, req.is_owner)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::json!({ "ok": true, "speaker": profile })))
}

async fn api_update_speaker(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(req): Json<UpdateSpeakerReq>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let profile = state
        .voice_identity
        .update_speaker(&id, req.name, req.is_owner, req.preferred_voice)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    Ok(Json(serde_json::json!({ "ok": true, "speaker": profile })))
}

async fn api_delete_speaker(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let removed = state
        .voice_identity
        .delete_speaker(&id)
        .map_err(internal_err)?;
    Ok(Json(serde_json::json!({ "ok": true, "removed": removed })))
}

#[derive(Deserialize)]
struct CallerTranscribeQuery {
    #[serde(default)]
    source: Option<String>,
}

async fn voice_transcribe_caller(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<CallerTranscribeQuery>,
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
    let source = ListeningSource::parse(q.source.as_deref().unwrap_or("system"));
    let mut listening_accepted = false;
    if !trimmed.is_empty() {
        if source == ListeningSource::Caller {
            state.voice.record_caller_transcript(&trimmed);
        } else {
            let archive_label = match source {
                ListeningSource::Music => format!("[Music] {}", trimmed),
                _ => format!("[System Audio] {}", trimmed),
            };
            state.voice.record_caller_transcript_labeled(&archive_label);
        }
        listening_accepted = state.listening.ingest(source, &trimmed) == IngestResult::Accepted;
        info!(
            caller_transcript = %trimmed,
            source = ?source,
            listening_accepted,
            "live system/caller utterance transcribed"
        );
    }
    Ok(Json(serde_json::json!({
        "text": trimmed,
        "speaker": match source {
            ListeningSource::Music => "music",
            ListeningSource::Caller => "caller",
            _ => "system",
        },
        "listening_accepted": listening_accepted,
        "listening_context": state.listening.prompt_block(),
    })))
}

async fn voice_vad(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> impl IntoResponse {
    use std::sync::atomic::{AtomicU64, Ordering};
    static VAD_CALLS: AtomicU64 = AtomicU64::new(0);
    let prob = state.vad.score_pcm_f32(&body).await;
    let n = VAD_CALLS.fetch_add(1, Ordering::Relaxed);
    if n % 20 == 0 || prob >= 0.45 {
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        let mut count = 0usize;
        for c in body.chunks_exact(4) {
            let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let a = s.abs();
            if a > peak { peak = a; }
            sum_sq += (s as f64) * (s as f64);
            count += 1;
        }
        let rms = if count > 0 { (sum_sq / count as f64).sqrt() as f32 } else { 0.0 };
        if n % 20 == 0 {
            info!(bytes = body.len(), rms, peak, prob, "voice vad sample");
        }
    }
    let mut barge_in_triggered = false;
    let mut ducking_db = 0.0f64;
    if prob >= 0.45 && state.voice.is_tts_active() {
        let decision = state.voice.trigger_barge_in(prob);
        barge_in_triggered = true;
        if let Some(d) = decision {
            ducking_db = d.ducking_db;
        }
        info!(prob, ducking_db, "VAD barge-in triggered mid-TTS");
    }
    Json(serde_json::json!({
        "prob": prob,
        "speech": prob >= 0.45,
        "duck": prob >= 0.62,
        "barge_in_triggered": barge_in_triggered,
        "ducking_db": ducking_db
    }))
}

#[derive(Deserialize, Default)]
struct VadResetQuery {
    #[serde(default)]
    mic: Option<String>,
    #[serde(default)]
    sr: Option<u32>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    muted: Option<bool>,
}

async fn voice_vad_reset(
    State(state): State<Arc<AppState>>,
    Query(q): Query<VadResetQuery>,
) -> StatusCode {
    if q.mic.is_some() || q.sr.is_some() || q.state.is_some() {
        info!(
            mic = ?q.mic,
            sample_rate = ?q.sr,
            ctx_state = ?q.state,
            muted = ?q.muted,
            "voice vad reset"
        );
    }
    state.vad.reset().await;
    state.voice.reset_barge_in();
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

async fn serve_audio_studio() -> Html<&'static str> {
    Html(AUDIO_HTML)
}

async fn audio_get_state(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let guard = state.audio_router.read().unwrap();
    Json(guard.to_json())
}

async fn audio_load_preset(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let preset = body
        .get("preset_id")
        .and_then(|v| v.as_str())
        .unwrap_or("fieldlog_voice_music");
    let mut guard = state.audio_router.write().unwrap();
    guard.load_preset(preset);
    Json(guard.to_json())
}

async fn audio_add_node(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, String)> {
    let node_type = body
        .get("node_type")
        .and_then(|v| v.as_str())
        .ok_or((StatusCode::BAD_REQUEST, "missing node_type".to_string()))?;
    let node_id = body
        .get("node_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{}_{}", node_type, &uuid::Uuid::new_v4().to_string()[..6]));
    let label = body.get("label").and_then(|v| v.as_str());
    let params = body.get("params").and_then(|v| v.as_object()).cloned();
    let x = body.get("x").and_then(|v| v.as_f64()).unwrap_or(180.0);
    let y = body.get("y").and_then(|v| v.as_f64()).unwrap_or(140.0);

    let node = build_node(&node_id, node_type, label, params, x, y)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let mut guard = state.audio_router.write().unwrap();
    guard.nodes.push(node.clone());
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "node": node, "state": guard.to_json() })),
    ))
}

async fn audio_patch_node(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let mut guard = state.audio_router.write().unwrap();
    let node = guard
        .nodes
        .iter_mut()
        .find(|n| n.node_id == id)
        .ok_or((StatusCode::NOT_FOUND, format!("node '{id}' not found")))?;
    if let Some(lbl) = body.get("label").and_then(|v| v.as_str()) {
        node.label = lbl.to_string();
    }
    if let Some(byp) = body.get("bypassed").and_then(|v| v.as_bool()) {
        node.bypassed = byp;
    }
    if let Some(pos) = body.get("position").and_then(|v| v.as_object()) {
        if let Some(x) = pos.get("x").and_then(|v| v.as_f64()) {
            node.position.x = x;
        }
        if let Some(y) = pos.get("y").and_then(|v| v.as_f64()) {
            node.position.y = y;
        }
    }
    if let Some(params) = body.get("params").and_then(|v| v.as_object()) {
        for (k, v) in params {
            node.params.insert(k.clone(), v.clone());
        }
    }
    let updated = node.clone();
    Ok(Json(
        serde_json::json!({ "node": updated, "state": guard.to_json() }),
    ))
}

async fn audio_delete_node(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<serde_json::Value> {
    let mut guard = state.audio_router.write().unwrap();
    let before = guard.nodes.len();
    guard.nodes.retain(|n| n.node_id != id);
    guard
        .connections
        .retain(|c| c.source_node != id && c.target_node != id);
    Json(serde_json::json!({ "removed": guard.nodes.len() < before, "state": guard.to_json() }))
}

async fn audio_add_connection(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, String)> {
    let sn = body
        .get("source_node")
        .and_then(|v| v.as_str())
        .ok_or((StatusCode::BAD_REQUEST, "missing source_node".to_string()))?;
    let sp = body
        .get("source_port")
        .and_then(|v| v.as_str())
        .ok_or((StatusCode::BAD_REQUEST, "missing source_port".to_string()))?;
    let tn = body
        .get("target_node")
        .and_then(|v| v.as_str())
        .ok_or((StatusCode::BAD_REQUEST, "missing target_node".to_string()))?;
    let tp = body
        .get("target_port")
        .and_then(|v| v.as_str())
        .ok_or((StatusCode::BAD_REQUEST, "missing target_port".to_string()))?;

    let mut guard = state.audio_router.write().unwrap();
    let conn = guard
        .connect(sn, sp, tn, tp)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "connection": conn, "state": guard.to_json() })),
    ))
}

async fn audio_delete_connection(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<serde_json::Value> {
    let mut guard = state.audio_router.write().unwrap();
    let before = guard.connections.len();
    guard.connections.retain(|c| c.connection_id != id);
    Json(serde_json::json!({ "removed": guard.connections.len() < before, "state": guard.to_json() }))
}

async fn audio_create_bus(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, String)> {
    let channels = body.get("channels").and_then(|v| v.as_u64()).unwrap_or(2) as u32;
    let sample_rate = body
        .get("sample_rate")
        .and_then(|v| v.as_u64())
        .unwrap_or(48000) as u32;
    if !SUPPORTED_CHANNELS.contains(&channels) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("unsupported channels {channels}"),
        ));
    }
    if !SUPPORTED_SAMPLE_RATES.contains(&sample_rate) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("unsupported sample_rate {sample_rate}"),
        ));
    }
    let bus_id = body
        .get("bus_id")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("vbus_{}", &uuid::Uuid::new_v4().to_string()[..6]));
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("BlackHole {channels}ch ({}kHz)", sample_rate / 1000));
    let bus = VirtualBus {
        bus_id,
        name,
        channels,
        sample_rate,
        ring_capacity_frames: 16384,
        latency_ms: 0.0,
        rms_db: -48.0,
        clients: Vec::new(),
    };
    let mut guard = state.audio_router.write().unwrap();
    guard.buses.push(bus.clone());
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({ "bus": bus, "state": guard.to_json() })),
    ))
}

async fn audio_delete_bus(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Json<serde_json::Value> {
    let mut guard = state.audio_router.write().unwrap();
    let before = guard.buses.len();
    guard.buses.retain(|b| b.bus_id != id);
    Json(serde_json::json!({ "removed": guard.buses.len() < before, "state": guard.to_json() }))
}

async fn audio_update_adaptive(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let mut guard = state.audio_router.write().unwrap();
    if let Some(v) = body.get("ambient_spl_db").and_then(|x| x.as_f64()) {
        guard.context.ambient_spl_db = v.clamp(20.0, 120.0);
    }
    if let Some(v) = body.get("speed_kmh").and_then(|x| x.as_f64()) {
        guard.context.speed_kmh = v.max(0.0);
    }
    if let Some(v) = body.get("weather_noise_index").and_then(|x| x.as_f64()) {
        guard.context.weather_noise_index = v.clamp(0.0, 1.0);
    }
    if let Some(v) = body.get("traffic_density").and_then(|x| x.as_f64()) {
        guard.context.traffic_density = v.clamp(0.0, 1.0);
    }
    if let Some(v) = body.get("activity").and_then(|x| x.as_str()) {
        guard.context.activity = v.to_string();
    }
    if let Some(v) = body.get("guidance_active").and_then(|x| x.as_bool()) {
        guard.context.guidance_active = v;
    }
    if let Some(v) = body.get("guidance_priority").and_then(|x| x.as_f64()) {
        guard.context.guidance_priority = v.clamp(0.0, 1.0);
    }
    if let Some(v) = body.get("calendar_in_meeting").and_then(|x| x.as_bool()) {
        guard.context.calendar_in_meeting = v;
    }
    let decision = guard.evaluate_adaptive();
    Json(serde_json::json!({ "decision": decision, "state": guard.to_json() }))
}

async fn audio_adaptive_override(
    State(state): State<Arc<AppState>>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let pref = body
        .get("preferred_gain_db")
        .and_then(|v| v.as_f64())
        .ok_or((StatusCode::BAD_REQUEST, "missing preferred_gain_db".to_string()))?;
    let mut guard = state.audio_router.write().unwrap();
    let res = guard.record_user_override(pref);
    Ok(Json(
        serde_json::json!({ "override": res, "state": guard.to_json() }),
    ))
}

async fn app_update_check() -> Json<serde_json::Value> {
    let info = check_fieldlog_update(env!("CARGO_PKG_VERSION")).await;
    Json(info)
}

async fn app_update_status() -> Json<updater::UpdateStatusSnapshot> {
    Json(updater::read_update_status())
}

async fn app_update_apply(
    body: Option<Json<updater::ApplyUpdateReq>>,
) -> Json<serde_json::Value> {
    let req = body.map(|Json(r)| r).unwrap_or_default();
    Json(updater::trigger_update(req))
}

async fn serve_plugins() -> Html<&'static str> {
    Html(PLUGINS_HTML)
}

/// Deprecated for direct zero-text embedded panel injection (issue #74).
/// Retained as the sandboxed iframe content source for the first-class `/plugins?open={name}` surface.
async fn serve_plugin_ui(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> Result<Html<String>, (StatusCode, String)> {
    match state.plugins.get_ui_html(&name).await {
        Ok(html) => Ok(Html(html)),
        Err(PluginUiError::InvalidName(msg)) => Err((StatusCode::BAD_REQUEST, msg)),
        Err(PluginUiError::NotFound(n)) => {
            Err((StatusCode::NOT_FOUND, format!("plugin '{}' not found", n)))
        }
        Err(PluginUiError::Disabled(n)) => Err((
            StatusCode::FORBIDDEN,
            format!("plugin '{}' is disabled and not loaded", n),
        )),
        Err(PluginUiError::NoUi(n)) => Err((
            StatusCode::NOT_FOUND,
            format!("plugin '{}' has no UI page", n),
        )),
    }
}

async fn plugins_list(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let plugins = state.plugins.list().await;
    Ok(Json(serde_json::json!({ "plugins": plugins })))
}

async fn plugins_marketplace(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let cfg = state.plugins.marketplace_config().await;
    let sources = state.plugins.effective_marketplace_sources().await;
    let primary_dir = sources
        .first()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| state.plugins.marketplace_dir().display().to_string());
    let source_strings: Vec<String> = sources.iter().map(|p| p.display().to_string()).collect();
    let plugins = state.plugins.list_marketplace().await;
    Ok(Json(serde_json::json!({
        "marketplace_dir": primary_dir,
        "configured_dir": cfg.marketplace_dir,
        "pinned_sources": cfg.pinned_sources,
        "sources": source_strings,
        "fieldlog_version": FIELDLOG_VERSION,
        "plugins": plugins,
    })))
}

async fn plugins_marketplace_config_get(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let cfg = state.plugins.marketplace_config().await;
    let sources: Vec<String> = state
        .plugins
        .effective_marketplace_sources()
        .await
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    Ok(Json(serde_json::json!({
        "marketplace_dir": cfg.marketplace_dir,
        "pinned_sources": cfg.pinned_sources,
        "sources": sources,
    })))
}

async fn plugins_marketplace_config_set(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MarketplaceConfig>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let cfg = state
        .plugins
        .update_marketplace_config(req)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let sources: Vec<String> = state
        .plugins
        .effective_marketplace_sources()
        .await
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let plugins = state.plugins.list_marketplace().await;
    Ok(Json(serde_json::json!({
        "marketplace_dir": sources.first().cloned().unwrap_or_default(),
        "configured_dir": cfg.marketplace_dir,
        "pinned_sources": cfg.pinned_sources,
        "sources": sources,
        "fieldlog_version": FIELDLOG_VERSION,
        "plugins": plugins,
    })))
}

async fn plugins_install(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PluginInstallReq>,
) -> Result<(StatusCode, Json<plugins::PluginInfo>), (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let info = state
        .plugins
        .install(req)
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok((StatusCode::CREATED, Json(info)))
}

fn map_plugin_op_err(err: PluginOpError) -> (StatusCode, String) {
    match err {
        PluginOpError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
        PluginOpError::NotFound(n) => (StatusCode::NOT_FOUND, format!("plugin '{}' not found", n)),
        PluginOpError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg),
    }
}

async fn plugins_enable(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<plugins::PluginInfo>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let info = state
        .plugins
        .enable(&name)
        .await
        .map_err(map_plugin_op_err)?;
    Ok(Json(info))
}

async fn plugins_disable(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<plugins::PluginInfo>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    let info = state
        .plugins
        .disable(&name)
        .await
        .map_err(map_plugin_op_err)?;
    Ok(Json(info))
}

async fn plugins_delete(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    state.auth.require_auth(&headers)?;
    state
        .plugins
        .delete(&name)
        .await
        .map_err(map_plugin_op_err)?;
    Ok(Json(serde_json::json!({ "deleted": true, "name": name })))
}

#[cfg(test)]
mod plugin_tool_api_tests {
    use super::*;
    use axum::body::to_bytes;
    use std::path::Path;
    use uuid::Uuid;

    fn make_test_state(tmp: &Path) -> Arc<AppState> {
        let identity =
            NodeIdentity::load_or_create(&tmp.join("identity.key")).expect("test identity");
        let store = Arc::new(CasStore::open(tmp, identity.clone()).expect("test store"));
        let voice = VoiceEngine::from_env(tmp);
        let vad = NeuralVad::from_env();
        let shell = Arc::new(ShellManager::new(tmp.to_path_buf()));
        let continuity = Arc::new(ContinuityStore::new(tmp));
        let plugins = Arc::new(PluginManager::load(tmp));
        let permission_gate = Arc::new(PermissionGate::new(tmp));
        let agent = AgentHarness::from_env(
            tmp,
            Arc::clone(&store),
            Arc::clone(&shell),
            Arc::clone(&continuity),
        )
        .with_plugins(Arc::clone(&plugins))
        .with_permission_gate(Arc::clone(&permission_gate));
        let listening = Arc::new(ListeningContext::open(tmp));
        agent.attach_listening_context(Arc::clone(&listening));
        voice.attach_listening_context(Arc::clone(&listening));
        let signal = SignalHub::new(tmp, identity, None);
        let pair_invites = PairInviteStore::open(tmp);
        let social = SocialPublisher::from_env();
        let auth = AuthGate::from_env(tmp, b"test-seed");
        let http = reqwest::Client::new();
        let telemetry = Arc::new(telemetry::Telemetry::open(tmp));
        let skydive = Arc::new(skydive::service::SkydiveService::open(tmp, false));
        let streamclip = Arc::new(StreamClipService::open(tmp, tmp));
        let voice_identity = Arc::new(voice_identity::VoiceIdentityEngine::open(tmp).unwrap());
        let audio_router = new_shared_audio_router();
        voice.attach_audio_router(Arc::clone(&audio_router));
        Arc::new(AppState {
            store,
            voice,
            voice_identity,
            vad,
            agent,
            shell,
            continuity,
            signal,
            pair_invites,
            social,
            auth,
            http,
            local_token: None,
            public_url: "http://127.0.0.1:8787".to_string(),
            is_cloud_server: false,
            audio_router,
            listening,
            telemetry,
            skydive,
            plugins,
            permission_gate,
            streamclip,
        })
    }

    #[tokio::test]
    async fn api_agent_tools_lists_and_agent_exec_tool_invokes_test_plugin() {
        let tmp = env::temp_dir().join(format!("fieldlog_api_plugin_test_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let state = make_test_state(&tmp);

        let before_count = state.agent.tool_count();
        agent::test_plugin::register(&state.agent).expect("register test plugin");

        // 1. Verify GET /api/agent/tools exposes the registered plugin tool
        let list_resp = agent_tools_list(State(Arc::clone(&state)))
            .await
            .into_response();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let list_bytes = to_bytes(list_resp.into_body(), usize::MAX).await.unwrap();
        let list_json: serde_json::Value = serde_json::from_slice(&list_bytes).unwrap();
        assert_eq!(list_json["count"].as_u64().unwrap() as usize, before_count + 1);
        let tools = list_json["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), before_count + 1);
        assert!(tools
            .iter()
            .any(|t| t["name"] == agent::test_plugin::TOOL_NAME));

        // 2. Verify POST /api/agent/tool invokes the plugin tool through agent_exec_tool
        let exec_resp = agent_exec_tool(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Json(AgentToolReq {
                tool: agent::test_plugin::TOOL_NAME.to_string(),
                args: serde_json::json!({ "message": "from_api" }),
            }),
        )
        .await
        .expect("agent_exec_tool ok")
        .into_response();
        assert_eq!(exec_resp.status(), StatusCode::OK);
        let exec_bytes = to_bytes(exec_resp.into_body(), usize::MAX).await.unwrap();
        let exec_result: agent::ToolExecResult = serde_json::from_slice(&exec_bytes).unwrap();
        assert!(exec_result.ok);
        assert_eq!(exec_result.tool, agent::test_plugin::TOOL_NAME);
        assert_eq!(
            exec_result.output,
            format!("{}: from_api", agent::test_plugin::CANNED_RESPONSE)
        );
        assert!(!exec_result.output_preview.is_empty());

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }

    #[tokio::test]
    async fn test_plugin_without_shell_permission_denied_via_agent_exec_tool_and_audited() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let tmp = env::temp_dir().join(format!(
            "fieldlog_perm_gate_api_test_{}",
            Uuid::new_v4()
        ));
        tokio::fs::create_dir_all(&tmp).await.unwrap();

        // Create a test plugin manifest on disk declaring NO shell permission (only cas:read).
        let plugin_dir = tmp.join("plugins").join("no_shell_test_plugin");
        tokio::fs::create_dir_all(&plugin_dir).await.unwrap();
        tokio::fs::write(
            plugin_dir.join("plugin.json"),
            r#"{
  "name": "no_shell_test_plugin",
  "version": "0.1.0",
  "permissions": ["cas:read"],
  "tools": [
    {
      "name": "no_shell_plugin_run_shell",
      "description": "Attempts a shell tool call without shell permission",
      "required_permissions": ["shell"]
    }
  ]
}"#,
        )
        .await
        .unwrap();

        let state = make_test_state(&tmp);

        let handler_ran = Arc::new(AtomicBool::new(false));
        let ran_flag = Arc::clone(&handler_ran);
        state
            .agent
            .register_plugin_tool(
                "no_shell_test_plugin",
                "no_shell_plugin_run_shell",
                move |_args| {
                    let ran_flag = Arc::clone(&ran_flag);
                    async move {
                        ran_flag.store(true, Ordering::SeqCst);
                        Ok("shell executed".to_string())
                    }
                },
            )
            .expect("register no-shell test plugin tool");

        // Invoke through /api/agent/tool (agent_exec_tool)
        let exec_resp = agent_exec_tool(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Json(AgentToolReq {
                tool: "no_shell_plugin_run_shell".to_string(),
                args: serde_json::json!({ "command": "whoami" }),
            }),
        )
        .await
        .expect("agent_exec_tool should return structured error, not HTTP 500 or panic")
        .into_response();
        assert_eq!(exec_resp.status(), StatusCode::OK);

        let exec_bytes = to_bytes(exec_resp.into_body(), usize::MAX).await.unwrap();
        let exec_result: agent::ToolExecResult = serde_json::from_slice(&exec_bytes).unwrap();
        assert!(!exec_result.ok, "shell tool call must be denied");
        assert!(
            !handler_ran.load(Ordering::SeqCst),
            "denied plugin tool handler must never run"
        );

        // Agent receives a structured JSON error it can read cleanly.
        let err_json: serde_json::Value =
            serde_json::from_str(&exec_result.output).expect("structured JSON error");
        assert_eq!(err_json["error"], "permission_denied");
        assert_eq!(err_json["code"], "permission_denied");
        assert_eq!(err_json["plugin"], "no_shell_test_plugin");
        assert_eq!(err_json["tool"], "no_shell_plugin_run_shell");
        assert_eq!(err_json["required_permission"], "shell");
        assert_eq!(
            err_json["declared_permissions"],
            serde_json::json!(["cas:read"])
        );

        // Verify JSONL audit log entry was written to disk.
        let audit_entries = state.permission_gate.read_audit_entries();
        assert_eq!(audit_entries.len(), 1);
        assert_eq!(audit_entries[0].decision, "denied");
        assert_eq!(audit_entries[0].plugin, "no_shell_test_plugin");
        assert_eq!(
            audit_entries[0].tool.as_deref(),
            Some("no_shell_plugin_run_shell")
        );
        assert_eq!(audit_entries[0].required_permission, "shell");

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }

    #[tokio::test]
    async fn plugin_routes_ui_state_persistence_and_panel_tools() {
        let tmp = env::temp_dir().join(format!("fieldlog_plugin_p45_test_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let state = make_test_state(&tmp);

        // 1. Initially empty plugin list
        let list0 = plugins_list(State(Arc::clone(&state)), HeaderMap::new())
            .await
            .expect("list ok")
            .0;
        assert_eq!(list0["plugins"].as_array().unwrap().len(), 0);

        // 2. Install plugin with HTML UI
        let (status, Json(installed)) = plugins_install(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Json(PluginInstallReq {
                name: Some("weather-hud".to_string()),
                version: Some("1.2.0".to_string()),
                description: Some("Live weather HUD".to_string()),
                author: Some("FieldLog".to_string()),
                icon: None,
                capabilities: Some(vec!["ui".to_string()]),
                ui_entry: None,
                ui_html: Some("<!doctype html><html><body><h1>Weather HUD</h1></body></html>".to_string()),
                source_path: None,
                enabled: Some(true),
                ..Default::default()
            }),
        )
        .await
        .expect("install ok");
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(installed.name, "weather-hud");
        assert!(installed.enabled);
        assert!(installed.loaded);
        assert!(installed.has_ui);

        // 3. Serve plugin HTML UI at /plugins/{name}/ui
        let Html(html) = serve_plugin_ui(
            State(Arc::clone(&state)),
            AxumPath("weather-hud".to_string()),
        )
        .await
        .expect("serve ui ok");
        assert!(html.contains("Weather HUD"));

        // 4. Agent tools include plugin_open_panel and plugin_close_panel and execute cleanly
        let list_resp = agent_tools_list(State(Arc::clone(&state)))
            .await
            .into_response();
        let list_bytes = to_bytes(list_resp.into_body(), usize::MAX).await.unwrap();
        let list_json: serde_json::Value = serde_json::from_slice(&list_bytes).unwrap();
        let tools = list_json["tools"].as_array().unwrap();
        assert!(tools.iter().any(|t| t["name"] == "plugin_open_panel"));
        assert!(tools.iter().any(|t| t["name"] == "plugin_close_panel"));

        let open_res = state
            .agent
            .execute_single_tool("plugin_open_panel", &serde_json::json!({ "name": "weather-hud" }))
            .await;
        assert!(open_res.ok, "plugin_open_panel failed: {}", open_res.output);
        assert!(
            open_res.output.contains("/plugins?open=weather-hud"),
            "expected new /plugins surface URL, got: {}",
            open_res.output
        );
        assert!(open_res.output.contains("/plugins/weather-hud/ui"));

        // First-class /plugins navigation surface renders cleanly
        let Html(plugins_page) = serve_plugins().await;
        assert!(plugins_page.contains("FieldLog Plugins"));

        let close_res = state
            .agent
            .execute_single_tool("plugin_close_panel", &serde_json::json!({ "name": "weather-hud" }))
            .await;
        assert!(close_res.ok, "plugin_close_panel failed: {}", close_res.output);

        // 5. Disable plugin -> persists in data/plugins/state.json, UI returns 403, open_panel fails
        let Json(disabled) = plugins_disable(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            AxumPath("weather-hud".to_string()),
        )
        .await
        .expect("disable ok");
        assert!(!disabled.enabled);
        assert!(!disabled.loaded);

        let ui_err = serve_plugin_ui(
            State(Arc::clone(&state)),
            AxumPath("weather-hud".to_string()),
        )
        .await
        .unwrap_err();
        assert_eq!(ui_err.0, StatusCode::FORBIDDEN);

        let open_disabled = state
            .agent
            .execute_single_tool("plugin_open_panel", &serde_json::json!({ "name": "weather-hud" }))
            .await;
        assert!(!open_disabled.ok);

        // 6. Reload fresh PluginManager from same data dir -> disabled plugin is NOT loaded
        let reloaded = PluginManager::load(&tmp);
        let reloaded_list = reloaded.list().await;
        assert_eq!(reloaded_list.len(), 1);
        assert!(!reloaded_list[0].enabled);
        assert!(!reloaded_list[0].loaded);

        // 7. Re-enable plugin -> loads again and serves HTML
        let Json(reenabled) = plugins_enable(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            AxumPath("weather-hud".to_string()),
        )
        .await
        .expect("enable ok");
        assert!(reenabled.enabled);
        assert!(reenabled.loaded);
        assert!(serve_plugin_ui(
            State(Arc::clone(&state)),
            AxumPath("weather-hud".to_string()),
        )
        .await
        .is_ok());

        // 8. Delete plugin -> removed from list and disk
        let Json(deleted) = plugins_delete(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            AxumPath("weather-hud".to_string()),
        )
        .await
        .expect("delete ok");
        assert_eq!(deleted["deleted"], true);
        let list_after = plugins_list(State(Arc::clone(&state)), HeaderMap::new())
            .await
            .expect("list ok")
            .0;
        assert_eq!(list_after["plugins"].as_array().unwrap().len(), 0);

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }

    #[tokio::test]
    async fn marketplace_route_lists_and_installs_disabled_by_default() {
        let tmp = env::temp_dir().join(format!("fieldlog_plugin_p6_test_{}", Uuid::new_v4()));
        let mp_plugin_dir = tmp.join("marketplace").join("compass-overlay");
        tokio::fs::create_dir_all(&mp_plugin_dir).await.unwrap();
        tokio::fs::write(
            mp_plugin_dir.join("plugin.toml"),
            r#"
name = "compass-overlay"
version = "0.9.1"
author = "FieldLog"
permissions = ["cas:read", "ui"]
"#,
        )
        .await
        .unwrap();
        tokio::fs::write(
            mp_plugin_dir.join("description.md"),
            "Heading and bearing compass overlay for field captures.",
        )
        .await
        .unwrap();
        tokio::fs::write(
            mp_plugin_dir.join("ui.html"),
            "<!doctype html><html><body><h1>Compass</h1></body></html>",
        )
        .await
        .unwrap();

        let state = make_test_state(&tmp);

        // 1. GET /api/plugins/marketplace lists the local marketplace plugin
        let mp_json = plugins_marketplace(State(Arc::clone(&state)), HeaderMap::new())
            .await
            .expect("marketplace ok")
            .0;
        let items = mp_json["plugins"].as_array().unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["id"], "compass-overlay");
        assert_eq!(items[0]["name"], "compass-overlay");
        assert_eq!(items[0]["version"], "0.9.1");
        assert_eq!(items[0]["permissions_summary"], "cas:read, ui");
        assert_eq!(
            items[0]["description"],
            "Heading and bearing compass overlay for field captures."
        );
        assert_eq!(items[0]["installed"], false);

        // 2. POST /api/plugins/install installs from marketplace disabled by default
        let (status, Json(installed)) = plugins_install(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Json(PluginInstallReq {
                marketplace_id: Some("compass-overlay".to_string()),
                ..Default::default()
            }),
        )
        .await
        .expect("marketplace install ok");
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(installed.name, "compass-overlay");
        assert!(!installed.enabled);
        assert!(!installed.loaded);
        assert!(tmp.join("plugins/compass-overlay/plugin.json").is_file());

        // 3. GET /api/plugins/marketplace now shows installed=true, enabled=false
        let mp_after = plugins_marketplace(State(Arc::clone(&state)), HeaderMap::new())
            .await
            .expect("marketplace ok")
            .0;
        assert_eq!(mp_after["plugins"][0]["installed"], true);
        assert_eq!(mp_after["plugins"][0]["enabled"], false);

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }
}
