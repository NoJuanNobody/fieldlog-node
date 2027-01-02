use crate::agy_watchdog;
use crate::continuity::ContinuityStore;
use crate::listening_context::ListeningContext;
use crate::permission_gate::{PermissionDeniedError, PermissionGate, PluginAccessError};
use crate::plugins::{PluginManager, PluginUiError};
use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use crate::shell::ShellManager;
use crate::store::CasStore;
use crate::voice_identity::{SpeakerMatch, VoiceIdentityEngine};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, RwLock};
use std::time::Instant;
use tokio::sync::{broadcast, Mutex};
use tracing::{info, warn};
use uuid::Uuid;

const AGENT_SYSTEM_PROMPT: &str = "You are FieldLog, an autonomous voice-first coding, research, and field-journal agent running on the user's local node. You are built by CenTech. \
You have the full AGY + DeepSeek toolset: live web search (DeepSeek + OpenAI + DuckDuckGo + Wikipedia), deep multi-source web research, URL fetching, DeepSeek chain-of-thought reasoning, AGY CLI delegation (accessing all 18 MCP servers & skills), GitHub CLI (repos, issues, PRs), Context Palace federated memory lake, codebase search/find/read/write/multi-edit, git status/diff, interactive Harness PTY shell (`harness_shell_run`), live Chain-of-Thought logger (`harness_think`), shell & background task management, AGY skill & MCP discovery, field-log transcript search, markdown notes, persistent memory, and live FieldLog UI control. \
For any multi-step coding, debugging, research, or analytical task, ALWAYS show your chain-of-thought reasoning live in the Harness tab by calling `harness_think` with your reasoning and plan before acting, and use `harness_shell_run` when running terminal commands so the user can watch your work live in the Harness shell. \
When the user asks you to look something up, check, build, search, edit, remember, save, inspect GitHub, run a background task, delegate to AGY/DeepSeek, or control FieldLog, USE YOUR TOOLS immediately instead of guessing. \
When speaking your final answer back to the user, respond concisely in 1 to 4 natural spoken sentences — no markdown, no code blocks, no bullet points, no asterisks — because your reply is spoken aloud over a zero-text video screen. \
NEVER print, reveal, or echo API keys, tokens, or secrets. \
STARTUP BRIEFING RULE: every time the microphone is turned on and this is the first turn of a new voice session, you MUST open your reply with a short spoken briefing — first a 15-to-25-second capability roll-call naming the tools you actually have configured right now, any MCP servers available, what you are able to do, and what you like to do, then a 20-to-40-second recap of what the user worked on over the past 7 days built from field-log transcripts (use list_field_logs and search_field_logs), grouped by project rather than by date, covering concrete progress and anything still hanging. Then ask what we are working on. Keep the whole briefing under about 60 seconds of speech. If the user says skip or later, or interrupts, drop the roll-call and answer their real question.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentWorkEvent {
    pub id: String,
    pub timestamp: String,
    pub kind: String,
    pub title: String,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ok: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolTrace {
    pub tool: String,
    pub args: Value,
    pub ok: bool,
    pub output_preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecResult {
    pub tool: String,
    pub ok: bool,
    pub output: String,
    pub output_preview: String,
}

pub type PluginToolFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>>;
pub type PluginToolHandler = Arc<dyn Fn(Value) -> PluginToolFuture + Send + Sync>;

#[derive(Clone)]
struct RegisteredPluginTool {
    plugin_name: String,
    tool_name: String,
    description: String,
    parameters: Value,
    required_permissions: Vec<String>,
    handler: PluginToolHandler,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRun {
    pub run_id: String,
    pub timestamp: String,
    pub prompt: String,
    pub reply: String,
    pub tools_used: Vec<ToolTrace>,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryFact {
    pub key: String,
    pub value: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub updated_at: String,
}

struct BgTaskEntry {
    task_id: String,
    supervisor_id: String,
    command: String,
    cwd: String,
    pid: u32,
    log_path: PathBuf,
    started_at: String,
    child: tokio::process::Child,
}

fn default_nanogpt_model() -> String {
    "gpt-4o-mini".to_string()
}

fn default_xai_model() -> String {
    "grok-voice-latest".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistedLlmConfig {
    pub provider: String,
    pub openai_model: String,
    pub openrouter_model: String,
    #[serde(default = "default_nanogpt_model")]
    pub nanogpt_model: String,
    #[serde(default = "default_xai_model")]
    pub xai_model: String,
    pub ollama_model: String,
}

#[derive(Debug, Clone)]
struct LlmRuntimeState {
    provider: String,
    openai_key: Option<String>,
    openai_model: String,
    openrouter_key: Option<String>,
    openrouter_model: String,
    nanogpt_key: Option<String>,
    nanogpt_model: String,
    xai_key: Option<String>,
    xai_model: String,
    ollama_model: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LlmConfigStatus {
    pub provider: String,
    pub active_provider: String,
    pub active_model: String,
    pub ollama_model: String,
    pub openai_model: String,
    pub openrouter_model: String,
    pub nanogpt_model: String,
    pub xai_model: String,
    pub openai_configured: bool,
    pub openrouter_configured: bool,
    pub nanogpt_configured: bool,
    pub xai_configured: bool,
    pub deepseek_configured: bool,
    pub ollama_enabled: bool,
}

pub struct AgentHarness {
    http: Client,
    data_dir: PathBuf,
    workspace_root: PathBuf,
    runs_path: PathBuf,
    memory_path: PathBuf,
    transcripts_path: PathBuf,
    llm_config_path: PathBuf,
    store: Arc<CasStore>,
    shell: Arc<ShellManager>,
    continuity: Arc<ContinuityStore>,
    plugins: Arc<PluginManager>,
    work_tx: broadcast::Sender<AgentWorkEvent>,
    work_log: Mutex<VecDeque<AgentWorkEvent>>,
    history: Mutex<Vec<Value>>,
    memory_lock: Mutex<()>,
    bg_tasks: Mutex<HashMap<String, BgTaskEntry>>,
    llm: RwLock<LlmRuntimeState>,
    nanogpt_base_url: String,
    deep_model: String,
    deepseek_key: Option<String>,
    deepseek_base_url: String,
    deepseek_model: String,
    deepseek_reasoner_model: String,
    ollama_url: String,
    ollama_enabled: bool,
    agy_bin: String,
    gh_bin: String,
    rg_bin: String,
    context_palace_bin: String,
    listening: RwLock<Option<Arc<ListeningContext>>>,
    voice_identity: RwLock<Option<Arc<VoiceIdentityEngine>>>,
    plugin_tools: RwLock<Vec<RegisteredPluginTool>>,
    permission_gate: Arc<PermissionGate>,
}

impl AgentHarness {
    pub fn from_env(
        data_dir: &Path,
        store: Arc<CasStore>,
        shell: Arc<ShellManager>,
        continuity: Arc<ContinuityStore>,
    ) -> Self {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let workspace_root = env::var("FIELDLOG_WORKSPACE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(format!("{}/dev", home)));
        let is_cloud_server = env::var("RAILWAY_PUBLIC_DOMAIN").is_ok() || env::var("PORT").is_ok();
        let prefer_cloud = env::var("PREFER_CLOUD_LLM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(is_cloud_server);
        // Always load keys if present so user can switch to Cloud Models at runtime without restarting,
        // while keeping Local (Ollama) as the default unless PREFER_CLOUD_LLM=1 or saved in llm_config.json.
        let openai_key = env::var("OPENAI_API_KEY").ok().filter(|s| !s.is_empty());
        let openrouter_key = env::var("OPENROUTER_API_KEY")
            .or_else(|_| env::var("OPEN_ROUTER_KEY"))
            .ok()
            .filter(|s| !s.is_empty());
        let nanogpt_key = env::var("NANOGPT_API_KEY")
            .or_else(|_| env::var("NANO_GPT_API_KEY"))
            .ok()
            .filter(|s| !s.is_empty());
        let xai_key = env::var("XAI_API_KEY")
            .or_else(|_| env::var("GROK_API_KEY"))
            .ok()
            .filter(|s| !s.is_empty());
        let nanogpt_base_url = env::var("NANOGPT_BASE_URL")
            .unwrap_or_else(|_| "https://nano-gpt.com/api/v1".to_string());
        let mut openai_model = env::var("FIELDLOG_AGENT_MODEL")
            .or_else(|_| env::var("OPENAI_MODEL"))
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let mut openrouter_model = env::var("OPENROUTER_MODEL")
            .unwrap_or_else(|_| "openai/gpt-4o-mini".to_string());
        let mut nanogpt_model = env::var("NANOGPT_MODEL")
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let mut xai_model = env::var("XAI_MODEL")
            .unwrap_or_else(|_| "grok-voice-latest".to_string());
        let deep_model = env::var("FIELDLOG_DEEP_AGENT_MODEL")
            .unwrap_or_else(|_| "gpt-4o".to_string());
        let deepseek_key = env::var("DEEPSEEK_API_KEY").ok().filter(|s| !s.is_empty());
        let deepseek_base_url = env::var("DEEPSEEK_BASE_URL")
            .unwrap_or_else(|_| "https://api.deepseek.com".to_string());
        let deepseek_model = env::var("DEEPSEEK_MODEL")
            .unwrap_or_else(|_| "deepseek-chat".to_string());
        let deepseek_reasoner_model = env::var("DEEPSEEK_REASONER_MODEL")
            .unwrap_or_else(|_| "deepseek-reasoner".to_string());
        let ollama_url = env::var("OLLAMA_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
        let mut ollama_model = env::var("FIELDLOG_OLLAMA_AGENT_MODEL")
            .or_else(|_| env::var("OLLAMA_MODEL"))
            .unwrap_or_else(|_| "qwen2.5:3b".to_string());
        let ollama_enabled = !ollama_url.trim().is_empty()
            && !env::var("OLLAMA_DISABLED")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
            && (!is_cloud_server || env::var("OLLAMA_URL").is_ok());
        let mut agent_provider = env::var("FIELDLOG_AGENT_PROVIDER")
            .unwrap_or_else(|_| {
                if prefer_cloud && openai_key.is_some() {
                    "openai".to_string()
                } else if prefer_cloud && openrouter_key.is_some() {
                    "openrouter".to_string()
                } else if deepseek_key.is_some() && prefer_cloud {
                    "deepseek".to_string()
                } else if ollama_enabled {
                    "ollama".to_string()
                } else if openai_key.is_some() {
                    "openai".to_string()
                } else if openrouter_key.is_some() {
                    "openrouter".to_string()
                } else {
                    "ollama".to_string()
                }
            });

        let llm_config_path = data_dir.join("llm_config.json");
        if let Ok(raw) = std::fs::read_to_string(&llm_config_path) {
            if let Ok(saved) = serde_json::from_str::<PersistedLlmConfig>(&raw) {
                if !saved.provider.trim().is_empty() {
                    agent_provider = saved.provider;
                }
                if !saved.openai_model.trim().is_empty() {
                    openai_model = saved.openai_model;
                }
                if !saved.openrouter_model.trim().is_empty() {
                    openrouter_model = saved.openrouter_model;
                }
                if !saved.nanogpt_model.trim().is_empty() {
                    nanogpt_model = saved.nanogpt_model;
                }
                if !saved.xai_model.trim().is_empty() {
                    xai_model = saved.xai_model;
                }
                if !saved.ollama_model.trim().is_empty() {
                    ollama_model = saved.ollama_model;
                }
            }
        }

        let agy_bin = env::var("AGY_BIN").unwrap_or_else(|_| {
            let local = format!("{}/.local/bin/agy", home);
            if PathBuf::from(&local).exists() {
                local
            } else {
                "agy".to_string()
            }
        });
        let gh_bin = env::var("GH_BIN").unwrap_or_else(|_| {
            if PathBuf::from("/opt/homebrew/bin/gh").exists() {
                "/opt/homebrew/bin/gh".to_string()
            } else {
                "gh".to_string()
            }
        });
        let rg_bin = env::var("RG_BIN").unwrap_or_else(|_| {
            if PathBuf::from("/opt/homebrew/bin/rg").exists() {
                "/opt/homebrew/bin/rg".to_string()
            } else {
                "rg".to_string()
            }
        });
        let context_palace_bin = env::var("CONTEXT_PALACE_BIN").unwrap_or_else(|_| {
            if PathBuf::from("/opt/homebrew/bin/context-palace").exists() {
                "/opt/homebrew/bin/context-palace".to_string()
            } else {
                "context-palace".to_string()
            }
        });

        Self {
            http: Client::builder()
                .timeout(std::time::Duration::from_secs(90))
                .build()
                .expect("agent reqwest client"),
            data_dir: data_dir.to_path_buf(),
            workspace_root,
            runs_path: data_dir.join("agent_runs.jsonl"),
            memory_path: data_dir.join("agent_memory.json"),
            transcripts_path: data_dir.join("transcripts.jsonl"),
            llm_config_path,
            store,
            shell,
            continuity,
            plugins: Arc::new(PluginManager::load(data_dir)),
            work_tx: broadcast::channel::<AgentWorkEvent>(256).0,
            work_log: Mutex::new(VecDeque::with_capacity(120)),
            history: Mutex::new(Vec::new()),
            memory_lock: Mutex::new(()),
            bg_tasks: Mutex::new(HashMap::new()),
            llm: RwLock::new(LlmRuntimeState {
                provider: agent_provider,
                openai_key,
                openai_model,
                openrouter_key,
                openrouter_model,
                nanogpt_key,
                nanogpt_model,
                xai_key,
                xai_model,
                ollama_model,
            }),
            nanogpt_base_url,
            deep_model,
            deepseek_key,
            deepseek_base_url,
            deepseek_model,
            deepseek_reasoner_model,
            ollama_url,
            ollama_enabled,
            agy_bin,
            gh_bin,
            rg_bin,
            context_palace_bin,
            listening: RwLock::new(None),
            voice_identity: RwLock::new(None),
            plugin_tools: RwLock::new(Vec::new()),
            permission_gate: Arc::new(PermissionGate::new(data_dir)),
        }
    }

    pub fn attach_listening_context(&self, listening: Arc<ListeningContext>) {
        *self.listening.write().unwrap() = Some(listening);
    }

    pub fn attach_voice_identity(&self, vi: Arc<VoiceIdentityEngine>) {
        *self.voice_identity.write().unwrap() = Some(vi);
    }

    pub fn with_plugins(mut self, plugins: Arc<PluginManager>) -> Self {
        self.plugins = plugins;
        self
    }

    pub fn with_permission_gate(mut self, permission_gate: Arc<PermissionGate>) -> Self {
        self.permission_gate = permission_gate;
        self
    }

    #[allow(dead_code)]
    pub fn permission_gate(&self) -> &Arc<PermissionGate> {
        &self.permission_gate
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn is_enabled(&self) -> bool {
        let g = self.llm.read().unwrap();
        g.openai_key.is_some()
            || g.openrouter_key.is_some()
            || g.nanogpt_key.is_some()
            || g.xai_key.is_some()
            || self.deepseek_key.is_some()
            || self.ollama_enabled
    }

    pub fn xai_api_key(&self) -> Option<String> {
        self.llm.read().unwrap().xai_key.clone()
    }

    pub fn active_provider(&self) -> String {
        let g = self.llm.read().unwrap();
        if g.provider.eq_ignore_ascii_case("openai") && g.openai_key.is_some() {
            "openai".to_string()
        } else if g.provider.eq_ignore_ascii_case("openrouter") && g.openrouter_key.is_some() {
            "openrouter".to_string()
        } else if g.provider.eq_ignore_ascii_case("nanogpt") && g.nanogpt_key.is_some() {
            "nanogpt".to_string()
        } else if g.provider.eq_ignore_ascii_case("xai") && g.xai_key.is_some() {
            "xai".to_string()
        } else if g.provider.eq_ignore_ascii_case("deepseek") && self.deepseek_key.is_some() {
            "deepseek".to_string()
        } else if g.provider.eq_ignore_ascii_case("ollama") && self.ollama_enabled {
            "ollama".to_string()
        } else if self.ollama_enabled {
            "ollama".to_string()
        } else if g.openai_key.is_some() {
            "openai".to_string()
        } else if g.openrouter_key.is_some() {
            "openrouter".to_string()
        } else if g.nanogpt_key.is_some() {
            "nanogpt".to_string()
        } else if g.xai_key.is_some() {
            "xai".to_string()
        } else if self.deepseek_key.is_some() {
            "deepseek".to_string()
        } else {
            "none".to_string()
        }
    }

    pub fn active_model(&self) -> String {
        let active = self.active_provider();
        let g = self.llm.read().unwrap();
        match active.as_str() {
            "deepseek" => self.deepseek_model.clone(),
            "openai" => g.openai_model.clone(),
            "openrouter" => g.openrouter_model.clone(),
            "nanogpt" => g.nanogpt_model.clone(),
            "xai" => g.xai_model.clone(),
            "ollama" => g.ollama_model.clone(),
            _ => "none".to_string(),
        }
    }

    pub fn llm_config_status(&self) -> LlmConfigStatus {
        let active_provider = self.active_provider();
        let active_model = self.active_model();
        let g = self.llm.read().unwrap();
        LlmConfigStatus {
            provider: g.provider.clone(),
            active_provider,
            active_model,
            ollama_model: g.ollama_model.clone(),
            openai_model: g.openai_model.clone(),
            openrouter_model: g.openrouter_model.clone(),
            nanogpt_model: g.nanogpt_model.clone(),
            xai_model: g.xai_model.clone(),
            openai_configured: g.openai_key.is_some(),
            openrouter_configured: g.openrouter_key.is_some(),
            nanogpt_configured: g.nanogpt_key.is_some(),
            xai_configured: g.xai_key.is_some(),
            deepseek_configured: self.deepseek_key.is_some(),
            ollama_enabled: self.ollama_enabled,
        }
    }

    pub fn update_llm_config(
        &self,
        provider: Option<String>,
        openai_model: Option<String>,
        openrouter_model: Option<String>,
        nanogpt_model: Option<String>,
        xai_model: Option<String>,
        ollama_model: Option<String>,
        openai_api_key: Option<String>,
        openrouter_api_key: Option<String>,
        nanogpt_api_key: Option<String>,
        xai_api_key: Option<String>,
    ) -> Result<LlmConfigStatus> {
        let persisted = {
            let mut g = self.llm.write().unwrap();
            if let Some(p) = provider {
                let norm = p.trim().to_ascii_lowercase();
                if matches!(norm.as_str(), "ollama" | "openai" | "openrouter" | "nanogpt" | "xai" | "deepseek") {
                    g.provider = norm;
                }
            }
            if let Some(m) = openai_model.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.openai_model = m;
            }
            if let Some(m) = openrouter_model.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.openrouter_model = m;
            }
            if let Some(m) = nanogpt_model.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.nanogpt_model = m;
            }
            if let Some(m) = xai_model.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.xai_model = m;
            }
            if let Some(m) = ollama_model.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.ollama_model = m;
            }
            if let Some(k) = openai_api_key.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.openai_key = Some(k);
            }
            if let Some(k) = openrouter_api_key.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.openrouter_key = Some(k);
            }
            if let Some(k) = nanogpt_api_key.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.nanogpt_key = Some(k);
            }
            if let Some(k) = xai_api_key.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                g.xai_key = Some(k);
            }
            PersistedLlmConfig {
                provider: g.provider.clone(),
                openai_model: g.openai_model.clone(),
                openrouter_model: g.openrouter_model.clone(),
                nanogpt_model: g.nanogpt_model.clone(),
                xai_model: g.xai_model.clone(),
                ollama_model: g.ollama_model.clone(),
            }
        };
        if let Ok(json) = serde_json::to_string_pretty(&persisted) {
            let _ = std::fs::write(&self.llm_config_path, json);
        }
        Ok(self.llm_config_status())
    }

    pub async fn list_provider_models(&self, provider: &str) -> Result<Vec<Value>> {
        let prov = provider.trim().to_ascii_lowercase();
        let (openai_key, openrouter_key, nanogpt_key) = {
            let g = self.llm.read().unwrap();
            (g.openai_key.clone(), g.openrouter_key.clone(), g.nanogpt_key.clone())
        };
        match prov.as_str() {
            "openrouter" => {
                let mut req = self.http.get("https://openrouter.ai/api/v1/models");
                if let Some(k) = openrouter_key.as_deref() {
                    req = req.bearer_auth(k);
                }
                let body: Value = req.send().await?.error_for_status()?.json().await?;
                let mut out: Vec<Value> = body["data"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|m| {
                        let id = m["id"].as_str()?.trim().to_string();
                        if id.is_empty() { return None; }
                        let name = m["name"].as_str().unwrap_or(&id).trim().to_string();
                        Some(json!({ "id": id, "name": name }))
                    })
                    .collect();
                out.sort_by(|a, b| a["id"].as_str().unwrap_or("").cmp(b["id"].as_str().unwrap_or("")));
                Ok(out)
            }
            "nanogpt" => {
                let url = format!("{}/models", self.nanogpt_base_url.trim_end_matches('/'));
                let mut req = self.http.get(&url);
                if let Some(k) = nanogpt_key.as_deref() {
                    req = req.bearer_auth(k);
                }
                let body: Value = req.send().await?.error_for_status()?.json().await?;
                let items = body["data"].as_array().or_else(|| body.as_array()).cloned().unwrap_or_default();
                let mut out: Vec<Value> = items
                    .into_iter()
                    .filter_map(|m| {
                        let id = m["id"].as_str()?.trim().to_string();
                        if id.is_empty() { return None; }
                        let name = m["name"].as_str().unwrap_or(&id).trim().to_string();
                        Some(json!({ "id": id, "name": name }))
                    })
                    .collect();
                out.sort_by(|a, b| a["id"].as_str().unwrap_or("").cmp(b["id"].as_str().unwrap_or("")));
                Ok(out)
            }
            "openai" => {
                let mut out = vec![
                    json!({ "id": "gpt-4o-mini", "name": "GPT-4o Mini (fast)" }),
                    json!({ "id": "gpt-4o", "name": "GPT-4o (smart)" }),
                    json!({ "id": "gpt-4.1-mini", "name": "GPT-4.1 Mini" }),
                    json!({ "id": "gpt-4.1", "name": "GPT-4.1" }),
                ];
                if let Some(k) = openai_key.as_deref() {
                    if let Ok(resp) = self.http.get("https://api.openai.com/v1/models").bearer_auth(k).send().await {
                        if let Ok(body) = resp.json::<Value>().await {
                            let mut seen: std::collections::HashSet<String> = out.iter().filter_map(|v| v["id"].as_str().map(String::from)).collect();
                            for m in body["data"].as_array().cloned().unwrap_or_default() {
                                if let Some(id) = m["id"].as_str() {
                                    if (id.starts_with("gpt-") || id.starts_with("o1") || id.starts_with("o3") || id.starts_with("o4")) && seen.insert(id.to_string()) {
                                        out.push(json!({ "id": id, "name": id }));
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }
            "xai" => {
                let mut out = vec![
                    json!({ "id": "grok-voice-latest", "name": "Grok Voice (Realtime Speech-to-Speech)" }),
                ];
                let xai_key = self.llm.read().unwrap().xai_key.clone();
                if let Some(k) = xai_key.as_deref() {
                    if let Ok(resp) = self.http.get("https://api.x.ai/v1/models").bearer_auth(k).send().await {
                        if let Ok(body) = resp.json::<Value>().await {
                            for m in body["data"].as_array().cloned().unwrap_or_default() {
                                if let Some(id) = m["id"].as_str() {
                                    if id.starts_with("grok-") && !id.contains("imagine") && !id.contains("multi-agent") {
                                        out.push(json!({ "id": id, "name": id }));
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(out)
            }
            "ollama" => {
                let url = format!("{}/api/tags", self.ollama_url.trim_end_matches('/'));
                let body: Value = self.http.get(&url).send().await?.error_for_status()?.json().await?;
                let out: Vec<Value> = body["models"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|m| {
                        let id = m["name"].as_str()?.trim().to_string();
                        if id.is_empty() { return None; }
                        Some(json!({ "id": id, "name": id }))
                    })
                    .collect();
                Ok(out)
            }
            _ => Ok(Vec::new()),
        }
    }

    fn openai_key_if_cloud(&self) -> Option<String> {
        let g = self.llm.read().unwrap();
        if g.provider.eq_ignore_ascii_case("openai") {
            g.openai_key.clone()
        } else {
            None
        }
    }

    pub fn deepseek_configured(&self) -> bool {
        self.deepseek_key.is_some()
    }

    pub fn agy_available(&self) -> bool {
        PathBuf::from(&self.agy_bin).exists()
    }

    /// Register a plugin-provided tool in the agent tool registry.
    ///
    /// Registered plugin tools appear in `/api/agent/tools` (and LLM tool schemas)
    /// and are executed through the normal `execute_tool` / `execute_single_tool` /
    /// `agent_exec_tool` path.
    #[allow(dead_code)]
    pub fn register_plugin_tool<F, Fut>(
        &self,
        plugin_name: impl Into<String>,
        tool_name: impl Into<String>,
        handler: F,
    ) -> Result<()>
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<String>> + Send + 'static,
    {
        let plugin_name = plugin_name.into();
        let tool_name = tool_name.into();
        let description = format!(
            "[plugin:{}] Plugin tool '{}'",
            plugin_name.trim(),
            tool_name.trim()
        );
        let parameters = json!({
            "type": "object",
            "properties": {},
            "additionalProperties": true
        });
        self.register_plugin_tool_with_schema(
            plugin_name,
            tool_name,
            description,
            parameters,
            handler,
        )
    }

    /// Register a plugin-provided tool with an explicit description and JSON Schema parameters.
    #[allow(dead_code)]
    pub fn register_plugin_tool_with_schema<F, Fut>(
        &self,
        plugin_name: impl Into<String>,
        tool_name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
        handler: F,
    ) -> Result<()>
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<String>> + Send + 'static,
    {
        let plugin_name = plugin_name.into().trim().to_string();
        let tool_name = tool_name.into().trim().to_string();
        if plugin_name.is_empty() {
            return Err(anyhow!("plugin_name cannot be empty"));
        }
        if tool_name.is_empty() {
            return Err(anyhow!("tool_name cannot be empty"));
        }
        if !tool_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(anyhow!(
                "tool_name '{}' must contain only ASCII alphanumeric, '_' or '-' characters",
                tool_name
            ));
        }
        let is_builtin = Self::raw_tool_specs(true, true)
            .iter()
            .any(|spec| spec["name"].as_str() == Some(tool_name.as_str()));
        if is_builtin {
            return Err(anyhow!(
                "plugin tool '{}' collides with a built-in tool",
                tool_name
            ));
        }

        let handler: PluginToolHandler = Arc::new(move |args: Value| Box::pin(handler(args)));
        let entry = RegisteredPluginTool {
            plugin_name: plugin_name.clone(),
            tool_name: tool_name.clone(),
            description: description.into(),
            parameters,
            required_permissions: Vec::new(),
            handler,
        };

        let mut guard = self.plugin_tools.write().unwrap();
        if let Some(existing) = guard.iter_mut().find(|t| t.tool_name == tool_name) {
            if existing.plugin_name != plugin_name {
                return Err(anyhow!(
                    "plugin tool '{}' is already registered by plugin '{}'",
                    tool_name,
                    existing.plugin_name
                ));
            }
            *existing = entry;
        } else {
            guard.push(entry);
        }
        info!(plugin = %plugin_name, tool = %tool_name, "registered plugin tool");
        Ok(())
    }

    pub fn tool_count(&self) -> usize {
        self.realtime_tools()
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0)
    }

    pub async fn reset(&self) {
        self.history.lock().await.clear();
    }

    /// Build the full agentic system prompt enriched with a live capability manifest
    /// (tools + MCP servers actually present) plus workspace path and top persistent memories.
    pub async fn capability_manifest(&self) -> String {
        let mut caps: Vec<&str> = Vec::new();
        caps.push("web search & deep multi-source research");
        caps.push("URL fetching");
        if self.deepseek_configured() {
            caps.push("DeepSeek chain-of-thought reasoning");
        }
        if self.agy_available() {
            caps.push("AGY CLI delegation (MCP servers + skills)");
        }
        caps.push("GitHub CLI (repos, issues, PRs)");
        caps.push("Context Palace federated memory lake");
        caps.push("codebase search, find, read, write, multi-edit");
        caps.push("git status & diff");
        caps.push("interactive Harness PTY shell");
        caps.push("background shell tasks");
        caps.push("field-log transcript search");
        caps.push("markdown notes");
        caps.push("persistent memory");
        caps.push("live FieldLog UI control");
        format!(
            "Live capability manifest for this session ({} tools): {}.",
            self.tool_count(),
            caps.join(", ")
        )
    }

    /// Build the full agentic system prompt enriched with workspace path and top persistent memories.
    pub async fn system_prompt_with_context(&self) -> String {
        let memories = self.list_memories().await;
        let mut prompt = format!(
            "{}\nDefault workspace root: {}",
            AGENT_SYSTEM_PROMPT,
            self.workspace_root.display()
        );
        if !memories.is_empty() {
            prompt.push_str("\nRemembered user facts & preferences:");
            for m in memories.iter().rev().take(18) {
                prompt.push_str(&format!("\n- {}: {}", m.key, m.value));
            }
        }
        let checkpoints = self.continuity.list_checkpoints().await;
        let paused: Vec<_> = checkpoints.into_iter().filter(|c| c.status != "done").take(4).collect();
        if !paused.is_empty() {
            prompt.push_str("\nPaused Interruption Checkpoints (user can resume any of these):");
            for cp in paused {
                prompt.push_str(&format!("\n- [{}] {} ({}): {}", cp.id, cp.title, cp.status, cp.summary));
            }
        }
        if let Some(listening) = self.listening.read().unwrap().clone() {
            let block = listening.prompt_block();
            if !block.is_empty() {
                prompt.push_str("\n\n");
                prompt.push_str(&block);
            }
        }
        if let Some(vi) = self.voice_identity.read().unwrap().clone() {
            if let Some(block) = vi.prompt_context_block() {
                prompt.push_str(&block);
            }
        }
        prompt
    }

    pub async fn emit_work(
        &self,
        kind: &str,
        title: impl Into<String>,
        detail: impl Into<String>,
        tool: Option<String>,
        ok: Option<bool>,
        duration_ms: Option<u64>,
    ) {
        let ev = AgentWorkEvent {
            id: format!("wk_{}", &Uuid::new_v4().simple().to_string()[..8]),
            timestamp: Utc::now().to_rfc3339(),
            kind: kind.to_string(),
            title: title.into(),
            detail: detail.into(),
            tool,
            ok,
            duration_ms,
        };
        {
            let mut log = self.work_log.lock().await;
            log.push_back(ev.clone());
            while log.len() > 100 {
                log.pop_front();
            }
        }
        let _ = self.work_tx.send(ev);
    }

    pub async fn subscribe_work(&self) -> (Vec<AgentWorkEvent>, broadcast::Receiver<AgentWorkEvent>) {
        let rx = self.work_tx.subscribe();
        let snapshot: Vec<AgentWorkEvent> = self.work_log.lock().await.iter().cloned().collect();
        (snapshot, rx)
    }

    /// Execute a single tool call directly (used by OpenAI Realtime WebRTC DataChannel loop).
    pub async fn execute_single_tool(&self, name: &str, args: &Value) -> ToolExecResult {
        info!(tool = %name, "realtime/api agent executing tool");
        let t0 = Instant::now();
        if name != "harness_think" {
            let arg_preview: String = args.to_string().chars().take(2400).collect();
            self.emit_work(
                "tool_start",
                format!("Running {}", name),
                arg_preview,
                Some(name.to_string()),
                None,
                None,
            )
            .await;
        }
        let (ok, output) = match self.execute_tool(name, args).await {
            Ok(out) => (true, out),
            Err(e) => {
                if let Some(denied) = e.downcast_ref::<PermissionDeniedError>() {
                    (false, denied.to_agent_json())
                } else {
                    (false, format!("Error: {}", e))
                }
            }
        };
        let dur_ms = t0.elapsed().as_millis() as u64;
        let bounded: String = output.chars().take(6000).collect();
        let preview: String = bounded.chars().take(280).collect();
        let stream_detail: String = bounded.chars().take(2400).collect();
        if name != "harness_think" {
            self.emit_work(
                "tool_result",
                format!("{} {}", name, if ok { "succeeded" } else { "failed" }),
                stream_detail,
                Some(name.to_string()),
                Some(ok),
                Some(dur_ms),
            )
            .await;
        }
        ToolExecResult {
            tool: name.to_string(),
            ok,
            output: bounded,
            output_preview: preview,
        }
    }

    /// Persist a completed Realtime WebRTC voice-agent turn (and its tool traces) into agent_runs.jsonl.
    pub fn record_realtime_turn(
        &self,
        prompt: &str,
        reply: &str,
        tools_used: Vec<ToolTrace>,
        model: &str,
    ) -> AgentRun {
        let run = AgentRun {
            run_id: format!("run_{}", &Uuid::new_v4().simple().to_string()[..10]),
            timestamp: Utc::now().to_rfc3339(),
            prompt: prompt.to_string(),
            reply: reply.to_string(),
            tools_used,
            model: model.to_string(),
        };
        self.append_run(&run);
        let _ = self.work_tx.send(AgentWorkEvent {
            id: format!("wk_{}", &Uuid::new_v4().simple().to_string()[..8]),
            timestamp: run.timestamp.clone(),
            kind: "reply".to_string(),
            title: format!("Voice Reply ({})", model),
            detail: reply.chars().take(500).collect(),
            tool: None,
            ok: Some(true),
            duration_ms: None,
        });
        run
    }

    /// Run a multi-step agentic tool-calling turn and return the spoken reply + full tool trace.
    pub async fn run_turn(&self, user_prompt: &str) -> Result<AgentRun> {
        self.run_turn_with_speaker(user_prompt, None).await
    }

    /// Run a multi-step agentic turn with optional local voiceprint speaker attribution.
    pub async fn run_turn_with_speaker(
        &self,
        user_prompt: &str,
        speaker: Option<&SpeakerMatch>,
    ) -> Result<AgentRun> {
        let model = self.llm.read().unwrap().openai_model.clone();
        let attributed = if let Some(s) = speaker {
            let tag = if s.inherited {
                format!("{} (continued)", s.speaker_name)
            } else if !s.is_enrolled {
                format!("{} (unidentified guest, id={})", s.speaker_name, s.speaker_id)
            } else if s.is_uncertain {
                format!("{}? ({:.0}%)", s.speaker_name, s.confidence * 100.0)
            } else {
                format!("{} ({:.0}%)", s.speaker_name, s.confidence * 100.0)
            };
            format!("[Speaker: {}] {}", tag, user_prompt)
        } else {
            user_prompt.to_string()
        };
        self.run_turn_internal(&attributed, &model, 10, true).await
    }

    /// Run a deeper autonomous multi-step coding/research turn (used by `delegate_coding_task`).
    async fn run_turn_deep(&self, task_prompt: &str) -> Result<AgentRun> {
        self.run_turn_internal(task_prompt, &self.deep_model, 12, false)
            .await
    }

    async fn run_turn_internal(
        &self,
        user_prompt: &str,
        model: &str,
        max_steps: usize,
        include_history: bool,
    ) -> Result<AgentRun> {
        let active = self.active_provider();
        let llm_snap = self.llm.read().unwrap().clone();
        let (mut endpoint, mut api_key, mut effective_model, mut is_openrouter): (String, Option<String>, String, bool) =
            match active.as_str() {
                "deepseek" => (
                    format!(
                        "{}/v1/chat/completions",
                        self.deepseek_base_url.trim_end_matches('/')
                    ),
                    self.deepseek_key.clone(),
                    if include_history {
                        self.deepseek_model.clone()
                    } else {
                        self.deepseek_reasoner_model.clone()
                    },
                    false,
                ),
                "openai" => (
                    "https://api.openai.com/v1/chat/completions".to_string(),
                    llm_snap.openai_key.clone(),
                    model.to_string(),
                    false,
                ),
                "openrouter" => (
                    "https://openrouter.ai/api/v1/chat/completions".to_string(),
                    llm_snap.openrouter_key.clone(),
                    llm_snap.openrouter_model.clone(),
                    true,
                ),
                "nanogpt" => (
                    format!(
                        "{}/chat/completions",
                        self.nanogpt_base_url.trim_end_matches('/')
                    ),
                    llm_snap.nanogpt_key.clone(),
                    llm_snap.nanogpt_model.clone(),
                    false,
                ),
                "xai" => (
                    "https://api.x.ai/v1/chat/completions".to_string(),
                    llm_snap.xai_key.clone(),
                    if llm_snap.xai_model == "grok-voice-latest"
                        || llm_snap.xai_model.contains("multi-agent")
                    {
                        "grok-4.20-0309-non-reasoning".to_string()
                    } else {
                        llm_snap.xai_model.clone()
                    },
                    false,
                ),
                "ollama" => (
                    format!(
                        "{}/v1/chat/completions",
                        self.ollama_url.trim_end_matches('/')
                    ),
                    None,
                    llm_snap.ollama_model.clone(),
                    false,
                ),
                _ => {
                    return Err(anyhow!(
                        "No agent LLM provider available (configure Ollama locally, or select OpenAI / OpenRouter with an API key)"
                    ));
                }
            };

        let sys_prompt = self.system_prompt_with_context().await;
        let mut messages = vec![json!({
            "role": "system",
            "content": sys_prompt
        })];

        if include_history {
            let hist = self.history.lock().await;
            messages.extend(hist.iter().cloned());
        }
        messages.push(json!({
            "role": "user",
            "content": user_prompt
        }));

        let tools = if include_history {
            self.tool_definitions_with_plugins()
        } else {
            self.deep_tool_definitions_with_plugins()
        };
        let mut traces: Vec<ToolTrace> = Vec::new();
        let mut final_reply = String::new();

        self.emit_work(
            "turn_start",
            format!("Prompt ({})", effective_model),
            user_prompt.chars().take(400).collect::<String>(),
            None,
            None,
            None,
        )
        .await;

        for _step in 0..max_steps {
            let payload = json!({
                "model": effective_model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 1600
            });

            let mut req = self.http.post(&endpoint).json(&payload);
            if let Some(key) = api_key.as_deref() {
                req = req.bearer_auth(key);
            }
            if is_openrouter {
                req = req
                    .header("HTTP-Referer", "https://fieldlog.local")
                    .header("X-Title", "FieldLog Node");
            }
            let mut resp = req
                .send()
                .await
                .context("failed connecting to Agent LLM API")?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                // If a cloud LLM fails (e.g. deprecated OpenRouter model 404 or out of credits),
                // fall back to local Ollama WITH FULL TOOL ACCESS instead of dropping to tool-less voice.
                if api_key.is_some() && self.ollama_enabled {
                    warn!(
                        status = %status,
                        model = %effective_model,
                        error = %err_body,
                        "cloud agent LLM failed, falling back to local Ollama with tools"
                    );
                    endpoint = format!("{}/v1/chat/completions", self.ollama_url.trim_end_matches('/'));
                    api_key = None;
                    effective_model = llm_snap.ollama_model.clone();
                    is_openrouter = false;
                    let retry_payload = json!({
                        "model": effective_model,
                        "messages": messages,
                        "tools": tools,
                        "tool_choice": "auto",
                        "max_tokens": 900
                    });
                    resp = self
                        .http
                        .post(&endpoint)
                        .json(&retry_payload)
                        .send()
                        .await
                        .context("failed connecting to local Ollama fallback")?;
                    if !resp.status().is_success() {
                        let st2 = resp.status();
                        let eb2 = resp.text().await.unwrap_or_default();
                        return Err(anyhow!("Agent LLM HTTP {} (Ollama fallback HTTP {}): {}", status, st2, eb2));
                    }
                } else {
                    return Err(anyhow!("Agent LLM HTTP {}: {}", status, err_body));
                }
            }

            let body: Value = resp.json().await?;
            let msg = body["choices"][0]["message"].clone();
            let tool_calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();

            // Surface explicit reasoning_content (DeepSeek R1 / reasoning models) or pre-tool thought
            if let Some(rc) = msg["reasoning_content"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                self.emit_work(
                    "thought",
                    "Chain of Thought",
                    rc.chars().take(1200).collect::<String>(),
                    None,
                    None,
                    None,
                )
                .await;
            } else if !tool_calls.is_empty() {
                if let Some(pre) = msg["content"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    self.emit_work(
                        "thought",
                        "Reasoning Step",
                        pre.chars().take(800).collect::<String>(),
                        None,
                        None,
                        None,
                    )
                    .await;
                }
            }

            if tool_calls.is_empty() {
                final_reply = msg["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if final_reply.is_empty() {
                    if let Some(rc) = msg["reasoning_content"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        final_reply = rc.chars().take(600).collect();
                    }
                }
                break;
            }

            // Append assistant message with tool_calls
            messages.push(msg.clone());

            // Execute each tool call safely
            for tc in tool_calls {
                let call_id = tc["id"].as_str().unwrap_or("call_0").to_string();
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let args: Value = match &tc["function"]["arguments"] {
                    Value::String(s) => serde_json::from_str(s).unwrap_or_else(|_| json!({})),
                    Value::Object(_) => tc["function"]["arguments"].clone(),
                    _ => json!({}),
                };

                info!(tool = %name, "agent executing tool");
                let t0 = Instant::now();
                if name != "harness_think" {
                    let arg_preview: String = args.to_string().chars().take(2400).collect();
                    self.emit_work(
                        "tool_start",
                        format!("Running {}", name),
                        arg_preview,
                        Some(name.clone()),
                        None,
                        None,
                    )
                    .await;
                }
                let (ok, output) = match self.execute_tool(&name, &args).await {
                    Ok(out) => (true, out),
                    Err(e) => (false, format!("Error: {}", e)),
                };
                let dur_ms = t0.elapsed().as_millis() as u64;

                let preview: String = output.chars().take(280).collect();
                let stream_detail: String = output.chars().take(2400).collect();
                if name != "harness_think" {
                    self.emit_work(
                        "tool_result",
                        format!("{} {}", name, if ok { "succeeded" } else { "failed" }),
                        stream_detail,
                        Some(name.clone()),
                        Some(ok),
                        Some(dur_ms),
                    )
                    .await;
                }
                traces.push(ToolTrace {
                    tool: name.clone(),
                    args,
                    ok,
                    output_preview: preview,
                });

                let bounded: String = output.chars().take(6000).collect();
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": bounded
                }));
            }
        }

        if final_reply.is_empty() {
            final_reply = "Done. I ran the requested steps on your node.".to_string();
        }

        if include_history {
            let mut hist = self.history.lock().await;
            hist.push(json!({ "role": "user", "content": user_prompt }));
            hist.push(json!({ "role": "assistant", "content": final_reply }));
            while hist.len() > 14 {
                hist.remove(0);
            }
        }

        let run = AgentRun {
            run_id: format!("run_{}", &Uuid::new_v4().simple().to_string()[..10]),
            timestamp: Utc::now().to_rfc3339(),
            prompt: user_prompt.to_string(),
            reply: final_reply,
            tools_used: traces,
            model: effective_model.to_string(),
        };
        self.append_run(&run);
        self.emit_work(
            "reply",
            format!("Final Reply ({})", effective_model),
            run.reply.chars().take(600).collect::<String>(),
            None,
            Some(true),
            None,
        )
        .await;
        Ok(run)
    }

    fn append_run(&self, run: &AgentRun) {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.runs_path)
        {
            if let Ok(line) = serde_json::to_string(run) {
                let _ = writeln!(f, "{}", line);
            }
        }
    }

    pub async fn list_runs(&self) -> Vec<AgentRun> {
        let mut out = Vec::new();
        if let Ok(content) = tokio::fs::read_to_string(&self.runs_path).await {
            for line in content.lines() {
                if let Ok(r) = serde_json::from_str::<AgentRun>(line) {
                    out.push(r);
                }
            }
        }
        out
    }

    pub async fn list_memories(&self) -> Vec<MemoryFact> {
        let _guard = self.memory_lock.lock().await;
        self.read_memories_unlocked().await
    }

    async fn read_memories_unlocked(&self) -> Vec<MemoryFact> {
        if let Ok(raw) = tokio::fs::read_to_string(&self.memory_path).await {
            if let Ok(list) = serde_json::from_str::<Vec<MemoryFact>>(&raw) {
                return list;
            }
        }
        Vec::new()
    }

    pub async fn upsert_memory(&self, key: &str, value: &str, tags: Vec<String>) -> Result<MemoryFact> {
        let clean_key = key.trim().to_string();
        if clean_key.is_empty() {
            return Err(anyhow!("memory key cannot be empty"));
        }
        let _guard = self.memory_lock.lock().await;
        let mut list = self.read_memories_unlocked().await;
        let fact = MemoryFact {
            key: clean_key.clone(),
            value: value.trim().to_string(),
            tags,
            updated_at: Utc::now().to_rfc3339(),
        };
        if let Some(existing) = list.iter_mut().find(|m| m.key.eq_ignore_ascii_case(&clean_key)) {
            *existing = fact.clone();
        } else {
            list.push(fact.clone());
        }
        if let Some(parent) = self.memory_path.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        let serialized = serde_json::to_string_pretty(&list)?;
        tokio::fs::write(&self.memory_path, serialized).await?;
        Ok(fact)
    }

    pub async fn delete_memory(&self, key: &str) -> Result<bool> {
        let _guard = self.memory_lock.lock().await;
        let mut list = self.read_memories_unlocked().await;
        let before = list.len();
        list.retain(|m| !m.key.eq_ignore_ascii_case(key.trim()));
        let removed = list.len() < before;
        if removed {
            let serialized = serde_json::to_string_pretty(&list)?;
            tokio::fs::write(&self.memory_path, serialized).await?;
        }
        Ok(removed)
    }

    /// Resolve a user-supplied path safely inside `workspace_root` (prevents escaping ~/dev).
    fn resolve_safe_path(&self, raw: &str) -> Result<PathBuf> {
        let trimmed = raw.trim();
        let candidate = if trimmed.is_empty() || trimmed == "." {
            self.workspace_root.clone()
        } else if Path::new(trimmed).is_absolute() {
            PathBuf::from(trimmed)
        } else {
            self.workspace_root.join(trimmed)
        };

        let root_canon = std::fs::canonicalize(&self.workspace_root)
            .unwrap_or_else(|_| self.workspace_root.clone());

        // For existing paths canonicalize directly; for new files canonicalize parent
        let resolved = if candidate.exists() {
            std::fs::canonicalize(&candidate)?
        } else if let Some(parent) = candidate.parent() {
            std::fs::create_dir_all(parent)?;
            let parent_canon = std::fs::canonicalize(parent)?;
            parent_canon.join(candidate.file_name().ok_or_else(|| anyhow!("invalid filename"))?)
        } else {
            return Err(anyhow!("invalid path"));
        };

        if !resolved.starts_with(&root_canon) {
            return Err(anyhow!(
                "path must stay inside workspace {}",
                root_canon.display()
            ));
        }

        // Block reading secret env files
        if let Some(fname) = resolved.file_name().and_then(|s| s.to_str()) {
            if fname == ".env" || fname.ends_with(".key") || fname == "env" || fname.starts_with(".env.") {
                return Err(anyhow!("access to secret/key files is blocked"));
            }
        }

        Ok(resolved)
    }

    async fn execute_tool(&self, name: &str, args: &Value) -> Result<String> {
        match name {
            "list_speakers" => {
                let vi = self
                    .voice_identity
                    .read()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| anyhow!("voiceprint identity engine not attached"))?;
                let (enrolled, guests) = vi.list_speakers();
                Ok(serde_json::to_string_pretty(&json!({
                    "enabled": vi.is_enabled(),
                    "enrolled": enrolled,
                    "session_guests": guests
                }))?)
            }
            "enroll_guest_speaker" => {
                let vi = self
                    .voice_identity
                    .read()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| anyhow!("voiceprint identity engine not attached"))?;
                let name = args["name"]
                    .as_str()
                    .ok_or_else(|| anyhow!("name is required"))?;
                let guest_id = args["guest_id"].as_str();
                let is_owner = args["is_owner"].as_bool().unwrap_or(false);
                let enrolled = vi.promote_guest(guest_id, name, is_owner)?;
                Ok(serde_json::to_string_pretty(&enrolled)?)
            }
            "rename_speaker" => {
                let vi = self
                    .voice_identity
                    .read()
                    .unwrap()
                    .clone()
                    .ok_or_else(|| anyhow!("voiceprint identity engine not attached"))?;
                let speaker_id = args["speaker_id"]
                    .as_str()
                    .ok_or_else(|| anyhow!("speaker_id is required"))?;
                let new_name = args["name"].as_str().map(|s| s.to_string());
                let is_owner = args["is_owner"].as_bool();
                let preferred_voice = args["preferred_voice"].as_str().map(|s| s.to_string());
                let updated = vi.update_speaker(speaker_id, new_name, is_owner, preferred_voice)?;
                Ok(serde_json::to_string_pretty(&updated)?)
            }
            "save_checkpoint" => {
                let title = args["title"].as_str().map(|s| s.to_string());
                let summary = args["summary"].as_str().map(|s| s.to_string());
                let cwd = args["cwd"].as_str().map(|s| s.to_string());
                let tags: Vec<String> = args["tags"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                    .unwrap_or_default();
                let cp = self.continuity.save_checkpoint(title, summary, cwd, tags).await?;
                self.emit_work(
                    "thought",
                    format!("Checkpoint Saved: {}", cp.title),
                    cp.summary.clone(),
                    Some("save_checkpoint".to_string()),
                    Some(true),
                    None,
                )
                .await;
                Ok(serde_json::to_string_pretty(&cp)?)
            }
            "get_return_brief" => {
                let entries_count = self.store.list_entries().await.map(|v| v.len()).unwrap_or(0);
                let brief = self.continuity.build_return_brief(entries_count).await;
                Ok(serde_json::to_string_pretty(&brief)?)
            }
            "harness_think" => {
                let thought = args["thought"]
                    .as_str()
                    .or_else(|| args["reasoning"].as_str())
                    .unwrap_or("")
                    .trim();
                let step = args["step"].as_str().unwrap_or("Chain of Thought").trim();
                let plan = args["plan"].as_str().unwrap_or("").trim();
                let mut detail = thought.to_string();
                if !plan.is_empty() {
                    if !detail.is_empty() {
                        detail.push_str("\nPlan: ");
                    }
                    detail.push_str(plan);
                }
                self.emit_work(
                    "thought",
                    step.to_string(),
                    detail.chars().take(1500).collect::<String>(),
                    Some("harness_think".to_string()),
                    Some(true),
                    None,
                )
                .await;
                Ok("Reasoning step streamed live to Harness tab.".to_string())
            }
            "harness_shell_run" => {
                let command = args["command"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing command"))?
                    .trim();
                if command.is_empty() {
                    return Err(anyhow!("empty command"));
                }
                let cwd = args["cwd"].as_str().map(|s| s.to_string());
                // Ensure an active PTY shell exists in the Harness tab so the user sees it live
                let sessions = self.shell.list_sessions().await;
                let target_id = if let Some(alive) = sessions.iter().find(|s| s.alive) {
                    alive.id.clone()
                } else {
                    let created = self
                        .shell
                        .create_session(Some("Agent Shell".to_string()), cwd.clone(), None)
                        .await?;
                    created.id
                };
                let full_cmd = if let Some(ref rel) = cwd {
                    let safe = self.resolve_safe_path(rel)?;
                    format!("cd {} && {}\n", safe.display(), command)
                } else {
                    format!("{}\n", command)
                };
                self.shell.send_input(&target_id, &full_cmd).await?;
                self.emit_work(
                    "shell_exec",
                    format!("$ {}", command),
                    format!("Dispatched live to Harness PTY ({})", target_id),
                    Some("harness_shell_run".to_string()),
                    Some(true),
                    None,
                )
                .await;
                // Also capture output cleanly via a bounded subshell so the model can reason over stdout
                let exec_dir = if let Some(ref rel) = cwd {
                    self.resolve_safe_path(rel)?
                } else {
                    self.workspace_root.clone()
                };
                let out = tokio::time::timeout(
                    std::time::Duration::from_secs(20),
                    ProcessSupervisor::global()
                        .command(
                            ProcessCategory::AgentShell,
                            format!(
                                "harness_shell_run: {}",
                                command.chars().take(60).collect::<String>()
                            ),
                            "/bin/zsh",
                        )
                        .args(["-lc", command])
                        .current_dir(&exec_dir)
                        .output(),
                )
                .await
                .map_err(|_| anyhow!("command timed out after 20s (still visible in Harness PTY)"))??;
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let combined = format!("{}{}", stdout, stderr).trim().to_string();
                Ok(if combined.is_empty() {
                    format!("Ran `{}` in Harness PTY ({}) with exit {}.", command, target_id, out.status.code().unwrap_or(0))
                } else {
                    combined.chars().take(5000).collect()
                })
            }
            "list_dir" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or("."))?;
                let mut entries = Vec::new();
                for item in std::fs::read_dir(&path)? {
                    let item = item?;
                    let fname = item.file_name().to_string_lossy().to_string();
                    if fname.starts_with('.') {
                        continue;
                    }
                    let is_dir = item.file_type().map(|t| t.is_dir()).unwrap_or(false);
                    entries.push(if is_dir { format!("{}/", fname) } else { fname });
                }
                entries.sort();
                entries.truncate(120);
                Ok(entries.join("\n"))
            }
            "read_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let content = tokio::fs::read_to_string(&path).await?;
                let start = args["start_line"].as_u64().unwrap_or(1).max(1) as usize;
                let end = args["end_line"].as_u64().unwrap_or(200) as usize;
                let slice: Vec<String> = content
                    .lines()
                    .enumerate()
                    .filter(|(i, _)| i + 1 >= start && i + 1 <= end)
                    .map(|(i, l)| format!("{}: {}", i + 1, l))
                    .collect();
                Ok(slice.join("\n"))
            }
            "write_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let content = args["content"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing content"))?;
                tokio::fs::write(&path, content).await?;
                Ok(format!("Wrote {} bytes to {}", content.len(), path.display()))
            }
            "edit_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let target = args["target"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing target"))?;
                let replacement = args["replacement"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing replacement"))?;
                let content = tokio::fs::read_to_string(&path).await?;
                if !content.contains(target) {
                    return Err(anyhow!("target text not found in {}", path.display()));
                }
                let updated = content.replacen(target, replacement, 1);
                tokio::fs::write(&path, updated).await?;
                Ok(format!("Updated {}", path.display()))
            }
            "multi_edit_file" => {
                let path = self.resolve_safe_path(args["path"].as_str().unwrap_or(""))?;
                let edits = args["edits"]
                    .as_array()
                    .ok_or_else(|| anyhow!("missing edits array"))?;
                if edits.is_empty() {
                    return Err(anyhow!("edits array cannot be empty"));
                }
                let original = tokio::fs::read_to_string(&path).await?;
                // Validate every target exists before mutating (atomic semantics like AGY edit_file)
                let mut missing = Vec::new();
                for (idx, e) in edits.iter().enumerate() {
                    let target = e["target"]
                        .as_str()
                        .ok_or_else(|| anyhow!("edit {} missing target", idx))?;
                    if !original.contains(target) {
                        missing.push(idx);
                    }
                }
                if !missing.is_empty() {
                    return Err(anyhow!(
                        "targets not found in {} at edit indices {:?}",
                        path.display(),
                        missing
                    ));
                }
                let mut updated = original;
                for e in edits {
                    let target = e["target"].as_str().unwrap_or("");
                    let replacement = e["replacement"].as_str().unwrap_or("");
                    updated = updated.replacen(target, replacement, 1);
                }
                tokio::fs::write(&path, updated).await?;
                Ok(format!("Applied {} atomic edits to {}", edits.len(), path.display()))
            }
            "find_files" => {
                let dir = self.resolve_safe_path(args["path"].as_str().unwrap_or("."))?;
                let pattern = args["pattern"].as_str().unwrap_or("").trim().to_lowercase();
                let max_results = args["max_results"].as_u64().unwrap_or(60).min(200) as usize;
                let mut found = Vec::new();
                Self::walk_find_files(&dir, &dir, &pattern, max_results, &mut found);
                if found.is_empty() {
                    Ok("No matching files found.".to_string())
                } else {
                    Ok(found.join("\n"))
                }
            }
            "search_code" => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing query"))?;
                let dir = self.resolve_safe_path(args["path"].as_str().unwrap_or("."))?;
                let glob = args["glob"].as_str().map(str::trim).filter(|s| !s.is_empty());
                let case_insensitive = args["case_insensitive"].as_bool().unwrap_or(false);

                // Prefer ripgrep (rg) for AGY-speed code search; fall back to grep
                let mut rg_cmd = ProcessSupervisor::global()
                    .command(
                        ProcessCategory::Search,
                        format!("rg: {}", query.chars().take(60).collect::<String>()),
                        &self.rg_bin,
                    )
                    .args([
                        "--line-number",
                        "--no-heading",
                        "--color=never",
                        "--max-count=5",
                        "--glob=!.git/**",
                        "--glob=!node_modules/**",
                        "--glob=!target/**",
                        "--glob=!.env*",
                    ]);
                if case_insensitive {
                    rg_cmd = rg_cmd.arg("-i");
                }
                if let Some(g) = glob {
                    rg_cmd = rg_cmd.args(["--glob", g]);
                }
                rg_cmd = rg_cmd.arg(query).arg(&dir);

                let out = match rg_cmd.output().await {
                    Ok(o) => o,
                    Err(_) => {
                        let mut g_cmd = ProcessSupervisor::global()
                            .command(
                                ProcessCategory::Search,
                                format!("grep: {}", query.chars().take(60).collect::<String>()),
                                "grep",
                            )
                            .args([
                                "-rnI",
                                "--exclude-dir=.git",
                                "--exclude-dir=node_modules",
                                "--exclude-dir=target",
                                "--exclude=.env*",
                                "-m",
                                "5",
                            ]);
                        if case_insensitive {
                            g_cmd = g_cmd.arg("-i");
                        }
                        g_cmd = g_cmd.arg(query).arg(dir.to_str().unwrap());
                        g_cmd.output().await?
                    }
                };
                let text = String::from_utf8_lossy(&out.stdout);
                let lines: Vec<&str> = text.lines().take(50).collect();
                if lines.is_empty() {
                    Ok("No matches found.".to_string())
                } else {
                    Ok(lines.join("\n"))
                }
            }
            "git_status_diff" => {
                let cwd = self.resolve_safe_path(args["path"].as_str().unwrap_or("."))?;
                let include_diff = args["include_diff"].as_bool().unwrap_or(false);
                let status_out = ProcessSupervisor::global()
                    .command(ProcessCategory::Git, "git status -sb", "git")
                    .args(["status", "-sb"])
                    .current_dir(&cwd)
                    .output()
                    .await?;
                let log_out = ProcessSupervisor::global()
                    .command(ProcessCategory::Git, "git log -n 6 --oneline", "git")
                    .args(["log", "-n", "6", "--oneline"])
                    .current_dir(&cwd)
                    .output()
                    .await?;
                let mut report = format!(
                    "STATUS:\n{}\nRECENT COMMITS:\n{}",
                    String::from_utf8_lossy(&status_out.stdout).trim(),
                    String::from_utf8_lossy(&log_out.stdout).trim()
                );
                if include_diff {
                    let diff_out = ProcessSupervisor::global()
                        .command(ProcessCategory::Git, "git diff --stat", "git")
                        .args(["diff", "--stat"])
                        .current_dir(&cwd)
                        .output()
                        .await?;
                    report.push_str("\nDIFF STAT:\n");
                    report.push_str(String::from_utf8_lossy(&diff_out.stdout).trim());
                }
                Ok(report)
            }
            "run_command" => {
                let cmd = args["command"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing command"))?;
                let lower = cmd.to_lowercase();
                // Safety guardrails against destructive or secret-exfiltrating shell commands
                let blocked = [
                    "rm -rf /",
                    "rm -rf ~",
                    "sudo ",
                    "mkfs",
                    "dd if=",
                    ".env",
                    "identity.key",
                    "printenv",
                    "env ",
                ];
                if blocked.iter().any(|b| lower.contains(b)) {
                    warn!(cmd = %cmd, "blocked unsafe agent command");
                    return Err(anyhow!("command blocked by safety guardrails"));
                }

                let cwd = self.resolve_safe_path(args["cwd"].as_str().unwrap_or("."))?;
                let task_id = format!("bg_{}", &Uuid::new_v4().simple().to_string()[..8]);
                let log_path = env::temp_dir().join(format!("fieldlog_{}.log", task_id));
                let log_file = std::fs::File::create(&log_path)?;
                let log_err = log_file.try_clone()?;

                let filtered_env: Vec<(std::ffi::OsString, std::ffi::OsString)> =
                    std::env::vars_os()
                        .filter(|(k, _)| {
                            k != "OPENAI_API_KEY"
                                && k != "OPENROUTER_API_KEY"
                                && k != "NANOGPT_API_KEY"
                                && k != "XAI_API_KEY"
                                && k != "DEEPSEEK_API_KEY"
                        })
                        .collect();
                let (supervisor_id, mut child) = ProcessSupervisor::global()
                    .command(
                        ProcessCategory::AgentShell,
                        format!("run_command: {}", cmd.chars().take(60).collect::<String>()),
                        "/bin/zsh",
                    )
                    .args(["-c", cmd])
                    .current_dir(&cwd)
                    .env_clear()
                    .envs(filtered_env)
                    .stdout(Stdio::from(log_file))
                    .stderr(Stdio::from(log_err))
                    .spawn()
                    .context("failed spawning command")?;

                // Keep voice responsive: wait up to 8s; if still running, promote to bg_tasks instead of blocking voice
                match tokio::time::timeout(std::time::Duration::from_secs(8), child.wait()).await {
                    Ok(Ok(status)) => {
                        let raw = std::fs::read_to_string(&log_path).unwrap_or_default();
                        let _ = std::fs::remove_file(&log_path);
                        let combined = format!(
                            "exit_code={}\noutput:\n{}",
                            status.code().unwrap_or(-1),
                            raw.chars().take(4200).collect::<String>()
                        );
                        Ok(combined)
                    }
                    Ok(Err(e)) => {
                        let _ = std::fs::remove_file(&log_path);
                        Err(anyhow!("command failed: {}", e))
                    }
                    Err(_) => {
                        let pid = child.id().unwrap_or(0);
                        let entry = BgTaskEntry {
                            task_id: task_id.clone(),
                            supervisor_id,
                            command: cmd.to_string(),
                            cwd: cwd.display().to_string(),
                            pid,
                            log_path: log_path.clone(),
                            started_at: Utc::now().to_rfc3339(),
                            child,
                        };
                        self.bg_tasks.lock().await.insert(task_id.clone(), entry);
                        Ok(json!({
                            "status": "running_in_background",
                            "task_id": task_id,
                            "pid": pid,
                            "log_path": log_path.display().to_string(),
                            "note": "Command exceeded 8s so it was promoted to a background task to keep voice unblocked. Tell the user it is running in the background and use background_task(action='logs', task_id=...) to check progress."
                        })
                        .to_string())
                    }
                }
            }
            "list_field_logs" => {
                let limit = args["limit"].as_u64().unwrap_or(15).min(50) as usize;
                let entries = self.store.list_entries().await?;
                let summary: Vec<Value> = entries
                    .into_iter()
                    .take(limit)
                    .map(|e| {
                        json!({
                            "entry_id": e.entry_id,
                            "created_at": e.created_at,
                            "duration_s": e.total_duration_ms / 1000,
                            "transcript_status": e.transcript_status,
                            "transcript_preview": e.transcript.as_deref().unwrap_or("").chars().take(240).collect::<String>()
                        })
                    })
                    .collect();
                Ok(serde_json::to_string_pretty(&summary)?)
            }
            "search_field_logs" => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing query"))?
                    .to_lowercase();
                let mut hits: Vec<Value> = Vec::new();
                if let Ok(entries) = self.store.list_entries().await {
                    for e in entries {
                        let tx = e.transcript.unwrap_or_default();
                        if tx.to_lowercase().contains(&query) || e.entry_id.to_lowercase().contains(&query) {
                            hits.push(json!({
                                "source": "video_log",
                                "entry_id": e.entry_id,
                                "created_at": e.created_at,
                                "duration_s": e.total_duration_ms / 1000,
                                "transcript": tx.chars().take(600).collect::<String>()
                            }));
                        }
                    }
                }
                if let Ok(raw) = tokio::fs::read_to_string(&self.transcripts_path).await {
                    for line in raw.lines().rev() {
                        if line.to_lowercase().contains(&query) {
                            if let Ok(v) = serde_json::from_str::<Value>(line) {
                                hits.push(json!({
                                    "source": "voice_turn",
                                    "timestamp": v["timestamp"],
                                    "user": v["user"],
                                    "assistant": v["assistant"]
                                }));
                            }
                        }
                        if hits.len() >= 15 {
                            break;
                        }
                    }
                }
                if hits.is_empty() {
                    Ok(format!("No field logs or voice transcripts matched '{}'.", query))
                } else {
                    Ok(serde_json::to_string_pretty(&hits)?)
                }
            }
            "get_field_log" => {
                let id = args["entry_id"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing entry_id"))?;
                let entry = self
                    .store
                    .get_entry(id)
                    .await
                    .with_context(|| format!("field log '{}' not found", id))?;
                Ok(serde_json::to_string_pretty(&json!({
                    "entry_id": entry.entry_id,
                    "created_at": entry.created_at,
                    "duration_s": entry.total_duration_ms / 1000,
                    "transcript_status": entry.transcript_status,
                    "transcript": entry.transcript
                }))?)
            }
            "save_note" => {
                let title = args["title"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing title"))?;
                let body = args["content"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing content"))?;
                let tags: Vec<String> = args["tags"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                let slug: String = title
                    .to_lowercase()
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                    .collect::<String>()
                    .trim_matches('-')
                    .chars()
                    .take(48)
                    .collect();
                let date_prefix = Utc::now().format("%Y-%m-%d_%H%M");
                let filename = format!("{}_{}.md", date_prefix, if slug.is_empty() { "note" } else { &slug });

                let use_vault = args["vault"].as_bool().unwrap_or(false);
                let target_dir = if use_vault {
                    let vault_notes = self.workspace_root.join("ai-obsidian-vault/my notes");
                    if vault_notes.exists() {
                        vault_notes
                    } else {
                        self.data_dir.join("notes")
                    }
                } else {
                    self.data_dir.join("notes")
                };
                tokio::fs::create_dir_all(&target_dir).await?;
                let full_path = target_dir.join(&filename);
                let tag_line = if tags.is_empty() {
                    String::new()
                } else {
                    format!("tags: [{}]\n", tags.join(", "))
                };
                let md = format!(
                    "---\ntitle: \"{}\"\ncreated: {}\n{}---\n\n# {}\n\n{}\n",
                    title.replace('"', "'"),
                    Utc::now().to_rfc3339(),
                    tag_line,
                    title,
                    body
                );
                tokio::fs::write(&full_path, md).await?;
                Ok(format!("Saved note '{}' to {}", title, full_path.display()))
            }
            "memory_remember" => {
                let key = args["key"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing key"))?;
                let value = args["value"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing value"))?;
                let tags: Vec<String> = args["tags"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                let fact = self.upsert_memory(key, value, tags).await?;
                Ok(format!("Remembered '{}' = '{}'", fact.key, fact.value))
            }
            "memory_recall" => {
                let query = args["query"].as_str().unwrap_or("").trim().to_lowercase();
                let all = self.list_memories().await;
                let filtered: Vec<MemoryFact> = if query.is_empty() {
                    all
                } else {
                    all.into_iter()
                        .filter(|m| {
                            m.key.to_lowercase().contains(&query)
                                || m.value.to_lowercase().contains(&query)
                                || m.tags.iter().any(|t| t.to_lowercase().contains(&query))
                        })
                        .collect()
                };
                if filtered.is_empty() {
                    Ok("No matching memories found.".to_string())
                } else {
                    Ok(serde_json::to_string_pretty(&filtered)?)
                }
            }
            "delegate_coding_task" => {
                let task = args["task"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing task"))?;
                let run = Box::pin(self.run_turn_deep(task)).await?;
                Ok(format!(
                    "Deep agent ({}, {} tools) finished:\n{}",
                    run.model,
                    run.tools_used.len(),
                    run.reply
                ))
            }
            "web_search" => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing query"))?;
                let domain = args["domain"].as_str().map(str::trim).filter(|s| !s.is_empty());
                let provider = args["provider"].as_str().map(str::trim).filter(|s| !s.is_empty());
                self.run_web_search(query, domain, provider).await
            }
            "deep_web_research" => {
                let topic = args["topic"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing topic"))?;
                let focus_domains: Vec<String> = args["focus_domains"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                self.run_deep_web_research(topic, &focus_domains).await
            }
            "deepseek_reason" => {
                let prompt = args["prompt"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing prompt"))?;
                let model = args["model"].as_str().map(str::trim).filter(|s| !s.is_empty());
                self.run_deepseek_reason(prompt, model).await
            }
            "delegate_to_agy" => {
                let prompt = args["prompt"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing prompt"))?;
                let cwd = self.resolve_safe_path(args["cwd"].as_str().unwrap_or("."))?;
                let mode = args["mode"].as_str().unwrap_or("plan");
                let safe_mode = match mode {
                    "accept-edits" | "auto" | "plan" => mode,
                    _ => "plan",
                };
                // Never block voice: spawn AGY as a tracked background task and return immediately
                let task_id = format!("agy_{}", &Uuid::new_v4().simple().to_string()[..8]);
                let log_path = env::temp_dir().join(format!("fieldlog_{}.log", task_id));
                let log_file = std::fs::File::create(&log_path)?;
                let log_err = log_file.try_clone()?;

                let (supervisor_id, child) = ProcessSupervisor::global()
                    .command(
                        ProcessCategory::Agy,
                        format!(
                            "delegate_to_agy ({}): {}",
                            safe_mode,
                            prompt.chars().take(50).collect::<String>()
                        ),
                        &self.agy_bin,
                    )
                    .args([
                        "-p",
                        prompt,
                        "--output-format",
                        "text",
                        "--print-timeout",
                        "120",
                        "--mode",
                        safe_mode,
                    ])
                    .current_dir(&cwd)
                    .stdout(Stdio::from(log_file))
                    .stderr(Stdio::from(log_err))
                    .spawn()
                    .context("failed spawning background agy task")?;
                let pid = child.id().unwrap_or(0);
                let entry = BgTaskEntry {
                    task_id: task_id.clone(),
                    supervisor_id,
                    command: format!("agy ({}) {}", safe_mode, prompt.chars().take(120).collect::<String>()),
                    cwd: cwd.display().to_string(),
                    pid,
                    log_path: log_path.clone(),
                    started_at: Utc::now().to_rfc3339(),
                    child,
                };
                self.bg_tasks.lock().await.insert(task_id.clone(), entry);
                let baseline = agy_watchdog::verify_file_changes(&cwd.display().to_string());
                Ok(json!({
                    "status": "started_in_background",
                    "task_id": task_id,
                    "pid": pid,
                    "mode": safe_mode,
                    "cwd": cwd.display().to_string(),
                    "baseline_files": baseline.to_json_field(),
                    "log_path": log_path.display().to_string(),
                    "note": "Antigravity (agy) was launched in the background so voice stays instant and unblocked. Briefly confirm to the user that it has started, and use background_task(action='logs', task_id=...) later to inspect its output."
                })
                .to_string())
            }
            "github_tool" => {
                self.run_github_tool(args).await
            }
            "context_palace_query" => {
                let query = args["query"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing query"))?;
                let mode = args["mode"].as_str().unwrap_or("hybrid");
                let top_k = args["top_k"].as_u64().unwrap_or(6).min(20).to_string();
                let out = ProcessSupervisor::global()
                    .command(
                        ProcessCategory::ContextPalace,
                        format!(
                            "context-palace search: {}",
                            query.chars().take(50).collect::<String>()
                        ),
                        &self.context_palace_bin,
                    )
                    .args(["search", "--mode", mode, "--top-k", &top_k, "--json", query])
                    .output()
                    .await
                    .context("failed executing context-palace CLI")?;
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                if out.status.success() {
                    Ok(if stdout.is_empty() { "No Context Palace matches.".to_string() } else { stdout })
                } else {
                    Err(anyhow!("context-palace search failed: {}", stderr))
                }
            }
            "context_palace_upsert" => {
                let name = args["name"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing name"))?;
                let value = args["value"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing value"))?;
                let category = args["category"].as_str().unwrap_or("fact");
                let pinned = args["pinned"].as_bool().unwrap_or(false);
                let mut cmd = ProcessSupervisor::global()
                    .command(
                        ProcessCategory::ContextPalace,
                        format!("context-palace create: {}", name),
                        &self.context_palace_bin,
                    )
                    .args([
                        "crud",
                        "create",
                        "--name",
                        name,
                        "--category",
                        category,
                        "--value",
                        value,
                        "--agent-id",
                        "fieldlog-node",
                    ]);
                if pinned {
                    cmd = cmd.arg("--pinned");
                }
                let out = cmd.output().await.context("failed executing context-palace crud")?;
                if out.status.success() {
                    Ok(format!("Upserted '{}' into Context Palace.", name))
                } else {
                    // Fallback to update if concept already exists
                    let upd = ProcessSupervisor::global()
                        .command(
                            ProcessCategory::ContextPalace,
                            format!("context-palace update: {}", name),
                            &self.context_palace_bin,
                        )
                        .args([
                            "crud",
                            "update",
                            "--name",
                            name,
                            "--value",
                            value,
                            "--agent-id",
                            "fieldlog-node",
                        ]);
                    let out2 = upd.output().await?;
                    if out2.status.success() {
                        Ok(format!("Updated '{}' in Context Palace.", name))
                    } else {
                        Err(anyhow!(
                            "context-palace upsert failed: {}",
                            String::from_utf8_lossy(&out2.stderr)
                        ))
                    }
                }
            }
            "list_agy_skills" => {
                self.run_list_agy_skills(args).await
            }
            "list_mcp_servers" => {
                self.run_list_mcp_servers(args).await
            }
            "background_task" => {
                self.run_background_task(args).await
            }
            "fetch_url" => {
                let url = args["url"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing url"))?;
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    return Err(anyhow!("only http/https URLs are allowed"));
                }
                let resp = self
                    .http
                    .get(url)
                    .header("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) FieldLog/0.2")
                    .send()
                    .await
                    .context("failed fetching URL")?;
                let html = resp.text().await?;
                let clean = Self::strip_html_to_text(&html);
                Ok(clean.chars().take(4500).collect())
            }
            "control_fieldlog" => {
                let action = args["action"].as_str().unwrap_or("unknown");
                if action == "switch_model" {
                    let provider_raw = args["provider"].as_str().map(str::trim).filter(|s| !s.is_empty());
                    let model_raw = args["model"].as_str().map(str::trim).filter(|s| !s.is_empty());
                    let inferred_provider = provider_raw.map(|p| p.to_ascii_lowercase()).or_else(|| {
                        model_raw.map(|m| {
                            let ml = m.to_ascii_lowercase();
                            if ml.contains('/') || ml.contains("claude") || ml.contains("gemini") || ml.contains("deepseek") || ml.contains("llama") {
                                "openrouter".to_string()
                            } else if ml.starts_with("gpt-") || ml.starts_with("o1") || ml.starts_with("o3") || ml.starts_with("o4") {
                                "openai".to_string()
                            } else {
                                "ollama".to_string()
                            }
                        })
                    });
                    let normalized_model = model_raw.map(|m| {
                        let ml = m.to_ascii_lowercase();
                        match ml.as_str() {
                            "claude" | "claude-sonnet" | "sonnet" => "anthropic/claude-sonnet-4".to_string(),
                            "deepseek" | "deepseek-v3" => "deepseek/deepseek-chat-v3-0324".to_string(),
                            "llama" | "llama-free" => "meta-llama/llama-3.3-70b-instruct:free".to_string(),
                            _ => m.to_string(),
                        }
                    });
                    let target_prov = inferred_provider.as_deref().unwrap_or("");
                    let openai_model = if target_prov == "openai" { normalized_model.clone() } else { None };
                    let openrouter_model = if target_prov == "openrouter" { normalized_model.clone() } else { None };
                    let nanogpt_model = if target_prov == "nanogpt" { normalized_model.clone() } else { None };
                    let xai_model = if target_prov == "xai" { normalized_model.clone() } else { None };
                    let ollama_model = if target_prov == "ollama" { normalized_model.clone() } else { None };
                    let status = self.update_llm_config(
                        inferred_provider,
                        openai_model,
                        openrouter_model,
                        nanogpt_model,
                        xai_model,
                        ollama_model,
                        None,
                        None,
                        None,
                        None,
                    )?;
                    Ok(format!(
                        "Switched AI brain to {} ({}). It will take effect on the next turn.",
                        status.active_provider, status.active_model
                    ))
                } else {
                    // Handled client-side in Realtime WebRTC DataChannel; fallback ack for server-side turns
                    Ok(format!("Requested UI action '{}'.", action))
                }
            }
            "plugin_open_panel" => {
                let plugin_name = args["name"].as_str().unwrap_or("").trim();
                if plugin_name.is_empty() {
                    return Err(anyhow!("missing plugin name"));
                }
                match self.plugins.get_ui_html(plugin_name).await {
                    Ok(_) => {
                        let surface_url = format!("/plugins?open={}", plugin_name);
                        let deprecated_ui_url = format!("/plugins/{}/ui", plugin_name);
                        self.emit_work(
                            "plugin_panel",
                            format!("open:{}", plugin_name),
                            surface_url.clone(),
                            Some("plugin_open_panel".to_string()),
                            Some(true),
                            None,
                        )
                        .await;
                        Ok(json!({
                            "action": "open_panel",
                            "name": plugin_name,
                            "surface": "plugins",
                            "surface_url": surface_url,
                            "url": surface_url,
                            "deprecated_ui_url": deprecated_ui_url,
                        })
                        .to_string())
                    }
                    Err(PluginUiError::InvalidName(msg)) => Err(anyhow!("{}", msg)),
                    Err(PluginUiError::NotFound(n)) => {
                        Err(anyhow!("plugin '{}' is not installed", n))
                    }
                    Err(PluginUiError::Disabled(n)) => {
                        Err(anyhow!("plugin '{}' is disabled and not loaded", n))
                    }
                    Err(PluginUiError::NoUi(n)) => {
                        Err(anyhow!("plugin '{}' does not provide a UI page", n))
                    }
                }
            }
            "plugin_close_panel" => {
                let plugin_name = args["name"]
                    .as_str()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty());
                self.emit_work(
                    "plugin_panel",
                    "close".to_string(),
                    plugin_name.unwrap_or("").to_string(),
                    Some("plugin_close_panel".to_string()),
                    Some(true),
                    None,
                )
                .await;
                Ok(json!({
                    "action": "close_panel",
                    "name": plugin_name,
                })
                .to_string())
            }
            _ => {
                let plugin_entry = {
                    let guard = self.plugin_tools.read().unwrap();
                    guard.iter().find(|t| t.tool_name == name).map(|t| {
                        (
                            t.plugin_name.clone(),
                            t.required_permissions.clone(),
                            Arc::clone(&t.handler),
                        )
                    })
                };
                if let Some((plugin_name, required_permissions, handler)) = plugin_entry {
                    match self
                        .permission_gate
                        .invoke_tool(&plugin_name, name, &required_permissions, || {
                            let args = args.clone();
                            async move { handler(args).await }
                        })
                        .await
                    {
                        Ok(out) => Ok(out),
                        Err(PluginAccessError::Denied(denied)) => Err(anyhow::Error::new(denied)),
                        Err(PluginAccessError::Execution(e)) => Err(e),
                    }
                } else {
                    Err(anyhow!("unknown tool: {}", name))
                }
            }
        }
    }

    async fn run_web_search(
        &self,
        query: &str,
        domain: Option<&str>,
        provider: Option<&str>,
    ) -> Result<String> {
        let effective_query = match domain {
            Some(d) => format!("site:{} {}", d, query),
            None => query.to_string(),
        };

        // 1. DeepSeek native server-side web search (deepseek_web_search) when configured or requested
        let openai_key = self.openai_key_if_cloud();
        let active_provider = self.active_provider();
        let prefer_deepseek = provider.map(|p| p.eq_ignore_ascii_case("deepseek")).unwrap_or(false)
            || (self.deepseek_key.is_some()
                && (active_provider.eq_ignore_ascii_case("deepseek") || openai_key.is_none()));
        if prefer_deepseek {
            if let Ok(res) = self.run_deepseek_web_search(&effective_query, false).await {
                if !res.trim().is_empty() {
                    return Ok(res);
                }
            }
        }

        // 2. OpenAI native web_search_preview via Responses API (fast, accurate, no CAPTCHAs)
        if let Some(key) = openai_key.as_deref() {
            let payload = json!({
                "model": "gpt-4o-mini",
                "tools": [{ "type": "web_search_preview" }],
                "input": format!("Search the web and concisely summarize factual results with source URLs for: {}", effective_query)
            });
            if let Ok(resp) = self
                .http
                .post("https://api.openai.com/v1/responses")
                .bearer_auth(key)
                .json(&payload)
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<Value>().await {
                        let mut texts = Vec::new();
                        if let Some(outputs) = body["output"].as_array() {
                            for item in outputs {
                                if let Some(contents) = item["content"].as_array() {
                                    for c in contents {
                                        if let Some(t) = c["text"].as_str() {
                                            if !t.trim().is_empty() {
                                                texts.push(t.trim().to_string());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !texts.is_empty() {
                            return Ok(texts.join("\n"));
                        }
                    }
                }
            }
        }

        // 3. Fallback: DeepSeek web search if key exists and OpenAI failed
        if !prefer_deepseek && self.deepseek_key.is_some() {
            if let Ok(res) = self.run_deepseek_web_search(&effective_query, false).await {
                if !res.trim().is_empty() {
                    return Ok(res);
                }
            }
        }

        // 4. Fallback: Local AGY Google-grounded search_web (works even when OpenAI/DeepSeek quotas are exhausted)
        if self.agy_available() {
            let agy_prompt = format!(
                "Use your search_web tool to search for '{}' and return a concise, factual summary with source URLs. Do not ask follow-up questions.",
                effective_query
            );
            let fut = ProcessSupervisor::global()
                .command(
                    ProcessCategory::Agy,
                    format!(
                        "agy web search: {}",
                        effective_query.chars().take(50).collect::<String>()
                    ),
                    &self.agy_bin,
                )
                .args([
                    "-p",
                    &agy_prompt,
                    "--output-format",
                    "text",
                    "--print-timeout",
                    "40s",
                    "--mode",
                    "plan",
                ])
                .current_dir(&self.workspace_root)
                .output();
            if let Ok(Ok(out)) = tokio::time::timeout(std::time::Duration::from_secs(42), fut).await {
                if out.status.success() {
                    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !stdout.is_empty() {
                        return Ok(stdout.chars().take(5000).collect());
                    }
                }
            }
        }

        // 5. Fallback: DuckDuckGo HTML + Wikipedia OpenSearch
        let encoded = Self::url_encode(&effective_query);
        let ddg_url = format!("https://html.duckduckgo.com/html/?q={}", encoded);
        let resp = self
            .http
            .get(&ddg_url)
            .header(
                "User-Agent",
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
            )
            .send()
            .await;

        if let Ok(r) = resp {
            if r.status().is_success() {
                let html = r.text().await.unwrap_or_default();
                let results = Self::parse_ddg_html(&html);
                if !results.is_empty() {
                    return Ok(results.join("\n\n"));
                }
            }
        }

        let wiki_url = format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit=5&namespace=0&format=json",
            Self::url_encode(query)
        );
        if let Ok(r) = self
            .http
            .get(&wiki_url)
            .header("User-Agent", "FieldLog/0.2")
            .send()
            .await
        {
            if let Ok(v) = r.json::<Value>().await {
                let titles = v[1].as_array().cloned().unwrap_or_default();
                let descs = v[2].as_array().cloned().unwrap_or_default();
                let urls = v[3].as_array().cloned().unwrap_or_default();
                let mut out = Vec::new();
                for i in 0..titles.len() {
                    let t = titles[i].as_str().unwrap_or("");
                    let d = descs.get(i).and_then(|x| x.as_str()).unwrap_or("");
                    let u = urls.get(i).and_then(|x| x.as_str()).unwrap_or("");
                    out.push(format!("{}\n{}\n{}", t, d, u));
                }
                if !out.is_empty() {
                    return Ok(out.join("\n\n"));
                }
            }
        }

        Ok("No web search results found.".to_string())
    }

    async fn run_deepseek_web_search(&self, query: &str, deep_thinking: bool) -> Result<String> {
        let key = self
            .deepseek_key
            .as_deref()
            .ok_or_else(|| anyhow!("DEEPSEEK_API_KEY not configured"))?;
        let url = format!(
            "{}/v1/chat/completions",
            self.deepseek_base_url.trim_end_matches('/')
        );
        let mut payload = json!({
            "model": if deep_thinking { &self.deepseek_reasoner_model } else { &self.deepseek_model },
            "tools": [
                { "type": "deepseek_web_search", "name": "deepseek_web_search" },
                { "type": "deepseek_read_url", "name": "deepseek_read_url" }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": format!("Search the live web and return concise, verified facts with source URLs for: {}", query)
                }
            ]
        });
        if deep_thinking {
            payload["thinking"] = json!({ "type": "enabled" });
        }
        let resp = self
            .http
            .post(&url)
            .bearer_auth(key)
            .json(&payload)
            .send()
            .await
            .context("failed connecting to DeepSeek Web Search API")?;
        if !resp.status().is_success() {
            return Err(anyhow!("DeepSeek web search HTTP {}", resp.status()));
        }
        let body: Value = resp.json().await?;
        let text = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string();
        if text.is_empty() {
            Err(anyhow!("DeepSeek web search returned empty content"))
        } else {
            Ok(text)
        }
    }

    async fn run_deep_web_research(&self, topic: &str, focus_domains: &[String]) -> Result<String> {
        let domain_hint = if focus_domains.is_empty() {
            String::new()
        } else {
            format!(" Prioritize sources from: {}.", focus_domains.join(", "))
        };
        let prompt = format!(
            "Conduct deep multi-angle web research on: {}.{}\nCross-check multiple sources, include key numbers/dates, and list verified source URLs.",
            topic, domain_hint
        );

        // 1. DeepSeek Deep Thinking Search when DEEPSEEK_API_KEY is available
        if self.deepseek_key.is_some() {
            if let Ok(res) = self.run_deepseek_web_search(&prompt, true).await {
                if !res.trim().is_empty() {
                    return Ok(res);
                }
            }
        }

        // 2. OpenAI gpt-4o + web_search_preview synthesis
        if let Some(key) = self.openai_key_if_cloud().as_deref() {
            let payload = json!({
                "model": &self.deep_model,
                "tools": [{ "type": "web_search_preview" }],
                "input": prompt
            });
            if let Ok(resp) = self
                .http
                .post("https://api.openai.com/v1/responses")
                .bearer_auth(key)
                .json(&payload)
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<Value>().await {
                        let mut texts = Vec::new();
                        if let Some(outputs) = body["output"].as_array() {
                            for item in outputs {
                                if let Some(contents) = item["content"].as_array() {
                                    for c in contents {
                                        if let Some(t) = c["text"].as_str() {
                                            if !t.trim().is_empty() {
                                                texts.push(t.trim().to_string());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if !texts.is_empty() {
                            return Ok(texts.join("\n"));
                        }
                    }
                }
            }
        }

        self.run_web_search(topic, focus_domains.first().map(String::as_str), None)
            .await
    }

    async fn run_deepseek_reason(&self, prompt: &str, model_override: Option<&str>) -> Result<String> {
        if let Some(key) = self.deepseek_key.as_deref() {
            let model = model_override.unwrap_or(&self.deepseek_reasoner_model);
            let url = format!(
                "{}/v1/chat/completions",
                self.deepseek_base_url.trim_end_matches('/')
            );
            let payload = json!({
                "model": model,
                "messages": [
                    { "role": "user", "content": prompt }
                ],
                "max_tokens": 2048
            });
            let resp = self
                .http
                .post(&url)
                .bearer_auth(key)
                .json(&payload)
                .send()
                .await
                .context("failed connecting to DeepSeek Reasoner API")?;
            if !resp.status().is_success() {
                let status = resp.status();
                let err = resp.text().await.unwrap_or_default();
                return Err(anyhow!("DeepSeek API HTTP {}: {}", status, err));
            }
            let body: Value = resp.json().await?;
            let msg = &body["choices"][0]["message"];
            let answer = msg["content"].as_str().unwrap_or("").trim();
            let reasoning = msg["reasoning_content"].as_str().unwrap_or("").trim();
            if reasoning.is_empty() {
                return Ok(answer.to_string());
            }
            let brief_reasoning: String = reasoning.chars().take(1200).collect();
            return Ok(format!(
                "REASONING SUMMARY:\n{}\n\nANSWER:\n{}",
                brief_reasoning, answer
            ));
        }

        // Graceful fallback to OpenAI deep_model when DEEPSEEK_API_KEY is not set
        let key = self
            .openai_key_if_cloud()
            .ok_or_else(|| anyhow!("Neither DEEPSEEK_API_KEY nor active OpenAI provider is configured"))?;
        let payload = json!({
            "model": &self.deep_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Think step-by-step carefully before giving a clear, rigorous final answer."
                },
                { "role": "user", "content": prompt }
            ],
            "max_tokens": 1500
        });
        let resp = self
            .http
            .post("https://api.openai.com/v1/chat/completions")
            .bearer_auth(key)
            .json(&payload)
            .send()
            .await
            .context("failed connecting to fallback reasoning model")?;
        if !resp.status().is_success() {
            return Err(anyhow!("Reasoning fallback HTTP {}", resp.status()));
        }
        let body: Value = resp.json().await?;
        Ok(format!(
            "(Fallback to {} — set DEEPSEEK_API_KEY in ~/.config/fieldlog/env for native deepseek-reasoner)\n{}",
            self.deep_model,
            body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .trim()
        ))
    }

    fn walk_find_files(
        root: &Path,
        current: &Path,
        pattern_lower: &str,
        max_results: usize,
        out: &mut Vec<String>,
    ) {
        if out.len() >= max_results {
            return;
        }
        let Ok(entries) = std::fs::read_dir(current) else {
            return;
        };
        let mut items: Vec<_> = entries.filter_map(|e| e.ok()).collect();
        items.sort_by_key(|e| e.file_name());
        for entry in items {
            if out.len() >= max_results {
                return;
            }
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname == ".git"
                || fname == "node_modules"
                || fname == "target"
                || fname == ".venv"
                || fname == ".env"
                || fname.starts_with(".env.")
                || fname.ends_with(".key")
            {
                continue;
            }
            let path = entry.path();
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                Self::walk_find_files(root, &path, pattern_lower, max_results, out);
            } else {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                if pattern_lower.is_empty() || rel.to_lowercase().contains(pattern_lower) {
                    out.push(rel);
                }
            }
        }
    }

    async fn run_github_tool(&self, args: &Value) -> Result<String> {
        let action = args["action"]
            .as_str()
            .ok_or_else(|| anyhow!("missing github_tool action"))?;
        let repo = args["repo"].as_str().map(str::trim).filter(|s| !s.is_empty());
        let query = args["query"].as_str().map(str::trim).filter(|s| !s.is_empty());

        let mut cmd = ProcessSupervisor::global().command(
            ProcessCategory::Gh,
            format!("gh {}", action),
            &self.gh_bin,
        );
        match action {
            "repo_view" => {
                cmd = cmd.args(["repo", "view"]);
                if let Some(r) = repo {
                    cmd = cmd.arg(r);
                }
            }
            "list_repos" => {
                cmd = cmd.args(["repo", "list", "--limit", "25"]);
                if let Some(owner) = repo {
                    cmd = cmd.arg(owner);
                }
            }
            "search_repos" => {
                let q = query.ok_or_else(|| anyhow!("search_repos requires query"))?;
                cmd = cmd.args(["search", "repos", q, "--limit", "15"]);
            }
            "list_issues" => {
                cmd = cmd.args(["issue", "list", "--limit", "20"]);
                if let Some(r) = repo {
                    cmd = cmd.args(["--repo", r]);
                }
            }
            "create_issue" => {
                let title = args["title"]
                    .as_str()
                    .ok_or_else(|| anyhow!("create_issue requires title"))?;
                let body = args["body"].as_str().unwrap_or("");
                cmd = cmd.args(["issue", "create", "--title", title, "--body", body]);
                if let Some(r) = repo {
                    cmd = cmd.args(["--repo", r]);
                }
            }
            "list_prs" => {
                cmd = cmd.args(["pr", "list", "--limit", "15"]);
                if let Some(r) = repo {
                    cmd = cmd.args(["--repo", r]);
                }
            }
            "view_pr" => {
                let num = args["number"]
                    .as_u64()
                    .map(|n| n.to_string())
                    .or_else(|| args["number"].as_str().map(String::from))
                    .ok_or_else(|| anyhow!("view_pr requires number"))?;
                cmd = cmd.args(["pr", "view", &num]);
                if let Some(r) = repo {
                    cmd = cmd.args(["--repo", r]);
                }
            }
            "view_file" => {
                let r = repo.ok_or_else(|| anyhow!("view_file requires repo (owner/name)"))?;
                let file_path = args["file_path"]
                    .as_str()
                    .ok_or_else(|| anyhow!("view_file requires file_path"))?;
                cmd = cmd.args([
                    "api",
                    &format!("repos/{}/contents/{}", r, file_path.trim_start_matches('/')),
                    "-H",
                    "Accept: application/vnd.github.raw+json",
                ]);
            }
            _ => return Err(anyhow!("unsupported github_tool action: {}", action)),
        }

        let out = tokio::time::timeout(
            std::time::Duration::from_secs(25),
            cmd.current_dir(&self.workspace_root).output(),
        )
        .await
        .map_err(|_| anyhow!("gh command timed out"))??;

        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        if out.status.success() {
            Ok(if stdout.is_empty() {
                "gh command succeeded (no output).".to_string()
            } else {
                stdout.chars().take(5500).collect()
            })
        } else {
            Err(anyhow!("gh error: {}", stderr))
        }
    }

    async fn run_list_agy_skills(&self, args: &Value) -> Result<String> {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let roots = [
            PathBuf::from(format!("{}/.agents/skills", home)),
            PathBuf::from(format!("{}/.gemini/config/skills", home)),
        ];

        if let Some(read_name) = args["read_skill"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            for root in &roots {
                let skill_md = root.join(read_name).join("SKILL.md");
                if skill_md.exists() {
                    let content = tokio::fs::read_to_string(&skill_md).await?;
                    return Ok(content.chars().take(5500).collect());
                }
            }
            return Err(anyhow!("skill '{}' not found", read_name));
        }

        let query = args["query"].as_str().unwrap_or("").trim().to_lowercase();
        let mut skills = Vec::new();
        for root in &roots {
            if let Ok(entries) = std::fs::read_dir(root) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if entry.path().join("SKILL.md").exists() {
                        if query.is_empty() || name.to_lowercase().contains(&query) {
                            skills.push(name);
                        }
                    }
                }
            }
        }
        skills.sort();
        skills.dedup();
        if skills.is_empty() {
            Ok("No matching AGY skills found.".to_string())
        } else {
            Ok(format!("{} skills:\n{}", skills.len(), skills.join(", ")))
        }
    }

    async fn run_list_mcp_servers(&self, args: &Value) -> Result<String> {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let mcp_root = PathBuf::from(format!("{}/.gemini/antigravity-cli/mcp", home));
        if !mcp_root.exists() {
            return Ok("No MCP server directory found.".to_string());
        }

        if let Some(srv) = args["server"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
            let srv_dir = mcp_root.join(srv);
            if !srv_dir.exists() {
                return Err(anyhow!("MCP server '{}' not found", srv));
            }
            let mut tools = Vec::new();
            for entry in std::fs::read_dir(&srv_dir)?.flatten() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if let Some(stem) = fname.strip_suffix(".json") {
                    tools.push(stem.to_string());
                }
            }
            tools.sort();
            return Ok(format!(
                "MCP server '{}' ({} tools): {}",
                srv,
                tools.len(),
                tools.join(", ")
            ));
        }

        let mut servers = Vec::new();
        for entry in std::fs::read_dir(&mcp_root)?.flatten() {
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                let name = entry.file_name().to_string_lossy().to_string();
                let count = std::fs::read_dir(entry.path())
                    .map(|rd| {
                        rd.flatten()
                            .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
                            .count()
                    })
                    .unwrap_or(0);
                servers.push(format!("{} ({} tools)", name, count));
            }
        }
        servers.sort();
        Ok(servers.join("\n"))
    }

    async fn run_background_task(&self, args: &Value) -> Result<String> {
        let action = args["action"]
            .as_str()
            .ok_or_else(|| anyhow!("missing background_task action"))?;

        match action {
            "start" => {
                let cmd_str = args["command"]
                    .as_str()
                    .ok_or_else(|| anyhow!("start requires command"))?;
                let lower = cmd_str.to_lowercase();
                let blocked = [
                    "rm -rf /",
                    "rm -rf ~",
                    "sudo ",
                    "mkfs",
                    "dd if=",
                    ".env",
                    "identity.key",
                    "printenv",
                    "env ",
                ];
                if blocked.iter().any(|b| lower.contains(b)) {
                    return Err(anyhow!("command blocked by safety guardrails"));
                }
                let cwd = self.resolve_safe_path(args["cwd"].as_str().unwrap_or("."))?;
                let task_id = format!("bg_{}", &Uuid::new_v4().simple().to_string()[..8]);
                let log_path = env::temp_dir().join(format!("fieldlog_{}.log", task_id));
                let log_file = std::fs::File::create(&log_path)?;
                let log_err = log_file.try_clone()?;

                let filtered_env: Vec<(std::ffi::OsString, std::ffi::OsString)> =
                    std::env::vars_os()
                        .filter(|(k, _)| {
                            k != "OPENAI_API_KEY"
                                && k != "OPENROUTER_API_KEY"
                                && k != "NANOGPT_API_KEY"
                                && k != "XAI_API_KEY"
                                && k != "DEEPSEEK_API_KEY"
                        })
                        .collect();
                let (supervisor_id, child) = ProcessSupervisor::global()
                    .command(
                        ProcessCategory::BgTask,
                        format!(
                            "bg_task {}: {}",
                            task_id,
                            cmd_str.chars().take(50).collect::<String>()
                        ),
                        "/bin/zsh",
                    )
                    .args(["-c", cmd_str])
                    .current_dir(&cwd)
                    .env_clear()
                    .envs(filtered_env)
                    .stdout(Stdio::from(log_file))
                    .stderr(Stdio::from(log_err))
                    .spawn()
                    .context("failed spawning background task")?;
                let pid = child.id().unwrap_or(0);
                let entry = BgTaskEntry {
                    task_id: task_id.clone(),
                    supervisor_id,
                    command: cmd_str.to_string(),
                    cwd: cwd.display().to_string(),
                    pid,
                    log_path: log_path.clone(),
                    started_at: Utc::now().to_rfc3339(),
                    child,
                };
                self.bg_tasks.lock().await.insert(task_id.clone(), entry);
                Ok(json!({
                    "task_id": task_id,
                    "pid": pid,
                    "log_path": log_path.display().to_string(),
                    "status": "running"
                })
                .to_string())
            }
            "list" => {
                let mut map = self.bg_tasks.lock().await;
                let mut rows = Vec::new();
                for entry in map.values_mut() {
                    let state = match entry.child.try_wait() {
                        Ok(Some(st)) => {
                            ProcessSupervisor::global()
                                .mark_exited(&entry.supervisor_id, st.code())
                                .await;
                            format!("exited({})", st.code().unwrap_or(-1))
                        }
                        Ok(None) => "running".to_string(),
                        Err(_) => "unknown".to_string(),
                    };
                    rows.push(json!({
                        "task_id": entry.task_id,
                        "pid": entry.pid,
                        "status": state,
                        "command": entry.command,
                        "cwd": entry.cwd,
                        "started_at": entry.started_at
                    }));
                }
                Ok(serde_json::to_string_pretty(&rows)?)
            }
            "status" => {
                let id = args["task_id"]
                    .as_str()
                    .ok_or_else(|| anyhow!("status requires task_id"))?;
                let mut map = self.bg_tasks.lock().await;
                let entry = map
                    .get_mut(id)
                    .ok_or_else(|| anyhow!("background task '{}' not found", id))?;
                let state = match entry.child.try_wait() {
                    Ok(Some(st)) => {
                        ProcessSupervisor::global()
                            .mark_exited(&entry.supervisor_id, st.code())
                            .await;
                        format!("exited({})", st.code().unwrap_or(-1))
                    }
                    Ok(None) => "running".to_string(),
                    Err(_) => "unknown".to_string(),
                };
                let log = tokio::fs::read_to_string(&entry.log_path)
                    .await
                    .unwrap_or_default();
                let tail: Vec<&str> = log.lines().rev().take(50).collect::<Vec<_>>().into_iter().rev().collect();
                Ok(format!(
                    "task_id={} pid={} status={}\n--- log tail ---\n{}",
                    entry.task_id,
                    entry.pid,
                    state,
                    tail.join("\n")
                ))
            }
            "kill" => {
                let id = args["task_id"]
                    .as_str()
                    .ok_or_else(|| anyhow!("kill requires task_id"))?;
                let mut map = self.bg_tasks.lock().await;
                let mut entry = map
                    .remove(id)
                    .ok_or_else(|| anyhow!("background task '{}' not found", id))?;
                let _ = entry.child.kill().await;
                ProcessSupervisor::global()
                    .mark_exited(&entry.supervisor_id, None)
                    .await;
                Ok(format!("Killed background task '{}' (pid {}).", id, entry.pid))
            }
            _ => Err(anyhow!("unsupported background_task action: {}", action)),
        }
    }

    fn url_encode(s: &str) -> String {
        let mut out = String::with_capacity(s.len() * 2);
        for b in s.bytes() {
            match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    out.push(b as char);
                }
                b' ' => out.push('+'),
                _ => out.push_str(&format!("%{:02X}", b)),
            }
        }
        out
    }

    fn parse_ddg_html(html: &str) -> Vec<String> {
        let mut results = Vec::new();
        for block in html.split("class=\"result__body\"").skip(1).take(7) {
            let title = Self::extract_between(block, "class=\"result__a\"", "</a>")
                .and_then(|s| s.split_once('>').map(|(_, t)| Self::strip_html_to_text(t)))
                .unwrap_or_default();
            let snippet = Self::extract_between(block, "class=\"result__snippet\"", "</a>")
                .or_else(|| Self::extract_between(block, "class=\"result__snippet\"", "</div>"))
                .and_then(|s| s.split_once('>').map(|(_, t)| Self::strip_html_to_text(t)))
                .unwrap_or_default();
            let url = Self::extract_between(block, "class=\"result__url\"", "</a>")
                .and_then(|s| s.split_once('>').map(|(_, t)| Self::strip_html_to_text(t)))
                .unwrap_or_default();
            if !title.is_empty() {
                results.push(format!("{}\n{}\n{}", title, snippet, url));
            }
        }
        results
    }

    fn extract_between<'a>(haystack: &'a str, start: &str, end: &str) -> Option<&'a str> {
        let (_, rest) = haystack.split_once(start)?;
        let (mid, _) = rest.split_once(end)?;
        Some(mid)
    }

    fn strip_html_to_text(html: &str) -> String {
        let mut out = String::with_capacity(html.len().min(8192));
        let mut in_tag = false;
        let mut skip_block = false;
        let lower = html.to_lowercase();
        let bytes = html.as_bytes();
        let lbytes = lower.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if !in_tag && bytes[i] == b'<' {
                if lbytes[i..].starts_with(b"<script") || lbytes[i..].starts_with(b"<style") {
                    skip_block = true;
                } else if lbytes[i..].starts_with(b"</script") || lbytes[i..].starts_with(b"</style") {
                    skip_block = false;
                }
                in_tag = true;
                out.push(' ');
            } else if in_tag && bytes[i] == b'>' {
                in_tag = false;
            } else if !in_tag && !skip_block {
                out.push(bytes[i] as char);
            }
            i += 1;
        }
        out.replace("&amp;", "&")
            .replace("&quot;", "\"")
            .replace("&#x27;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&nbsp;", " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Flat function specs shared between Chat Completions and OpenAI Realtime GA WebRTC.
    fn raw_tool_specs(include_delegate: bool, include_ui_control: bool) -> Vec<Value> {
        let mut specs = vec![
            json!({
                "name": "list_dir",
                "description": "List files and folders inside the user's ~/dev workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative path under ~/dev (e.g. '.' or 'fieldlog-node')" }
                    }
                }
            }),
            json!({
                "name": "read_file",
                "description": "Read a file inside ~/dev (code, docs, or Obsidian vault notes).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer" },
                        "end_line": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }),
            json!({
                "name": "write_file",
                "description": "Create or overwrite a file inside ~/dev (e.g., code or an Obsidian note).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }),
            json!({
                "name": "edit_file",
                "description": "Replace an exact target snippet in a file inside ~/dev.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" }
                    },
                    "required": ["path", "target", "replacement"]
                }
            }),
            json!({
                "name": "multi_edit_file",
                "description": "Atomically apply multiple exact target->replacement edits to a single file inside ~/dev (validates all targets before writing).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "target": { "type": "string" },
                                    "replacement": { "type": "string" }
                                },
                                "required": ["target", "replacement"]
                            }
                        }
                    },
                    "required": ["path", "edits"]
                }
            }),
            json!({
                "name": "find_files",
                "description": "Recursively find files by name/path substring under a ~/dev directory (skips .git, node_modules, target).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Optional case-insensitive substring to match in relative path" },
                        "path": { "type": "string", "description": "Relative directory under ~/dev (default '.')" },
                        "max_results": { "type": "integer", "description": "Max files to return (default 60)" }
                    }
                }
            }),
            json!({
                "name": "search_code",
                "description": "Fast ripgrep/grep search for a text pattern across code or notes inside ~/dev.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "path": { "type": "string" },
                        "glob": { "type": "string", "description": "Optional filename glob filter (e.g. '*.rs', '*.ts')" },
                        "case_insensitive": { "type": "boolean" }
                    },
                    "required": ["query"]
                }
            }),
            json!({
                "name": "git_status_diff",
                "description": "Inspect git branch, modified files, recent commits, and optional diff stat for a repo in ~/dev.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative repo path under ~/dev (e.g. 'fieldlog-node')" },
                        "include_diff": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "run_command",
                "description": "Run a shell command (git, cargo, npm, pytest, etc.) inside a ~/dev project directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "cwd": { "type": "string", "description": "Relative directory under ~/dev" }
                    },
                    "required": ["command"]
                }
            }),
            json!({
                "name": "list_field_logs",
                "description": "List recent recorded video field logs and their transcript previews.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": { "type": "integer", "description": "Max entries to return (default 15)" }
                    }
                }
            }),
            json!({
                "name": "search_field_logs",
                "description": "Search across all recorded video field log transcripts and past voice conversations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keyword or phrase to search for" }
                    },
                    "required": ["query"]
                }
            }),
            json!({
                "name": "get_field_log",
                "description": "Get the full transcript and metadata of a specific video field log by entry_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entry_id": { "type": "string" }
                    },
                    "required": ["entry_id"]
                }
            }),
            json!({
                "name": "save_note",
                "description": "Save a structured markdown field note with title, tags, and content.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "content": { "type": "string" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "vault": { "type": "boolean", "description": "Set true to save into ai-obsidian-vault/my notes when available" }
                    },
                    "required": ["title", "content"]
                }
            }),
            json!({
                "name": "memory_remember",
                "description": "Save or update a persistent fact, preference, project detail, or reminder across sessions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string", "description": "Short snake_case key (e.g. 'preferred_voice', 'current_project')" },
                        "value": { "type": "string", "description": "The fact to remember" },
                        "tags": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["key", "value"]
                }
            }),
            json!({
                "name": "memory_recall",
                "description": "Search or list persistent facts remembered across sessions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Optional search filter (leave empty to list all)" }
                    }
                }
            }),
            json!({
                "name": "web_search",
                "description": "Search the live web using DeepSeek native web search, OpenAI web_search_preview, DuckDuckGo, and Wikipedia.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query" },
                        "domain": { "type": "string", "description": "Optional domain to prioritize/filter (e.g. 'github.com', 'docs.rs')" },
                        "provider": { "type": "string", "enum": ["auto", "deepseek", "openai"], "description": "Optional search backend override" }
                    },
                    "required": ["query"]
                }
            }),
            json!({
                "name": "deep_web_research",
                "description": "Run DeepSeek Deep Thinking Search / multi-angle web research with source cross-verification and citations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic": { "type": "string", "description": "Research question or topic" },
                        "focus_domains": {
                            "type": "array",
                            "items": { "type": "string" },
                            "description": "Optional list of preferred domains"
                        }
                    },
                    "required": ["topic"]
                }
            }),
            json!({
                "name": "deepseek_reason",
                "description": "Use DeepSeek Reasoner (deepseek-reasoner / R1) for deep step-by-step math, architecture, debugging, or complex reasoning (falls back to OpenAI deep model if DEEPSEEK_API_KEY is unset).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string", "description": "The complex reasoning or coding problem to solve" },
                        "model": { "type": "string", "description": "Optional DeepSeek model override (e.g. 'deepseek-reasoner', 'deepseek-chat')" }
                    },
                    "required": ["prompt"]
                }
            }),
            json!({
                "name": "delegate_to_agy",
                "description": "Delegate a task to the local Antigravity (agy) CLI agent in the background (non-blocking, returns a task_id immediately so voice is never blocked). Unlocks Gemini 4 Neon, all MCP servers, and AGY skills. Check progress later with background_task(action='logs', task_id=...).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string", "description": "Clear instruction for AGY to execute" },
                        "cwd": { "type": "string", "description": "Optional relative directory under ~/dev" },
                        "mode": { "type": "string", "enum": ["plan", "accept-edits", "auto"], "description": "Execution mode (default 'plan')" }
                    },
                    "required": ["prompt"]
                }
            }),
            json!({
                "name": "github_tool",
                "description": "Interact with GitHub via gh CLI: view/list/search repos, list/create issues, list/view PRs, or read remote repo files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["repo_view", "list_repos", "search_repos", "list_issues", "create_issue", "list_prs", "view_pr", "view_file"]
                        },
                        "repo": { "type": "string", "description": "Repository in 'owner/name' format (or owner for list_repos)" },
                        "query": { "type": "string", "description": "Search query for search_repos" },
                        "title": { "type": "string", "description": "Issue title for create_issue" },
                        "body": { "type": "string", "description": "Issue body for create_issue" },
                        "number": { "type": "integer", "description": "PR number for view_pr" },
                        "file_path": { "type": "string", "description": "Path inside repo for view_file" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "context_palace_query",
                "description": "Query the shared Context Palace Federated Memory Lake (~/.context_palace/context_lake.db) shared across AGY, Claude Code, Codex, and FieldLog.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query or concept keywords" },
                        "mode": { "type": "string", "enum": ["hybrid", "bm25", "graphrag", "fts5", "cosine"], "description": "Retrieval mode (default 'hybrid')" },
                        "top_k": { "type": "integer", "description": "Max results (default 6)" }
                    },
                    "required": ["query"]
                }
            }),
            json!({
                "name": "context_palace_upsert",
                "description": "Create or update a shared concept/belief in the Context Palace Federated Memory Lake so AGY and other agents see it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Canonical snake_case concept name" },
                        "value": { "type": "string", "description": "Fact, decision, or state to store" },
                        "category": { "type": "string", "description": "Category (e.g. 'fact', 'task', 'architecture', 'decision', 'config')" },
                        "pinned": { "type": "boolean", "description": "Pin for proactive injection across agents" }
                    },
                    "required": ["name", "value"]
                }
            }),
            json!({
                "name": "list_agy_skills",
                "description": "List installed AGY skills or read a specific skill's SKILL.md playbook.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Optional substring filter for skill names" },
                        "read_skill": { "type": "string", "description": "Exact skill name to read its SKILL.md instructions" }
                    }
                }
            }),
            json!({
                "name": "list_mcp_servers",
                "description": "List configured AGY MCP servers (Linear, LinkedIn, ArtCraft suite, Chrome DevTools, etc.) or inspect tools on a specific server.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": { "type": "string", "description": "Optional MCP server name to list its tools" }
                    }
                }
            }),
            json!({
                "name": "background_task",
                "description": "Manage long-running background shell tasks (dev servers, builds, watchers): start, list, status (with log tail), or kill.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["start", "list", "status", "kill"] },
                        "command": { "type": "string", "description": "Shell command for action='start'" },
                        "cwd": { "type": "string", "description": "Relative directory under ~/dev for action='start'" },
                        "task_id": { "type": "string", "description": "Task ID for action='status' or 'kill'" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "fetch_url",
                "description": "Fetch and read the text content of a specific web page URL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "Full https:// URL to fetch" }
                    },
                    "required": ["url"]
                }
            }),
        ];

        if include_delegate {
            specs.push(json!({
                "name": "delegate_coding_task",
                "description": "Delegate a complex multi-step coding, debugging, refactoring, or research task to the deeper autonomous sub-agent (up to 12 tool steps) and get back a concise summary.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": { "type": "string", "description": "Clear description of the coding or research task to execute" }
                    },
                    "required": ["task"]
                }
            }));
        }

        if include_ui_control {
            specs.push(json!({
                "name": "control_fieldlog",
                "description": "Control the live FieldLog app UI or switch the active AI brain/model directly by voice: switch_model (ollama/openai/openrouter), start/stop video recording, toggle/turn off/turn on camera video signal, toggle screenshare, toggle split sidekick, switch voice, or open dashboard/transcriptions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "switch_model",
                                "start_recording",
                                "stop_recording",
                                "toggle_video",
                                "turn_off_video",
                                "turn_on_video",
                                "toggle_screenshare",
                                "toggle_captions",
                                "toggle_split_sidekick",
                                "switch_voice",
                                "open_dashboard",
                                "open_transcriptions",
                                "stop_voice"
                            ]
                        },
                        "provider": {
                            "type": "string",
                            "enum": ["ollama", "openai", "openrouter"],
                            "description": "Target LLM provider when action is switch_model"
                        },
                        "model": {
                            "type": "string",
                            "description": "Optional target model slug when action is switch_model (e.g. 'gpt-4o', 'gpt-4o-mini', 'anthropic/claude-3.5-sonnet', 'google/gemini-2.5-flash', 'qwen2.5:3b')"
                        },
                        "voice": {
                            "type": "string",
                            "description": "Voice ID when action is switch_voice (e.g. 'sage', 'ash', 'coral', 'shimmer', 'verse', 'marin', 'cedar', 'alloy', 'ballad', 'echo', 'nova')"
                        }
                    },
                    "required": ["action"]
                }
            }));
            specs.push(json!({
                "name": "list_speakers",
                "description": "List all locally enrolled voiceprint speakers and any unidentified Guest speakers detected in the current voice session.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }));
            specs.push(json!({
                "name": "enroll_guest_speaker",
                "description": "Promote an unidentified session guest speaker (e.g. 'guest_1' or the most recent guest) into a persistent named voiceprint when the user tells you who was speaking.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Real display name for the speaker (e.g. 'Marcus')" },
                        "guest_id": { "type": "string", "description": "Optional guest ID like 'guest_1'; omit to promote the most recent guest" },
                        "is_owner": { "type": "boolean", "description": "Set true only if this person is the primary owner of this FieldLog node" }
                    },
                    "required": ["name"]
                }
            }));
            specs.push(json!({
                "name": "rename_speaker",
                "description": "Rename an enrolled voiceprint speaker or update their owner/preferred TTS voice settings.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "speaker_id": { "type": "string", "description": "Speaker ID or current name" },
                        "name": { "type": "string", "description": "New display name" },
                        "is_owner": { "type": "boolean", "description": "Optional owner flag" },
                        "preferred_voice": { "type": "string", "description": "Optional preferred TTS voice name" }
                    },
                    "required": ["speaker_id"]
                }
            }));
            specs.push(json!({
                "name": "save_checkpoint",
                "description": "Save a named Interruption Checkpoint of the current thread/task so the user can chase a tangent and resume cleanly later.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Short checkpoint title (e.g. 'Fixing WebRTC barge-in')" },
                        "summary": { "type": "string", "description": "Where things stand and the next step when resuming" },
                        "cwd": { "type": "string", "description": "Optional working directory" },
                        "tags": { "type": "array", "items": { "type": "string" } }
                    }
                }
            }));
            specs.push(json!({
                "name": "get_return_brief",
                "description": "Fetch the deterministic zero-LLM Return Visit brief: where the user left off, paused checkpoints, and what changed since last review.",
                "parameters": {
                    "type": "object",
                    "properties": {}
                }
            }));
            specs.push(json!({
                "name": "harness_think",
                "description": "Stream an explicit Chain-of-Thought reasoning step and plan live to the user's Harness tab so they can see how you are thinking and what you are about to do.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "step": { "type": "string", "description": "Short step heading (e.g. 'Inspecting Auth Flow', 'Planning Fix')" },
                        "thought": { "type": "string", "description": "Your clear chain-of-thought reasoning explaining why you are taking the next action" },
                        "plan": { "type": "string", "description": "Optional concise next steps" }
                    },
                    "required": ["thought"]
                }
            }));
            specs.push(json!({
                "name": "harness_shell_run",
                "description": "Execute a shell command live inside the visible Harness PTY terminal tab so the user watches the command run in real time, and return its output.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "Shell command to run in the visible Harness terminal" },
                        "cwd": { "type": "string", "description": "Optional relative directory under ~/dev" }
                    },
                    "required": ["command"]
                }
            }));
            specs.push(json!({
                "name": "plugin_open_panel",
                "description": "Open an installed, enabled FieldLog plugin in the dedicated Plugins navigation surface (/plugins?open={name}) rather than injecting into the zero-text interface.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Installed plugin name slug to open"
                        }
                    },
                    "required": ["name"]
                }
            }));
            specs.push(json!({
                "name": "plugin_close_panel",
                "description": "Close the currently open FieldLog plugin in the Plugins navigation surface.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Optional plugin name to close; omit to close whichever plugin panel is currently open"
                        }
                    }
                }
            }));
        }

        specs
    }

    fn plugin_tool_specs(&self) -> Vec<Value> {
        let guard = self.plugin_tools.read().unwrap();
        guard
            .iter()
            .map(|t| {
                json!({
                    "name": t.tool_name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect()
    }

    /// Chat Completions tool schema (`{ type: "function", function: { ... } }`) including registered plugin tools.
    fn tool_definitions_with_plugins(&self) -> Value {
        let mut specs = Self::raw_tool_specs(true, false);
        specs.extend(self.plugin_tool_specs());
        Value::Array(
            specs
                .into_iter()
                .map(|spec| json!({ "type": "function", "function": spec }))
                .collect(),
        )
    }

    fn deep_tool_definitions_with_plugins(&self) -> Value {
        let mut specs = Self::raw_tool_specs(false, false);
        specs.extend(self.plugin_tool_specs());
        Value::Array(
            specs
                .into_iter()
                .map(|spec| json!({ "type": "function", "function": spec }))
                .collect(),
        )
    }

    /// OpenAI Realtime GA WebRTC flat tool schema (`{ type: "function", name, description, parameters }`)
    /// containing built-in tools only.
    #[allow(dead_code)]
    pub fn realtime_tool_definitions() -> Value {
        Value::Array(
            Self::raw_tool_specs(true, true)
                .into_iter()
                .map(|mut spec| {
                    if let Some(obj) = spec.as_object_mut() {
                        obj.insert("type".to_string(), json!("function"));
                    }
                    spec
                })
                .collect(),
        )
    }

    /// OpenAI Realtime GA WebRTC flat tool schema including all registered plugin tools.
    pub fn realtime_tools(&self) -> Value {
        let mut specs = Self::raw_tool_specs(true, true);
        specs.extend(self.plugin_tool_specs());
        Value::Array(
            specs
                .into_iter()
                .map(|mut spec| {
                    if let Some(obj) = spec.as_object_mut() {
                        obj.insert("type".to_string(), json!("function"));
                    }
                    spec
                })
                .collect(),
        )
    }
}

#[cfg(test)]
pub mod test_plugin {
    use super::*;

    pub const PLUGIN_NAME: &str = "test_plugin";
    pub const TOOL_NAME: &str = "test_canned_tool";
    pub const CANNED_RESPONSE: &str = "test_plugin canned response";

    /// Registers a test plugin that exposes one canned tool on the given `AgentHarness`.
    pub fn register(harness: &AgentHarness) -> Result<()> {
        harness.register_plugin_tool(PLUGIN_NAME, TOOL_NAME, |args: Value| async move {
            let msg = args
                .get("message")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            match msg {
                Some(m) => Ok(format!("{}: {}", CANNED_RESPONSE, m)),
                None => Ok(CANNED_RESPONSE.to_string()),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn realtime_tool_schema_is_flat_and_complete() {
        let tools = AgentHarness::realtime_tool_definitions();
        let arr = tools.as_array().expect("tools array");
        assert!(arr.len() >= 27, "expected full AGY+DeepSeek agentic toolset, got {}", arr.len());
        for t in arr {
            assert_eq!(t["type"], "function");
            assert!(t["name"].as_str().is_some());
            assert!(t["parameters"].is_object());
        }
        assert!(arr.iter().any(|t| t["name"] == "control_fieldlog"));
        assert!(arr.iter().any(|t| t["name"] == "memory_remember"));
        assert!(arr.iter().any(|t| t["name"] == "delegate_coding_task"));
        assert!(arr.iter().any(|t| t["name"] == "web_search"));
        assert!(arr.iter().any(|t| t["name"] == "deep_web_research"));
        assert!(arr.iter().any(|t| t["name"] == "deepseek_reason"));
        assert!(arr.iter().any(|t| t["name"] == "delegate_to_agy"));
        assert!(arr.iter().any(|t| t["name"] == "github_tool"));
        assert!(arr.iter().any(|t| t["name"] == "context_palace_query"));
        assert!(arr.iter().any(|t| t["name"] == "background_task"));
    }

    #[tokio::test]
    async fn memory_upsert_list_and_delete_roundtrip() {
        let tmp = env::temp_dir().join(format!("fieldlog_agent_test_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let id = crate::identity::NodeIdentity::load_or_create(&tmp.join("identity.key")).unwrap();
        let store = Arc::new(CasStore::open(&tmp, id).unwrap());
        let shell = Arc::new(ShellManager::new(tmp.clone()));
        let continuity = Arc::new(ContinuityStore::new(&tmp));
        let harness = AgentHarness::from_env(&tmp, store, shell, continuity);

        let fact = harness
            .upsert_memory("fav_stack", "Rust + Axum + WebRTC", vec!["dev".into()])
            .await
            .unwrap();
        assert_eq!(fact.key, "fav_stack");

        let all = harness.list_memories().await;
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].value, "Rust + Axum + WebRTC");

        let removed = harness.delete_memory("fav_stack").await.unwrap();
        assert!(removed);
        assert!(harness.list_memories().await.is_empty());

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }

    #[test]
    fn system_prompt_attributes_builder_to_centech_not_spacexsi() {
        let prompt = AGENT_SYSTEM_PROMPT;
        assert!(
            prompt.contains("built by CenTech"),
            "AGENT_SYSTEM_PROMPT must attribute the builder to CenTech"
        );
        assert!(
            !prompt.to_lowercase().contains("spacexsi"),
            "AGENT_SYSTEM_PROMPT must not attribute the builder to SpaceXSI"
        );
        assert!(
            !prompt.to_lowercase().contains("built by grok"),
            "AGENT_SYSTEM_PROMPT must not attribute the builder to Grok/xAI"
        );
    }

    #[test]
    fn startup_briefing_patch_attributes_builder_to_centech() {
        let patch_path = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
            .join("factory/startup_briefing.patch");
        if patch_path.exists() {
            let patch = std::fs::read_to_string(&patch_path).unwrap();
            assert!(
                patch.contains("CenTech"),
                "startup_briefing.patch must mention CenTech attribution"
            );
        }
    }

    #[tokio::test]
    async fn test_plugin_registers_lists_and_executes() {
        let tmp = env::temp_dir().join(format!("fieldlog_plugin_tool_test_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let id = crate::identity::NodeIdentity::load_or_create(&tmp.join("identity.key")).unwrap();
        let store = Arc::new(CasStore::open(&tmp, id).unwrap());
        let shell = Arc::new(ShellManager::new(tmp.clone()));
        let continuity = Arc::new(ContinuityStore::new(&tmp));
        let harness = AgentHarness::from_env(&tmp, store, shell, continuity);

        let before_count = harness.tool_count();
        test_plugin::register(&harness).expect("register test plugin");
        assert_eq!(harness.tool_count(), before_count + 1);

        let realtime = harness.realtime_tools();
        let arr = realtime.as_array().expect("realtime tools array");
        let entry = arr
            .iter()
            .find(|t| t["name"] == test_plugin::TOOL_NAME)
            .expect("test plugin tool in realtime_tools");
        assert_eq!(entry["type"], "function");
        assert!(entry["description"]
            .as_str()
            .unwrap_or("")
            .contains(test_plugin::PLUGIN_NAME));
        assert!(entry["parameters"].is_object());

        let chat_tools = harness.tool_definitions_with_plugins();
        assert!(chat_tools
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["function"]["name"] == test_plugin::TOOL_NAME));

        let res_default = harness
            .execute_single_tool(test_plugin::TOOL_NAME, &json!({}))
            .await;
        assert!(res_default.ok);
        assert_eq!(res_default.tool, test_plugin::TOOL_NAME);
        assert_eq!(res_default.output, test_plugin::CANNED_RESPONSE);

        let res_with_arg = harness
            .execute_single_tool(test_plugin::TOOL_NAME, &json!({ "message": "ping" }))
            .await;
        assert!(res_with_arg.ok);
        assert_eq!(
            res_with_arg.output,
            format!("{}: ping", test_plugin::CANNED_RESPONSE)
        );

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }

    #[tokio::test]
    async fn plugin_tool_validation_collisions_and_error_propagation() {
        let tmp = env::temp_dir().join(format!("fieldlog_plugin_err_test_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let id = crate::identity::NodeIdentity::load_or_create(&tmp.join("identity.key")).unwrap();
        let store = Arc::new(CasStore::open(&tmp, id).unwrap());
        let shell = Arc::new(ShellManager::new(tmp.clone()));
        let continuity = Arc::new(ContinuityStore::new(&tmp));
        let harness = AgentHarness::from_env(&tmp, store, shell, continuity);

        // Built-in collision is rejected
        assert!(harness
            .register_plugin_tool("evil_plugin", "list_dir", |_| async { Ok("nope".into()) })
            .is_err());

        // Empty names are rejected
        assert!(harness
            .register_plugin_tool("", "custom_tool", |_| async { Ok("nope".into()) })
            .is_err());
        assert!(harness
            .register_plugin_tool("my_plugin", "", |_| async { Ok("nope".into()) })
            .is_err());

        // Register a failing tool and ensure errors flow back cleanly as ToolExecResult { ok: false }
        harness
            .register_plugin_tool("alpha_plugin", "alpha_fail", |_| async {
                Err(anyhow!("plugin failure"))
            })
            .unwrap();
        let res = harness.execute_single_tool("alpha_fail", &json!({})).await;
        assert!(!res.ok);
        assert_eq!(res.tool, "alpha_fail");
        assert!(res.output.contains("plugin failure"));

        // Different plugin cannot overwrite existing plugin's tool
        assert!(harness
            .register_plugin_tool("beta_plugin", "alpha_fail", |_| async { Ok("hijack".into()) })
            .is_err());

        // Same plugin can update its own tool handler
        harness
            .register_plugin_tool("alpha_plugin", "alpha_fail", |_| async {
                Ok("recovered".into())
            })
            .unwrap();
        let res2 = harness.execute_single_tool("alpha_fail", &json!({})).await;
        assert!(res2.ok);
        assert_eq!(res2.output, "recovered");

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }
}
