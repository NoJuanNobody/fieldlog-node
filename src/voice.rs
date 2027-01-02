use anyhow::{anyhow, Context, Result};
use bytes::{BufMut, Bytes, BytesMut};
use chrono::Utc;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use crate::audio_routing::{apply_duck_fade_pcm16le, AdaptiveDecision, SharedAudioRouter};
use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use crate::listening_context::ListeningContext;
use tokio::io::{AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::{broadcast, Mutex};
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct BargeInEvent {
    pub prob: f32,
    pub decision: Option<AdaptiveDecision>,
}

struct TtsPlaybackGuard {
    active: Arc<AtomicBool>,
}

impl Drop for TtsPlaybackGuard {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
    }
}

const KOKORO_WORKER_PY: &str = r#"
import json, os, struct, sys
import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro

model_dir = sys.argv[1]
model_path = os.path.join(model_dir, "kokoro-v1.0.onnx")
voices_path = os.path.join(model_dir, "voices-v1.0.bin")

so = ort.SessionOptions()
so.intra_op_num_threads = min(8, os.cpu_count() or 4)
so.inter_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
kokoro = Kokoro.from_session(sess, voices_path)

# Warm up ONNX execution graph once at startup
try:
    kokoro.create("Hi.", voice="af_heart", speed=1.0, lang="en-us")
except Exception:
    pass

out = sys.stdout.buffer
for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        text = (req.get("text") or "").strip()
        voice = req.get("voice") or "af_heart"
        speed = float(req.get("speed") or 1.0)
        if not text:
            out.write(struct.pack(">I", 0))
            out.flush()
            continue
        samples, _sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        out.write(struct.pack(">I", len(pcm)))
        out.write(pcm)
        out.flush()
    except Exception:
        out.write(struct.pack(">I", 0))
        out.flush()
"#;

struct WarmKokoroWorker {
    supervisor_id: String,
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for WarmKokoroWorker {
    fn drop(&mut self) {
        if !self.supervisor_id.is_empty() {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let id = std::mem::take(&mut self.supervisor_id);
                handle.spawn(async move {
                    ProcessSupervisor::global().mark_exited(&id, None).await;
                });
            }
        }
    }
}

const SYSTEM_PROMPT: &str = "You are FieldLog, a warm, calm, thoughtful voice-only journal companion. \
The user is speaking to you out loud as they record thoughts and field notes. \
Respond naturally like an attentive friend in 1 to 3 short, spoken sentences. \
Never use markdown, bullet points, asterisks, emojis, or formatting — only plain spoken words.";

const SPEECH_ISOLATION_AF: &str =
    "highpass=f=100,lowpass=f=7600,afftdn=nf=-24:tn=1,speechnorm=e=12.5:r=0.0001:l=1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OutOfCreditsFlag {
    pub active: bool,
    pub provider: Option<String>,
    pub reason: Option<String>,
    pub since: Option<String>,
    pub manual: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceCapabilities {
    pub openai_configured: bool,
    pub openai_model: String,
    pub openai_tts_voice: String,
    pub whisper_vm_configured: bool,
    pub whisper_bin: Option<String>,
    pub whisper_model: Option<String>,
    pub kokoro_bin: Option<String>,
    pub ollama_url: String,
    pub ollama_model: String,
    pub openrouter_configured: bool,
    pub music_separation_enabled: bool,
    pub out_of_credits: OutOfCreditsFlag,
}

#[derive(Debug, Clone)]
struct VoiceLlmState {
    provider: String,
    openai_key: Option<String>,
    openai_model: String,
    openrouter_key: Option<String>,
    openrouter_model: String,
    nanogpt_key: Option<String>,
    nanogpt_model: String,
    ollama_model: String,
}

pub struct VoiceEngine {
    http: Client,
    history: Mutex<VecDeque<ChatMessage>>,
    transcripts_path: PathBuf,
    llm: RwLock<VoiceLlmState>,
    nanogpt_base_url: String,
    openai_tts_voice: String,
    whisper_vm_url: Option<String>,
    whisper_vm_token: Option<String>,
    ollama_url: String,
    whisper_bin: String,
    whisper_model: Option<PathBuf>,
    stt_language: String,
    kokoro_bin: String,
    kokoro_voice: String,
    kokoro_python: Option<PathBuf>,
    kokoro_model_dir: Option<PathBuf>,
    kokoro_worker: Mutex<Option<WarmKokoroWorker>>,
    ffmpeg_bin: String,
    music_separation_enabled: bool,
    isolate_python: String,
    isolate_script: PathBuf,
    silero_model: PathBuf,
    out_of_credits: RwLock<OutOfCreditsFlag>,
    listening: RwLock<Option<std::sync::Arc<ListeningContext>>>,
    barge_in_flag: Arc<AtomicBool>,
    barge_in_tx: broadcast::Sender<BargeInEvent>,
    tts_active: Arc<AtomicBool>,
    audio_router: RwLock<Option<SharedAudioRouter>>,
}

impl VoiceEngine {
    pub fn from_env(data_dir: &Path) -> Self {
        let is_cloud_server = env::var("RAILWAY_PUBLIC_DOMAIN").is_ok() || env::var("PORT").is_ok();
        let prefer_cloud = env::var("PREFER_CLOUD_LLM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(is_cloud_server);
        // Load keys if present so switching to Cloud Models works at runtime without restarting,
        // while keeping Local (Ollama) as the default unless PREFER_CLOUD_LLM=1 or saved in llm_config.json.
        let openai_key = env::var("OPENAI_API_KEY").ok().filter(|s| !s.is_empty());
        let mut openai_model = env::var("OPENAI_MODEL")
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let openai_tts_voice = env::var("OPENAI_TTS_VOICE")
            .unwrap_or_else(|_| "sage".to_string());
        let whisper_vm_url = env::var("WHISPER_VM_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let whisper_vm_token = env::var("WHISPER_VM_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let ollama_url = env::var("OLLAMA_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
        let mut ollama_model = env::var("OLLAMA_MODEL")
            .unwrap_or_else(|_| "qwen2.5:3b".to_string());
        let openrouter_key = env::var("OPENROUTER_API_KEY")
            .or_else(|_| env::var("OPEN_ROUTER_KEY"))
            .ok()
            .filter(|s| !s.is_empty());
        let mut openrouter_model = env::var("OPENROUTER_MODEL")
            .unwrap_or_else(|_| "openai/gpt-4o-mini".to_string());
        let nanogpt_key = env::var("NANOGPT_API_KEY")
            .or_else(|_| env::var("NANO_GPT_API_KEY"))
            .ok()
            .filter(|s| !s.is_empty());
        let nanogpt_base_url = env::var("NANOGPT_BASE_URL")
            .unwrap_or_else(|_| "https://nano-gpt.com/api/v1".to_string());
        let mut nanogpt_model = env::var("NANOGPT_MODEL")
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let mut provider = env::var("FIELDLOG_AGENT_PROVIDER").unwrap_or_else(|_| {
            if prefer_cloud && openai_key.is_some() {
                "openai".to_string()
            } else if prefer_cloud && openrouter_key.is_some() {
                "openrouter".to_string()
            } else if prefer_cloud && nanogpt_key.is_some() {
                "nanogpt".to_string()
            } else {
                "ollama".to_string()
            }
        });

        let llm_config_path = data_dir.join("llm_config.json");
        if let Ok(raw) = std::fs::read_to_string(&llm_config_path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(p) = v["provider"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    provider = p.to_string();
                }
                if let Some(m) = v["openai_model"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    openai_model = m.to_string();
                }
                if let Some(m) = v["openrouter_model"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    openrouter_model = m.to_string();
                }
                if let Some(m) = v["nanogpt_model"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    nanogpt_model = m.to_string();
                }
                if let Some(m) = v["ollama_model"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    ollama_model = m.to_string();
                }
            }
        }

        let whisper_bin = env::var("WHISPER_BIN").unwrap_or_else(|_| "whisper-cli".to_string());
        let whisper_model = Self::discover_whisper_model();
        let stt_language = env::var("FIELDLOG_STT_LANGUAGE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "en".to_string());
        let kokoro_bin = env::var("KOKORO_BIN").unwrap_or_else(|_| "kokoro-say".to_string());
        let kokoro_voice = env::var("KOKORO_VOICE").unwrap_or_else(|_| "af_heart".to_string());
        let ffmpeg_bin = env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());

        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let say_venv_py = PathBuf::from(format!("{}/.local/share/say/venv/bin/python", home));
        let say_models_dir = PathBuf::from(format!("{}/.local/share/say/models", home));
        let kokoro_python = if say_venv_py.exists() {
            Some(say_venv_py.clone())
        } else {
            None
        };
        let kokoro_model_dir = if say_models_dir.join("kokoro-v1.0.onnx").exists()
            && say_models_dir.join("voices-v1.0.bin").exists()
        {
            Some(say_models_dir)
        } else {
            None
        };
        let music_separation_enabled = env::var("FIELDLOG_SEPARATE_MUSIC")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let isolate_python = env::var("FIELDLOG_VAD_PYTHON").unwrap_or_else(|_| {
            let say_venv = format!("{}/.local/share/say/venv/bin/python", home);
            if PathBuf::from(&say_venv).exists() {
                say_venv
            } else {
                "python3".to_string()
            }
        });
        let isolate_script = env::var("FIELDLOG_ISOLATE_SCRIPT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                PathBuf::from(format!(
                    "{}/dev/fieldlog-node/scripts/speech_isolate.py",
                    home
                ))
            });
        let silero_model = env::var("SILERO_VAD_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(format!("{}/.cache/fieldlog/silero_vad.onnx", home)));

        let initial_out_of_credits = env::var("FIELDLOG_OUT_OF_CREDITS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let out_of_credits_flag = if initial_out_of_credits {
            OutOfCreditsFlag {
                active: true,
                provider: Some("manual".to_string()),
                reason: Some("Enabled via FIELDLOG_OUT_OF_CREDITS environment variable".to_string()),
                since: Some(Utc::now().to_rfc3339()),
                manual: true,
            }
        } else {
            OutOfCreditsFlag::default()
        };

        Self {
            http: Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .expect("reqwest client"),
            history: Mutex::new(VecDeque::with_capacity(16)),
            transcripts_path: data_dir.join("transcripts.jsonl"),
            llm: RwLock::new(VoiceLlmState {
                provider,
                openai_key,
                openai_model,
                openrouter_key,
                openrouter_model,
                nanogpt_key,
                nanogpt_model,
                ollama_model,
            }),
            nanogpt_base_url,
            openai_tts_voice,
            whisper_vm_url,
            whisper_vm_token,
            ollama_url,
            whisper_bin,
            whisper_model,
            stt_language,
            kokoro_bin,
            kokoro_voice,
            kokoro_python,
            kokoro_model_dir,
            kokoro_worker: Mutex::new(None),
            ffmpeg_bin,
            music_separation_enabled,
            isolate_python,
            isolate_script,
            silero_model,
            out_of_credits: RwLock::new(out_of_credits_flag),
            listening: RwLock::new(None),
            barge_in_flag: Arc::new(AtomicBool::new(false)),
            barge_in_tx: broadcast::channel(32).0,
            tts_active: Arc::new(AtomicBool::new(false)),
            audio_router: RwLock::new(None),
        }
    }

    pub fn attach_listening_context(&self, listening: std::sync::Arc<ListeningContext>) {
        *self.listening.write().unwrap() = Some(listening);
    }

    fn system_prompt_with_listening(&self) -> String {
        let mut prompt = SYSTEM_PROMPT.to_string();
        if let Some(listening) = self.listening.read().unwrap().clone() {
            let block = listening.prompt_block();
            if !block.is_empty() {
                prompt.push_str("\n\n");
                prompt.push_str(&block);
            }
        }
        prompt
    }

    fn remember_tts(&self, text: &str) {
        if let Some(listening) = self.listening.read().unwrap().clone() {
            listening.remember_assistant_speech(text);
        }
    }

    /// Attach the shared audio router so barge-in events duck output via `AdaptiveDecision`.
    pub fn attach_audio_router(&self, router: SharedAudioRouter) {
        if let Ok(mut g) = self.audio_router.write() {
            *g = Some(router);
        }
    }

    /// Returns true while TTS audio is actively streaming.
    pub fn is_tts_active(&self) -> bool {
        self.tts_active.load(Ordering::Acquire)
    }

    /// Returns true if a VAD barge-in signal has fired for the current TTS turn.
    pub fn is_barge_in_triggered(&self) -> bool {
        self.barge_in_flag.load(Ordering::Acquire)
    }

    /// Subscribe to immediate barge-in broadcast notifications.
    pub fn subscribe_barge_in(&self) -> broadcast::Receiver<BargeInEvent> {
        self.barge_in_tx.subscribe()
    }

    /// Clear any latched barge-in flag and release adaptive ducking.
    pub fn reset_barge_in(&self) {
        self.barge_in_flag.store(false, Ordering::Release);
        if let Ok(g) = self.audio_router.read() {
            if let Some(router) = g.as_ref() {
                if let Ok(mut state) = router.write() {
                    state.clear_barge_in_duck();
                }
            }
        }
    }

    /// Fire a barge-in signal from the VAD event stream, engaging `audio_routing.rs`
    /// `AdaptiveDecision` ducking and broadcasting immediately to abort in-flight TTS.
    pub fn trigger_barge_in(&self, prob: f32) -> Option<AdaptiveDecision> {
        self.barge_in_flag.store(true, Ordering::Release);
        let decision = self
            .audio_router
            .read()
            .ok()
            .and_then(|g| g.clone())
            .and_then(|router| router.write().ok().map(|mut s| s.apply_barge_in_duck(prob)));
        let _ = self.barge_in_tx.send(BargeInEvent {
            prob,
            decision: decision.clone(),
        });
        decision
    }

    fn begin_tts_playback(&self) -> TtsPlaybackGuard {
        self.reset_barge_in();
        self.tts_active.store(true, Ordering::Release);
        TtsPlaybackGuard {
            active: Arc::clone(&self.tts_active),
        }
    }

    fn current_duck_decision(&self, event: Option<&BargeInEvent>) -> AdaptiveDecision {
        if let Some(dec) = event.and_then(|e| e.decision.clone()) {
            return dec;
        }
        if let Ok(g) = self.audio_router.read() {
            if let Some(router) = g.as_ref() {
                if let Ok(s) = router.read() {
                    if s.last_decision.ducking_db < 0.0 {
                        return s.last_decision.clone();
                    }
                }
                if let Ok(mut s) = router.write() {
                    let prob = event.map(|e| e.prob).unwrap_or(0.65);
                    return s.apply_barge_in_duck(prob);
                }
            }
        }
        AdaptiveDecision {
            target_gain_db: 0.0,
            smoothed_gain_db: 0.0,
            ducking_db: -12.0,
            effective_gain_db: -12.0,
            estimated_output_spl_db: 53.0,
            snr_margin_db: 9.0,
            ml_residual_db: 0.0,
            hearing_limiter_engaged: false,
            reason: "priority voice ducking".to_string(),
        }
    }

    async fn emit_barge_in_duck_and_notify(
        &self,
        tail_pcm: Option<&[u8]>,
        event: Option<BargeInEvent>,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) {
        let decision = self.current_duck_decision(event.as_ref());
        if let Some(pcm) = tail_pcm {
            if !pcm.is_empty() {
                let faded = apply_duck_fade_pcm16le(pcm, &decision);
                if !faded.is_empty() {
                    let _ = tx.send(Ok(Self::frame_packet(2, &faded))).await;
                }
            }
        }
        let prob = event.map(|e| e.prob).unwrap_or(0.65);
        let meta = serde_json::json!({
            "type": "barge_in",
            "prob": prob,
            "ducking_db": decision.ducking_db,
            "effective_gain_db": decision.effective_gain_db,
            "reason": decision.reason,
        })
        .to_string();
        let _ = tx.send(Ok(Self::frame_packet(1, meta.as_bytes()))).await;
    }

    fn discover_whisper_model() -> Option<PathBuf> {
        if let Ok(explicit) = env::var("WHISPER_MODEL") {
            let p = PathBuf::from(explicit);
            if p.exists() {
                return Some(p);
            }
        }
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let candidates = [
            PathBuf::from(format!("{}/.cache/whisper/ggml-base.en.bin", home)),
            PathBuf::from(format!("{}/.cache/whisper/ggml-small.en.bin", home)),
            PathBuf::from(format!("{}/.cache/whisper/ggml-tiny.en.bin", home)),
            PathBuf::from(format!("{}/.cache/whisper/ggml-base.bin", home)),
            PathBuf::from("./models/ggml-base.en.bin"),
            PathBuf::from("./models/ggml-tiny.en.bin"),
            PathBuf::from("/opt/homebrew/share/whisper-cpp/ggml-base.en.bin"),
            PathBuf::from("/opt/homebrew/share/whisper-cpp/for-tests-ggml-tiny.bin"),
            PathBuf::from("/usr/local/share/whisper-cpp/ggml-base.en.bin"),
            PathBuf::from("/usr/local/share/whisper-cpp/for-tests-ggml-tiny.bin"),
        ];
        candidates.into_iter().find(|p| p.exists())
    }

    pub fn is_out_of_credits_response(status: reqwest::StatusCode, body: &str) -> bool {
        if status.as_u16() == 402 {
            return true;
        }
        let code = status.as_u16();
        if code == 429 || code == 403 || code == 400 {
            let lower = body.to_ascii_lowercase();
            return lower.contains("insufficient_quota")
                || lower.contains("billing_hard_limit")
                || lower.contains("exceeded your current quota")
                || lower.contains("out of credits")
                || lower.contains("insufficient credits")
                || lower.contains("insufficient_balance")
                || lower.contains("credit balance")
                || lower.contains("payment required")
                || lower.contains("account_deactivated");
        }
        false
    }

    pub fn is_out_of_credits_error_str(msg: &str) -> bool {
        let lower = msg.to_ascii_lowercase();
        lower.contains("402")
            || lower.contains("insufficient_quota")
            || lower.contains("billing_hard_limit")
            || lower.contains("exceeded your current quota")
            || lower.contains("out of credits")
            || lower.contains("insufficient credits")
            || lower.contains("insufficient_balance")
            || lower.contains("credit balance")
            || lower.contains("payment required")
    }

    pub fn out_of_credits(&self) -> OutOfCreditsFlag {
        self.out_of_credits
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn is_out_of_credits(&self) -> bool {
        self.out_of_credits
            .read()
            .map(|g| g.active)
            .unwrap_or(false)
    }

    pub fn trip_out_of_credits(&self, provider: &str, reason: &str) {
        let short_reason: String = reason.chars().take(240).collect();
        warn!(provider = %provider, reason = %short_reason, "OUT OF CREDITS flag tripped");
        if let Ok(mut g) = self.out_of_credits.write() {
            g.active = true;
            g.provider = Some(provider.to_string());
            g.reason = Some(short_reason);
            g.since = Some(Utc::now().to_rfc3339());
            g.manual = false;
        }
    }

    pub fn set_out_of_credits(
        &self,
        active: bool,
        provider: Option<String>,
        reason: Option<String>,
    ) -> OutOfCreditsFlag {
        if let Ok(mut g) = self.out_of_credits.write() {
            if active {
                g.active = true;
                g.provider = provider.or_else(|| Some("manual".to_string()));
                g.reason = reason.or_else(|| Some("Out of credits flag enabled manually".to_string()));
                g.since = Some(Utc::now().to_rfc3339());
                g.manual = true;
            } else {
                *g = OutOfCreditsFlag::default();
            }
            return g.clone();
        }
        OutOfCreditsFlag::default()
    }

    fn active_openai_key(&self) -> Option<String> {
        let g = self.llm.read().unwrap();
        if g.provider.eq_ignore_ascii_case("openai") {
            g.openai_key.clone()
        } else {
            None
        }
    }

    fn active_openrouter_key(&self) -> Option<String> {
        let g = self.llm.read().unwrap();
        if g.provider.eq_ignore_ascii_case("openrouter") {
            g.openrouter_key.clone()
        } else {
            None
        }
    }

    fn active_nanogpt_key(&self) -> Option<String> {
        let g = self.llm.read().unwrap();
        if g.provider.eq_ignore_ascii_case("nanogpt") {
            g.nanogpt_key.clone()
        } else {
            None
        }
    }

    pub fn update_llm_config(
        &self,
        provider: Option<String>,
        openai_model: Option<String>,
        openrouter_model: Option<String>,
        nanogpt_model: Option<String>,
        ollama_model: Option<String>,
        openai_api_key: Option<String>,
        openrouter_api_key: Option<String>,
        nanogpt_api_key: Option<String>,
    ) {
        let mut g = self.llm.write().unwrap();
        if let Some(p) = provider {
            let norm = p.trim().to_ascii_lowercase();
            if matches!(norm.as_str(), "ollama" | "openai" | "openrouter" | "nanogpt" | "deepseek") {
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
    }

    pub fn capabilities(&self) -> VoiceCapabilities {
        let g = self.llm.read().unwrap();
        VoiceCapabilities {
            openai_configured: g.provider.eq_ignore_ascii_case("openai") && g.openai_key.is_some(),
            openai_model: g.openai_model.clone(),
            openai_tts_voice: self.openai_tts_voice.clone(),
            whisper_vm_configured: self.whisper_vm_url.is_some(),
            whisper_bin: Some(self.whisper_bin.clone()),
            whisper_model: self
                .whisper_model
                .as_ref()
                .map(|p| p.display().to_string()),
            kokoro_bin: Some(self.kokoro_bin.clone()),
            ollama_url: self.ollama_url.clone(),
            ollama_model: g.ollama_model.clone(),
            openrouter_configured: g.provider.eq_ignore_ascii_case("openrouter") && g.openrouter_key.is_some(),
            music_separation_enabled: self.music_separation_enabled,
            out_of_credits: self.out_of_credits(),
        }
    }

    pub async fn reset_history(&self) {
        self.history.lock().await.clear();
    }

    /// Transcribe a full (potentially multi-hour) video field log from its content-addressed chunk files.
    /// Splits audio into 5-minute 16kHz mono WAV segments so long recordings stay under API/RAM limits.
    /// When `dual_channel` is true, Left = Mic and Right = Headphones/System Audio, each isolated from music independently.
    pub async fn transcribe_video_chunks(
        &self,
        chunk_paths: &[PathBuf],
        stt_model: Option<&str>,
        dual_channel: bool,
    ) -> Result<String> {
        if chunk_paths.is_empty() {
            return Ok(String::new());
        }
        let tmp_dir = env::temp_dir().join(format!("fieldlog_tx_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp_dir).await?;
        let res = self
            .run_video_transcription(&tmp_dir, chunk_paths, stt_model, dual_channel)
            .await;
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        res
    }

    /// Run neural Silero VAD v5 speech isolation to strip ducked/background music before Whisper STT.
    /// Returns Ok(Some(isolated_path)) if speech >= 0.25s was detected, Ok(None) if pure music/silence.
    async fn isolate_speech_for_stt(
        &self,
        input_wav: &Path,
        output_wav: &Path,
        threshold: f32,
    ) -> Option<PathBuf> {
        if !self.music_separation_enabled
            || !self.isolate_script.exists()
            || !self.silero_model.exists()
        {
            return if Self::wav_has_speech(input_wav) {
                Some(input_wav.to_path_buf())
            } else {
                None
            };
        }

        let out = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceStt, "speech-isolate", &self.isolate_python)
            .arg(&self.isolate_script)
            .arg(input_wav)
            .arg(output_wav)
            .arg("--threshold")
            .arg(format!("{:.2}", threshold))
            .env("SILERO_VAD_MODEL", &self.silero_model)
            .output()
            .await;

        match out {
            Ok(o) if o.status.success() && output_wav.exists() => {
                let stdout = String::from_utf8_lossy(&o.stdout);
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(stdout.trim()) {
                    let speech_sec = v.get("speech_sec").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let stripped = v
                        .get("music_stripped_sec")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(0.0);
                    info!(
                        speech_sec,
                        music_stripped_sec = stripped,
                        threshold,
                        "isolated foreground speech from background/ducked music"
                    );
                    if speech_sec < 0.25 {
                        return None;
                    }
                }
                Some(output_wav.to_path_buf())
            }
            Ok(o) => {
                warn!(
                    stderr = %String::from_utf8_lossy(&o.stderr),
                    "speech_isolate.py failed, falling back to vocal-filtered WAV"
                );
                if Self::wav_has_speech(input_wav) {
                    Some(input_wav.to_path_buf())
                } else {
                    None
                }
            }
            Err(e) => {
                warn!(error = %e, "could not spawn speech_isolate.py, using vocal-filtered WAV");
                if Self::wav_has_speech(input_wav) {
                    Some(input_wav.to_path_buf())
                } else {
                    None
                }
            }
        }
    }

    async fn transcribe_segment_file(&self, wav_path: &Path, openai_stt: &str) -> Result<String> {
        let text = self
            .transcribe_cloud_or_local(wav_path, openai_stt)
            .await?;
        Ok(self.sanitize_transcript(&text))
    }

    /// Route STT for cloud users: dedicated Whisper VM primary -> OpenAI fallback -> local whisper-cli fallback.
    async fn transcribe_cloud_or_local(&self, wav_path: &Path, openai_stt: &str) -> Result<String> {
        if openai_stt != "local" {
            if self.whisper_vm_url.is_some() {
                match self.transcribe_whisper_vm(wav_path).await {
                    Ok(t) => return Ok(t),
                    Err(e) => {
                        warn!(error = %e, "Whisper VM STT failed, falling back");
                    }
                }
            }
            if self.active_openai_key().is_some() && !self.is_out_of_credits() {
                match self.transcribe_openai(wav_path, openai_stt).await {
                    Ok(t) => return Ok(t),
                    Err(e) => {
                        warn!(error = %e, model = %openai_stt, "OpenAI STT failed, falling back to local whisper-cli");
                    }
                }
            }
        }
        self.transcribe_whisper(wav_path).await
    }

    fn collect_sorted_segments(tmp_dir: &Path, prefix: &str) -> Result<Vec<PathBuf>> {
        let mut segments: Vec<PathBuf> = std::fs::read_dir(tmp_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with(prefix) && n.ends_with(".wav"))
                    .unwrap_or(false)
            })
            .collect();
        segments.sort();
        Ok(segments)
    }

    async fn extract_channel_segments(
        &self,
        combined: &Path,
        pattern: &Path,
        channel_pan: Option<&str>,
    ) -> Result<()> {
        let af = match (channel_pan, self.music_separation_enabled) {
            (Some(pan), true) => format!("{},{}", pan, SPEECH_ISOLATION_AF),
            (Some(pan), false) => pan.to_string(),
            (None, true) => SPEECH_ISOLATION_AF.to_string(),
            (None, false) => String::new(),
        };

        let mut cmd = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "ffmpeg-extract-audio", &self.ffmpeg_bin)
            .args(["-y", "-i", combined.to_str().unwrap(), "-vn"]);
        if !af.is_empty() {
            cmd = cmd.args(["-af", &af]);
        }
        let ff_out = cmd
            .args([
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-f",
                "segment",
                "-segment_time",
                "300",
                pattern.to_str().unwrap(),
            ])
            .output()
            .await
            .context("failed to execute ffmpeg for video transcription")?;

        if !ff_out.status.success() {
            let err = String::from_utf8_lossy(&ff_out.stderr);
            return Err(anyhow!("ffmpeg audio extract failed: {}", err));
        }
        Ok(())
    }

    fn speaker_runtime() -> PathBuf {
        PathBuf::from(env::var_os("HOME").unwrap_or_default())
            .join(".local/share/fieldlog/diarization")
    }

    pub fn speakers_available(&self) -> bool {
        let dir = Self::speaker_runtime();
        self.whisper_model.as_ref().is_some_and(|p| p.is_file())
            && ["segment.onnx", "embed.onnx", "runtime/bin/python"]
                .iter().all(|p| dir.join(p).is_file())
    }

    async fn speaker_transcript(&self, source: &Path, dual: bool, count: i32) -> Result<String> {
        // Avoid concurrent model loads when processing a batch of recordings.
        static QUEUE: Mutex<()> = Mutex::const_new(());
        let _turn = QUEUE.lock().await;
        let models = Self::speaker_runtime();
        let voiceprints_arg = self
            .transcripts_path
            .parent()
            .map(|p| p.join("voiceprints.json"))
            .filter(|p| p.is_file())
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        let result = ProcessSupervisor::global()
            .command(
                ProcessCategory::VoiceStt,
                "speaker-diarization",
                models.join("runtime/bin/python"),
            )
            .arg("-I").arg("-c").arg(include_str!("speakers.py"))
            .arg(source).arg(&models).arg(if dual { "1" } else { "0" })
            .arg(&self.ffmpeg_bin).arg(&self.whisper_bin)
            .arg(self.whisper_model.as_ref().context("local Whisper model missing")?)
            .arg(&self.stt_language).arg(count.to_string())
            .arg(&voiceprints_arg)
            .kill_on_drop(true)
            .output().await.context("local speaker analysis unavailable")?;
        if !result.status.success() {
            return Err(anyhow!("local speaker analysis failed: {}", result.status));
        }
        let turns: Vec<(f64, String, String)> = serde_json::from_slice(&result.stdout)?;
        let mut lines = Vec::new();
        for (seconds, speaker, raw) in turns {
            let text = self.sanitize_transcript(&raw);
            if !text.is_empty() {
                let t = seconds as u64;
                lines.push(format!("[{:02}:{:02}:{:02}] {}: {}", t/3600, t/60%60, t%60, speaker, text));
            }
        }
        Ok(lines.join("\n\n"))
    }

    async fn run_video_transcription(
        &self,
        tmp_dir: &Path,
        chunk_paths: &[PathBuf],
        stt_model: Option<&str>,
        dual_channel: bool,
    ) -> Result<String> {
        let combined = tmp_dir.join("combined.webm");
        let mut out_file = tokio::fs::File::create(&combined).await?;
        for p in chunk_paths {
            let bytes = tokio::fs::read(p).await?;
            tokio::io::AsyncWriteExt::write_all(&mut out_file, &bytes).await?;
        }
        drop(out_file);

        let count = stt_model.and_then(|s| s.strip_prefix("speakers-"))
            .and_then(|s| s.parse::<i32>().ok()).filter(|n| (2..=8).contains(n));
        let requested = stt_model == Some("speakers") || count.is_some();
        let automatic = stt_model.is_none() && self.speakers_available();
        if requested || automatic {
            match self.speaker_transcript(&combined, dual_channel, count.unwrap_or(-1)).await {
                Ok(text) if !text.is_empty() => return Ok(text),
                _ if requested => return Err(anyhow!("no speaker turns detected")),
                _ => warn!("Speaker analysis unavailable, keeping transcription local"),
            }
        }
        let openai_stt = if automatic { "local" } else { stt_model.unwrap_or("whisper-1") };

        if dual_channel {
            // Dual-channel stereo: Left (FL) = Mic, Right (FR) = Headphones / System Audio
            let mic_pattern = tmp_dir.join("mic_%04d.wav");
            let sys_pattern = tmp_dir.join("sys_%04d.wav");
            let mic_ok = self
                .extract_channel_segments(&combined, &mic_pattern, Some("pan=mono|c0=FL"))
                .await
                .is_ok();
            let sys_ok = self
                .extract_channel_segments(&combined, &sys_pattern, Some("pan=mono|c0=FR"))
                .await
                .is_ok();

            if mic_ok && sys_ok {
                let mic_segs = Self::collect_sorted_segments(tmp_dir, "mic_")?;
                let sys_segs = Self::collect_sorted_segments(tmp_dir, "sys_")?;
                let max_len = mic_segs.len().max(sys_segs.len());
                let mut mic_parts: Vec<String> = Vec::new();
                let mut sys_parts: Vec<String> = Vec::new();

                for idx in 0..max_len {
                    if let Some(m_seg) = mic_segs.get(idx) {
                        let iso = tmp_dir.join(format!("iso_mic_{:04}.wav", idx));
                        if let Some(clean) = self.isolate_speech_for_stt(m_seg, &iso, 0.42).await {
                            let tx = self.transcribe_segment_file(&clean, openai_stt).await?;
                            if !tx.trim().is_empty() {
                                mic_parts.push(tx.trim().to_string());
                            }
                        }
                    }
                    if let Some(s_seg) = sys_segs.get(idx) {
                        let iso = tmp_dir.join(format!("iso_sys_{:04}.wav", idx));
                        // Slightly stricter threshold on headphones channel to aggressively reject ducked music beds
                        if let Some(clean) = self.isolate_speech_for_stt(s_seg, &iso, 0.50).await {
                            let tx = self.transcribe_segment_file(&clean, openai_stt).await?;
                            if !tx.trim().is_empty() {
                                sys_parts.push(tx.trim().to_string());
                            }
                        }
                    }
                }

                let mic_joined = mic_parts.join("\n\n");
                let sys_joined = sys_parts.join("\n\n");
                return match (mic_joined.is_empty(), sys_joined.is_empty()) {
                    (false, false) => Ok(format!(
                        "[Mic]\n{}\n\n[Headphones]\n{}",
                        mic_joined, sys_joined
                    )),
                    (false, true) => Ok(mic_joined),
                    (true, false) => Ok(format!("[Headphones]\n{}", sys_joined)),
                    (true, true) => Ok(String::new()),
                };
            }
        }

        // Single-channel (or fallback if stereo split unavailable): vocal-band + music isolation
        let seg_pattern = tmp_dir.join("seg_%04d.wav");
        self.extract_channel_segments(&combined, &seg_pattern, None)
            .await?;

        let segments = Self::collect_sorted_segments(tmp_dir, "seg_")?;
        let mut parts = Vec::with_capacity(segments.len());
        for (idx, seg) in segments.into_iter().enumerate() {
            let iso = tmp_dir.join(format!("iso_seg_{:04}.wav", idx));
            let Some(clean) = self.isolate_speech_for_stt(&seg, &iso, 0.45).await else {
                continue;
            };
            let text = self.transcribe_segment_file(&clean, openai_stt).await?;
            if !text.trim().is_empty() {
                parts.push(text.trim().to_string());
            }
        }

        Ok(parts.join("\n\n"))
    }

    /// Transcribe raw browser audio bytes (WebM/MP4/WAV) -> text (OpenAI Whisper primary, local fallback).
    pub async fn transcribe_audio_bytes(&self, audio_bytes: &[u8]) -> Result<String> {
        let tmp_dir = env::temp_dir().join(format!("fieldlog_stt_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp_dir).await?;
        let res = self.run_stt_only(&tmp_dir, audio_bytes).await;
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        res
    }

    async fn run_stt_only(&self, tmp_dir: &Path, audio_bytes: &[u8]) -> Result<String> {
        // Ultra-fast path for live voice turns: send native WAV/WebM/MP4 directly to remote STT
        // (Whisper VM primary, OpenAI fallback), skipping ffmpeg + Python Silero subprocess startup.
        if self.whisper_vm_url.is_some() || (self.active_openai_key().is_some() && !self.is_out_of_credits()) {
            if let Some(ext) = Self::detect_whisper_native_ext(audio_bytes) {
                let native_path = tmp_dir.join(format!("input.{}", ext));
                tokio::fs::write(&native_path, audio_bytes).await?;
                if ext == "wav" && !Self::wav_has_speech(&native_path) {
                    info!("dropping silent/low-energy voice clip before STT");
                    return Ok(String::new());
                }
                if self.whisper_vm_url.is_some() {
                    match self.transcribe_whisper_vm(&native_path).await {
                        Ok(raw) => return Ok(self.sanitize_transcript(&raw)),
                        Err(e) => {
                            warn!(error = %e, "Whisper VM native-format STT failed, trying fallback");
                        }
                    }
                }
                if self.active_openai_key().is_some() && !self.is_out_of_credits() {
                    match self.transcribe_openai(&native_path, "whisper-1").await {
                        Ok(raw) => return Ok(self.sanitize_transcript(&raw)),
                        Err(e) => {
                            warn!(error = %e, "OpenAI native-format STT failed, falling back to ffmpeg");
                        }
                    }
                }
            }
        }

        let wav_in = tmp_dir.join("input.wav");
        // Fast path: if audio_bytes is already a 16kHz mono 16-bit PCM WAV, skip ffmpeg transcode
        let is_ready_16k_wav = audio_bytes.len() > 44
            && &audio_bytes[0..4] == b"RIFF"
            && &audio_bytes[8..12] == b"WAVE"
            && &audio_bytes[12..16] == b"fmt "
            && u16::from_le_bytes([audio_bytes[20], audio_bytes[21]]) == 1
            && u16::from_le_bytes([audio_bytes[22], audio_bytes[23]]) == 1
            && u32::from_le_bytes([audio_bytes[24], audio_bytes[25], audio_bytes[26], audio_bytes[27]]) == 16000
            && u16::from_le_bytes([audio_bytes[34], audio_bytes[35]]) == 16;

        if is_ready_16k_wav {
            tokio::fs::write(&wav_in, audio_bytes).await?;
        } else {
            let raw_in = tmp_dir.join("input.bin");
            tokio::fs::write(&raw_in, audio_bytes).await?;

            let mut ff_cmd = ProcessSupervisor::global()
                .command(ProcessCategory::Media, "ffmpeg-stt-transcode", &self.ffmpeg_bin)
                .args(["-y", "-i", raw_in.to_str().unwrap()]);
            if self.music_separation_enabled {
                ff_cmd = ff_cmd.args(["-af", SPEECH_ISOLATION_AF]);
            }
            let ff_status = ff_cmd
                .args([
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    wav_in.to_str().unwrap(),
                ])
                .output()
                .await
                .context("failed to execute ffmpeg")?;

            if !ff_status.status.success() {
                let err = String::from_utf8_lossy(&ff_status.stderr);
                return Err(anyhow!("ffmpeg transcode failed: {}", err));
            }
        }

        // Live voice turns already passed browser Silero VAD; use fast in-process energy gate
        // instead of spawning a cold Python Silero subprocess per utterance.
        if !Self::wav_has_speech(&wav_in) {
            info!("dropping silent/low-energy voice clip before STT");
            return Ok(String::new());
        }

        let raw = self.transcribe_cloud_or_local(&wav_in, "whisper-1").await?;
        Ok(self.sanitize_transcript(&raw))
    }

    /// Synthesize spoken reply text -> WAV bytes (OpenAI TTS primary, local Kokoro-82M fallback).
    pub async fn synthesize_reply_wav(&self, reply_text: &str) -> Result<Vec<u8>> {
        if self.active_openai_key().is_some() {
            match self.synthesize_openai(reply_text).await {
                Ok(wav_bytes) => return Ok(wav_bytes),
                Err(e) => {
                    warn!(error = %e, "OpenAI TTS failed, falling back to local Kokoro-82M");
                }
            }
        }
        let tmp_dir = env::temp_dir().join(format!("fieldlog_tts_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp_dir).await?;
        let wav_out = tmp_dir.join("reply.wav");
        let res = self.synthesize_speech(reply_text, &wav_out).await;
        let bytes = if res.is_ok() {
            tokio::fs::read(&wav_out).await.map_err(anyhow::Error::from)
        } else {
            Err(res.unwrap_err())
        };
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        bytes
    }

    pub fn archive_turn(&self, user: &str, assistant: &str) {
        self.append_transcript_with_speaker(user, assistant, None, None);
    }

    pub fn archive_turn_with_speaker(
        &self,
        user: &str,
        assistant: &str,
        speaker_id: Option<&str>,
        speaker_name: Option<&str>,
    ) {
        self.append_transcript_with_speaker(user, assistant, speaker_id, speaker_name);
    }

    /// Full voice-to-voice turn: raw audio bytes -> STT -> LLM -> TTS WAV bytes.
    /// Uses OpenAI when OPENAI_API_KEY is configured, with automatic local Whisper/Ollama/Kokoro fallback.
    pub async fn process_voice_turn(&self, audio_bytes: &[u8]) -> Result<Vec<u8>> {
        let tmp_dir = env::temp_dir().join(format!("fieldlog_voice_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp_dir).await?;

        let result = self.run_pipeline(&tmp_dir, audio_bytes).await;
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        result
    }

    async fn run_pipeline(&self, tmp_dir: &Path, audio_bytes: &[u8]) -> Result<Vec<u8>> {
        let raw_in = tmp_dir.join("input.bin");
        let wav_in = tmp_dir.join("input.wav");
        let wav_out = tmp_dir.join("reply.wav");

        tokio::fs::write(&raw_in, audio_bytes).await?;

        // 1. Convert browser WebM/Opus/MP4 audio to 16kHz mono PCM WAV
        let ff_status = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "ffmpeg-voice-transcode", &self.ffmpeg_bin)
            .args([
                "-y",
                "-i",
                raw_in.to_str().unwrap(),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                wav_in.to_str().unwrap(),
            ])
            .output()
            .await
            .context("failed to execute ffmpeg")?;

        if !ff_status.status.success() {
            let err = String::from_utf8_lossy(&ff_status.stderr);
            return Err(anyhow!("ffmpeg transcode failed: {}", err));
        }

        if !Self::wav_has_speech(&wav_in) {
            info!("dropping silent/low-energy voice turn before STT");
            return Ok(Vec::new());
        }

        // 2. Transcribe (Whisper VM primary -> OpenAI fallback -> local whisper-cli fallback)
        let raw_transcript = self.transcribe_cloud_or_local(&wav_in, "whisper-1").await?;
        let transcript = self.sanitize_transcript(&raw_transcript);
        info!(transcript = %transcript, "voice turn transcribed");

        if transcript.trim().is_empty() {
            return Ok(Vec::new());
        }

        if new_session_command(&transcript) {
            self.reset_history().await;
            return self.synthesize_reply_wav("New session started.").await;
        }

        let reply_text = self.generate_reply(&transcript).await?;
        info!(reply = %reply_text, "voice turn reply generated");

        // Archive transcript locally (hidden from zero-text UI, available for future search/sync)
        if !transcript.trim().is_empty() {
            self.append_transcript(&transcript, &reply_text);
        }

        // 3. Synthesize spoken response (OpenAI TTS primary if configured -> local Kokoro-82M fallback)
        if self.active_openai_key().is_some() {
            match self.synthesize_openai(&reply_text).await {
                Ok(wav_bytes) => return Ok(wav_bytes),
                Err(e) => {
                    warn!(error = %e, "OpenAI TTS failed, falling back to local Kokoro-82M");
                }
            }
        }

        self.synthesize_speech(&reply_text, &wav_out).await?;
        let wav_bytes = tokio::fs::read(&wav_out)
            .await
            .context("failed reading synthesized reply wav")?;
        Ok(wav_bytes)
    }

    pub fn record_caller_transcript(&self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        self.append_transcript(&format!( "[Caller] {}" , trimmed ), "" )
    }

    pub fn record_caller_transcript_labeled(&self, labeled: &str) {
        let trimmed = labeled.trim();
        if trimmed.is_empty() {
            return;
        }
        self.append_transcript(trimmed, "")
    }
    fn append_transcript(&self, user: &str, assistant: &str) {
        self.append_transcript_with_speaker(user, assistant, None, None);
    }

    fn append_transcript_with_speaker(
        &self,
        user: &str,
        assistant: &str,
        speaker_id: Option<&str>,
        speaker_name: Option<&str>,
    ) {
        let mut entry = serde_json::json!({
            "timestamp": Utc::now().to_rfc3339(),
            "user": user,
            "assistant": assistant
        });
        if let Some(id) = speaker_id {
            entry["speaker_id"] = serde_json::json!(id);
        }
        if let Some(name) = speaker_name {
            entry["speaker_name"] = serde_json::json!(name);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.transcripts_path)
        {
            let _ = writeln!(f, "{}", entry);
        }
    }

    async fn transcribe_whisper_vm(&self, audio_path: &Path) -> Result<String> {
        let base_url = self
            .whisper_vm_url
            .as_deref()
            .ok_or_else(|| anyhow!("WHISPER_VM_URL not set"))?;
        let endpoint = format!("{}/v1/audio/transcriptions", base_url);
        self.transcribe_remote_whisper(
            audio_path,
            &endpoint,
            self.whisper_vm_token.as_deref(),
            "whisper-1",
            "whisper_vm",
        )
        .await
    }

    async fn transcribe_openai(&self, wav_path: &Path, model: &str) -> Result<String> {
        let key = self
            .active_openai_key()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set or OpenAI provider not active"))?;
        self.transcribe_remote_whisper(
            wav_path,
            "https://api.openai.com/v1/audio/transcriptions",
            Some(key.as_str()),
            model,
            "openai",
        )
        .await
    }

    async fn transcribe_remote_whisper(
        &self,
        wav_path: &Path,
        endpoint_url: &str,
        bearer_token: Option<&str>,
        model: &str,
        provider: &str,
    ) -> Result<String> {
        let wav_bytes = tokio::fs::read(wav_path).await?;
        let boundary = format!("----FieldLogBoundary{}", Uuid::new_v4().simple());

        let mut body = Vec::with_capacity(wav_bytes.len() + 1024);
        // model field (whisper-1 | gpt-4o-transcribe)
        body.extend_from_slice(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{m}\r\n",
                b = boundary,
                m = model
            )
            .as_bytes(),
        );
        // Lock language (default: "en") to prevent phantom Japanese/Russian hallucinations on noise
        if !self.stt_language.eq_ignore_ascii_case("auto") {
            body.extend_from_slice(
                format!(
                    "--{b}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{l}\r\n",
                    b = boundary,
                    l = self.stt_language
                )
                .as_bytes(),
            );
        }
        // Deterministic decoding reduces Whisper hallucinations on silence/noise
        body.extend_from_slice(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0\r\n",
                b = boundary
            )
            .as_bytes(),
        );
        // Request verbose_json for whisper-1 so we can filter segments by no_speech_prob & compression_ratio
        let use_verbose = model == "whisper-1";
        if use_verbose {
            body.extend_from_slice(
                format!(
                    "--{b}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
                    b = boundary
                )
                .as_bytes(),
            );
        }
        let ext = wav_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("wav")
            .to_ascii_lowercase();
        let content_type = match ext.as_str() {
            "webm" => "audio/webm",
            "mp4" | "m4a" => "audio/mp4",
            "ogg" => "audio/ogg",
            "mp3" => "audio/mpeg",
            _ => "audio/wav",
        };
        // audio file part
        body.extend_from_slice(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.{ext}\"\r\nContent-Type: {ct}\r\n\r\n",
                b = boundary,
                ext = ext,
                ct = content_type
            )
            .as_bytes(),
        );
        body.extend_from_slice(&wav_bytes);
        body.extend_from_slice(format!("\r\n--{b}--\r\n", b = boundary).as_bytes());

        #[derive(Deserialize)]
        struct WhisperSegment {
            #[serde(default)]
            text: String,
            #[serde(default)]
            no_speech_prob: f64,
            #[serde(default)]
            avg_logprob: f64,
            #[serde(default)]
            compression_ratio: f64,
        }
        #[derive(Deserialize)]
        struct WhisperResp {
            #[serde(default)]
            text: String,
            #[serde(default)]
            segments: Vec<WhisperSegment>,
        }

        let mut req = self
            .http
            .post(endpoint_url)
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={}", boundary),
            )
            .body(body);
        if let Some(token) = bearer_token {
            req = req.bearer_auth(token);
        }

        let resp = req
            .send()
            .await
            .with_context(|| format!("failed connecting to {} Transcriptions API", provider))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if provider == "openai" && Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openai", &err_text);
            }
            return Err(anyhow!("{} STT HTTP {}: {}", provider, status, err_text));
        }

        let parsed: WhisperResp = resp.json().await?;
        if use_verbose && !parsed.segments.is_empty() {
            let kept: Vec<&str> = parsed
                .segments
                .iter()
                .filter(|seg| {
                    let is_silence = seg.no_speech_prob > 0.65;
                    let is_loop = seg.compression_ratio > 2.4;
                    let is_low_conf_noise = seg.avg_logprob < -1.1 && seg.no_speech_prob > 0.45;
                    if is_silence || is_loop || is_low_conf_noise {
                        warn!(
                            text = %seg.text.trim(),
                            no_speech_prob = seg.no_speech_prob,
                            avg_logprob = seg.avg_logprob,
                            compression_ratio = seg.compression_ratio,
                            "filtered Whisper hallucination segment"
                        );
                        return false;
                    }
                    true
                })
                .map(|seg| seg.text.trim())
                .filter(|s| !s.is_empty())
                .collect();
            return Ok(kept.join(" "));
        }
        Ok(parsed.text.trim().to_string())
    }

    async fn call_openai_chat(&self, messages: &[ChatMessage]) -> Result<String> {
        let key = self
            .active_openai_key()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set or OpenAI provider not active"))?;
        let openai_model = self.llm.read().unwrap().openai_model.clone();

        #[derive(Serialize)]
        struct OaiReq<'a> {
            model: &'a str,
            messages: &'a [ChatMessage],
            max_tokens: u32,
        }
        #[derive(Deserialize)]
        struct OaiChoice {
            message: ChatMessage,
        }
        #[derive(Deserialize)]
        struct OaiResp {
            choices: Vec<OaiChoice>,
        }

        let resp = self
            .http
            .post("https://api.openai.com/v1/chat/completions")
            .bearer_auth(&key)
            .json(&OaiReq {
                model: &openai_model,
                messages,
                max_tokens: 180,
            })
            .send()
            .await
            .context("failed connecting to OpenAI Chat API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openai", &err_text);
            }
            return Err(anyhow!("OpenAI Chat HTTP {}: {}", status, err_text));
        }
        let body: OaiResp = resp.json().await?;
        body.choices
            .into_iter()
            .next()
            .map(|c| c.message.content.trim().to_string())
            .ok_or_else(|| anyhow!("OpenAI returned empty choices"))
    }

    async fn synthesize_openai(&self, text: &str) -> Result<Vec<u8>> {
        let key = self
            .active_openai_key()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set or OpenAI provider not active"))?;

        #[derive(Serialize)]
        struct TtsReq<'a> {
            model: &'a str,
            voice: &'a str,
            input: &'a str,
            response_format: &'a str,
        }

        let resp = self
            .http
            .post("https://api.openai.com/v1/audio/speech")
            .bearer_auth(key)
            .json(&TtsReq {
                model: "gpt-4o-mini-tts",
                voice: &self.openai_tts_voice,
                input: text,
                response_format: "wav",
            })
            .send()
            .await
            .context("failed connecting to OpenAI TTS API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openai", &err_text);
            }
            return Err(anyhow!("OpenAI TTS HTTP {}: {}", status, err_text));
        }

        let bytes = resp.bytes().await?;
        Ok(bytes.to_vec())
    }

    async fn transcribe_whisper(&self, wav_path: &Path) -> Result<String> {
        let model = match &self.whisper_model {
            Some(m) => m,
            None => {
                warn!("No Whisper ggml model found; set WHISPER_MODEL to enable local STT");
                return Ok(String::new());
            }
        };

        let mut cmd = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceStt, "whisper-cli", &self.whisper_bin)
            .args([
                "-m",
                model.to_str().unwrap(),
                "-f",
                wav_path.to_str().unwrap(),
                "--no-timestamps",
                "-np",
                "-nth",
                "0.65",
                "-et",
                "2.4",
                "-tp",
                "0.0",
                "-bs",
                "1",
                "-bo",
                "1",
                "-t",
                "8",
            ]);
        if !self.stt_language.eq_ignore_ascii_case("auto") {
            cmd = cmd.args(["-l", &self.stt_language]);
        }
        let out = cmd
            .output()
            .await
            .context("failed to execute whisper-cli")?;

        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            warn!(error = %err, "whisper-cli returned non-zero");
            return Ok(String::new());
        }

        let text = String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('[') && !l.starts_with('('))
            .collect::<Vec<_>>()
            .join(" ");
        Ok(text)
    }

    async fn generate_reply(&self, user_text: &str) -> Result<String> {
        let mut messages = vec![ChatMessage {
            role: "system".to_string(),
            content: self.system_prompt_with_listening(),
        }];
        {
            let hist = self.history.lock().await;
            messages.extend(hist.iter().cloned());
        }
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: user_text.to_string(),
        });

        let reply = if self.active_openai_key().is_some() {
            match self.call_openai_chat(&messages).await {
                Ok(r) => r,
                Err(e) => {
                    warn!(error = %e, "OpenAI Chat failed, falling back to local Ollama");
                    self.call_ollama(&messages).await?
                }
            }
        } else if self.active_openrouter_key().is_some() {
            match self.call_openrouter(&messages).await {
                Ok(r) => r,
                Err(e) => {
                    warn!(error = %e, "OpenRouter failed, falling back to local Ollama");
                    self.call_ollama(&messages).await?
                }
            }
        } else if self.active_nanogpt_key().is_some() {
            match self.call_nanogpt(&messages).await {
                Ok(r) => r,
                Err(e) => {
                    warn!(error = %e, "NanoGPT failed, falling back to local Ollama");
                    self.call_ollama(&messages).await?
                }
            }
        } else {
            self.call_ollama(&messages).await?
        };

        // Update rolling conversation window (max 12 messages)
        {
            let mut hist = self.history.lock().await;
            hist.push_back(ChatMessage {
                role: "user".to_string(),
                content: user_text.to_string(),
            });
            hist.push_back(ChatMessage {
                role: "assistant".to_string(),
                content: reply.clone(),
            });
            while hist.len() > 12 {
                hist.pop_front();
            }
        }

        Ok(reply)
    }

    async fn call_ollama(&self, messages: &[ChatMessage]) -> Result<String> {
        #[derive(Serialize)]
        struct OllamaReq<'a> {
            model: &'a str,
            messages: &'a [ChatMessage],
            stream: bool,
        }
        #[derive(Deserialize)]
        struct OllamaResp {
            message: ChatMessage,
        }

        let url = format!("{}/api/chat", self.ollama_url.trim_end_matches('/'));
        let ollama_model = self.llm.read().unwrap().ollama_model.clone();
        let resp = self
            .http
            .post(&url)
            .json(&OllamaReq {
                model: &ollama_model,
                messages,
                stream: false,
            })
            .send()
            .await
            .context("failed connecting to local Ollama")?;

        if !resp.status().is_success() {
            return Err(anyhow!("Ollama returned HTTP {}", resp.status()));
        }
        let body: OllamaResp = resp.json().await?;
        Ok(body.message.content.trim().to_string())
    }

    async fn call_openrouter(&self, messages: &[ChatMessage]) -> Result<String> {
        let key = self
            .active_openrouter_key()
            .ok_or_else(|| anyhow!("OPENROUTER_API_KEY not set or OpenRouter provider not active"))?;
        let openrouter_model = self.llm.read().unwrap().openrouter_model.clone();

        #[derive(Serialize)]
        struct OrReq<'a> {
            model: &'a str,
            messages: &'a [ChatMessage],
        }
        #[derive(Deserialize)]
        struct OrChoice {
            message: ChatMessage,
        }
        #[derive(Deserialize)]
        struct OrResp {
            choices: Vec<OrChoice>,
        }

        let resp = self
            .http
            .post("https://openrouter.ai/api/v1/chat/completions")
            .bearer_auth(&key)
            .header("HTTP-Referer", "https://fieldlog.local")
            .header("X-Title", "FieldLog Node")
            .json(&OrReq {
                model: &openrouter_model,
                messages,
            })
            .send()
            .await
            .context("failed connecting to OpenRouter")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openrouter", &err_text);
            }
            return Err(anyhow!("OpenRouter returned HTTP {}: {}", status, err_text));
        }
        let body: OrResp = resp.json().await?;
        body.choices
            .into_iter()
            .next()
            .map(|c| c.message.content.trim().to_string())
            .ok_or_else(|| anyhow!("OpenRouter returned empty choices"))
    }

    async fn call_nanogpt(&self, messages: &[ChatMessage]) -> Result<String> {
        let key = self
            .active_nanogpt_key()
            .ok_or_else(|| anyhow!("NANOGPT_API_KEY not set or NanoGPT provider not active"))?;
        let nanogpt_model = self.llm.read().unwrap().nanogpt_model.clone();
        let url = format!("{}/chat/completions", self.nanogpt_base_url.trim_end_matches('/'));

        #[derive(Serialize)]
        struct NgReq<'a> {
            model: &'a str,
            messages: &'a [ChatMessage],
        }
        #[derive(Deserialize)]
        struct NgChoice {
            message: ChatMessage,
        }
        #[derive(Deserialize)]
        struct NgResp {
            choices: Vec<NgChoice>,
        }

        let resp = self
            .http
            .post(&url)
            .bearer_auth(&key)
            .json(&NgReq {
                model: &nanogpt_model,
                messages,
            })
            .send()
            .await
            .context("failed connecting to NanoGPT")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("nanogpt", &err_text);
            }
            return Err(anyhow!("NanoGPT returned HTTP {}: {}", status, err_text));
        }
        let body: NgResp = resp.json().await?;
        body.choices
            .into_iter()
            .next()
            .map(|c| c.message.content.trim().to_string())
            .ok_or_else(|| anyhow!("NanoGPT returned empty choices"))
    }

    /// Pre-warm the persistent Kokoro-82M ONNX TTS worker in the background so the first voice turn has zero cold-start.
    pub async fn warm_kokoro(&self) {
        let mut guard = self.kokoro_worker.lock().await;
        if guard.is_none() {
            if let Ok(worker) = self.spawn_kokoro_worker() {
                *guard = Some(worker);
                info!("warm Kokoro-82M TTS worker spawned");
            }
        }
    }

    fn spawn_kokoro_worker(&self) -> Result<WarmKokoroWorker> {
        let py = self
            .kokoro_python
            .as_ref()
            .ok_or_else(|| anyhow!("kokoro venv python not found"))?;
        let model_dir = self
            .kokoro_model_dir
            .as_ref()
            .ok_or_else(|| anyhow!("kokoro models dir not found"))?;
        let (supervisor_id, mut child) = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceTts, "kokoro-warm-worker", py)
            .arg("-u")
            .arg("-c")
            .arg(KOKORO_WORKER_PY)
            .arg(model_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .context("failed to spawn warm kokoro worker")?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("missing kokoro worker stdin"))?;
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| anyhow!("missing kokoro worker stdout"))?,
        );
        Ok(WarmKokoroWorker {
            supervisor_id,
            _child: child,
            stdin,
            stdout,
        })
    }

    /// Synthesize raw 24kHz PCM16LE bytes using the warm persistent Kokoro-82M worker (zero cold start, zero temp files).
    async fn synthesize_kokoro_pcm(&self, text: &str) -> Result<Vec<u8>> {
        let mut guard = self.kokoro_worker.lock().await;
        if guard.is_none() {
            *guard = Some(self.spawn_kokoro_worker()?);
        }
        let req = serde_json::json!({
            "text": text,
            "voice": self.kokoro_voice,
            "speed": 1.0
        })
        .to_string();

        let attempt = async {
            let worker = guard.as_mut().ok_or_else(|| anyhow!("no kokoro worker"))?;
            worker.stdin.write_all(req.as_bytes()).await?;
            worker.stdin.write_all(b"\n").await?;
            worker.stdin.flush().await?;
            let mut len_buf = [0u8; 4];
            worker.stdout.read_exact(&mut len_buf).await?;
            let pcm_len = u32::from_be_bytes(len_buf) as usize;
            if pcm_len == 0 {
                return Err(anyhow!("warm kokoro worker returned empty PCM"));
            }
            let mut pcm = vec![0u8; pcm_len];
            worker.stdout.read_exact(&mut pcm).await?;
            Ok(pcm)
        }
        .await;

        if attempt.is_err() {
            // Reset dead worker so next call respawns cleanly
            *guard = None;
        }
        attempt
    }

    async fn synthesize_speech(&self, text: &str, out_wav: &Path) -> Result<()> {
        // Primary local: Kokoro-82M via kokoro-say -v <voice> -o <out.wav> <text>
        let kokoro_res = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceTts, "kokoro-tts", &self.kokoro_bin)
            .args([
                "-v",
                &self.kokoro_voice,
                "-o",
                out_wav.to_str().unwrap(),
                text,
            ])
            .output()
            .await;

        if let Ok(out) = kokoro_res {
            if out.status.success() && out_wav.exists() {
                return Ok(());
            }
            warn!(
                stderr = %String::from_utf8_lossy(&out.stderr),
                "kokoro-say failed, trying fallback TTS"
            );
        }

        // Fallback 1 (Linux IoT): espeak-ng
        if let Ok(out) = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceTts, "espeak-ng-tts", "espeak-ng")
            .args(["-w", out_wav.to_str().unwrap(), text])
            .output()
            .await
        {
            if out.status.success() && out_wav.exists() {
                return Ok(());
            }
        }

        // Fallback 2 (macOS): say -> wav
        let out = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceTts, "macos-say-tts", "say")
            .args([
                "--data-format=LEI16@22050",
                "-o",
                out_wav.to_str().unwrap(),
                text,
            ])
            .output()
            .await
            .context("all TTS engines (kokoro-say, espeak-ng, say) failed")?;

        if !out.status.success() {
            return Err(anyhow!(
                "TTS fallback failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    }

    /// Fast PCM energy gate on 16kHz 16-bit mono WAV so pure silence/mic clicks never reach Whisper.
    fn wav_has_speech(wav_path: &Path) -> bool {
        let bytes = match std::fs::read(wav_path) {
            Ok(b) => b,
            Err(_) => return true,
        };
        // Locate WAV "data" chunk (fallback to 44-byte canonical header)
        let pcm = if let Some(pos) = bytes.windows(4).position(|w| w == b"data") {
            let start = pos + 8;
            if start < bytes.len() {
                &bytes[start..]
            } else {
                return false;
            }
        } else if bytes.len() > 44 {
            &bytes[44..]
        } else {
            return false;
        };

        let sample_count = pcm.len() / 2;
        // Require at least 200ms of audio at 16kHz (3200 samples)
        if sample_count < 3200 {
            return false;
        }

        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for chunk in pcm.chunks_exact(2) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0;
            let abs = s.abs();
            if abs > peak {
                peak = abs;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / sample_count as f64).sqrt() as f32;
        rms >= 0.005 || peak >= 0.03
    }

    /// Filter out classic Whisper silence/noise hallucinations (phantom Japanese/CJK/Cyrillic,
    /// YouTube subtitle boilerplate, and repetitive token loops).
    fn sanitize_transcript(&self, raw: &str) -> String {
        Self::filter_hallucination(raw, &self.stt_language)
    }

    fn filter_hallucination(raw: &str, lang: &str) -> String {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return String::new();
        }

        // 1. Drop phantom CJK / Cyrillic hallucinations when STT is locked to English/Latin
        let lock_latin = lang.eq_ignore_ascii_case("en")
            || lang.eq_ignore_ascii_case("es")
            || lang.eq_ignore_ascii_case("fr")
            || lang.eq_ignore_ascii_case("de")
            || lang.eq_ignore_ascii_case("pt");
        if lock_latin {
            let mut alpha_total = 0usize;
            let mut non_latin_phantom = 0usize;
            for ch in trimmed.chars() {
                if ch.is_alphabetic() {
                    alpha_total += 1;
                    let cp = ch as u32;
                    let is_cjk_or_kana = (0x3040..=0x30FF).contains(&cp) // Hiragana + Katakana
                        || (0x4E00..=0x9FFF).contains(&cp) // CJK Unified Ideographs
                        || (0xAC00..=0xD7AF).contains(&cp) // Hangul
                        || (0x3400..=0x4DBF).contains(&cp); // CJK Ext A
                    let is_cyrillic = (0x0400..=0x04FF).contains(&cp);
                    if is_cjk_or_kana || is_cyrillic {
                        non_latin_phantom += 1;
                    }
                }
            }
            if alpha_total == 0 {
                return String::new();
            }
            if non_latin_phantom * 4 >= alpha_total {
                warn!(
                    transcript = %trimmed,
                    non_latin_phantom,
                    alpha_total,
                    "dropped phantom non-Latin Whisper hallucination"
                );
                return String::new();
            }
        }

        // 2. Drop known Whisper silence-hallucination boilerplate phrases
        let normalized: String = trimmed
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || c.is_whitespace())
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");

        const PHANTOM_EXACT: &[&str] = &[
            "thank you for watching",
            "thanks for watching",
            "thank you for watching my video",
            "thanks for watching my video",
            "thank you for watching this video",
            "please subscribe",
            "subscribe to my channel",
            "like and subscribe",
            "subtitles by the amaraorg community",
            "amaraorg",
            "you",
            "bye",
            "thank you",
            "thanks",
            "ご視聴ありがとうございました",
            "私のビデオを見てくれてありがとう",
            "チャンネル登録よろしくお願いします",
            "字幕提供",
        ];
        if PHANTOM_EXACT.contains(&normalized.as_str()) {
            warn!(transcript = %trimmed, "dropped known Whisper boilerplate hallucination");
            return String::new();
        }

        // 3. Drop severe repetition loops (same token repeated 4+ times in a row)
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() >= 4 {
            let mut run = 1usize;
            for i in 1..tokens.len() {
                if tokens[i].eq_ignore_ascii_case(tokens[i - 1]) {
                    run += 1;
                    if run >= 4 {
                        warn!(transcript = %trimmed, "dropped repetitive Whisper hallucination loop");
                        return String::new();
                    }
                } else {
                    run = 1;
                }
            }
        }

        trimmed.to_string()
    }

    fn detect_whisper_native_ext(bytes: &[u8]) -> Option<&'static str> {
        if bytes.len() < 12 {
            return None;
        }
        if &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Some("wav");
        }
        if bytes[0..4] == [0x1a, 0x45, 0xdf, 0xa3] {
            return Some("webm");
        }
        if &bytes[4..8] == b"ftyp" {
            return Some("mp4");
        }
        None
    }

    pub async fn notify_new_session(
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) {
        for (kind, payload) in [(1, r#"{"type":"new_session"}"#), (3, r#"{"type":"done"}"#)] {
            let _ = tx.send(Ok(Self::frame_packet(kind, payload.as_bytes()))).await;
        }
    }

    fn frame_packet(kind: u8, payload: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(5 + payload.len());
        buf.put_u8(kind);
        buf.put_u32(payload.len() as u32);
        buf.put_slice(payload);
        buf.freeze()
    }

    pub fn resolve_openai_voice<'a>(&'a self, requested: Option<&'a str>) -> &'a str {
        const VALID: &[&str] = &[
            "alloy", "ash", "ballad", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer", "verse",
        ];
        if let Some(v) = requested.map(|s| s.trim()) {
            if let Some(&matched) = VALID.iter().find(|&&x| x.eq_ignore_ascii_case(v)) {
                return matched;
            }
        }
        &self.openai_tts_voice
    }

    pub fn resolve_kokoro_voice<'a>(&'a self, requested: Option<&'a str>) -> &'a str {
        const VALID: &[&str] = &[
            "af_heart", "af_bella", "af_nova", "af_sky", "am_adam", "am_michael", "bf_emma", "bm_george",
        ];
        if let Some(v) = requested.map(|s| s.trim()) {
            if let Some(&matched) = VALID.iter().find(|&&x| x.eq_ignore_ascii_case(v)) {
                return matched;
            }
        }
        &self.kokoro_voice
    }

    /// Ultra-low-latency streaming voice turn:
    ///   1. Fast-path STT (skips ffmpeg & Python subprocess for native WAV/WebM/MP4 when OpenAI is active)
    ///   2. Streams LLM tokens (OpenAI SSE or Ollama NDJSON)
    ///   3. Flushes on first clause/sentence boundary -> streams 24kHz 16-bit LE mono PCM audio chunks
    /// Framed binary protocol: [u8 kind][u32 BE len][payload]
    ///   kind=1 JSON metadata, kind=2 raw 24kHz PCM16LE audio, kind=3 done JSON
    pub async fn run_streaming_voice_turn(
        &self,
        audio_bytes: &[u8],
        voice_override: Option<&str>,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<()> {
        let transcript = self.transcribe_audio_bytes(audio_bytes).await?;
        if transcript.trim().is_empty() {
            let done = serde_json::json!({"type":"empty"}).to_string();
            let _ = tx.send(Ok(Self::frame_packet(3, done.as_bytes()))).await;
            return Ok(());
        }

        if new_session_command(&transcript) {
            self.reset_history().await;
            Self::notify_new_session(tx).await;
            return Ok(());
        }

        let meta = serde_json::json!({"type":"transcript","text":transcript}).to_string();
        let _ = tx.send(Ok(Self::frame_packet(1, meta.as_bytes()))).await;

        let mut messages = vec![ChatMessage {
            role: "system".to_string(),
            content: self.system_prompt_with_listening(),
        }];
        {
            let hist = self.history.lock().await;
            for msg in hist.iter() {
                messages.push(msg.clone());
            }
        }
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: transcript.clone(),
        });

        // Stream LLM tokens -> sentence chunks -> concurrent PCM TTS
        let _tts_guard = self.begin_tts_playback();
        let (sent_tx, mut sent_rx) = tokio::sync::mpsc::channel::<String>(16);
        let full_reply = if self.active_openai_key().is_some() {
            let llm_fut = self.stream_openai_sentences(&messages, sent_tx);
            let tts_fut = async {
                let mut use_local_fallback = false;
                let mut barge_rx = self.subscribe_barge_in();
                loop {
                    if tx.is_closed() || self.is_barge_in_triggered() {
                        break;
                    }
                    let sentence = tokio::select! {
                        biased;
                        ev = barge_rx.recv() => {
                            self.emit_barge_in_duck_and_notify(None, ev.ok(), tx).await;
                            break;
                        }
                        maybe_sent = sent_rx.recv() => match maybe_sent {
                            Some(s) => s,
                            None => break,
                        }
                    };
                    if tx.is_closed() || self.is_barge_in_triggered() {
                        break;
                    }
                    let delta = serde_json::json!({"type":"sentence","text":sentence}).to_string();
                    if tx.send(Ok(Self::frame_packet(1, delta.as_bytes()))).await.is_err() {
                        break;
                    }
                    if !use_local_fallback {
                        if let Err(e) = self.stream_openai_pcm(&sentence, voice_override, tx).await {
                            warn!(error = %e, "streaming OpenAI PCM TTS failed; falling back to local Kokoro-82M");
                            use_local_fallback = true;
                            if self.stream_local_tts_pcm(&sentence, tx).await {
                                break;
                            }
                        }
                    } else if self.stream_local_tts_pcm(&sentence, tx).await {
                        break;
                    }
                    if self.is_barge_in_triggered() {
                        break;
                    }
                }
            };
            let (llm_res, _) = tokio::join!(llm_fut, tts_fut);
            llm_res?
        } else {
            drop(sent_tx);
            let reply = self.generate_reply(&transcript).await?;
            let _ = self.stream_local_tts_pcm(&reply, tx).await;
            reply
        };

        let interrupted = self.is_barge_in_triggered();
        {
            let mut hist = self.history.lock().await;
            hist.push_back(ChatMessage {
                role: "user".to_string(),
                content: transcript.clone(),
            });
            hist.push_back(ChatMessage {
                role: "assistant".to_string(),
                content: full_reply.clone(),
            });
            while hist.len() > 14 {
                hist.pop_front();
            }
        }
        self.archive_turn(&transcript, &full_reply);

        let done = serde_json::json!({
            "type": "done",
            "transcript": transcript,
            "reply": full_reply,
            "interrupted": interrupted
        })
        .to_string();
        let _ = tx.send(Ok(Self::frame_packet(3, done.as_bytes()))).await;
        Ok(())
    }

    async fn stream_openai_sentences(
        &self,
        messages: &[ChatMessage],
        sent_tx: tokio::sync::mpsc::Sender<String>,
    ) -> Result<String> {
        let key = self
            .active_openai_key()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set or OpenAI provider not active"))?;
        let openai_model = self.llm.read().unwrap().openai_model.clone();

        #[derive(Serialize)]
        struct StreamReq<'a> {
            model: &'a str,
            messages: &'a [ChatMessage],
            max_tokens: u32,
            stream: bool,
        }

        let resp = self
            .http
            .post("https://api.openai.com/v1/chat/completions")
            .bearer_auth(&key)
            .json(&StreamReq {
                model: &openai_model,
                messages,
                max_tokens: 130,
                stream: true,
            })
            .send()
            .await
            .context("failed connecting to OpenAI Chat Stream API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openai", &err_text);
            }
            return Err(anyhow!("OpenAI Chat Stream HTTP {}: {}", status, err_text));
        }

        let mut stream = resp.bytes_stream();
        let mut barge_rx = self.subscribe_barge_in();
        let mut line_buf = String::new();
        let mut cur_sentence = String::new();
        let mut full_reply = String::new();

        loop {
            if self.is_barge_in_triggered() {
                break;
            }
            let chunk = tokio::select! {
                biased;
                _ = barge_rx.recv() => break,
                next_item = stream.next() => match next_item {
                    Some(Ok(c)) => c,
                    Some(Err(e)) => return Err(e.into()),
                    None => break,
                }
            };
            line_buf.push_str(&String::from_utf8_lossy(&chunk));
            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim().to_string();
                line_buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data == "[DONE]" {
                    break;
                }
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                    if let Some(tok) = v
                        .pointer("/choices/0/delta/content")
                        .and_then(|c| c.as_str())
                    {
                        full_reply.push_str(tok);
                        cur_sentence.push_str(tok);

                        let trimmed = cur_sentence.trim();
                        let word_count = trimmed.split_whitespace().count();
                        let ends_sentence = trimmed.ends_with('.')
                            || trimmed.ends_with('!')
                            || trimmed.ends_with('?')
                            || (word_count >= 6
                                && (trimmed.ends_with(',')
                                    || trimmed.ends_with(';')
                                    || trimmed.ends_with(':')
                                    || trimmed.ends_with('—')));

                        if ends_sentence && !trimmed.is_empty() {
                            let _ = sent_tx.send(trimmed.to_string()).await;
                            cur_sentence.clear();
                        }
                    }
                }
            }
        }

        let rem = cur_sentence.trim().to_string();
        if !rem.is_empty() {
            let _ = sent_tx.send(rem).await;
        }
        Ok(full_reply.trim().to_string())
    }

    async fn stream_openai_pcm(
        &self,
        text: &str,
        voice_override: Option<&str>,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<()> {
        if self.is_barge_in_triggered() {
            return Ok(());
        }
        let mut barge_rx = self.subscribe_barge_in();
        let key = self
            .active_openai_key()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set or OpenAI provider not active"))?;

        #[derive(Serialize)]
        struct TtsReq<'a> {
            model: &'a str,
            voice: &'a str,
            input: &'a str,
            response_format: &'a str,
        }

        let voice_name = self.resolve_openai_voice(voice_override);
        let send_fut = self
            .http
            .post("https://api.openai.com/v1/audio/speech")
            .bearer_auth(key)
            .json(&TtsReq {
                model: "gpt-4o-mini-tts",
                voice: voice_name,
                input: text,
                response_format: "pcm",
            })
            .send();

        let resp = tokio::select! {
            biased;
            ev = barge_rx.recv() => {
                self.emit_barge_in_duck_and_notify(None, ev.ok(), tx).await;
                return Ok(());
            }
            res = send_fut => res.context("failed connecting to OpenAI PCM TTS API")?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openai", &err_text);
            }
            return Err(anyhow!("OpenAI PCM TTS HTTP {}: {}", status, err_text));
        }

        let mut stream = resp.bytes_stream();
        let mut leftover: Option<u8> = None;
        let mut last_tail: Vec<u8> = Vec::new();
        loop {
            if self.is_barge_in_triggered() {
                self.emit_barge_in_duck_and_notify(
                    (!last_tail.is_empty()).then_some(last_tail.as_slice()),
                    None,
                    tx,
                )
                .await;
                break;
            }
            let chunk = tokio::select! {
                biased;
                ev = barge_rx.recv() => {
                    self.emit_barge_in_duck_and_notify(
                        (!last_tail.is_empty()).then_some(last_tail.as_slice()),
                        ev.ok(),
                        tx,
                    )
                    .await;
                    break;
                }
                next_item = stream.next() => match next_item {
                    Some(Ok(c)) => c,
                    Some(Err(e)) => return Err(e.into()),
                    None => break,
                }
            };
            if chunk.is_empty() {
                continue;
            }
            // Ensure every PCM16LE frame has an even byte count
            let mut merged = BytesMut::with_capacity(chunk.len() + 1);
            if let Some(b) = leftover.take() {
                merged.put_u8(b);
            }
            merged.put_slice(&chunk);
            if merged.len() % 2 == 1 {
                leftover = Some(merged.split_off(merged.len() - 1)[0]);
            }
            if !merged.is_empty() {
                if self.is_barge_in_triggered() {
                    self.emit_barge_in_duck_and_notify(Some(&merged), None, tx).await;
                    break;
                }
                let tail_start = merged.len().saturating_sub(960);
                let tail_aligned = tail_start - (tail_start % 2);
                last_tail.clear();
                last_tail.extend_from_slice(&merged[tail_aligned..]);

                let send_ok = tokio::select! {
                    biased;
                    ev = barge_rx.recv() => {
                        self.emit_barge_in_duck_and_notify(Some(&merged), ev.ok(), tx).await;
                        return Ok(());
                    }
                    res = tx.send(Ok(Self::frame_packet(2, &merged))) => res.is_ok(),
                };
                if !send_ok {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Stream raw 24kHz PCM16LE bytes in 40ms (1920-byte) frames while watching the barge-in signal.
    /// Returns `true` if aborted early due to barge-in.
    async fn stream_pcm_chunks_with_barge_in(
        &self,
        pcm: &[u8],
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
        barge_rx: &mut broadcast::Receiver<BargeInEvent>,
        pace_chunk_ms: Option<u64>,
    ) -> bool {
        // 1920 bytes = 960 samples = 40ms at 24kHz 16-bit mono PCM (well under 150ms barge-in budget)
        const CHUNK_BYTES: usize = 1920;
        for chunk in pcm.chunks(CHUNK_BYTES) {
            if self.is_barge_in_triggered() {
                let ev = barge_rx.try_recv().ok();
                self.emit_barge_in_duck_and_notify(Some(chunk), ev, tx).await;
                return true;
            }
            if let Ok(ev) = barge_rx.try_recv() {
                self.emit_barge_in_duck_and_notify(Some(chunk), Some(ev), tx).await;
                return true;
            }
            let sent = tokio::select! {
                biased;
                ev = barge_rx.recv() => {
                    self.emit_barge_in_duck_and_notify(Some(chunk), ev.ok(), tx).await;
                    return true;
                }
                res = tx.send(Ok(Self::frame_packet(2, chunk))) => res.is_ok(),
            };
            if !sent {
                return false;
            }
            if let Some(ms) = pace_chunk_ms.filter(|&m| m > 0) {
                tokio::select! {
                    biased;
                    ev = barge_rx.recv() => {
                        self.emit_barge_in_duck_and_notify(Some(chunk), ev.ok(), tx).await;
                        return true;
                    }
                    _ = tokio::time::sleep(std::time::Duration::from_millis(ms)) => {}
                }
            }
        }
        false
    }

    /// Stream an already-generated agent reply sentence-by-sentence as 24kHz PCM audio frames.
    /// Returns `true` if aborted early due to VAD barge-in.
    async fn stream_local_tts_pcm(
        &self,
        sentence: &str,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> bool {
        self.stream_local_tts_pcm_paced(sentence, tx, None).await
    }

    async fn stream_local_tts_pcm_paced(
        &self,
        sentence: &str,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
        pace_chunk_ms: Option<u64>,
    ) -> bool {
        if self.is_barge_in_triggered() {
            return true;
        }
        let mut barge_rx = self.subscribe_barge_in();
        let synth_fut = async {
            match self.synthesize_kokoro_pcm(sentence).await {
                Ok(pcm) => Ok(pcm),
                Err(kokoro_err) => {
                    warn!(error = %kokoro_err, "warm Kokoro-82M worker failed; falling back to CLI WAV TTS");
                    self.synthesize_reply_wav(sentence).await.map(|wav| {
                        if wav.len() > 44 && &wav[0..4] == b"RIFF" {
                            wav[44..].to_vec()
                        } else {
                            wav
                        }
                    })
                }
            }
        };

        let pcm_res = tokio::select! {
            biased;
            ev = barge_rx.recv() => {
                self.emit_barge_in_duck_and_notify(None, ev.ok(), tx).await;
                return true;
            }
            res = synth_fut => res,
        };

        match pcm_res {
            Ok(pcm) => {
                self.stream_pcm_chunks_with_barge_in(&pcm, tx, &mut barge_rx, pace_chunk_ms)
                    .await
            }
            Err(e) => {
                warn!(error = %e, "local TTS synthesis failed for sentence");
                false
            }
        }
    }

    pub async fn stream_text_reply_pcm(
        &self,
        transcript: &str,
        reply_text: &str,
        voice_override: Option<&str>,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<()> {
        self.stream_text_reply_pcm_with_pacing(transcript, reply_text, voice_override, tx, None)
            .await
    }

    pub async fn stream_text_reply_pcm_with_pacing(
        &self,
        transcript: &str,
        reply_text: &str,
        voice_override: Option<&str>,
        tx: &tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
        pace_chunk_ms: Option<u64>,
    ) -> Result<()> {
        let _tts_guard = self.begin_tts_playback();
        let meta = serde_json::json!({"type":"transcript","text":transcript}).to_string();
        let _ = tx.send(Ok(Self::frame_packet(1, meta.as_bytes()))).await;

        let sentences: Vec<String> = reply_text
            .split_inclusive(|c| c == '.' || c == '!' || c == '?')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let chunks = if sentences.is_empty() {
            vec![reply_text.trim().to_string()]
        } else {
            sentences
        };

        let mut use_local_fallback = self.active_openai_key().is_none() || pace_chunk_ms.is_some();
        let mut interrupted = false;
        for sentence in chunks {
            if tx.is_closed() || self.is_barge_in_triggered() {
                interrupted = self.is_barge_in_triggered();
                break;
            }
            let delta = serde_json::json!({"type":"sentence","text":sentence}).to_string();
            if tx.send(Ok(Self::frame_packet(1, delta.as_bytes()))).await.is_err() {
                break;
            }
            if !use_local_fallback {
                if let Err(e) = self.stream_openai_pcm(&sentence, voice_override, tx).await {
                    warn!(error = %e, "streaming OpenAI PCM TTS failed for agent sentence; falling back to local Kokoro-82M");
                    use_local_fallback = true;
                    if self
                        .stream_local_tts_pcm_paced(&sentence, tx, pace_chunk_ms)
                        .await
                    {
                        interrupted = true;
                        break;
                    }
                }
            } else if self
                .stream_local_tts_pcm_paced(&sentence, tx, pace_chunk_ms)
                .await
            {
                interrupted = true;
                break;
            }
            if self.is_barge_in_triggered() {
                interrupted = true;
                break;
            }
        }

        self.archive_turn(transcript, reply_text);
        let done = if interrupted {
            let decision = self.current_duck_decision(None);
            serde_json::json!({
                "type": "done",
                "transcript": transcript,
                "reply": reply_text,
                "interrupted": true,
                "ducking_db": decision.ducking_db
            })
        } else {
            serde_json::json!({
                "type": "done",
                "transcript": transcript,
                "reply": reply_text,
                "interrupted": false
            })
        }
        .to_string();
        let _ = tx.send(Ok(Self::frame_packet(3, done.as_bytes()))).await;
        Ok(())
    }

    /// Mint a short-lived ephemeral OpenAI Realtime WebRTC session token
    /// so the browser can connect directly over WebRTC (~350ms TTFA) without seeing OPENAI_API_KEY.
    pub async fn create_realtime_session(
        &self,
        voice_override: Option<&str>,
        instructions_override: Option<&str>,
        tools: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        let key = self
            .active_openai_key()
            .ok_or_else(|| anyhow!("OpenAI provider not active or OPENAI_API_KEY not configured"))?;

        let voice_name = self.resolve_openai_voice(voice_override);
        let instructions = instructions_override.map(|s| s.to_string()).unwrap_or_else(|| self.system_prompt_with_listening());
        let mut session = serde_json::json!({
            "type": "realtime",
            "model": "gpt-realtime",
            "instructions": instructions,
            "audio": {
                "input": {
                    "transcription": {
                        "model": "gpt-4o-mini-transcribe"
                    },
                    "noise_reduction": {
                        "type": "near_field"
                    },
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.52,
                        "prefix_padding_ms": 180,
                        "silence_duration_ms": 350,
                        "interrupt_response": true,
                        "create_response": true
                    }
                },
                "output": {
                    "voice": voice_name
                }
            }
        });
        if let Some(t) = tools {
            if let Some(obj) = session.as_object_mut() {
                obj.insert("tools".to_string(), t);
                obj.insert("tool_choice".to_string(), serde_json::json!("auto"));
            }
        }
        let body = serde_json::json!({ "session": session });

        let resp = self
            .http
            .post("https://api.openai.com/v1/realtime/client_secrets")
            .bearer_auth(key)
            .json(&body)
            .send()
            .await
            .context("failed connecting to OpenAI Realtime client_secrets API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            if Self::is_out_of_credits_response(status, &err_text) {
                self.trip_out_of_credits("openai", &err_text);
            }
            return Err(anyhow!("OpenAI Realtime HTTP {}: {}", status, err_text));
        }
        let json: serde_json::Value = resp.json().await?;
        Ok(json)
    }
}

#[cfg(test)]
mod tests {
    use super::VoiceEngine;

    #[test]
    fn filters_phantom_japanese_and_russian_hallucinations() {
        assert_eq!(
            VoiceEngine::filter_hallucination("私のビデオを見てくれてありがとう!", "en"),
            ""
        );
        assert_eq!(
            VoiceEngine::filter_hallucination(
                "132room temperature room temperature forgotten foam kelley メーメーン 砂糖 もえろ 焼酎 メル リリー メルリリー メルリリー メルリリー メルリリー",
                "en"
            ),
            ""
        );
        assert_eq!(
            VoiceEngine::filter_hallucination("Нормально.", "en"),
            ""
        );
        assert_eq!(
            VoiceEngine::filter_hallucination("Thank you for watching!", "en"),
            ""
        );
    }

    #[test]
    fn preserves_real_english_and_spanglish_speech() {
        assert_eq!(
            VoiceEngine::filter_hallucination("Can you hear me?", "en"),
            "Can you hear me?"
        );
        assert_eq!(
            VoiceEngine::filter_hallucination("Claro, puedo hablar en Spanglish.", "en"),
            "Claro, puedo hablar en Spanglish."
        );
    }

    #[test]
    fn detects_out_of_credits_responses() {
        assert!(VoiceEngine::is_out_of_credits_response(
            reqwest::StatusCode::PAYMENT_REQUIRED,
            "payment required"
        ));
        assert!(VoiceEngine::is_out_of_credits_response(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}"#
        ));
        assert!(!VoiceEngine::is_out_of_credits_response(
            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
            "transient backend failure"
        ));
    }

    #[tokio::test]
    async fn barge_in_aborts_pcm_stream_within_150ms_with_adaptive_duck() {
        let dir = std::env::temp_dir().join(format!("fieldlog_barge_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let engine = std::sync::Arc::new(VoiceEngine::from_env(&dir));
        let router = crate::audio_routing::new_shared_audio_router();
        engine.attach_audio_router(std::sync::Arc::clone(&router));

        // 2 seconds of 24kHz 16-bit mono PCM (96000 bytes)
        let mut pcm = Vec::with_capacity(96000);
        for _ in 0..48000 {
            pcm.extend_from_slice(&12000_i16.to_le_bytes());
        }

        let (tx, mut rx) = tokio::sync::mpsc::channel(32);
        let eng_stream = std::sync::Arc::clone(&engine);
        let stream_task = tokio::spawn(async move {
            let _guard = eng_stream.begin_tts_playback();
            let mut barge_rx = eng_stream.subscribe_barge_in();
            eng_stream
                .stream_pcm_chunks_with_barge_in(&pcm, &tx, &mut barge_rx, Some(25))
                .await
        });

        // Wait for at least 2 PCM chunks to arrive before firing barge-in
        let mut pre_chunks = 0usize;
        while pre_chunks < 2 {
            let pkt = rx.recv().await.expect("expected initial PCM packet").unwrap();
            if pkt[0] == 2 {
                pre_chunks += 1;
            }
        }

        let t_inject = std::time::Instant::now();
        let decision = engine.trigger_barge_in(0.85).expect("expected AdaptiveDecision");
        assert!(decision.ducking_db < 0.0, "expected negative ducking_db");

        let mut saw_barge_in_meta = false;
        let mut post_chunks = 0usize;
        while let Some(Ok(pkt)) = rx.recv().await {
            if pkt[0] == 1 {
                let payload = &pkt[5..];
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(payload) {
                    if v.get("type").and_then(|t| t.as_str()) == Some("barge_in") {
                        saw_barge_in_meta = true;
                        assert!(v["ducking_db"].as_f64().unwrap_or(0.0) < 0.0);
                    }
                }
            } else if pkt[0] == 2 {
                post_chunks += 1;
            }
        }
        let elapsed_ms = t_inject.elapsed().as_millis();
        let aborted = stream_task.await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert!(aborted, "expected stream_pcm_chunks_with_barge_in to abort on barge-in");
        assert!(saw_barge_in_meta, "expected barge_in metadata event");
        assert!(post_chunks <= 2, "expected at most duck-fade tail after barge-in, got {post_chunks}");
        assert!(
            elapsed_ms < 150,
            "expected TTS halt within 150ms of barge-in, took {elapsed_ms}ms"
        );
    }
}

/// Only a complete spoken command may start a new conversation.
pub fn new_session_command(text: &str) -> bool {
    let words = text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ").to_lowercase();
    let words = words.strip_prefix("hey fieldlog ").or_else(|| words.strip_prefix("fieldlog "))
        .or_else(|| words.strip_prefix("hey field log ")).or_else(|| words.strip_prefix("field log "))
        .unwrap_or(&words);
    let words = words.strip_prefix("please ").unwrap_or(words);
    let words = words.strip_suffix(" please").unwrap_or(words);
    let command = words.strip_prefix("start a ").or_else(|| words.strip_prefix("start ")).unwrap_or(words);
    matches!(command, "new session" | "new conversation" | "new chat")
}

#[test]
fn spoken_session_command_is_standalone() {
    for text in ["New session.", "Start a new session!", "Hey Field Log, please start a new conversation.", "New chat please"] {
        assert!(new_session_command(text), "{text}");
    }
    for text in ["Don't start a new session", "How do I start a new session?", "start a new recording", "new session notes", "start a new session and email me", ""] {
        assert!(!new_session_command(text), "{text}");
    }
}

#[tokio::test]
#[ignore = "needs the local speaker runtime and a two-speaker audio fixture"]
async fn speaker_fixture() {
    let dir = std::env::temp_dir().join(Uuid::new_v4().to_string());
    tokio::fs::create_dir_all(&dir).await.unwrap();
    let engine = VoiceEngine::from_env(&dir);
    let dual = std::env::var("TEST_DUAL").is_ok();
    let sample = PathBuf::from(std::env::var("SPEAKER_FIXTURE").unwrap());
    let text = engine.transcribe_video_chunks(&[sample], Some("speakers"), dual).await.unwrap();
    let rows: Vec<_> = text.split("\n\n").collect();
    assert!(rows.len() >= 2);
    assert!(rows.windows(2).all(|pair| pair[0][..10] <= pair[1][..10]));
    if dual {
        assert!(text.contains("Mic · Speaker 1:") && text.contains("System · Speaker 1:"));
    } else {
        assert!(text.contains("Speaker 1:") && text.contains("Speaker 2:"));
    }
    tokio::fs::remove_dir_all(dir).await.unwrap();
}
