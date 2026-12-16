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
use tokio::process::Command;
use tokio::sync::Mutex;
use tracing::{info, warn};
use uuid::Uuid;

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

#[derive(Debug, Clone, Serialize)]
pub struct VoiceCapabilities {
    pub openai_configured: bool,
    pub openai_model: String,
    pub openai_tts_voice: String,
    pub whisper_bin: Option<String>,
    pub whisper_model: Option<String>,
    pub kokoro_bin: Option<String>,
    pub ollama_url: String,
    pub ollama_model: String,
    pub openrouter_configured: bool,
    pub music_separation_enabled: bool,
}

pub struct VoiceEngine {
    http: Client,
    history: Mutex<VecDeque<ChatMessage>>,
    transcripts_path: PathBuf,
    openai_key: Option<String>,
    openai_model: String,
    openai_tts_voice: String,
    ollama_url: String,
    ollama_model: String,
    openrouter_key: Option<String>,
    openrouter_model: String,
    prefer_cloud: bool,
    whisper_bin: String,
    whisper_model: Option<PathBuf>,
    stt_language: String,
    kokoro_bin: String,
    kokoro_voice: String,
    ffmpeg_bin: String,
    music_separation_enabled: bool,
    isolate_python: String,
    isolate_script: PathBuf,
    silero_model: PathBuf,
}

impl VoiceEngine {
    pub fn from_env(data_dir: &Path) -> Self {
        let openai_key = env::var("OPENAI_API_KEY").ok().filter(|s| !s.is_empty());
        let openai_model = env::var("OPENAI_MODEL")
            .unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let openai_tts_voice = env::var("OPENAI_TTS_VOICE")
            .unwrap_or_else(|_| "sage".to_string());

        let ollama_url = env::var("OLLAMA_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
        let ollama_model = env::var("OLLAMA_MODEL")
            .unwrap_or_else(|_| "qwen2.5:3b".to_string());
        let openrouter_key = env::var("OPENROUTER_API_KEY").ok().filter(|s| !s.is_empty());
        let openrouter_model = env::var("OPENROUTER_MODEL")
            .unwrap_or_else(|_| "meta-llama/llama-3.1-8b-instruct:free".to_string());
        let prefer_cloud = env::var("PREFER_CLOUD_LLM")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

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

        Self {
            http: Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .expect("reqwest client"),
            history: Mutex::new(VecDeque::with_capacity(16)),
            transcripts_path: data_dir.join("transcripts.jsonl"),
            openai_key,
            openai_model,
            openai_tts_voice,
            ollama_url,
            ollama_model,
            openrouter_key,
            openrouter_model,
            prefer_cloud,
            whisper_bin,
            whisper_model,
            stt_language,
            kokoro_bin,
            kokoro_voice,
            ffmpeg_bin,
            music_separation_enabled,
            isolate_python,
            isolate_script,
            silero_model,
        }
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

    pub fn capabilities(&self) -> VoiceCapabilities {
        VoiceCapabilities {
            openai_configured: self.openai_key.is_some(),
            openai_model: self.openai_model.clone(),
            openai_tts_voice: self.openai_tts_voice.clone(),
            whisper_bin: Some(self.whisper_bin.clone()),
            whisper_model: self
                .whisper_model
                .as_ref()
                .map(|p| p.display().to_string()),
            kokoro_bin: Some(self.kokoro_bin.clone()),
            ollama_url: self.ollama_url.clone(),
            ollama_model: self.ollama_model.clone(),
            openrouter_configured: self.openrouter_key.is_some(),
            music_separation_enabled: self.music_separation_enabled,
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

        let out = Command::new(&self.isolate_python)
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
        let text = if self.openai_key.is_some() && openai_stt != "local" {
            match self.transcribe_openai(wav_path, openai_stt).await {
                Ok(t) => t,
                Err(e) => {
                    warn!(error = %e, model = %openai_stt, "OpenAI segment STT failed, falling back to local whisper-cli");
                    self.transcribe_whisper(wav_path).await?
                }
            }
        } else {
            self.transcribe_whisper(wav_path).await?
        };
        Ok(self.sanitize_transcript(&text))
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

        let mut cmd = Command::new(&self.ffmpeg_bin);
        cmd.args(["-y", "-i", combined.to_str().unwrap(), "-vn"]);
        if !af.is_empty() {
            cmd.args(["-af", &af]);
        }
        cmd.args([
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
        ]);

        let ff_out = cmd
            .output()
            .await
            .context("failed to execute ffmpeg for video transcription")?;

        if !ff_out.status.success() {
            let err = String::from_utf8_lossy(&ff_out.stderr);
            return Err(anyhow!("ffmpeg audio extract failed: {}", err));
        }
        Ok(())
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

        let openai_stt = stt_model.unwrap_or("whisper-1");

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
        // Ultra-fast path for live voice turns: send native WAV/WebM/MP4 directly to OpenAI STT,
        // skipping ffmpeg + Python Silero subprocess startup (saves 1.5-3.0s per turn).
        if self.openai_key.is_some() {
            if let Some(ext) = Self::detect_whisper_native_ext(audio_bytes) {
                let native_path = tmp_dir.join(format!("input.{}", ext));
                tokio::fs::write(&native_path, audio_bytes).await?;
                if ext == "wav" && !Self::wav_has_speech(&native_path) {
                    info!("dropping silent/low-energy voice clip before STT");
                    return Ok(String::new());
                }
                match self.transcribe_openai(&native_path, "whisper-1").await {
                    Ok(raw) => return Ok(self.sanitize_transcript(&raw)),
                    Err(e) => {
                        warn!(error = %e, "OpenAI native-format STT failed, falling back to ffmpeg");
                    }
                }
            }
        }

        let raw_in = tmp_dir.join("input.bin");
        let wav_in = tmp_dir.join("input.wav");
        let wav_iso = tmp_dir.join("input_iso.wav");
        tokio::fs::write(&raw_in, audio_bytes).await?;

        let mut ff_cmd = Command::new(&self.ffmpeg_bin);
        ff_cmd.args(["-y", "-i", raw_in.to_str().unwrap()]);
        if self.music_separation_enabled {
            ff_cmd.args(["-af", SPEECH_ISOLATION_AF]);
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

        let Some(stt_target) = self.isolate_speech_for_stt(&wav_in, &wav_iso, 0.42).await else {
            info!("dropping music-only/silent voice clip before STT");
            return Ok(String::new());
        };

        let raw = if self.openai_key.is_some() {
            match self.transcribe_openai(&stt_target, "whisper-1").await {
                Ok(t) => t,
                Err(e) => {
                    warn!(error = %e, "OpenAI STT failed, falling back to local whisper-cli");
                    self.transcribe_whisper(&stt_target).await?
                }
            }
        } else {
            self.transcribe_whisper(&stt_target).await?
        };
        Ok(self.sanitize_transcript(&raw))
    }

    /// Synthesize spoken reply text -> WAV bytes (OpenAI TTS primary, local Kokoro-82M fallback).
    pub async fn synthesize_reply_wav(&self, reply_text: &str) -> Result<Vec<u8>> {
        if self.openai_key.is_some() {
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
        self.append_transcript(user, assistant);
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
        let ff_status = Command::new(&self.ffmpeg_bin)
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

        // 2. Transcribe (OpenAI Whisper API primary if configured -> local whisper-cli fallback)
        let raw_transcript = if self.openai_key.is_some() {
            match self.transcribe_openai(&wav_in, "whisper-1").await {
                Ok(t) => t,
                Err(e) => {
                    warn!(error = %e, "OpenAI STT failed, falling back to local whisper-cli");
                    self.transcribe_whisper(&wav_in).await?
                }
            }
        } else {
            self.transcribe_whisper(&wav_in).await?
        };
        let transcript = self.sanitize_transcript(&raw_transcript);
        info!(transcript = %transcript, "voice turn transcribed");

        if transcript.trim().is_empty() {
            return Ok(Vec::new());
        }

        let reply_text = self.generate_reply(&transcript).await?;
        info!(reply = %reply_text, "voice turn reply generated");

        // Archive transcript locally (hidden from zero-text UI, available for future search/sync)
        if !transcript.trim().is_empty() {
            self.append_transcript(&transcript, &reply_text);
        }

        // 3. Synthesize spoken response (OpenAI TTS primary if configured -> local Kokoro-82M fallback)
        if self.openai_key.is_some() {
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

    fn append_transcript(&self, user: &str, assistant: &str) {
        let entry = serde_json::json!({
            "timestamp": Utc::now().to_rfc3339(),
            "user": user,
            "assistant": assistant
        });
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.transcripts_path)
        {
            let _ = writeln!(f, "{}", entry);
        }
    }

    async fn transcribe_openai(&self, wav_path: &Path, model: &str) -> Result<String> {
        let key = self
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set"))?;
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
        // audio file part
        body.extend_from_slice(
            format!(
                "--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
                b = boundary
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

        let resp = self
            .http
            .post("https://api.openai.com/v1/audio/transcriptions")
            .bearer_auth(key)
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={}", boundary),
            )
            .body(body)
            .send()
            .await
            .context("failed connecting to OpenAI Transcriptions API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("OpenAI STT HTTP {}: {}", status, err_text));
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
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set"))?;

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
            .bearer_auth(key)
            .json(&OaiReq {
                model: &self.openai_model,
                messages,
                max_tokens: 180,
            })
            .send()
            .await
            .context("failed connecting to OpenAI Chat API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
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
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set"))?;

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

        let mut cmd = Command::new(&self.whisper_bin);
        cmd.args([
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
        ]);
        if !self.stt_language.eq_ignore_ascii_case("auto") {
            cmd.args(["-l", &self.stt_language]);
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
            content: SYSTEM_PROMPT.to_string(),
        }];
        {
            let hist = self.history.lock().await;
            messages.extend(hist.iter().cloned());
        }
        messages.push(ChatMessage {
            role: "user".to_string(),
            content: user_text.to_string(),
        });

        let reply = if self.openai_key.is_some() {
            match self.call_openai_chat(&messages).await {
                Ok(r) => r,
                Err(e) => {
                    warn!(error = %e, "OpenAI Chat failed, falling back to local Ollama");
                    self.call_ollama(&messages).await?
                }
            }
        } else if self.prefer_cloud && self.openrouter_key.is_some() {
            match self.call_openrouter(&messages).await {
                Ok(r) => r,
                Err(e) => {
                    warn!(error = %e, "OpenRouter failed, falling back to local Ollama");
                    self.call_ollama(&messages).await?
                }
            }
        } else {
            match self.call_ollama(&messages).await {
                Ok(r) => r,
                Err(e) => {
                    if self.openrouter_key.is_some() {
                        warn!(error = %e, "Ollama failed, falling back to OpenRouter");
                        self.call_openrouter(&messages).await?
                    } else {
                        return Err(e);
                    }
                }
            }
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
        let resp = self
            .http
            .post(&url)
            .json(&OllamaReq {
                model: &self.ollama_model,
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
            .openrouter_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENROUTER_API_KEY not set"))?;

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
            .bearer_auth(key)
            .json(&OrReq {
                model: &self.openrouter_model,
                messages,
            })
            .send()
            .await
            .context("failed connecting to OpenRouter")?;

        if !resp.status().is_success() {
            return Err(anyhow!("OpenRouter returned HTTP {}", resp.status()));
        }
        let body: OrResp = resp.json().await?;
        body.choices
            .into_iter()
            .next()
            .map(|c| c.message.content.trim().to_string())
            .ok_or_else(|| anyhow!("OpenRouter returned empty choices"))
    }

    async fn synthesize_speech(&self, text: &str, out_wav: &Path) -> Result<()> {
        // Primary local: Kokoro-82M via kokoro-say -v <voice> -o <out.wav> <text>
        let kokoro_res = Command::new(&self.kokoro_bin)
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
        if let Ok(out) = Command::new("espeak-ng")
            .args(["-w", out_wav.to_str().unwrap(), text])
            .output()
            .await
        {
            if out.status.success() && out_wav.exists() {
                return Ok(());
            }
        }

        // Fallback 2 (macOS): say -> wav
        let out = Command::new("say")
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

        let meta = serde_json::json!({"type":"transcript","text":transcript}).to_string();
        let _ = tx.send(Ok(Self::frame_packet(1, meta.as_bytes()))).await;

        let mut messages = vec![ChatMessage {
            role: "system".to_string(),
            content: SYSTEM_PROMPT.to_string(),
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
        let (sent_tx, mut sent_rx) = tokio::sync::mpsc::channel::<String>(16);
        let full_reply = if self.openai_key.is_some() {
            let llm_fut = self.stream_openai_sentences(&messages, sent_tx);
            let tts_fut = async {
                while let Some(sentence) = sent_rx.recv().await {
                    let delta = serde_json::json!({"type":"sentence","text":sentence}).to_string();
                    let _ = tx.send(Ok(Self::frame_packet(1, delta.as_bytes()))).await;
                    if let Err(e) = self.stream_openai_pcm(&sentence, voice_override, tx).await {
                        warn!(error = %e, "streaming PCM TTS failed for sentence");
                    }
                }
            };
            let (llm_res, _) = tokio::join!(llm_fut, tts_fut);
            llm_res?
        } else {
            drop(sent_tx);
            let reply = self.generate_reply(&transcript).await?;
            let wav = self.synthesize_reply_wav(&reply).await?;
            let pcm = if wav.len() > 44 && &wav[0..4] == b"RIFF" {
                &wav[44..]
            } else {
                &wav[..]
            };
            for chunk in pcm.chunks(8192) {
                let _ = tx.send(Ok(Self::frame_packet(2, chunk))).await;
            }
            reply
        };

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

        let done = serde_json::json!({"type":"done","transcript":transcript,"reply":full_reply}).to_string();
        let _ = tx.send(Ok(Self::frame_packet(3, done.as_bytes()))).await;
        Ok(())
    }

    async fn stream_openai_sentences(
        &self,
        messages: &[ChatMessage],
        sent_tx: tokio::sync::mpsc::Sender<String>,
    ) -> Result<String> {
        let key = self
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set"))?;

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
            .bearer_auth(key)
            .json(&StreamReq {
                model: &self.openai_model,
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
            return Err(anyhow!("OpenAI Chat Stream HTTP {}: {}", status, err_text));
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut cur_sentence = String::new();
        let mut full_reply = String::new();

        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res?;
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
        let key = self
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not set"))?;

        #[derive(Serialize)]
        struct TtsReq<'a> {
            model: &'a str,
            voice: &'a str,
            input: &'a str,
            response_format: &'a str,
        }

        let voice_name = self.resolve_openai_voice(voice_override);
        let resp = self
            .http
            .post("https://api.openai.com/v1/audio/speech")
            .bearer_auth(key)
            .json(&TtsReq {
                model: "gpt-4o-mini-tts",
                voice: voice_name,
                input: text,
                response_format: "pcm",
            })
            .send()
            .await
            .context("failed connecting to OpenAI PCM TTS API")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("OpenAI PCM TTS HTTP {}: {}", status, err_text));
        }

        let mut stream = resp.bytes_stream();
        let mut leftover: Option<u8> = None;
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res?;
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
                if tx.send(Ok(Self::frame_packet(2, &merged))).await.is_err() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Mint a short-lived ephemeral OpenAI Realtime WebRTC session token
    /// so the browser can connect directly over WebRTC (~350ms TTFA) without seeing OPENAI_API_KEY.
    pub async fn create_realtime_session(&self, voice_override: Option<&str>) -> Result<serde_json::Value> {
        let key = self
            .openai_key
            .as_deref()
            .ok_or_else(|| anyhow!("OPENAI_API_KEY not configured on server"))?;

        let voice_name = self.resolve_openai_voice(voice_override);
        let body = serde_json::json!({
            "session": {
                "type": "realtime",
                "model": "gpt-realtime",
                "instructions": SYSTEM_PROMPT,
                "audio": {
                    "output": {
                        "voice": voice_name
                    }
                }
            }
        });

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
}
