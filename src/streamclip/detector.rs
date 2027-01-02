use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use crate::streamclip::types::{SignalScores, SignalWeights, StreamMonitorConfig, WordTimestamp};
use anyhow::{Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde_json::{json, Value};
use std::env;
use std::path::{Path, PathBuf};
use tracing::{debug, warn};
use uuid::Uuid;

/// Multi-signal AI moment detector inspired by lxgic-clipper, clipstorm,
/// Aseiel/VideoHighlighter, opensource-clipping, and clipmint.
///
/// Combines:
/// 1. Audio spikes (FFmpeg volumedetect / ebur128 loudness & peak dB)
/// 2. Visual motion (FFmpeg scene-change detection)
/// 3. Speech semantics (Whisper transcription + local Ollama LLM hook scoring)
/// 4. Chat velocity (optional Twitch/Kick/YouTube chat-rate spike signal)
pub struct MomentDetector {
    pub ffmpeg_bin: String,
    pub whisper_cli_bin: String,
    pub http: Client,
}

impl MomentDetector {
    pub fn new(ffmpeg_bin: impl Into<String>) -> Self {
        let whisper_cli_bin = env::var("WHISPER_CLI_BIN")
            .unwrap_or_else(|_| "whisper-cli".to_string());
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .build()
            .expect("detector reqwest client");
        Self {
            ffmpeg_bin: ffmpeg_bin.into(),
            whisper_cli_bin,
            http,
        }
    }

    /// Analyze a single ring-buffer segment across all 4 signals and compute the composite score.
    pub async fn analyze_segment(
        &self,
        segment_path: &Path,
        config: &StreamMonitorConfig,
        chat_msgs_per_min: f32,
        transcript_override: Option<&str>,
    ) -> Result<(SignalScores, Vec<WordTimestamp>)> {
        let (audio_res, visual_res, speech_res) = tokio::join!(
            self.analyze_audio_loudness(segment_path),
            self.analyze_visual_motion(segment_path),
            self.transcribe_segment(segment_path, config, transcript_override),
        );

        let (audio_score, audio_peak_db, audio_lufs) = audio_res.unwrap_or((0.0, -60.0, -40.0));
        let (visual_score, scene_changes) = visual_res.unwrap_or((0.0, 0));
        let (transcript, words) = speech_res.unwrap_or_default();

        let (speech_score, hook_reason, suggested_caption) = self
            .score_transcript_hook(&transcript, config)
            .await;

        let chat_score = normalize_chat_velocity(chat_msgs_per_min);
        let composite_score = compute_composite_score(
            audio_score,
            visual_score,
            speech_score,
            chat_score,
            &config.weights,
            chat_msgs_per_min > 0.0,
        );
        let triggered = composite_score >= config.score_threshold;

        let scores = SignalScores {
            audio_score,
            audio_peak_db,
            audio_lufs,
            visual_score,
            scene_changes,
            speech_score,
            transcript,
            hook_reason,
            suggested_caption,
            chat_score,
            chat_msgs_per_min,
            composite_score,
            triggered,
            segment_path: segment_path.to_string_lossy().into_owned(),
            timestamp: Utc::now().to_rfc3339(),
        };

        Ok((scores, words))
    }

    /// Signal 1: Audio loudness & peak spike detection using FFmpeg `volumedetect` + `ebur128`.
    pub async fn analyze_audio_loudness(&self, segment_path: &Path) -> Result<(f32, f32, f32)> {
        let out = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "streamclip-audio-loudness", &self.ffmpeg_bin)
            .args([
                "-hide_banner",
                "-i",
                segment_path.to_str().unwrap_or_default(),
                "-vn",
                "-af",
                "volumedetect,ebur128=framelog=quiet",
                "-f",
                "null",
                "-",
            ])
            .output()
            .await
            .context("failed to run ffmpeg loudness analysis")?;

        let stderr = String::from_utf8_lossy(&out.stderr);
        let (peak_db, mean_db, lufs) = parse_ffmpeg_loudness(&stderr);
        let score = score_audio_metrics(peak_db, mean_db, lufs);
        debug!(peak_db, mean_db, lufs, score, "audio loudness analyzed");
        Ok((score, peak_db, lufs))
    }

    /// Signal 2: Visual motion / scene-change scoring using FFmpeg `select=gt(scene,0.22)`.
    pub async fn analyze_visual_motion(&self, segment_path: &Path) -> Result<(f32, u32)> {
        let out = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "streamclip-scene-detect", &self.ffmpeg_bin)
            .args([
                "-hide_banner",
                "-i",
                segment_path.to_str().unwrap_or_default(),
                "-an",
                "-vf",
                "select='gt(scene,0.22)',showinfo",
                "-vsync",
                "vfr",
                "-f",
                "null",
                "-",
            ])
            .output()
            .await
            .context("failed to run ffmpeg scene detection")?;

        let stderr = String::from_utf8_lossy(&out.stderr);
        let scene_changes = parse_scene_changes(&stderr);
        // 0 cuts -> 0.05, 1 cut -> 0.45, 2 cuts -> 0.72, 3+ cuts -> 0.88..1.0
        let score = match scene_changes {
            0 => 0.05,
            1 => 0.45,
            2 => 0.72,
            3 => 0.88,
            _ => 1.0,
        };
        debug!(scene_changes, score, "visual motion analyzed");
        Ok((score, scene_changes))
    }

    /// Signal 3a: Transcribe segment audio with local `whisper-cli` (word-level timestamps)
    /// or configured Whisper HTTP server.
    pub async fn transcribe_segment(
        &self,
        segment_path: &Path,
        config: &StreamMonitorConfig,
        transcript_override: Option<&str>,
    ) -> Result<(String, Vec<WordTimestamp>)> {
        if let Some(ov) = transcript_override {
            let trimmed = ov.trim().to_string();
            let words = synthesize_word_timestamps(&trimmed, 0.0, config.segment_duration_sec as f64);
            return Ok((trimmed, words));
        }

        let tmp_wav = env::temp_dir().join(format!("streamclip_asr_{}.wav", Uuid::new_v4()));
        let extract = ProcessSupervisor::global()
            .command(ProcessCategory::VoiceStt, "streamclip-extract-wav", &self.ffmpeg_bin)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                segment_path.to_str().unwrap_or_default(),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                tmp_wav.to_str().unwrap_or_default(),
            ])
            .output()
            .await;

        let Ok(ext_out) = extract else {
            return Ok((String::new(), Vec::new()));
        };
        if !ext_out.status.success() || !tmp_wav.exists() {
            let _ = tokio::fs::remove_file(&tmp_wav).await;
            return Ok((String::new(), Vec::new()));
        }

        // Try local whisper-cli with a discovered ggml model first
        if let Some(model_path) = resolve_whisper_model(config.whisper_model.as_deref()) {
            let json_prefix = tmp_wav.with_extension("whisper");
            let json_file = PathBuf::from(format!("{}.json", json_prefix.display()));
            let run = ProcessSupervisor::global()
                .command(ProcessCategory::VoiceStt, "streamclip-whisper-cli", &self.whisper_cli_bin)
                .args([
                    "-m",
                    model_path.to_str().unwrap_or_default(),
                    "-f",
                    tmp_wav.to_str().unwrap_or_default(),
                    "-ojf",
                    "-of",
                    json_prefix.to_str().unwrap_or_default(),
                    "-np",
                ])
                .output()
                .await;

            let _ = tokio::fs::remove_file(&tmp_wav).await;

            if let Ok(out) = run {
                if out.status.success() && json_file.exists() {
                    if let Ok(raw) = tokio::fs::read_to_string(&json_file).await {
                        let _ = tokio::fs::remove_file(&json_file).await;
                        let parsed = parse_whisper_json(&raw);
                        return Ok(parsed);
                    }
                }
            }
            let _ = tokio::fs::remove_file(&json_file).await;
        } else {
            let _ = tokio::fs::remove_file(&tmp_wav).await;
        }

        Ok((String::new(), Vec::new()))
    }

    /// Signal 3b: Score transcript hook strength using local Ollama LLM (with deterministic heuristic fallback).
    pub async fn score_transcript_hook(
        &self,
        transcript: &str,
        config: &StreamMonitorConfig,
    ) -> (f32, String, Option<String>) {
        let trimmed = transcript.trim();
        if trimmed.is_empty() {
            return (0.0, "no speech detected".to_string(), None);
        }

        let ollama_url = config
            .ollama_url
            .clone()
            .or_else(|| env::var("OLLAMA_URL").ok())
            .unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
        let ollama_model = config
            .ollama_model
            .clone()
            .or_else(|| env::var("FIELDLOG_OLLAMA_AGENT_MODEL").ok())
            .unwrap_or_else(|| "llama3.2".to_string());

        if !ollama_url.trim().is_empty() && !ollama_url.eq_ignore_ascii_case("off") {
            let prompt = format!(
                "You are a viral short-form video editor. Score this livestream transcript snippet for hook strength, emotional peak, and clip-worthiness.\n\
                Respond ONLY with valid JSON: {{\"score\": 0.0-1.0, \"reason\": \"short explanation\", \"caption\": \"punchy TikTok/Reels hook <= 120 chars\"}}\n\n\
                Transcript:\n\"{}\"",
                trimmed
            );
            let url = format!("{}/api/generate", ollama_url.trim_end_matches('/'));
            let body = json!({
                "model": ollama_model,
                "prompt": prompt,
                "stream": false,
                "format": "json",
            });

            if let Ok(resp) = self.http.post(&url).json(&body).send().await {
                if resp.status().is_success() {
                    if let Ok(v) = resp.json::<Value>().await {
                        if let Some(raw_text) = v["response"].as_str() {
                            if let Ok(parsed) = serde_json::from_str::<Value>(raw_text) {
                                let score = parsed["score"]
                                    .as_f64()
                                    .map(|s| (s as f32).clamp(0.0, 1.0))
                                    .unwrap_or_else(|| heuristic_hook_score(trimmed).0);
                                let reason = parsed["reason"]
                                    .as_str()
                                    .unwrap_or("LLM hook score")
                                    .to_string();
                                let caption = parsed["caption"]
                                    .as_str()
                                    .map(|s| s.trim().to_string())
                                    .filter(|s| !s.is_empty());
                                return (score, reason, caption);
                            }
                        }
                    }
                }
            } else {
                warn!("Ollama unreachable for hook scoring; using deterministic heuristic fallback");
            }
        }

        heuristic_hook_score(trimmed)
    }
}

/// Parse `max_volume`, `mean_volume`, and `I:` (LUFS) from FFmpeg stderr.
pub fn parse_ffmpeg_loudness(stderr: &str) -> (f32, f32, f32) {
    let mut peak_db = -60.0_f32;
    let mut mean_db = -50.0_f32;
    let mut lufs = -40.0_f32;

    for line in stderr.lines() {
        let l = line.trim();
        if let Some(rest) = l.split("max_volume:").nth(1) {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(v) = num.parse::<f32>() {
                    peak_db = v;
                }
            }
        } else if let Some(rest) = l.split("mean_volume:").nth(1) {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(v) = num.parse::<f32>() {
                    mean_db = v;
                }
            }
        } else if l.starts_with("I:") && l.contains("LUFS") {
            if let Some(num) = l.trim_start_matches("I:").split_whitespace().next() {
                if let Ok(v) = num.parse::<f32>() {
                    lufs = v;
                }
            }
        }
    }

    (peak_db, mean_db, lufs)
}

/// Normalize peak dB + loudness into a `0.0..=1.0` audio excitement score.
pub fn score_audio_metrics(peak_db: f32, mean_db: f32, lufs: f32) -> f32 {
    // Peak close to 0 dBFS => high energy; -40 dBFS => quiet
    let peak_norm = ((peak_db + 36.0) / 36.0).clamp(0.0, 1.0);
    // Integrated loudness: -14 LUFS is broadcast-hot; -36 LUFS is silent
    let lufs_norm = ((lufs + 36.0) / 24.0).clamp(0.0, 1.0);
    // Dynamic punch: peak - mean > 12 dB indicates sharp spike / shout / hype
    let crest_bonus = (((peak_db - mean_db) - 8.0) / 18.0).clamp(0.0, 0.25);
    (0.55 * peak_norm + 0.35 * lufs_norm + crest_bonus).clamp(0.0, 1.0)
}

/// Count scene-change frames emitted by FFmpeg `select='gt(scene,...)',showinfo`.
pub fn parse_scene_changes(stderr: &str) -> u32 {
    stderr
        .lines()
        .filter(|l| l.contains("Parsed_showinfo") && l.contains("pts_time:"))
        .count() as u32
}

/// Normalize chat velocity (messages per minute) into `0.0..=1.0`.
pub fn normalize_chat_velocity(msgs_per_min: f32) -> f32 {
    if msgs_per_min <= 0.0 {
        return 0.0;
    }
    (msgs_per_min / 60.0).clamp(0.0, 1.0)
}

/// Weighted multi-signal fusion. When chat isn't connected, its weight is redistributed
/// across audio/visual/speech so live streams without chat still trigger cleanly.
pub fn compute_composite_score(
    audio: f32,
    visual: f32,
    speech: f32,
    chat: f32,
    weights: &SignalWeights,
    has_chat: bool,
) -> f32 {
    let w_chat = if has_chat { weights.chat } else { 0.0 };
    let total_w = (weights.audio + weights.visual + weights.speech + w_chat).max(0.001);
    let raw = (weights.audio * audio
        + weights.visual * visual
        + weights.speech * speech
        + w_chat * chat)
        / total_w;
    // Boost when any single signal is an extreme peak (>= 0.90)
    let peak_boost = if audio >= 0.92 || speech >= 0.90 || chat >= 0.90 {
        0.12
    } else {
        0.0
    };
    (raw + peak_boost).clamp(0.0, 1.0)
}

/// Deterministic offline hook-strength scorer when Ollama is unavailable.
pub fn heuristic_hook_score(transcript: &str) -> (f32, String, Option<String>) {
    let lower = transcript.to_ascii_lowercase();
    let exclamations = transcript.matches('!').count() as f32;
    let questions = transcript.matches('?').count() as f32;
    let hook_phrases = [
        "no way",
        "oh my god",
        "wait a second",
        "let's go",
        "clip that",
        "insane",
        "crazy",
        "secret",
        "watch this",
        "holy",
        "unbelievable",
        "broke",
        "finally",
        "boom",
        "clutch",
        "viral",
    ];
    let matched: Vec<&str> = hook_phrases
        .iter()
        .copied()
        .filter(|p| lower.contains(p))
        .collect();

    let word_count = transcript.split_whitespace().count() as f32;
    let density = (word_count / 25.0).clamp(0.1, 0.35);
    let score = (density
        + (matched.len() as f32 * 0.24)
        + (exclamations * 0.12)
        + (questions * 0.08))
        .clamp(0.0, 1.0);

    let reason = if !matched.is_empty() {
        format!("hook keywords matched: {}", matched.join(", "))
    } else if exclamations > 0.0 {
        "high vocal excitement punctuation".to_string()
    } else {
        "speech energy heuristic".to_string()
    };

    let caption = transcript
        .split(|c| c == '.' || c == '!' || c == '?' || c == '\n')
        .map(str::trim)
        .find(|s| s.len() >= 8)
        .unwrap_or(transcript)
        .chars()
        .take(120)
        .collect::<String>();

    (score, reason, Some(caption))
}

/// Parse whisper.cpp `-ojf` JSON output into full transcript + word-level timestamps.
pub fn parse_whisper_json(raw: &str) -> (String, Vec<WordTimestamp>) {
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return (String::new(), Vec::new());
    };
    let mut full_text = Vec::new();
    let mut words = Vec::new();

    if let Some(arr) = val["transcription"].as_array() {
        for seg in arr {
            if let Some(t) = seg["text"].as_str() {
                let trimmed = t.trim();
                if !trimmed.is_empty() {
                    full_text.push(trimmed.to_string());
                }
            }
            if let Some(tokens) = seg["tokens"].as_array() {
                for tok in tokens {
                    let text = tok["text"].as_str().unwrap_or("").trim();
                    if text.is_empty() || text.starts_with('[') {
                        continue;
                    }
                    let start = tok["offsets"]["from"].as_f64().unwrap_or(0.0) / 1000.0;
                    let end = tok["offsets"]["to"].as_f64().unwrap_or(start + 0.25) / 1000.0;
                    words.push(WordTimestamp {
                        word: text.to_string(),
                        start_sec: start,
                        end_sec: end.max(start + 0.08),
                    });
                }
            }
        }
    }

    let joined = full_text.join(" ");
    if words.is_empty() && !joined.is_empty() {
        words = synthesize_word_timestamps(&joined, 0.0, 10.0);
    }
    (joined, words)
}

/// Evenly distribute word timestamps across `[start_sec, end_sec]` when word-level ASR
/// timestamps aren't available (e.g., synthetic tests or manual caption overrides).
pub fn synthesize_word_timestamps(
    text: &str,
    start_sec: f64,
    end_sec: f64,
) -> Vec<WordTimestamp> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    if toks.is_empty() {
        return Vec::new();
    }
    let total = (end_sec - start_sec).max(1.0);
    let step = total / toks.len() as f64;
    toks.into_iter()
        .enumerate()
        .map(|(i, w)| WordTimestamp {
            word: w.to_string(),
            start_sec: start_sec + i as f64 * step,
            end_sec: start_sec + (i + 1) as f64 * step,
        })
        .collect()
}

fn resolve_whisper_model(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = explicit.filter(|s| !s.trim().is_empty()) {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    if let Ok(p) = env::var("WHISPER_MODEL") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let home = env::var("HOME").ok()?;
    let candidates = [
        format!("{}/.cache/whisper/ggml-base.en.bin", home),
        format!("{}/.cache/whisper/ggml-small.en.bin", home),
        format!("{}/.cache/whisper/ggml-tiny.en.bin", home),
        format!("{}/models/ggml-base.en.bin", home),
    ];
    candidates.into_iter().map(PathBuf::from).find(|p| p.exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ffmpeg_loudness_output() {
        let sample = r#"
[Parsed_volumedetect_0 @ 0x1] mean_volume: -18.4 dB
[Parsed_volumedetect_0 @ 0x1] max_volume: -1.2 dB
  Integrated loudness:
    I:         -13.8 LUFS
"#;
        let (peak, mean, lufs) = parse_ffmpeg_loudness(sample);
        assert!((peak - (-1.2)).abs() < 0.01);
        assert!((mean - (-18.4)).abs() < 0.01);
        assert!((lufs - (-13.8)).abs() < 0.01);
        let score = score_audio_metrics(peak, mean, lufs);
        assert!(score > 0.85, "loud hype audio should score high, got {}", score);
    }

    #[test]
    fn parses_scene_changes() {
        let sample = "\
[Parsed_showinfo_1 @ 0x1] n:   0 pts: 1200 pts_time:1.200 pos:100
[Parsed_showinfo_1 @ 0x1] n:   1 pts: 4500 pts_time:4.500 pos:400
";
        assert_eq!(parse_scene_changes(sample), 2);
    }

    #[test]
    fn composite_triggers_on_multi_signal_peak() {
        let w = SignalWeights::default();
        let high = compute_composite_score(0.95, 0.72, 0.80, 0.0, &w, false);
        assert!(high >= 0.80, "expected high composite score, got {}", high);
        let low = compute_composite_score(0.10, 0.05, 0.10, 0.0, &w, false);
        assert!(low < 0.20, "expected low composite score, got {}", low);
    }

    #[test]
    fn heuristic_hook_detects_exciting_speech() {
        let (score, reason, caption) =
            heuristic_hook_score("OH MY GOD! No way we just hit that clutch! Clip that!");
        assert!(score >= 0.8, "got {}", score);
        assert!(reason.contains("no way"));
        assert!(caption.is_some());
    }
}
