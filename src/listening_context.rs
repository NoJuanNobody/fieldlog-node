//! Rolling listening context for FieldLog's AI agent.
//!
//! Transcribed system / headphone / music audio is stored here as passive
//! awareness — labeled separately from the user's own speech — so that when
//! the user talks to the agent it already knows what they have been hearing.
//! FieldLog's own TTS is gated out to prevent a feedback loop.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

pub const LABEL_SYSTEM: &str = "[System Audio / Listening]";
pub const LABEL_MUSIC: &str = "[Music / Listening]";
pub const LABEL_USER: &str = "[User]";
pub const LABEL_CALLER: &str = "[Caller / Listening]";

const DEFAULT_MAX_UTTERANCES: usize = 48;
const DEFAULT_MAX_CHARS: usize = 7000;
const RECENT_TTS_CAP: usize = 8;
const SETTINGS_FILE: &str = "listening_context.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListeningSource {
    System,
    Music,
    Caller,
    User,
}

impl ListeningSource {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "music" | "music_apps" | "music-apps" => Self::Music,
            "caller" | "phone" => Self::Caller,
            "user" | "mic" => Self::User,
            "tts" | "assistant" | "ai" => Self::User,
            _ => Self::System,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::System => LABEL_SYSTEM,
            Self::Music => LABEL_MUSIC,
            Self::Caller => LABEL_CALLER,
            Self::User => LABEL_USER,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListeningSettings {
    /// When true, transcribed system audio is injected into the agent's prompt.
    #[serde(default = "default_true")]
    pub agent_hears_system_audio: bool,
    /// When true, separated music-app audio is also transcribed into context.
    #[serde(default = "default_true")]
    pub include_music: bool,
    /// Drop transcripts that match FieldLog's own recent spoken replies.
    #[serde(default = "default_true")]
    pub gate_own_tts: bool,
}

fn default_true() -> bool {
    true
}

impl Default for ListeningSettings {
    fn default() -> Self {
        Self {
            agent_hears_system_audio: true,
            include_music: true,
            gate_own_tts: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListeningUtterance {
    pub timestamp: String,
    pub source: ListeningSource,
    pub label: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListeningSnapshot {
    pub settings: ListeningSettings,
    pub utterances: Vec<ListeningUtterance>,
    pub prompt_block: String,
    pub utterance_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestResult {
    Accepted,
    Disabled,
    Empty,
    TtsEcho,
    Duplicate,
    MusicExcluded,
}

struct Inner {
    settings: ListeningSettings,
    utterances: VecDeque<ListeningUtterance>,
    recent_tts: VecDeque<String>,
    persist_path: Option<PathBuf>,
}

pub struct ListeningContext {
    inner: RwLock<Inner>,
    max_utterances: usize,
    max_chars: usize,
}

impl ListeningContext {
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_MAX_UTTERANCES, DEFAULT_MAX_CHARS)
    }

    pub fn with_limits(max_utterances: usize, max_chars: usize) -> Self {
        Self {
            inner: RwLock::new(Inner {
                settings: ListeningSettings::default(),
                utterances: VecDeque::with_capacity(max_utterances),
                recent_tts: VecDeque::with_capacity(RECENT_TTS_CAP),
                persist_path: None,
            }),
            max_utterances: max_utterances.max(1),
            max_chars: max_chars.max(64),
        }
    }

    pub fn open(data_dir: &Path) -> Self {
        let ctx = Self::new();
        let path = data_dir.join(SETTINGS_FILE);
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(saved) = serde_json::from_str::<ListeningSettings>(&raw) {
                ctx.inner.write().unwrap().settings = saved;
            }
        }
        ctx.inner.write().unwrap().persist_path = Some(path);
        ctx
    }

    pub fn settings(&self) -> ListeningSettings {
        self.inner.read().unwrap().settings.clone()
    }

    pub fn update_settings(&self, patch: ListeningSettingsPatch) -> ListeningSettings {
        let mut g = self.inner.write().unwrap();
        if let Some(v) = patch.agent_hears_system_audio {
            g.settings.agent_hears_system_audio = v;
        }
        if let Some(v) = patch.include_music {
            g.settings.include_music = v;
        }
        if let Some(v) = patch.gate_own_tts {
            g.settings.gate_own_tts = v;
        }
        let settings = g.settings.clone();
        persist_settings(&g);
        settings
    }

    pub fn remember_assistant_speech(&self, text: &str) {
        let norm = normalize_speech(text);
        if norm.len() < 4 {
            return;
        }
        let mut g = self.inner.write().unwrap();
        g.recent_tts.push_back(norm);
        while g.recent_tts.len() > RECENT_TTS_CAP {
            g.recent_tts.pop_front();
        }
    }

    pub fn ingest(&self, source: ListeningSource, text: &str) -> IngestResult {
        let trimmed = collapse_ws(text);
        if trimmed.is_empty() {
            return IngestResult::Empty;
        }
        let mut g = self.inner.write().unwrap();
        if !g.settings.agent_hears_system_audio && source != ListeningSource::User {
            return IngestResult::Disabled;
        }
        if source == ListeningSource::Music && !g.settings.include_music {
            return IngestResult::MusicExcluded;
        }
        if g.settings.gate_own_tts && looks_like_tts_echo(&trimmed, &g.recent_tts) {
            return IngestResult::TtsEcho;
        }
        if let Some(last) = g.utterances.back() {
            if last.source == source && normalize_speech(&last.text) == normalize_speech(&trimmed) {
                return IngestResult::Duplicate;
            }
        }
        g.utterances.push_back(ListeningUtterance {
            timestamp: Utc::now().to_rfc3339(),
            source,
            label: source.label().to_string(),
            text: trimmed,
        });
        evict(&mut g.utterances, self.max_utterances, self.max_chars);
        IngestResult::Accepted
    }

    pub fn snapshot(&self) -> ListeningSnapshot {
        let g = self.inner.read().unwrap();
        let utterances: Vec<ListeningUtterance> = g.utterances.iter().cloned().collect();
        let prompt_block = format_prompt_block(&g.settings, &utterances);
        ListeningSnapshot {
            utterance_count: utterances.len(),
            settings: g.settings.clone(),
            utterances,
            prompt_block,
        }
    }

    /// Prompt injection used by the agent harness, local voice LLM, and Realtime session.
    pub fn prompt_block(&self) -> String {
        let g = self.inner.read().unwrap();
        let utterances: Vec<ListeningUtterance> = g.utterances.iter().cloned().collect();
        format_prompt_block(&g.settings, &utterances)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn clear_utterances(&self) {
        self.inner.write().unwrap().utterances.clear();
    }
}

impl Default for ListeningContext {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ListeningSettingsPatch {
    #[serde(default)]
    pub agent_hears_system_audio: Option<bool>,
    #[serde(default)]
    pub include_music: Option<bool>,
    #[serde(default)]
    pub gate_own_tts: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ListeningIngestReq {
    pub text: String,
    #[serde(default)]
    pub source: Option<String>,
}

fn persist_settings(inner: &Inner) {
    let Some(path) = inner.persist_path.as_ref() else {
        return;
    };
    if let Ok(json) = serde_json::to_string_pretty(&inner.settings) {
        let _ = fs::write(path, json);
    }
}

fn evict(q: &mut VecDeque<ListeningUtterance>, max_utterances: usize, max_chars: usize) {
    while q.len() > max_utterances {
        q.pop_front();
    }
    loop {
        let chars: usize = q.iter().map(|u| u.text.len() + u.label.len() + 1).sum();
        if chars <= max_chars || q.len() <= 1 {
            break;
        }
        q.pop_front();
    }
}

pub fn format_prompt_block(settings: &ListeningSettings, utterances: &[ListeningUtterance]) -> String {
    if !settings.agent_hears_system_audio {
        return String::new();
    }
    let audible: Vec<&ListeningUtterance> = utterances
        .iter()
        .filter(|u| u.source != ListeningSource::User)
        .filter(|u| settings.include_music || u.source != ListeningSource::Music)
        .collect();
    if audible.is_empty() {
        return String::new();
    }
    let mut block = String::from(
        "Live listening context (passive awareness — do not reply to this audio unless the user asks about it). \
These lines are what the user has been hearing on their Mac through headphones or system audio. \
They are NOT the user's own speech. Never treat FieldLog's own spoken replies as user or system audio. \
When the user refers to \"that\", \"this video\", \"the call\", or \"what I was listening to\", use this context.\n",
    );
    for u in audible {
        block.push_str(u.source.label());
        block.push(' ');
        block.push_str(&u.text);
        block.push('\n');
    }
    block
}

pub fn looks_like_tts_echo(transcript: &str, recent_tts: &VecDeque<String>) -> bool {
    let needle = normalize_speech(transcript);
    if needle.len() < 8 {
        return false;
    }
    for spoken in recent_tts {
        if spoken.is_empty() {
            continue;
        }
        if spoken.contains(&needle) || needle.contains(spoken) {
            return true;
        }
        if token_overlap(&needle, spoken) >= 0.72 {
            return true;
        }
    }
    false
}

pub fn normalize_speech(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn token_overlap(a: &str, b: &str) -> f32 {
    let ta: Vec<&str> = a.split_whitespace().filter(|t| t.len() > 1).collect();
    let tb: Vec<&str> = b.split_whitespace().filter(|t| t.len() > 1).collect();
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for t in &ta {
        if tb.iter().any(|u| u == t) {
            hits += 1;
        }
    }
    hits as f32 / ta.len().max(tb.len()) as f32
}

/// Heuristic used by the web mixer: Bluetooth headset mics can force HFP 16 kHz
/// and collapse headphone playback quality if opened automatically.
#[cfg_attr(not(test), allow(dead_code))]
pub fn is_bluetooth_headset_mic_label(label: &str) -> bool {
    let l = label.to_ascii_lowercase();
    const NEEDLES: &[&str] = &[
        "airpods",
        "bluetooth",
        "beats",
        "bose",
        "sony",
        "jabra",
        "headset",
        "jbl",
        "wh-",
        "wf-",
        "buds",
        "hands-free",
        "hands free",
        "hfp",
        "live 670",
    ];
    NEEDLES.iter().any(|n| l.contains(n))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn is_loopback_input_label(label: &str) -> bool {
    let l = label.to_ascii_lowercase();
    l.contains("blackhole")
        || l.contains("loopback")
        || l.contains("soundflower")
        || l.contains("vb-cable")
        || l.contains("virtual cable")
        || l.contains("fieldlog bus")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ingest_labels_system_audio_separately_from_user() {
        let ctx = ListeningContext::new();
        assert_eq!(
            ctx.ingest(ListeningSource::System, "the host said the launch is Friday"),
            IngestResult::Accepted
        );
        let snap = ctx.snapshot();
        assert_eq!(snap.utterance_count, 1);
        assert_eq!(snap.utterances[0].label, LABEL_SYSTEM);
        assert!(snap.prompt_block.contains(LABEL_SYSTEM));
        assert!(snap.prompt_block.contains("the host said the launch is Friday"));
        assert!(!snap.prompt_block.contains(&format!("{} the host", LABEL_USER)));
        assert!(snap.prompt_block.contains("NOT the user's own speech"));
    }

    #[test]
    fn disabled_toggle_blocks_system_ingest_and_prompt() {
        let ctx = ListeningContext::new();
        ctx.update_settings(ListeningSettingsPatch {
            agent_hears_system_audio: Some(false),
            ..Default::default()
        });
        assert_eq!(
            ctx.ingest(ListeningSource::System, "podcast chatter"),
            IngestResult::Disabled
        );
        assert!(ctx.prompt_block().is_empty());
        assert_eq!(ctx.snapshot().utterance_count, 0);
    }

    #[test]
    fn music_can_be_excluded_without_dropping_system_audio() {
        let ctx = ListeningContext::new();
        ctx.update_settings(ListeningSettingsPatch {
            include_music: Some(false),
            ..Default::default()
        });
        assert_eq!(
            ctx.ingest(ListeningSource::Music, "never gonna give you up"),
            IngestResult::MusicExcluded
        );
        assert_eq!(
            ctx.ingest(ListeningSource::System, "zoom call about the budget"),
            IngestResult::Accepted
        );
        let block = ctx.prompt_block();
        assert!(block.contains("zoom call about the budget"));
        assert!(!block.contains("never gonna give you up"));
    }

    #[test]
    fn music_reaches_listening_context_when_enabled() {
        let ctx = ListeningContext::new();
        assert_eq!(
            ctx.ingest(ListeningSource::Music, "this is the evening news"),
            IngestResult::Accepted
        );
        let block = ctx.prompt_block();
        assert!(block.contains(LABEL_MUSIC));
        assert!(block.contains("this is the evening news"));
    }

    #[test]
    fn tts_echo_is_gated_so_agent_does_not_hear_itself() {
        let ctx = ListeningContext::new();
        ctx.remember_assistant_speech("The capital of France is Paris, and the river is the Seine.");
        assert_eq!(
            ctx.ingest(
                ListeningSource::System,
                "The capital of France is Paris and the river is the Seine"
            ),
            IngestResult::TtsEcho
        );
        assert_eq!(
            ctx.ingest(ListeningSource::System, "unrelated caller asking about lunch"),
            IngestResult::Accepted
        );
        assert_eq!(ctx.snapshot().utterance_count, 1);
    }

    #[test]
    fn rolling_window_evicts_oldest_lines() {
        let ctx = ListeningContext::with_limits(3, 10_000);
        for i in 0..5 {
            assert_eq!(
                ctx.ingest(ListeningSource::System, &format!("utterance number {i} with extra words")),
                IngestResult::Accepted
            );
        }
        let snap = ctx.snapshot();
        assert_eq!(snap.utterance_count, 3);
        assert!(snap.utterances[0].text.contains("utterance number 2"));
        assert!(snap.utterances[2].text.contains("utterance number 4"));
        assert!(!snap.prompt_block.contains("utterance number 0"));
    }

    #[test]
    fn duplicate_consecutive_transcripts_are_dropped() {
        let ctx = ListeningContext::new();
        assert_eq!(
            ctx.ingest(ListeningSource::System, "same line"),
            IngestResult::Accepted
        );
        assert_eq!(
            ctx.ingest(ListeningSource::System, "same   line"),
            IngestResult::Duplicate
        );
        assert_eq!(ctx.snapshot().utterance_count, 1);
    }

    #[test]
    fn source_parse_and_bluetooth_loopback_labels() {
        assert_eq!(ListeningSource::parse("music"), ListeningSource::Music);
        assert_eq!(ListeningSource::parse("caller"), ListeningSource::Caller);
        assert_eq!(ListeningSource::parse("headphones"), ListeningSource::System);
        assert!(is_bluetooth_headset_mic_label("JBL Live 670NC"));
        assert!(is_bluetooth_headset_mic_label("AirPods Pro"));
        assert!(!is_bluetooth_headset_mic_label("MacBook Pro Microphone"));
        assert!(is_loopback_input_label("BlackHole 2ch"));
        assert!(!is_loopback_input_label("MacBook Pro Microphone"));
    }

    #[test]
    fn clear_utterances_drops_prompt_block() {
        let ctx = ListeningContext::new();
        ctx.ingest(ListeningSource::System, "weather report for the coast");
        assert!(!ctx.prompt_block().is_empty());
        ctx.clear_utterances();
        assert!(ctx.prompt_block().is_empty());
        assert_eq!(ctx.snapshot().utterance_count, 0);
    }

    #[test]
    fn prompt_block_stays_passive_and_mentions_tts_guard() {
        let ctx = ListeningContext::new();
        ctx.ingest(ListeningSource::Caller, "can you send the deck");
        let block = ctx.prompt_block();
        assert!(block.contains("passive awareness"));
        assert!(block.contains("do not reply to this audio unless the user asks"));
        assert!(block.contains(LABEL_CALLER));
        assert!(block.contains("FieldLog's own spoken replies"));
    }
}
