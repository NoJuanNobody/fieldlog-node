use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamSourceMode {
    Srt,
    Rtmp,
    FileTail,
    ObsReplay,
}

impl StreamSourceMode {
    pub fn infer(source_url: &str) -> Self {
        let lower = source_url.trim().to_ascii_lowercase();
        if lower.starts_with("srt://") {
            Self::Srt
        } else if lower.starts_with("rtmp://") || lower.starts_with("rtmps://") {
            Self::Rtmp
        } else if lower.starts_with("ws://") || lower.starts_with("wss://") {
            Self::ObsReplay
        } else {
            Self::FileTail
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CropLayout {
    FaceTrack,
    Center,
    SplitScreen,
}

impl Default for CropLayout {
    fn default() -> Self {
        Self::FaceTrack
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalWeights {
    pub audio: f32,
    pub visual: f32,
    pub speech: f32,
    pub chat: f32,
}

impl Default for SignalWeights {
    fn default() -> Self {
        Self {
            audio: 0.30,
            visual: 0.25,
            speech: 0.35,
            chat: 0.10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamMonitorConfig {
    pub source_url: String,
    #[serde(default)]
    pub source_mode: Option<StreamSourceMode>,
    #[serde(default = "default_ring_duration_sec")]
    pub ring_duration_sec: u32,
    #[serde(default = "default_segment_duration_sec")]
    pub segment_duration_sec: u32,
    #[serde(default = "default_pre_roll_sec")]
    pub pre_roll_sec: u32,
    #[serde(default = "default_post_roll_sec")]
    pub post_roll_sec: u32,
    #[serde(default = "default_score_threshold")]
    pub score_threshold: f32,
    #[serde(default = "default_cooldown_sec")]
    pub cooldown_sec: u32,
    #[serde(default)]
    pub crop_layout: CropLayout,
    #[serde(default = "default_true")]
    pub burn_subtitles: bool,
    #[serde(default = "default_true")]
    pub manual_approval_required: bool,
    #[serde(default)]
    pub auto_publish_platforms: Vec<String>,
    #[serde(default)]
    pub obs_ws_url: Option<String>,
    #[serde(default)]
    pub obs_ws_password: Option<String>,
    #[serde(default)]
    pub whisper_model: Option<String>,
    #[serde(default)]
    pub ollama_url: Option<String>,
    #[serde(default)]
    pub ollama_model: Option<String>,
    #[serde(default)]
    pub weights: SignalWeights,
}

fn default_ring_duration_sec() -> u32 {
    600 // 10 minutes
}
fn default_segment_duration_sec() -> u32 {
    10
}
fn default_pre_roll_sec() -> u32 {
    15
}
fn default_post_roll_sec() -> u32 {
    10
}
fn default_score_threshold() -> f32 {
    0.62
}
fn default_cooldown_sec() -> u32 {
    30
}
fn default_true() -> bool {
    true
}

impl StreamMonitorConfig {
    pub fn resolved_mode(&self) -> StreamSourceMode {
        self.source_mode
            .unwrap_or_else(|| StreamSourceMode::infer(&self.source_url))
    }

    pub fn ring_segment_count(&self) -> u32 {
        let seg = self.segment_duration_sec.max(2);
        (self.ring_duration_sec.max(seg) + seg - 1) / seg
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SignalScores {
    pub audio_score: f32,
    pub audio_peak_db: f32,
    pub audio_lufs: f32,
    pub visual_score: f32,
    pub scene_changes: u32,
    pub speech_score: f32,
    pub transcript: String,
    pub hook_reason: String,
    pub suggested_caption: Option<String>,
    pub chat_score: f32,
    pub chat_msgs_per_min: f32,
    pub composite_score: f32,
    pub triggered: bool,
    pub segment_path: String,
    pub timestamp: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipStatus {
    Queued,
    Rendering,
    PendingReview,
    Approved,
    Publishing,
    Published,
    ManualUploadRequired,
    Rejected,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishReceipt {
    pub platform: String,
    pub status: String,
    pub external_id: Option<String>,
    pub review_bundle_dir: Option<String>,
    pub message: String,
    pub published_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipItem {
    pub id: String,
    pub session_id: String,
    pub status: ClipStatus,
    pub trigger_reason: String,
    pub scores: SignalScores,
    pub transcript: String,
    pub words: Vec<WordTimestamp>,
    pub caption: String,
    pub raw_slice_path: Option<String>,
    pub rendered_mp4_path: Option<String>,
    pub subtitle_ass_path: Option<String>,
    pub review_bundle_dir: Option<String>,
    pub duration_sec: f32,
    pub video_bytes: u64,
    pub crop_layout: CropLayout,
    pub face_track_used: bool,
    pub hw_accel_used: String,
    pub created_at: String,
    pub updated_at: String,
    pub publish_receipts: Vec<PublishReceipt>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitorStatus {
    pub running: bool,
    pub session_id: Option<String>,
    pub source_url: Option<String>,
    pub source_mode: Option<StreamSourceMode>,
    pub ffmpeg_proc_id: Option<String>,
    pub ring_dir: Option<String>,
    pub ring_segments: usize,
    pub ring_duration_sec: u32,
    pub segment_duration_sec: u32,
    pub score_threshold: f32,
    pub manual_approval_required: bool,
    pub started_at: Option<String>,
    pub latest_score: Option<SignalScores>,
    pub recent_scores: Vec<SignalScores>,
    pub queue_count: usize,
    pub published_count: usize,
    pub review_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamClipEvent {
    MonitorStarted {
        session_id: String,
        source_url: String,
        source_mode: StreamSourceMode,
        ffmpeg_proc_id: String,
    },
    MonitorStopped {
        session_id: String,
    },
    ScoreSample {
        session_id: String,
        scores: SignalScores,
    },
    ClipQueued {
        clip: ClipItem,
    },
    ClipUpdated {
        clip: ClipItem,
    },
    ClipPublished {
        clip_id: String,
        receipt: PublishReceipt,
    },
    Error {
        message: String,
    },
}
