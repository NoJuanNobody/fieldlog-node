pub mod detector;
pub mod ingest;
pub mod publisher;
pub mod renderer;
pub mod types;

use crate::proc_supervisor::ProcessSupervisor;
use anyhow::{anyhow, Result};
use chrono::Utc;
use detector::MomentDetector;
use ingest::RingBufferIngestor;
use publisher::ClipSocialPublisher;
use renderer::ClipRenderer;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{broadcast, Mutex};
use tokio::task::JoinHandle;
use tracing::{info, warn};
use types::*;
use uuid::Uuid;

const MAX_RECENT_SCORES: usize = 60;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedState {
    clips: Vec<ClipItem>,
}

struct ActiveMonitor {
    session_id: String,
    config: StreamMonitorConfig,
    ffmpeg_proc_id: String,
    ring_dir: PathBuf,
    started_at: String,
    watcher: JoinHandle<()>,
}

struct InnerState {
    active: Option<ActiveMonitor>,
    clips: Vec<ClipItem>,
    recent_scores: VecDeque<SignalScores>,
    chat_msgs_per_min: f32,
    last_trigger_epoch: i64,
}

/// Central orchestrator for FieldLog's live stream AI clipping & publishing pipeline (issue #76).
pub struct StreamClipService {
    base_dir: PathBuf,
    review_dir: PathBuf,
    clips_dir: PathBuf,
    state_file: PathBuf,
    ffmpeg_bin: String,
    detector: Arc<MomentDetector>,
    renderer: Arc<ClipRenderer>,
    publisher: Arc<ClipSocialPublisher>,
    inner: Arc<Mutex<InnerState>>,
    tx: broadcast::Sender<StreamClipEvent>,
}

impl StreamClipService {
    pub fn open(data_dir: &Path, workspace_root: &Path) -> Self {
        let base_dir = data_dir.join("streamclip");
        let review_dir = base_dir.join("review");
        let clips_dir = base_dir.join("clips");
        let state_file = base_dir.join("state.json");
        let _ = std::fs::create_dir_all(&review_dir);
        let _ = std::fs::create_dir_all(&clips_dir);

        let ffmpeg_bin = env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());

        let persisted: PersistedState = std::fs::read_to_string(&state_file)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let (tx, _) = broadcast::channel(256);

        Self {
            base_dir,
            review_dir,
            clips_dir,
            state_file,
            ffmpeg_bin: ffmpeg_bin.clone(),
            detector: Arc::new(MomentDetector::new(ffmpeg_bin.clone())),
            renderer: Arc::new(ClipRenderer::new(ffmpeg_bin, workspace_root)),
            publisher: Arc::new(ClipSocialPublisher::from_env()),
            inner: Arc::new(Mutex::new(InnerState {
                active: None,
                clips: persisted.clips,
                recent_scores: VecDeque::with_capacity(MAX_RECENT_SCORES),
                chat_msgs_per_min: 0.0,
                last_trigger_epoch: 0,
            })),
            tx,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<StreamClipEvent> {
        self.tx.subscribe()
    }

    pub fn review_dir(&self) -> &Path {
        &self.review_dir
    }

    fn emit(&self, ev: StreamClipEvent) {
        let _ = self.tx.send(ev);
    }

    async fn persist(&self) {
        let clips = {
            let g = self.inner.lock().await;
            g.clips.clone()
        };
        let payload = PersistedState { clips };
        if let Ok(json_str) = serde_json::to_string_pretty(&payload) {
            let _ = tokio::fs::write(&self.state_file, json_str).await;
        }
    }

    /// Start monitoring a live stream (SRT/RTMP/file tail) with a rolling FFmpeg ring buffer
    /// and real-time multi-signal AI moment detection.
    pub async fn start_monitor(
        self: &Arc<Self>,
        config: StreamMonitorConfig,
    ) -> Result<MonitorStatus> {
        if config.source_url.trim().is_empty() {
            return Err(anyhow!("source_url is required"));
        }

        // Stop any existing monitor cleanly first
        let _ = self.stop_monitor().await;

        let session_id = format!("sc_{}", &Uuid::new_v4().to_string()[..8]);
        let ingestor = RingBufferIngestor::new(
            &self.base_dir,
            session_id.clone(),
            self.ffmpeg_bin.clone(),
            &config,
        );
        let ffmpeg_proc_id = ingestor.spawn(&config).await?;
        let ring_dir = ingestor.ring_dir.clone();
        let started_at = Utc::now().to_rfc3339();
        let source_mode = config.resolved_mode();

        let svc = Arc::clone(self);
        let cfg_clone = config.clone();
        let sid_clone = session_id.clone();
        let proc_id_clone = ffmpeg_proc_id.clone();

        let watcher = tokio::spawn(async move {
            svc.monitor_loop(sid_clone, cfg_clone, ingestor, proc_id_clone)
                .await;
        });

        {
            let mut g = self.inner.lock().await;
            g.active = Some(ActiveMonitor {
                session_id: session_id.clone(),
                config: config.clone(),
                ffmpeg_proc_id: ffmpeg_proc_id.clone(),
                ring_dir,
                started_at,
                watcher,
            });
        }

        self.emit(StreamClipEvent::MonitorStarted {
            session_id,
            source_url: config.source_url,
            source_mode,
            ffmpeg_proc_id,
        });

        Ok(self.status().await)
    }

    /// Stop the active stream monitor and terminate its supervised FFmpeg ingest process.
    pub async fn stop_monitor(&self) -> Result<MonitorStatus> {
        let stopped = {
            let mut g = self.inner.lock().await;
            g.active.take()
        };

        if let Some(active) = stopped {
            active.watcher.abort();
            let _ = ProcessSupervisor::global()
                .kill(&active.ffmpeg_proc_id)
                .await;
            info!(session_id = %active.session_id, "StreamClip monitor stopped");
            self.emit(StreamClipEvent::MonitorStopped {
                session_id: active.session_id,
            });
        }

        Ok(self.status().await)
    }

    /// Background segment-analysis loop: watches the ring buffer directory for completed `.ts`
    /// segments, scores each with the multi-signal detector, and triggers vertical clip rendering.
    async fn monitor_loop(
        self: Arc<Self>,
        session_id: String,
        config: StreamMonitorConfig,
        ingestor: RingBufferIngestor,
        ffmpeg_proc_id: String,
    ) {
        let mut seen: HashSet<(PathBuf, u64)> = HashSet::new();
        let mut idle_ticks = 0u32;

        loop {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;

            let segments = match ingestor.list_segments_chronological().await {
                Ok(s) => s,
                Err(e) => {
                    warn!(error = %e, "failed listing ring segments");
                    continue;
                }
            };

            let ingestor_still_running = ProcessSupervisor::global()
                .list()
                .await
                .into_iter()
                .any(|p| p.id == ffmpeg_proc_id && p.status == crate::proc_supervisor::ProcessStatus::Running);

            // While FFmpeg is actively writing, skip the very newest segment so we analyze only complete ones.
            // Once FFmpeg finishes (e.g. finite file tail), analyze all remaining segments too.
            let analyze_len = if ingestor_still_running && segments.len() > 1 {
                segments.len() - 1
            } else {
                segments.len()
            };

            let mut analyzed_any = false;
            for seg in segments.iter().take(analyze_len) {
                let key = (seg.path.clone(), seg.size_bytes);
                if seen.contains(&key) {
                    continue;
                }
                seen.insert(key);
                analyzed_any = true;

                let chat_rate = {
                    let g = self.inner.lock().await;
                    g.chat_msgs_per_min
                };

                match self
                    .detector
                    .analyze_segment(&seg.path, &config, chat_rate, None)
                    .await
                {
                    Ok((scores, words)) => {
                        let should_trigger = {
                            let mut g = self.inner.lock().await;
                            if g.recent_scores.len() >= MAX_RECENT_SCORES {
                                g.recent_scores.pop_front();
                            }
                            g.recent_scores.push_back(scores.clone());

                            let now_epoch = Utc::now().timestamp();
                            let cooled_down =
                                now_epoch - g.last_trigger_epoch >= config.cooldown_sec as i64;
                            if scores.triggered && cooled_down {
                                g.last_trigger_epoch = now_epoch;
                                true
                            } else {
                                false
                            }
                        };

                        self.emit(StreamClipEvent::ScoreSample {
                            session_id: session_id.clone(),
                            scores: scores.clone(),
                        });

                        if should_trigger {
                            let reason = format!(
                                "AI moment trigger (score {:.2}: audio {:.2}, visual {:.2}, speech {:.2})",
                                scores.composite_score,
                                scores.audio_score,
                                scores.visual_score,
                                scores.speech_score
                            );
                            if let Err(err) = self
                                .create_and_render_clip(
                                    &session_id,
                                    &ingestor,
                                    &config,
                                    scores,
                                    words,
                                    reason,
                                    None,
                                )
                                .await
                            {
                                warn!(error = %err, "auto-clip render failed");
                                self.emit(StreamClipEvent::Error {
                                    message: format!("auto-clip render failed: {}", err),
                                });
                            }
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, seg = %seg.path.display(), "segment analysis failed");
                    }
                }
            }

            if !ingestor_still_running && !analyzed_any {
                idle_ticks += 1;
                if idle_ticks >= 3 {
                    info!(session_id = %session_id, "StreamClip ingestor completed; ending monitor loop");
                    break;
                }
            } else {
                idle_ticks = 0;
            }
        }
    }

    /// Manually trigger a clip from the active ring buffer ("clip that" voice command or Harness button).
    pub async fn trigger_manual_clip(
        &self,
        reason: Option<&str>,
        caption_override: Option<&str>,
    ) -> Result<ClipItem> {
        let (session_id, config, latest_score) = {
            let g = self.inner.lock().await;
            let active = g
                .active
                .as_ref()
                .ok_or_else(|| anyhow!("no active stream monitor running"))?;
            (
                active.session_id.clone(),
                active.config.clone(),
                g.recent_scores.back().cloned().unwrap_or_default(),
            )
        };

        let ingestor = RingBufferIngestor::new(
            &self.base_dir,
            session_id.clone(),
            self.ffmpeg_bin.clone(),
            &config,
        );

        let trigger_reason = reason
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Manual trigger ('clip that')")
            .to_string();

        self.create_and_render_clip(
            &session_id,
            &ingestor,
            &config,
            latest_score,
            Vec::new(),
            trigger_reason,
            caption_override.map(str::to_string),
        )
        .await
    }

    /// Slice the ring buffer window, render 9:16 vertical MP4 with face-tracking + burned-in subtitles,
    /// enqueue into the approval queue, and optionally auto-publish if configured.
    #[allow(clippy::too_many_arguments)]
    async fn create_and_render_clip(
        &self,
        session_id: &str,
        ingestor: &RingBufferIngestor,
        config: &StreamMonitorConfig,
        scores: SignalScores,
        words: Vec<WordTimestamp>,
        trigger_reason: String,
        caption_override: Option<String>,
    ) -> Result<ClipItem> {
        let clip_id = format!("clip_{}", &Uuid::new_v4().to_string()[..8]);
        let now = Utc::now().to_rfc3339();
        let caption = caption_override
            .filter(|s| !s.trim().is_empty())
            .or_else(|| scores.suggested_caption.clone())
            .unwrap_or_else(|| {
                if !scores.transcript.trim().is_empty() {
                    format!(
                        "{}\n\n#fieldlog #streamclip #reels #tiktok",
                        scores.transcript.chars().take(120).collect::<String>()
                    )
                } else {
                    format!(
                        "Live highlight captured by FieldLog ({}). #fieldlog #streamclip",
                        clip_id
                    )
                }
            });

        let mut item = ClipItem {
            id: clip_id.clone(),
            session_id: session_id.to_string(),
            status: ClipStatus::Rendering,
            trigger_reason,
            transcript: scores.transcript.clone(),
            scores,
            words: words.clone(),
            caption: caption.clone(),
            raw_slice_path: None,
            rendered_mp4_path: None,
            subtitle_ass_path: None,
            review_bundle_dir: None,
            duration_sec: 0.0,
            video_bytes: 0,
            crop_layout: config.crop_layout,
            face_track_used: false,
            hw_accel_used: String::new(),
            created_at: now.clone(),
            updated_at: now,
            publish_receipts: Vec::new(),
            error: None,
        };

        {
            let mut g = self.inner.lock().await;
            g.clips.insert(0, item.clone());
        }
        self.persist().await;
        self.emit(StreamClipEvent::ClipQueued { clip: item.clone() });

        let window_sec = config.pre_roll_sec + config.post_roll_sec;
        let raw_slice = self.clips_dir.join(format!("{}_raw.mp4", clip_id));
        let out_mp4 = self.clips_dir.join(format!("{}_9x16.mp4", clip_id));

        let slice_res = ingestor.slice_recent_window(window_sec, &raw_slice).await;
        let (raw_path, duration_sec) = match slice_res {
            Ok(v) => v,
            Err(e) => {
                item.status = ClipStatus::Failed;
                item.error = Some(e.to_string());
                item.updated_at = Utc::now().to_rfc3339();
                self.update_clip_in_store(item.clone()).await;
                return Err(e);
            }
        };

        item.raw_slice_path = Some(raw_path.to_string_lossy().into_owned());
        item.duration_sec = duration_sec;

        match self
            .renderer
            .render_vertical_clip(
                &raw_path,
                &out_mp4,
                config.crop_layout,
                config.burn_subtitles,
                &words,
                &caption,
            )
            .await
        {
            Ok(rendered) => {
                item.rendered_mp4_path = Some(rendered.mp4_path.to_string_lossy().into_owned());
                item.subtitle_ass_path = rendered
                    .subtitle_ass_path
                    .map(|p| p.to_string_lossy().into_owned());
                item.video_bytes = rendered.video_bytes;
                item.face_track_used = rendered.face_track_used;
                item.hw_accel_used = rendered.hw_accel_used;
                item.status = if config.manual_approval_required {
                    ClipStatus::PendingReview
                } else {
                    ClipStatus::Approved
                };
                item.updated_at = Utc::now().to_rfc3339();

                if config.manual_approval_required {
                    if let Ok(bundle) = self
                        .publisher
                        .stage_manual_review_bundle(
                            &item,
                            &self.review_dir,
                            "review_queue",
                            "Awaiting creator approval before publishing",
                        )
                        .await
                    {
                        item.review_bundle_dir = Some(bundle.to_string_lossy().into_owned());
                    }
                }

                self.update_clip_in_store(item.clone()).await;

                // If auto-publish is enabled and manual approval is disabled, publish right away
                if !config.manual_approval_required && !config.auto_publish_platforms.is_empty() {
                    for plat in &config.auto_publish_platforms {
                        let _ = self
                            .publish_clip(&item.id, plat, None, None, false, None)
                            .await;
                    }
                }

                Ok(item)
            }
            Err(e) => {
                item.status = ClipStatus::Failed;
                item.error = Some(e.to_string());
                item.updated_at = Utc::now().to_rfc3339();
                self.update_clip_in_store(item.clone()).await;
                Err(e)
            }
        }
    }

    async fn update_clip_in_store(&self, updated: ClipItem) {
        {
            let mut g = self.inner.lock().await;
            if let Some(slot) = g.clips.iter_mut().find(|c| c.id == updated.id) {
                *slot = updated.clone();
            }
        }
        self.persist().await;
        self.emit(StreamClipEvent::ClipUpdated { clip: updated });
    }

    pub async fn ingest_chat_signal(&self, msgs_per_min: f32) {
        let mut g = self.inner.lock().await;
        g.chat_msgs_per_min = msgs_per_min.max(0.0);
    }

    pub async fn status(&self) -> MonitorStatus {
        let g = self.inner.lock().await;
        let ring_segments = if let Some(active) = &g.active {
            std::fs::read_dir(&active.ring_dir)
                .ok()
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("ts"))
                        .count()
                })
                .unwrap_or(0)
        } else {
            0
        };

        let published_count = g
            .clips
            .iter()
            .filter(|c| c.status == ClipStatus::Published)
            .count();

        MonitorStatus {
            running: g.active.is_some(),
            session_id: g.active.as_ref().map(|a| a.session_id.clone()),
            source_url: g.active.as_ref().map(|a| a.config.source_url.clone()),
            source_mode: g.active.as_ref().map(|a| a.config.resolved_mode()),
            ffmpeg_proc_id: g.active.as_ref().map(|a| a.ffmpeg_proc_id.clone()),
            ring_dir: g
                .active
                .as_ref()
                .map(|a| a.ring_dir.to_string_lossy().into_owned()),
            ring_segments,
            ring_duration_sec: g
                .active
                .as_ref()
                .map(|a| a.config.ring_duration_sec)
                .unwrap_or(600),
            segment_duration_sec: g
                .active
                .as_ref()
                .map(|a| a.config.segment_duration_sec)
                .unwrap_or(10),
            score_threshold: g
                .active
                .as_ref()
                .map(|a| a.config.score_threshold)
                .unwrap_or(0.62),
            manual_approval_required: g
                .active
                .as_ref()
                .map(|a| a.config.manual_approval_required)
                .unwrap_or(true),
            started_at: g.active.as_ref().map(|a| a.started_at.clone()),
            latest_score: g.recent_scores.back().cloned(),
            recent_scores: g.recent_scores.iter().cloned().collect(),
            queue_count: g.clips.len(),
            published_count,
            review_dir: self.review_dir.to_string_lossy().into_owned(),
        }
    }

    pub async fn get_clip_queue(&self, status_filter: Option<ClipStatus>) -> Vec<ClipItem> {
        let g = self.inner.lock().await;
        match status_filter {
            Some(st) => g.clips.iter().filter(|c| c.status == st).cloned().collect(),
            None => g.clips.clone(),
        }
    }

    pub async fn get_clip(&self, clip_id: &str) -> Option<ClipItem> {
        let g = self.inner.lock().await;
        g.clips.iter().find(|c| c.id == clip_id).cloned()
    }

    pub async fn approve_clip(
        &self,
        clip_id: &str,
        caption_override: Option<&str>,
    ) -> Result<ClipItem> {
        let mut clip = self
            .get_clip(clip_id)
            .await
            .ok_or_else(|| anyhow!("clip '{}' not found", clip_id))?;

        if let Some(cap) = caption_override.map(str::trim).filter(|s| !s.is_empty()) {
            clip.caption = cap.to_string();
        }
        clip.status = ClipStatus::Approved;
        clip.updated_at = Utc::now().to_rfc3339();
        self.update_clip_in_store(clip.clone()).await;
        Ok(clip)
    }

    pub async fn reject_clip(&self, clip_id: &str) -> Result<ClipItem> {
        let mut clip = self
            .get_clip(clip_id)
            .await
            .ok_or_else(|| anyhow!("clip '{}' not found", clip_id))?;
        clip.status = ClipStatus::Rejected;
        clip.updated_at = Utc::now().to_rfc3339();
        self.update_clip_in_store(clip.clone()).await;
        Ok(clip)
    }

    pub async fn publish_clip(
        &self,
        clip_id: &str,
        platform: &str,
        caption_override: Option<&str>,
        privacy_level: Option<&str>,
        direct_post: bool,
        public_base_override: Option<&str>,
    ) -> Result<Vec<PublishReceipt>> {
        let mut clip = self
            .get_clip(clip_id)
            .await
            .ok_or_else(|| anyhow!("clip '{}' not found", clip_id))?;

        let platforms: Vec<&str> = match platform.trim().to_ascii_lowercase().as_str() {
            "tiktok" => vec!["tiktok"],
            "instagram" | "reels" | "ig" => vec!["instagram"],
            "both" | "all" => vec!["tiktok", "instagram"],
            other => return Err(anyhow!("unsupported platform '{}'; use tiktok, instagram, or both", other)),
        };

        let mut receipts = Vec::new();
        for p in platforms {
            let receipt = match p {
                "tiktok" => {
                    self.publisher
                        .publish_tiktok(
                            &clip,
                            &self.review_dir,
                            caption_override,
                            privacy_level,
                            direct_post,
                        )
                        .await?
                }
                "instagram" => {
                    self.publisher
                        .publish_instagram_reel(
                            &clip,
                            &self.review_dir,
                            caption_override,
                            public_base_override,
                        )
                        .await?
                }
                _ => unreachable!(),
            };
            self.emit(StreamClipEvent::ClipPublished {
                clip_id: clip.id.clone(),
                receipt: receipt.clone(),
            });
            receipts.push(receipt);
        }

        let all_published = receipts
            .iter()
            .all(|r| r.status == "published" || r.status == "uploaded_to_drafts_inbox");
        let any_manual = receipts
            .iter()
            .any(|r| r.status == "manual_review_fallback");

        clip.publish_receipts.extend(receipts.clone());
        clip.status = if all_published {
            ClipStatus::Published
        } else if any_manual {
            ClipStatus::ManualUploadRequired
        } else {
            clip.status
        };
        if let Some(bundle) = receipts.iter().find_map(|r| r.review_bundle_dir.clone()) {
            clip.review_bundle_dir = Some(bundle);
        }
        clip.updated_at = Utc::now().to_rfc3339();
        self.update_clip_in_store(clip).await;

        Ok(receipts)
    }

    pub async fn list_published(&self) -> Vec<ClipItem> {
        let g = self.inner.lock().await;
        g.clips
            .iter()
            .filter(|c| {
                c.status == ClipStatus::Published
                    || !c.publish_receipts.is_empty()
            })
            .cloned()
            .collect()
    }

    /// Voice-command router supporting:
    /// - "clip that"
    /// - "post the last clip to tiktok" / "post the last clip to instagram"
    /// - "show me the queue" / "show clip queue"
    pub async fn handle_voice_command(&self, utterance: &str) -> Result<Option<Value>> {
        let lower = utterance.trim().to_ascii_lowercase();
        if lower.contains("clip that") || lower.contains("clip it") || lower.contains("save that clip") {
            let clip = self
                .trigger_manual_clip(Some("Voice command: 'clip that'"), None)
                .await?;
            return Ok(Some(json!({
                "action": "clip_that",
                "clip": clip,
                "spoken": format!("Clipped! Saved {} to the StreamClip queue.", clip.id),
            })));
        }
        if lower.contains("post the last clip") || lower.contains("publish the last clip") {
            let queue = self.get_clip_queue(None).await;
            let last = queue
                .first()
                .ok_or_else(|| anyhow!("No clips in the queue yet"))?;
            let platform = if lower.contains("instagram") || lower.contains("reel") {
                "instagram"
            } else if lower.contains("both") {
                "both"
            } else {
                "tiktok"
            };
            let receipts = self
                .publish_clip(&last.id, platform, None, None, false, None)
                .await?;
            return Ok(Some(json!({
                "action": "publish_last_clip",
                "clip_id": last.id,
                "platform": platform,
                "receipts": receipts,
                "spoken": format!("Processed {} for {}.", last.id, platform),
            })));
        }
        if lower.contains("show me the queue")
            || lower.contains("show clip queue")
            || lower.contains("what's in the clip queue")
        {
            let queue = self.get_clip_queue(None).await;
            return Ok(Some(json!({
                "action": "show_queue",
                "count": queue.len(),
                "clips": queue,
                "spoken": format!("You have {} clips in the StreamClip queue.", queue.len()),
            })));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        routing::{get, post, put},
        Json as AxumJson, Router,
    };

    #[tokio::test]
    async fn e2e_synthetic_stream_ingest_detect_and_vertical_render() {
        let tmp = env::temp_dir().join(format!("streamclip_e2e_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let _sup = ProcessSupervisor::init_global(&tmp);

        // 1. Generate a synthetic 4-second 1280x720 test stream with loud audio & color cut
        let synth_mp4 = tmp.join("synthetic_stream.mp4");
        let gen = ProcessSupervisor::global()
            .command(crate::proc_supervisor::ProcessCategory::Media, "test-gen-synth", "ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=1280x720:rate=30:duration=4",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=880:sample_rate=44100:duration=4",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                synth_mp4.to_str().unwrap(),
            ])
            .output()
            .await
            .expect("ffmpeg must be available");
        assert!(gen.status.success(), "failed generating synthetic video");

        // 2. Ingest into rolling ring buffer (2s segments)
        let cfg = StreamMonitorConfig {
            source_url: synth_mp4.to_string_lossy().into_owned(),
            source_mode: Some(StreamSourceMode::FileTail),
            ring_duration_sec: 600,
            segment_duration_sec: 2,
            pre_roll_sec: 2,
            post_roll_sec: 2,
            score_threshold: 0.45,
            cooldown_sec: 5,
            crop_layout: CropLayout::FaceTrack,
            burn_subtitles: true,
            manual_approval_required: true,
            auto_publish_platforms: vec![],
            obs_ws_url: None,
            obs_ws_password: None,
            whisper_model: None,
            ollama_url: Some("off".into()),
            ollama_model: None,
            weights: SignalWeights::default(),
        };

        let ingestor = RingBufferIngestor::new(&tmp, "sess_e2e", "ffmpeg", &cfg);
        let _proc_id = ingestor.spawn(&cfg).await.unwrap();

        // Wait for FFmpeg to produce ring buffer segments
        let mut segments = Vec::new();
        for _ in 0..30 {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            segments = ingestor.list_segments_chronological().await.unwrap();
            if !segments.is_empty() {
                break;
            }
        }
        assert!(!segments.is_empty(), "ring buffer must contain .ts segments");

        // 3. Run multi-signal AI detector on segment with synthetic hype transcript
        let detector = MomentDetector::new("ffmpeg");
        let (scores, words) = detector
            .analyze_segment(
                &segments[0].path,
                &cfg,
                45.0,
                Some("OH MY GOD! No way we just hit that! Clip that!"),
            )
            .await
            .unwrap();
        assert!(scores.audio_score > 0.5, "loud sine should spike audio_score: {}", scores.audio_score);
        assert!(scores.speech_score > 0.6, "hype transcript should score high: {}", scores.speech_score);
        assert!(scores.triggered, "composite score {} should trigger >= {}", scores.composite_score, cfg.score_threshold);

        // 4. Slice ring buffer and render 9:16 vertical MP4 with kinetic burned-in subtitles
        let raw_slice = tmp.join("raw_slice.mp4");
        let (slice_path, _dur) = ingestor.slice_recent_window(4, &raw_slice).await.unwrap();
        assert!(slice_path.exists());

        let renderer = ClipRenderer::new("ffmpeg", Path::new(env!("CARGO_MANIFEST_DIR")));
        let out_mp4 = tmp.join("clip_9x16.mp4");
        let rendered = renderer
            .render_vertical_clip(
                &slice_path,
                &out_mp4,
                CropLayout::FaceTrack,
                true,
                &words,
                "OH MY GOD! Clip that!",
            )
            .await
            .unwrap();
        assert!(rendered.video_bytes > 5_000, "rendered MP4 should be non-empty");
        assert!(rendered.subtitle_ass_path.as_ref().is_some_and(|p| p.exists()));

        // Verify 1080x1920 vertical dimensions via ffprobe
        let probe = ProcessSupervisor::global()
            .command(crate::proc_supervisor::ProcessCategory::Media, "test-ffprobe", "ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=s=x:p=0",
                out_mp4.to_str().unwrap(),
            ])
            .output()
            .await
            .unwrap();
        let dims = String::from_utf8_lossy(&probe.stdout).trim().to_string();
        assert_eq!(dims, "1080x1920", "rendered clip must be 1080x1920 vertical 9:16");

        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }

    #[tokio::test]
    async fn e2e_tiktok_and_instagram_direct_publish_plus_manual_fallback() {
        let tmp = env::temp_dir().join(format!("streamclip_pub_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp).await.unwrap();
        let review_dir = tmp.join("review");
        let dummy_mp4 = tmp.join("test_clip.mp4");
        tokio::fs::write(&dummy_mp4, b"FAKE_MP4_BYTES_FOR_UPLOAD_TEST")
            .await
            .unwrap();

        // Spawn a local mock HTTP server simulating TikTok v2 + Instagram Graph API v21.0
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{}", addr);
        let upload_url = format!("{}/tiktok/upload", base_url);

        let upload_url_clone = upload_url.clone();
        let app = Router::new()
            .route(
                "/v2/post/publish/video/init/",
                post(move || {
                    let u = upload_url_clone.clone();
                    async move {
                        AxumJson(json!({
                            "data": {
                                "publish_id": "tt_pub_12345",
                                "upload_url": u
                            }
                        }))
                    }
                }),
            )
            .route("/tiktok/upload", put(|| async { "OK" }))
            .route(
                "/v21.0/ig_acct_99/media",
                post(|| async { AxumJson(json!({ "id": "ig_container_77" })) }),
            )
            .route(
                "/v21.0/ig_container_77",
                get(|| async { AxumJson(json!({ "status_code": "FINISHED" })) }),
            )
            .route(
                "/v21.0/ig_acct_99/media_publish",
                post(|| async { AxumJson(json!({ "id": "ig_reel_888" })) }),
            );

        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let clip = ClipItem {
            id: "clip_test01".into(),
            session_id: "sess_1".into(),
            status: ClipStatus::Approved,
            trigger_reason: "test".into(),
            scores: SignalScores::default(),
            transcript: "Let's go!".into(),
            words: vec![],
            caption: "Live clip test #fieldlog".into(),
            raw_slice_path: None,
            rendered_mp4_path: Some(dummy_mp4.to_string_lossy().into_owned()),
            subtitle_ass_path: None,
            review_bundle_dir: None,
            duration_sec: 5.0,
            video_bytes: 30,
            crop_layout: CropLayout::FaceTrack,
            face_track_used: false,
            hw_accel_used: "libx264".into(),
            created_at: Utc::now().to_rfc3339(),
            updated_at: Utc::now().to_rfc3339(),
            publish_receipts: vec![],
            error: None,
        };

        // 1. Direct TikTok + Instagram publish with credentials configured
        let pub_configured = ClipSocialPublisher::with_overrides(
            base_url.clone(),
            base_url.clone(),
            Some("tok_tt_test".into()),
            Some("tok_ig_test".into()),
            Some("ig_acct_99".into()),
            Some("https://fieldlog.example.com".into()),
        );
        assert!(pub_configured.tiktok_ready());
        assert!(pub_configured.instagram_ready());

        let tt_receipt = pub_configured
            .publish_tiktok(&clip, &review_dir, None, Some("SELF_ONLY"), true)
            .await
            .unwrap();
        assert_eq!(tt_receipt.status, "published");
        assert_eq!(tt_receipt.external_id.as_deref(), Some("tt_pub_12345"));

        let ig_receipt = pub_configured
            .publish_instagram_reel(&clip, &review_dir, None, None)
            .await
            .unwrap();
        assert_eq!(ig_receipt.status, "published");
        assert_eq!(ig_receipt.external_id.as_deref(), Some("ig_reel_888"));

        // 2. Manual-approval fallback when API tokens are missing (app review pending)
        let pub_unconfigured = ClipSocialPublisher::with_overrides(
            base_url.clone(),
            base_url.clone(),
            None,
            None,
            None,
            None,
        );
        let fallback = pub_unconfigured
            .publish_tiktok(&clip, &review_dir, None, None, true)
            .await
            .unwrap();
        assert_eq!(fallback.status, "manual_review_fallback");
        let bundle_dir = PathBuf::from(fallback.review_bundle_dir.unwrap());
        assert!(bundle_dir.join("manifest.json").exists());
        assert!(bundle_dir.join("clip_test01.mp4").exists());

        server.abort();
        let _ = tokio::fs::remove_dir_all(&tmp).await;
    }
}
