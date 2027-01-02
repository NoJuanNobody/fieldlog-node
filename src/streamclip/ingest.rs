use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use crate::streamclip::types::{StreamMonitorConfig, StreamSourceMode};
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use tracing::{info, warn};

/// Manages the FFmpeg rolling ring buffer ingestion process for a live stream
/// (SRT/RTMP ingest, local file tail, or optional OBS replay-buffer companion).
///
/// Every subprocess is launched through `ProcessSupervisor::global()` so it is
/// live-visible, audited, and killable from the FieldLog Harness UI (no headless jobs).
pub struct RingBufferIngestor {
    pub session_id: String,
    pub ring_dir: PathBuf,
    pub ffmpeg_bin: String,
    pub segment_duration_sec: u32,
    pub ring_segment_count: u32,
}

#[derive(Debug, Clone)]
pub struct RingSegment {
    pub path: PathBuf,
    pub modified: SystemTime,
    pub size_bytes: u64,
}

impl RingBufferIngestor {
    pub fn new(
        base_dir: &Path,
        session_id: impl Into<String>,
        ffmpeg_bin: impl Into<String>,
        config: &StreamMonitorConfig,
    ) -> Self {
        let session_id = session_id.into();
        let ring_dir = base_dir.join("ring").join(&session_id);
        Self {
            session_id,
            ring_dir,
            ffmpeg_bin: ffmpeg_bin.into(),
            segment_duration_sec: config.segment_duration_sec.max(2),
            ring_segment_count: config.ring_segment_count().max(3),
        }
    }

    /// Build the FFmpeg argument list for rolling MPEG-TS ring-buffer segmentation.
    ///
    /// - `Srt` / `Rtmp`: connects directly to the live stream and writes wrapped
    ///   10s MPEG-TS segments (`-segment_wrap 60` => 10-minute rolling buffer)
    ///   with stream copy (`-c copy`) for near-zero CPU overhead.
    /// - `FileTail`: tails a local growing recording or static synthetic file
    ///   (`-re` when looping/tailing live, or fast ingest for synthetic clips).
    pub fn build_ffmpeg_args(&self, config: &StreamMonitorConfig) -> Vec<String> {
        let mode = config.resolved_mode();
        let seg_pattern = self.ring_dir.join("seg_%03d.ts");
        let seg_time = self.segment_duration_sec.to_string();
        let seg_wrap = self.ring_segment_count.to_string();
        let source = config.source_url.trim().trim_start_matches("file://");

        let mut args: Vec<String> = vec![
            "-hide_banner".into(),
            "-loglevel".into(),
            "warning".into(),
            "-y".into(),
        ];

        match mode {
            StreamSourceMode::Srt => {
                args.extend([
                    "-fflags".into(),
                    "+genpts+discardcorrupt".into(),
                    "-i".into(),
                    source.to_string(),
                    "-c".into(),
                    "copy".into(),
                ]);
            }
            StreamSourceMode::Rtmp => {
                args.extend([
                    "-rw_timeout".into(),
                    "10000000".into(),
                    "-fflags".into(),
                    "+genpts+discardcorrupt".into(),
                    "-i".into(),
                    source.to_string(),
                    "-c".into(),
                    "copy".into(),
                ]);
            }
            StreamSourceMode::FileTail | StreamSourceMode::ObsReplay => {
                // Re-encode lightly only if needed for clean MPEG-TS keyframes on arbitrary files,
                // or copy when already H.264/AAC TS/MP4. Using stream copy + keyframe-aligned segmenting
                // keeps CPU usage tiny and preserves full 1080p60 quality.
                args.extend([
                    "-fflags".into(),
                    "+genpts".into(),
                    "-i".into(),
                    source.to_string(),
                    "-c".into(),
                    "copy".into(),
                ]);
            }
        }

        args.extend([
            "-f".into(),
            "segment".into(),
            "-segment_time".into(),
            seg_time,
            "-segment_wrap".into(),
            seg_wrap,
            "-segment_format".into(),
            "mpegts".into(),
            "-reset_timestamps".into(),
            "1".into(),
            seg_pattern.to_string_lossy().into_owned(),
        ]);

        args
    }

    /// Spawn the supervised FFmpeg ring-buffer ingestor process.
    /// Returns the `ProcessSupervisor` tracked process ID so the caller can stop it cleanly.
    pub async fn spawn(&self, config: &StreamMonitorConfig) -> Result<String> {
        tokio::fs::create_dir_all(&self.ring_dir)
            .await
            .with_context(|| format!("failed to create ring dir {}", self.ring_dir.display()))?;

        let mode = config.resolved_mode();
        if matches!(mode, StreamSourceMode::FileTail) {
            let path = Path::new(config.source_url.trim().trim_start_matches("file://"));
            if !path.exists() {
                return Err(anyhow!(
                    "file tail source does not exist: {}",
                    path.display()
                ));
            }
        }

        let args = self.build_ffmpeg_args(config);
        let label = format!("streamclip-ingest-{}", &self.session_id[..8.min(self.session_id.len())]);

        let (proc_id, mut child) = ProcessSupervisor::global()
            .command(ProcessCategory::Media, &label, &self.ffmpeg_bin)
            .args(&args)
            .spawn()
            .context("failed to spawn supervised ffmpeg ring-buffer ingestor")?;

        info!(
            session_id = %self.session_id,
            proc_id = %proc_id,
            mode = ?mode,
            ring_dir = %self.ring_dir.display(),
            "StreamClip ring-buffer ingestor spawned"
        );

        let proc_id_wait = proc_id.clone();
        tokio::spawn(async move {
            let code = child.wait().await.ok().and_then(|s| s.code());
            ProcessSupervisor::global().mark_exited(&proc_id_wait, code).await;
        });

        Ok(proc_id)
    }

    /// List all `.ts` segments currently in the ring buffer, sorted chronologically (oldest -> newest).
    pub async fn list_segments_chronological(&self) -> Result<Vec<RingSegment>> {
        let mut segments = Vec::new();
        if !self.ring_dir.exists() {
            return Ok(segments);
        }
        let mut rd = tokio::fs::read_dir(&self.ring_dir).await?;
        while let Some(entry) = rd.next_entry().await? {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ts") {
                continue;
            }
            if let Ok(meta) = entry.metadata().await {
                if meta.len() == 0 {
                    continue;
                }
                let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                segments.push(RingSegment {
                    path,
                    modified,
                    size_bytes: meta.len(),
                });
            }
        }
        segments.sort_by(|a, b| a.modified.cmp(&b.modified).then_with(|| a.path.cmp(&b.path)));
        Ok(segments)
    }

    /// Concatenate the most recent segments covering `window_sec` (pre-roll + post-roll)
    /// into a single raw `.mp4` slice ready for vertical reframing and subtitle burn-in.
    pub async fn slice_recent_window(
        &self,
        window_sec: u32,
        out_path: &Path,
    ) -> Result<(PathBuf, f32)> {
        let segments = self.list_segments_chronological().await?;
        if segments.is_empty() {
            return Err(anyhow!(
                "ring buffer at {} has no segments yet",
                self.ring_dir.display()
            ));
        }

        let seg_len = self.segment_duration_sec.max(1);
        let needed = ((window_sec + seg_len - 1) / seg_len).max(1) as usize + 1;
        let selected: Vec<&RingSegment> = segments
            .iter()
            .rev()
            .take(needed)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        if let Some(parent) = out_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let concat_list = out_path.with_extension("concat.txt");
        let mut list_body = String::new();
        for seg in &selected {
            let escaped = seg.path.to_string_lossy().replace('\'', "'\\''");
            list_body.push_str(&format!("file '{}'\n", escaped));
        }
        tokio::fs::write(&concat_list, &list_body).await?;

        let out = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "streamclip-ring-slice", &self.ffmpeg_bin)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_list.to_str().unwrap_or_default(),
                "-t",
                &window_sec.max(2).to_string(),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                out_path.to_str().unwrap_or_default(),
            ])
            .output()
            .await
            .context("failed to run ffmpeg ring slice")?;

        let _ = tokio::fs::remove_file(&concat_list).await;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            warn!(stderr = %stderr, "stream copy slice failed; retrying with clean transcode");
            // Fallback: re-encode slice if container timestamps had discontinuity
            let concat_list2 = out_path.with_extension("concat2.txt");
            tokio::fs::write(&concat_list2, &list_body).await?;
            let retry = ProcessSupervisor::global()
                .command(ProcessCategory::Media, "streamclip-ring-slice-reencode", &self.ffmpeg_bin)
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    concat_list2.to_str().unwrap_or_default(),
                    "-t",
                    &window_sec.max(2).to_string(),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "22",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-movflags",
                    "+faststart",
                    out_path.to_str().unwrap_or_default(),
                ])
                .output()
                .await
                .context("failed to run ffmpeg ring slice fallback")?;
            let _ = tokio::fs::remove_file(&concat_list2).await;
            if !retry.status.success() {
                return Err(anyhow!(
                    "ffmpeg ring slice failed: {}",
                    String::from_utf8_lossy(&retry.stderr)
                ));
            }
        }

        let est_duration = (selected.len() as u32 * seg_len).min(window_sec) as f32;
        Ok((out_path.to_path_buf(), est_duration))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_stream_modes_correctly() {
        assert_eq!(StreamSourceMode::infer("srt://0.0.0.0:9000?mode=listener"), StreamSourceMode::Srt);
        assert_eq!(StreamSourceMode::infer("rtmp://live.twitch.tv/app/key"), StreamSourceMode::Rtmp);
        assert_eq!(StreamSourceMode::infer("ws://127.0.0.1:4455"), StreamSourceMode::ObsReplay);
        assert_eq!(StreamSourceMode::infer("/tmp/stream.mp4"), StreamSourceMode::FileTail);
    }

    #[test]
    fn builds_ten_minute_ring_buffer_args() {
        let cfg = StreamMonitorConfig {
            source_url: "srt://127.0.0.1:9000?mode=listener".into(),
            source_mode: None,
            ring_duration_sec: 600,
            segment_duration_sec: 10,
            pre_roll_sec: 15,
            post_roll_sec: 10,
            score_threshold: 0.62,
            cooldown_sec: 30,
            crop_layout: Default::default(),
            burn_subtitles: true,
            manual_approval_required: true,
            auto_publish_platforms: vec![],
            obs_ws_url: None,
            obs_ws_password: None,
            whisper_model: None,
            ollama_url: None,
            ollama_model: None,
            weights: Default::default(),
        };
        let ing = RingBufferIngestor::new(Path::new("/tmp/sc"), "sess123456", "ffmpeg", &cfg);
        let args = ing.build_ffmpeg_args(&cfg);
        assert!(args.contains(&"-segment_time".to_string()));
        assert!(args.contains(&"10".to_string()));
        assert!(args.contains(&"-segment_wrap".to_string()));
        assert!(args.contains(&"60".to_string()));
        assert!(args.contains(&"mpegts".to_string()));
    }
}
