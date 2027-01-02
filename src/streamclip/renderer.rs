use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use crate::streamclip::types::{CropLayout, WordTimestamp};
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize)]
pub struct FaceTrackResult {
    pub face_detected: bool,
    pub crop_x_ratio: f32,
    #[allow(dead_code)]
    pub crop_y_ratio: f32,
    pub method: String,
}

impl Default for FaceTrackResult {
    fn default() -> Self {
        Self {
            face_detected: false,
            crop_x_ratio: 0.5,
            crop_y_ratio: 0.5,
            method: "center_fallback".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub mp4_path: PathBuf,
    pub subtitle_ass_path: Option<PathBuf>,
    pub video_bytes: u64,
    pub face_track_used: bool,
    pub hw_accel_used: String,
}

/// Hardware-accelerated 9:16 vertical clip renderer with MediaPipe face-tracking crop
/// and kinetic burned-in Whisper subtitles.
pub struct ClipRenderer {
    pub ffmpeg_bin: String,
    pub python_bin: String,
    pub face_track_script: PathBuf,
}

impl ClipRenderer {
    pub fn new(ffmpeg_bin: impl Into<String>, workspace_root: &Path) -> Self {
        let python_bin = std::env::var("FIELDLOG_PYTHON_BIN")
            .unwrap_or_else(|_| "python3".to_string());
        let face_track_script = workspace_root.join("scripts/streamclip_face_track.py");
        Self {
            ffmpeg_bin: ffmpeg_bin.into(),
            python_bin,
            face_track_script,
        }
    }

    /// Run MediaPipe face-tracking script via ProcessSupervisor to find optimal crop center.
    pub async fn detect_face_crop(&self, input_path: &Path) -> FaceTrackResult {
        if !self.face_track_script.exists() {
            return FaceTrackResult::default();
        }
        let res = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "streamclip-mediapipe-facetrack", &self.python_bin)
            .args([
                self.face_track_script.to_str().unwrap_or_default(),
                input_path.to_str().unwrap_or_default(),
            ])
            .output()
            .await;

        let Ok(out) = res else {
            return FaceTrackResult::default();
        };
        if !out.status.success() {
            return FaceTrackResult::default();
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        serde_json::from_str::<FaceTrackResult>(stdout.trim()).unwrap_or_default()
    }

    /// Render a vertical 1080x1920 9:16 H.264/AAC MP4 with optional MediaPipe face-tracking crop
    /// and kinetic burned-in ASS subtitles. Uses macOS VideoToolbox hardware acceleration when
    /// available, with automatic software libx264 fallback.
    pub async fn render_vertical_clip(
        &self,
        input_path: &Path,
        out_mp4: &Path,
        layout: CropLayout,
        burn_subtitles: bool,
        words: &[WordTimestamp],
        fallback_caption: &str,
    ) -> Result<RenderOutput> {
        if let Some(parent) = out_mp4.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let face = if matches!(layout, CropLayout::FaceTrack) {
            self.detect_face_crop(input_path).await
        } else {
            FaceTrackResult::default()
        };

        let mut subtitle_ass_path: Option<PathBuf> = None;
        if burn_subtitles {
            let ass_content = build_kinetic_ass_subtitles(words, fallback_caption);
            if !ass_content.is_empty() {
                let ass_path = out_mp4.with_extension("ass");
                tokio::fs::write(&ass_path, ass_content).await?;
                subtitle_ass_path = Some(ass_path);
            }
        }

        let vf_with_subs = build_vertical_filter_graph(
            layout,
            face.crop_x_ratio,
            subtitle_ass_path.as_deref(),
        );
        let vf_no_subs = build_vertical_filter_graph(layout, face.crop_x_ratio, None);

        // Prefer hardware-accelerated encoding on macOS (VideoToolbox) with graceful libx264 fallback,
        // and gracefully fall back if the local FFmpeg build lacks `libass` (`ass` filter).
        let try_codecs: &[&str] = if cfg!(target_os = "macos") {
            &["h264_videotoolbox", "libx264"]
        } else {
            &["libx264"]
        };

        let mut hw_used = String::new();
        let mut last_err: Option<anyhow::Error> = None;

        'outer: for (vf, with_subs) in [(&vf_with_subs, true), (&vf_no_subs, false)] {
            if !with_subs && subtitle_ass_path.is_none() {
                break;
            }
            for &codec in try_codecs {
                match self
                    .run_ffmpeg_encode(input_path, out_mp4, vf, layout, codec)
                    .await
                {
                    Ok(()) => {
                        hw_used = codec.to_string();
                        last_err = None;
                        break 'outer;
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if with_subs && msg.contains("No such filter: 'ass'") {
                            warn!(
                                "FFmpeg build lacks libass ('ass' filter); retrying 9:16 render with sidecar .ass subtitles"
                            );
                            last_err = Some(err);
                            break; // skip remaining codecs for vf_with_subs and move to vf_no_subs
                        }
                        warn!(codec = codec, error = %msg, "vertical clip encode attempt failed");
                        last_err = Some(err);
                    }
                }
            }
        }

        if let Some(err) = last_err {
            return Err(err).context("vertical clip encode failed");
        }

        let meta = tokio::fs::metadata(out_mp4)
            .await
            .with_context(|| format!("missing rendered clip at {}", out_mp4.display()))?;

        info!(
            out = %out_mp4.display(),
            bytes = meta.len(),
            hw = %hw_used,
            face_track = face.face_detected,
            method = %face.method,
            "StreamClip 9:16 vertical clip rendered"
        );

        Ok(RenderOutput {
            mp4_path: out_mp4.to_path_buf(),
            subtitle_ass_path,
            video_bytes: meta.len(),
            face_track_used: face.face_detected,
            hw_accel_used: hw_used,
        })
    }

    async fn run_ffmpeg_encode(
        &self,
        input_path: &Path,
        out_mp4: &Path,
        filter_spec: &str,
        layout: CropLayout,
        vcodec: &str,
    ) -> Result<()> {
        let mut args: Vec<String> = vec![
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-y".into(),
            "-i".into(),
            input_path.to_string_lossy().into_owned(),
        ];

        if matches!(layout, CropLayout::SplitScreen) {
            args.extend([
                "-filter_complex".into(),
                filter_spec.to_string(),
                "-map".into(),
                "[vout]".into(),
                "-map".into(),
                "0:a?".into(),
            ]);
        } else {
            args.extend(["-vf".into(), filter_spec.to_string()]);
        }

        args.extend(["-c:v".into(), vcodec.to_string()]);
        if vcodec == "h264_videotoolbox" {
            args.extend([
                "-b:v".into(),
                "6000k".into(),
                "-allow_sw".into(),
                "1".into(),
            ]);
        } else {
            args.extend([
                "-preset".into(),
                "veryfast".into(),
                "-crf".into(),
                "22".into(),
            ]);
        }

        args.extend([
            "-pix_fmt".into(),
            "yuv420p".into(),
            "-r".into(),
            "30".into(),
            "-af".into(),
            "loudnorm=I=-14:TP=-1.5:LRA=11".into(),
            "-c:a".into(),
            "aac".into(),
            "-b:a".into(),
            "128k".into(),
            "-ar".into(),
            "44100".into(),
            "-movflags".into(),
            "+faststart".into(),
            out_mp4.to_string_lossy().into_owned(),
        ]);

        let out = ProcessSupervisor::global()
            .command(ProcessCategory::Media, &format!("streamclip-render-{}", vcodec), &self.ffmpeg_bin)
            .args(&args)
            .output()
            .await
            .context("failed to execute ffmpeg vertical clip render")?;

        if !out.status.success() {
            return Err(anyhow!(
                "ffmpeg ({}) render failed: {}",
                vcodec,
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    }
}

/// Build the FFmpeg video filter string for 9:16 vertical reframe + optional burned-in ASS subtitles.
pub fn build_vertical_filter_graph(
    layout: CropLayout,
    crop_x_ratio: f32,
    ass_path: Option<&Path>,
) -> String {
    let clamped_x = crop_x_ratio.clamp(0.15, 0.85);
    let sub_suffix = ass_path
        .map(|p| {
            let escaped = escape_ffmpeg_filter_path(&p.to_string_lossy());
            format!(",ass=filename='{}'", escaped)
        })
        .unwrap_or_default();

    match layout {
        CropLayout::SplitScreen => {
            // Top 1080x720 webcam/face region + bottom 1080x1200 gameplay/action region
            format!(
                "[0:v]split=2[top][bot];\
                [top]crop=iw*0.45:ih*0.45:iw*0.55:0,scale=1080:720:force_original_aspect_ratio=increase,crop=1080:720[t];\
                [bot]scale=1080:1200:force_original_aspect_ratio=increase,crop=1080:1200[b];\
                [t][b]vstack=inputs=2,setsar=1{}[vout]",
                sub_suffix
            )
        }
        CropLayout::FaceTrack => {
            // Dynamic 9:16 crop centered on MediaPipe tracked face X ratio, clamped to bounds
            format!(
                "crop=w='min(iw,ih*9/16)':h='ih':x='max(0,min(iw-ow,iw*{:.4}-ow/2))':y=0,\
                scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1{}",
                clamped_x, sub_suffix
            )
        }
        CropLayout::Center => {
            format!(
                "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1{}",
                sub_suffix
            )
        }
    }
}

fn escape_ffmpeg_filter_path(path: &str) -> String {
    path.replace('\\', "\\\\")
        .replace(':', "\\:")
        .replace('\'', "\\'")
}

/// Generate a kinetic ASS subtitle file (1080x1920 PlayRes) with bold karaoke-style
/// active-word highlighting in the lower-third TikTok/Reels safe zone.
pub fn build_kinetic_ass_subtitles(words: &[WordTimestamp], fallback_caption: &str) -> String {
    let mut active_words: Vec<WordTimestamp> = words.to_vec();
    if active_words.is_empty() && !fallback_caption.trim().is_empty() {
        let toks: Vec<&str> = fallback_caption.split_whitespace().take(16).collect();
        let step = 0.45_f64;
        active_words = toks
            .into_iter()
            .enumerate()
            .map(|(i, w)| WordTimestamp {
                word: w.to_string(),
                start_sec: i as f64 * step,
                end_sec: (i + 1) as f64 * step,
            })
            .collect();
    }
    if active_words.is_empty() {
        return String::new();
    }

    let mut ass = String::from(
        "[Script Info]\n\
         Title: FieldLog StreamClip Kinetic Subtitles\n\
         ScriptType: v4.00+\n\
         PlayResX: 1080\n\
         PlayResY: 1920\n\
         ScaledBorderAndShadow: yes\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Kinetic,Arial,74,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,3,2,60,60,290,1\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
    );

    // Group into punchy 4-word chunks and emit per-word active yellow highlight dialogue lines
    for chunk in active_words.chunks(4) {
        for (active_idx, w) in chunk.iter().enumerate() {
            let start = format_ass_time(w.start_sec);
            let end = format_ass_time(w.end_sec.max(w.start_sec + 0.12));
            let rendered_line: String = chunk
                .iter()
                .enumerate()
                .map(|(i, cw)| {
                    let clean = cw.word.replace(['{', '}', '\n', '\r'], "");
                    if i == active_idx {
                        format!("{{\\c&H0000FFFF&\\fscx108\\fscy108}}{}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}", clean)
                    } else {
                        clean
                    }
                })
                .collect::<Vec<_>>()
                .join(" ");
            ass.push_str(&format!(
                "Dialogue: 0,{},{},Kinetic,,0,0,0,,{}\n",
                start, end, rendered_line
            ));
        }
    }

    ass
}

fn format_ass_time(sec: f64) -> String {
    let clamped = sec.max(0.0);
    let hours = (clamped / 3600.0).floor() as u32;
    let mins = ((clamped % 3600.0) / 60.0).floor() as u32;
    let secs = (clamped % 60.0).floor() as u32;
    let centis = ((clamped - clamped.floor()) * 100.0).round() as u32 % 100;
    format!("{}:{:02}:{:02}.{:02}", hours, mins, secs, centis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_kinetic_ass_with_word_highlights() {
        let words = vec![
            WordTimestamp { word: "NO".into(), start_sec: 0.0, end_sec: 0.3 },
            WordTimestamp { word: "WAY".into(), start_sec: 0.3, end_sec: 0.7 },
            WordTimestamp { word: "CLIP".into(), start_sec: 0.7, end_sec: 1.1 },
            WordTimestamp { word: "THAT!".into(), start_sec: 1.1, end_sec: 1.6 },
        ];
        let ass = build_kinetic_ass_subtitles(&words, "");
        assert!(ass.contains("PlayResX: 1080"));
        assert!(ass.contains("PlayResY: 1920"));
        assert!(ass.contains("Dialogue: 0,0:00:00.00,0:00:00.30,Kinetic"));
        assert!(ass.contains("\\c&H0000FFFF&"));
    }

    #[test]
    fn builds_face_track_and_split_filters() {
        let ft = build_vertical_filter_graph(CropLayout::FaceTrack, 0.38, None);
        assert!(ft.contains("iw*0.3800"));
        assert!(ft.contains("scale=1080:1920"));

        let sp = build_vertical_filter_graph(CropLayout::SplitScreen, 0.5, None);
        assert!(sp.contains("vstack=inputs=2"));
    }
}
