use crate::store::CasStore;
use anyhow::{anyhow, Context, Result};
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Value};
use std::env;
use std::path::{Path, PathBuf};
use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize)]
pub struct SocialStatus {
    pub tiktok_configured: bool,
    pub instagram_configured: bool,
    pub public_url: Option<String>,
    pub env_file: String,
    pub required_env_vars: Value,
}

pub struct SocialPublisher {
    http: Client,
    ffmpeg_bin: String,
    tiktok_access_token: Option<String>,
    instagram_access_token: Option<String>,
    instagram_account_id: Option<String>,
    public_url: Option<String>,
}

impl SocialPublisher {
    pub fn from_env() -> Self {
        let ffmpeg_bin = env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());
        let tiktok_access_token = env::var("TIKTOK_ACCESS_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let instagram_access_token = env::var("INSTAGRAM_ACCESS_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let instagram_account_id = env::var("INSTAGRAM_ACCOUNT_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let public_url = env::var("FIELDLOG_PUBLIC_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());

        Self {
            http: Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .expect("social reqwest client"),
            ffmpeg_bin,
            tiktok_access_token,
            instagram_access_token,
            instagram_account_id,
            public_url,
        }
    }

    pub fn status(&self) -> SocialStatus {
        let home = env::var("HOME").unwrap_or_else(|_| "~".to_string());
        SocialStatus {
            tiktok_configured: self.tiktok_access_token.is_some(),
            instagram_configured: self.instagram_access_token.is_some()
                && self.instagram_account_id.is_some(),
            public_url: self.public_url.clone(),
            env_file: format!("{}/.config/fieldlog/env", home),
            required_env_vars: json!({
                "tiktok": ["TIKTOK_ACCESS_TOKEN"],
                "instagram": ["INSTAGRAM_ACCESS_TOKEN", "INSTAGRAM_ACCOUNT_ID", "FIELDLOG_PUBLIC_URL"]
            }),
        }
    }

    /// Render a 1080x1920 9:16 H.264/AAC MP4 (loudness-normalized, +faststart) ready for TikTok & Instagram Reels.
    pub async fn render_vertical_mp4(
        &self,
        store: &CasStore,
        entry_id: &str,
        out_path: &Path,
    ) -> Result<u64> {
        let manifest = store.get_entry(entry_id).await?;
        if manifest.chunks.is_empty() {
            return Err(anyhow!("entry '{}' has no media chunks", entry_id));
        }

        let tmp_dir = env::temp_dir().join(format!("fieldlog_vert_{}", Uuid::new_v4()));
        tokio::fs::create_dir_all(&tmp_dir).await?;
        let raw_in = tmp_dir.join("input.webm");

        let mut f = tokio::fs::File::create(&raw_in).await?;
        for chunk in &manifest.chunks {
            let p = store.block_path(&chunk.sha256)?;
            let bytes = tokio::fs::read(&p).await?;
            tokio::io::AsyncWriteExt::write_all(&mut f, &bytes).await?;
        }
        drop(f);

        if let Some(parent) = out_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }

        let ff = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "ffmpeg-vertical-mp4", &self.ffmpeg_bin)
            .args([
                "-y",
                "-i",
                raw_in.to_str().unwrap(),
                "-vf",
                "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                "-af",
                "loudnorm=I=-14:TP=-1.5:LRA=11",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                out_path.to_str().unwrap(),
            ])
            .output()
            .await
            .context("failed to execute ffmpeg for 9:16 vertical export")?;

        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;

        if !ff.status.success() {
            let err = String::from_utf8_lossy(&ff.stderr);
            return Err(anyhow!("ffmpeg 9:16 transcode failed: {}", err));
        }

        let meta = tokio::fs::metadata(out_path).await?;
        Ok(meta.len())
    }

    /// Save a 9:16 vertical MP4 into ~/Downloads/FieldLog-Social/ and optionally reveal in Finder for instant AirDrop.
    pub async fn export_vertical_to_downloads(
        &self,
        store: &CasStore,
        entry_id: &str,
        reveal_in_finder: bool,
    ) -> Result<(PathBuf, u64)> {
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let out_dir = PathBuf::from(home).join("Downloads/FieldLog-Social");
        tokio::fs::create_dir_all(&out_dir).await?;
        let out_path = out_dir.join(format!("{}_vertical_9x16.mp4", entry_id));
        let size = self.render_vertical_mp4(store, entry_id, &out_path).await?;
        if reveal_in_finder {
            if let Ok((id, mut child)) = ProcessSupervisor::global()
                .command(ProcessCategory::Media, "reveal-in-finder", "open")
                .args(["-R", out_path.to_str().unwrap()])
                .spawn()
            {
                tokio::spawn(async move {
                    let code = child.wait().await.ok().and_then(|s| s.code());
                    ProcessSupervisor::global().mark_exited(&id, code).await;
                });
            }
        }
        Ok((out_path, size))
    }

    /// Upload a 9:16 MP4 directly into the user's TikTok Drafts / Inbox via TikTok Content Posting API v2.
    pub async fn publish_tiktok_draft(
        &self,
        store: &CasStore,
        entry_id: &str,
        caption: Option<&str>,
    ) -> Result<Value> {
        let token = self.tiktok_access_token.as_deref().ok_or_else(|| {
            anyhow!("TIKTOK_ACCESS_TOKEN is not set in ~/.config/fieldlog/env")
        })?;

        let tmp_mp4 = env::temp_dir().join(format!("fieldlog_tt_{}.mp4", Uuid::new_v4()));
        let video_size = self.render_vertical_mp4(store, entry_id, &tmp_mp4).await?;
        let bytes = tokio::fs::read(&tmp_mp4).await?;
        let _ = tokio::fs::remove_file(&tmp_mp4).await;

        let init_payload = json!({
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": video_size,
                "chunk_size": video_size,
                "total_chunk_count": 1
            }
        });

        let init_resp = self
            .http
            .post("https://open.tiktokapis.com/v2/post/publish/inbox/video/init/")
            .bearer_auth(token)
            .header("Content-Type", "application/json; charset=UTF-8")
            .json(&init_payload)
            .send()
            .await
            .context("failed connecting to TikTok Content Posting API")?;

        let init_status = init_resp.status();
        let init_body: Value = init_resp.json().await.unwrap_or_else(|_| json!({}));
        if !init_status.is_success() {
            return Err(anyhow!("TikTok init HTTP {}: {}", init_status, init_body));
        }

        let upload_url = init_body["data"]["upload_url"]
            .as_str()
            .ok_or_else(|| anyhow!("TikTok init missing upload_url: {}", init_body))?;
        let publish_id = init_body["data"]["publish_id"]
            .as_str()
            .unwrap_or("")
            .to_string();

        let range_hdr = format!("bytes 0-{}/{}", video_size.saturating_sub(1), video_size);
        let put_resp = self
            .http
            .put(upload_url)
            .header("Content-Type", "video/mp4")
            .header("Content-Range", range_hdr)
            .body(bytes)
            .send()
            .await
            .context("failed uploading MP4 bytes to TikTok upload_url")?;

        if !put_resp.status().is_success() {
            let st = put_resp.status();
            let err = put_resp.text().await.unwrap_or_default();
            return Err(anyhow!("TikTok upload HTTP {}: {}", st, err));
        }

        Ok(json!({
            "platform": "tiktok",
            "status": "uploaded_to_drafts_inbox",
            "publish_id": publish_id,
            "entry_id": entry_id,
            "video_bytes": video_size,
            "caption": caption.unwrap_or(""),
            "next_step": "Open TikTok on your phone -> Notifications / Inbox -> finish editing and post."
        }))
    }

    /// Publish a 9:16 MP4 as an Instagram Reel via Meta Instagram Graph API v21.0.
    pub async fn publish_instagram_reel(
        &self,
        entry_id: &str,
        caption: &str,
        public_base_override: Option<&str>,
    ) -> Result<Value> {
        let token = self.instagram_access_token.as_deref().ok_or_else(|| {
            anyhow!("INSTAGRAM_ACCESS_TOKEN is not set in ~/.config/fieldlog/env")
        })?;
        let ig_id = self.instagram_account_id.as_deref().ok_or_else(|| {
            anyhow!("INSTAGRAM_ACCOUNT_ID is not set in ~/.config/fieldlog/env")
        })?;
        let base_url = public_base_override
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
            .or(self.public_url.as_deref())
            .ok_or_else(|| {
                anyhow!("FIELDLOG_PUBLIC_URL (public https:// URL reachable by Meta) is required for Instagram Reels API")
            })?;

        let video_url = format!("{}/api/entries/{}/export-vertical.mp4", base_url, entry_id);
        let create_url = format!("https://graph.facebook.com/v21.0/{}/media", ig_id);
        let create_resp = self
            .http
            .post(&create_url)
            .form(&[
                ("media_type", "REELS"),
                ("video_url", video_url.as_str()),
                ("caption", caption),
                ("share_to_feed", "true"),
                ("access_token", token),
            ])
            .send()
            .await
            .context("failed creating Instagram Reels media container")?;

        let create_status = create_resp.status();
        let create_body: Value = create_resp.json().await.unwrap_or_else(|_| json!({}));
        if !create_status.is_success() {
            return Err(anyhow!("Instagram container HTTP {}: {}", create_status, create_body));
        }

        let creation_id = create_body["id"]
            .as_str()
            .ok_or_else(|| anyhow!("Instagram container missing id: {}", create_body))?
            .to_string();

        // Poll container processing status until FINISHED (max ~45s)
        let status_url = format!(
            "https://graph.facebook.com/v21.0/{}?fields=status_code,status&access_token={}",
            creation_id, token
        );
        for _ in 0..15 {
            tokio::time::sleep(std::time::Duration::from_secs(3)).await;
            if let Ok(r) = self.http.get(&status_url).send().await {
                if let Ok(v) = r.json::<Value>().await {
                    let code = v["status_code"].as_str().unwrap_or("");
                    if code == "FINISHED" {
                        break;
                    }
                    if code == "ERROR" {
                        return Err(anyhow!("Instagram Reel processing failed: {}", v));
                    }
                }
            }
        }

        let pub_url = format!("https://graph.facebook.com/v21.0/{}/media_publish", ig_id);
        let pub_resp = self
            .http
            .post(&pub_url)
            .form(&[
                ("creation_id", creation_id.as_str()),
                ("access_token", token),
            ])
            .send()
            .await
            .context("failed publishing Instagram Reel")?;

        let pub_status = pub_resp.status();
        let pub_body: Value = pub_resp.json().await.unwrap_or_else(|_| json!({}));
        if !pub_status.is_success() {
            return Err(anyhow!("Instagram publish HTTP {}: {}", pub_status, pub_body));
        }

        Ok(json!({
            "platform": "instagram",
            "status": "published_reel",
            "media_id": pub_body["id"],
            "creation_id": creation_id,
            "entry_id": entry_id,
            "video_url": video_url
        }))
    }

    /// Generate a ready-to-paste TikTok / Instagram Reels caption + hashtags from a transcript.
    pub fn build_caption(transcript: Option<&str>, entry_id: &str) -> String {
        let tx = transcript.unwrap_or("").trim();
        if tx.is_empty() {
            return format!(
                "Field note captured live on FieldLog ({}).\n\n#fieldlog #buildinpublic #ai #tech",
                entry_id
            );
        }
        let first_sentence: String = tx
            .split(|c| c == '.' || c == '!' || c == '?' || c == '\n')
            .map(str::trim)
            .find(|s| s.len() >= 12)
            .unwrap_or(tx)
            .chars()
            .take(180)
            .collect();
        format!(
            "{}\n\nRecorded live with FieldLog.\n#fieldlog #buildinpublic #reels #tiktok #ai",
            first_sentence
        )
    }
}
