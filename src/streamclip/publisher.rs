use crate::streamclip::types::{ClipItem, PublishReceipt};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde_json::{json, Value};
use std::env;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// Direct social publisher for StreamClip supporting:
/// - TikTok Content Posting API v2 (direct post & drafts inbox)
/// - Instagram Graph API v21.0 Reels (`/{ig-user-id}/media` + `/{ig-user-id}/media_publish`)
/// - Manual-approval fallback queue (`review/<clip_id>/`) when API review or credentials are pending
pub struct ClipSocialPublisher {
    http: Client,
    tiktok_api_base: String,
    instagram_api_base: String,
    tiktok_access_token: Option<String>,
    instagram_access_token: Option<String>,
    instagram_account_id: Option<String>,
    public_url: Option<String>,
}

impl ClipSocialPublisher {
    pub fn from_env() -> Self {
        let tiktok_api_base = env::var("TIKTOK_API_BASE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://open.tiktokapis.com".to_string());
        let instagram_api_base = env::var("INSTAGRAM_API_BASE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://graph.facebook.com".to_string());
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
                .expect("streamclip publisher reqwest client"),
            tiktok_api_base: tiktok_api_base.trim_end_matches('/').to_string(),
            instagram_api_base: instagram_api_base.trim_end_matches('/').to_string(),
            tiktok_access_token,
            instagram_access_token,
            instagram_account_id,
            public_url,
        }
    }

    pub fn with_overrides(
        tiktok_api_base: String,
        instagram_api_base: String,
        tiktok_access_token: Option<String>,
        instagram_access_token: Option<String>,
        instagram_account_id: Option<String>,
        public_url: Option<String>,
    ) -> Self {
        Self {
            http: Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("streamclip publisher reqwest client"),
            tiktok_api_base: tiktok_api_base.trim_end_matches('/').to_string(),
            instagram_api_base: instagram_api_base.trim_end_matches('/').to_string(),
            tiktok_access_token,
            instagram_access_token,
            instagram_account_id,
            public_url,
        }
    }

    pub fn tiktok_ready(&self) -> bool {
        self.tiktok_access_token.is_some()
    }

    pub fn instagram_ready(&self) -> bool {
        self.instagram_access_token.is_some()
            && self.instagram_account_id.is_some()
            && self.public_url.is_some()
    }

    /// Stage a rendered clip + metadata bundle into `review_root/<clip_id>/`
    /// so the creator can review/approve or upload manually when social API review is pending.
    pub async fn stage_manual_review_bundle(
        &self,
        clip: &ClipItem,
        review_root: &Path,
        platform: &str,
        reason: &str,
    ) -> Result<PathBuf> {
        let bundle_dir = review_root.join(&clip.id);
        tokio::fs::create_dir_all(&bundle_dir).await?;

        if let Some(mp4) = &clip.rendered_mp4_path {
            let src = Path::new(mp4);
            if src.exists() {
                let dst = bundle_dir.join(format!("{}.mp4", clip.id));
                let _ = tokio::fs::copy(src, &dst).await;
            }
        }
        if let Some(ass) = &clip.subtitle_ass_path {
            let src = Path::new(ass);
            if src.exists() {
                let dst = bundle_dir.join(format!("{}.ass", clip.id));
                let _ = tokio::fs::copy(src, &dst).await;
            }
        }

        let manifest = json!({
            "clip_id": clip.id,
            "platform": platform,
            "reason": reason,
            "caption": clip.caption,
            "transcript": clip.transcript,
            "trigger_reason": clip.trigger_reason,
            "scores": clip.scores,
            "rendered_mp4": format!("{}.mp4", clip.id),
            "staged_at": Utc::now().to_rfc3339(),
        });
        tokio::fs::write(
            bundle_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )
        .await?;

        Ok(bundle_dir)
    }

    /// Publish a clip to TikTok via Content Posting API v2 (`direct` or `inbox` mode).
    /// Falls back cleanly to the manual-approval review folder when `TIKTOK_ACCESS_TOKEN` is unset.
    pub async fn publish_tiktok(
        &self,
        clip: &ClipItem,
        review_root: &Path,
        caption_override: Option<&str>,
        privacy_level: Option<&str>,
        direct_post: bool,
    ) -> Result<PublishReceipt> {
        let Some(token) = self.tiktok_access_token.as_deref() else {
            let reason = "TIKTOK_ACCESS_TOKEN not configured (API review pending); staged in manual review folder";
            let bundle = self
                .stage_manual_review_bundle(clip, review_root, "tiktok", reason)
                .await?;
            return Ok(PublishReceipt {
                platform: "tiktok".into(),
                status: "manual_review_fallback".into(),
                external_id: None,
                review_bundle_dir: Some(bundle.to_string_lossy().into_owned()),
                message: reason.into(),
                published_at: Utc::now().to_rfc3339(),
            });
        };

        let mp4_path = clip
            .rendered_mp4_path
            .as_deref()
            .ok_or_else(|| anyhow!("clip '{}' has no rendered MP4 yet", clip.id))?;
        let bytes = tokio::fs::read(mp4_path)
            .await
            .with_context(|| format!("failed reading rendered MP4 {}", mp4_path))?;
        let video_size = bytes.len() as u64;
        if video_size == 0 {
            return Err(anyhow!("rendered MP4 for clip '{}' is empty", clip.id));
        }

        let title = caption_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&clip.caption);
        let privacy = privacy_level
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("SELF_ONLY");

        let (init_url, init_payload) = if direct_post {
            (
                format!("{}/v2/post/publish/video/init/", self.tiktok_api_base),
                json!({
                    "post_info": {
                        "title": title,
                        "privacy_level": privacy,
                        "disable_duet": false,
                        "disable_comment": false,
                        "disable_stitch": false
                    },
                    "source_info": {
                        "source": "FILE_UPLOAD",
                        "video_size": video_size,
                        "chunk_size": video_size,
                        "total_chunk_count": 1
                    }
                }),
            )
        } else {
            (
                format!("{}/v2/post/publish/inbox/video/init/", self.tiktok_api_base),
                json!({
                    "source_info": {
                        "source": "FILE_UPLOAD",
                        "video_size": video_size,
                        "chunk_size": video_size,
                        "total_chunk_count": 1
                    }
                }),
            )
        };

        let init_resp = self
            .http
            .post(&init_url)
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
            .context("failed uploading clip bytes to TikTok upload_url")?;

        if !put_resp.status().is_success() {
            let st = put_resp.status();
            let err = put_resp.text().await.unwrap_or_default();
            return Err(anyhow!("TikTok upload HTTP {}: {}", st, err));
        }

        let status = if direct_post {
            "published".to_string()
        } else {
            "uploaded_to_drafts_inbox".to_string()
        };

        info!(clip_id = %clip.id, publish_id = %publish_id, status = %status, "TikTok upload succeeded");

        Ok(PublishReceipt {
            platform: "tiktok".into(),
            status,
            external_id: if publish_id.is_empty() { None } else { Some(publish_id) },
            review_bundle_dir: None,
            message: if direct_post {
                "Published directly to TikTok via Content Posting API v2".into()
            } else {
                "Uploaded to TikTok Drafts Inbox; open TikTok app to finalize".into()
            },
            published_at: Utc::now().to_rfc3339(),
        })
    }

    /// Publish a clip as an Instagram Reel via Meta Instagram Graph API v21.0.
    /// Falls back cleanly to the manual-approval review folder when credentials or public URL are unset.
    pub async fn publish_instagram_reel(
        &self,
        clip: &ClipItem,
        review_root: &Path,
        caption_override: Option<&str>,
        public_base_override: Option<&str>,
    ) -> Result<PublishReceipt> {
        let base_url = public_base_override
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
            .or(self.public_url.as_deref());

        let (Some(token), Some(ig_id), Some(base_url)) = (
            self.instagram_access_token.as_deref(),
            self.instagram_account_id.as_deref(),
            base_url,
        ) else {
            let reason = "INSTAGRAM_ACCESS_TOKEN, INSTAGRAM_ACCOUNT_ID, or FIELDLOG_PUBLIC_URL not configured; staged in manual review folder";
            let bundle = self
                .stage_manual_review_bundle(clip, review_root, "instagram", reason)
                .await?;
            return Ok(PublishReceipt {
                platform: "instagram".into(),
                status: "manual_review_fallback".into(),
                external_id: None,
                review_bundle_dir: Some(bundle.to_string_lossy().into_owned()),
                message: reason.into(),
                published_at: Utc::now().to_rfc3339(),
            });
        };

        let caption = caption_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&clip.caption);

        let video_url = format!("{}/api/streamclip/clips/{}/video.mp4", base_url, clip.id);
        let create_url = format!("{}/v21.0/{}/media", self.instagram_api_base, ig_id);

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
            .context("failed creating Instagram Reels container")?;

        let create_status = create_resp.status();
        let create_body: Value = create_resp.json().await.unwrap_or_else(|_| json!({}));
        if !create_status.is_success() {
            return Err(anyhow!(
                "Instagram container HTTP {}: {}",
                create_status,
                create_body
            ));
        }

        let creation_id = create_body["id"]
            .as_str()
            .ok_or_else(|| anyhow!("Instagram container missing id: {}", create_body))?
            .to_string();

        // Poll container status until FINISHED (fast poll for local/sandbox mocks, capped at 15 tries)
        let status_url = format!(
            "{}/v21.0/{}?fields=status_code,status&access_token={}",
            self.instagram_api_base, creation_id, token
        );
        for attempt in 0..15 {
            if attempt > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            if let Ok(r) = self.http.get(&status_url).send().await {
                if let Ok(v) = r.json::<Value>().await {
                    let code = v["status_code"].as_str().unwrap_or("");
                    if code == "FINISHED" {
                        break;
                    }
                    if code == "ERROR" {
                        return Err(anyhow!("Instagram Reel container processing failed: {}", v));
                    }
                }
            }
        }

        let pub_url = format!("{}/v21.0/{}/media_publish", self.instagram_api_base, ig_id);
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
            warn!(status = %pub_status, body = %pub_body, "Instagram publish failed");
            return Err(anyhow!(
                "Instagram publish HTTP {}: {}",
                pub_status,
                pub_body
            ));
        }

        let media_id = pub_body["id"].as_str().map(str::to_string);
        info!(clip_id = %clip.id, media_id = ?media_id, "Instagram Reel published");

        Ok(PublishReceipt {
            platform: "instagram".into(),
            status: "published".into(),
            external_id: media_id,
            review_bundle_dir: None,
            message: format!("Published Instagram Reel via Graph API v21.0 ({})", video_url),
            published_at: Utc::now().to_rfc3339(),
        })
    }
}
