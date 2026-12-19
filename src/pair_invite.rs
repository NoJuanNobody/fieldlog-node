use crate::identity::NodeIdentity;
use axum::http::StatusCode;
use chrono::{DateTime, Duration, Utc};
use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use tokio::sync::Mutex;

const SHORT_CODE_ALPHABET: &[u8] = b"ABCDEFGHJKMNPQRSTUVWXYZ23456789";
const TOKEN_ALPHABET: &[u8] = b"abcdefghjkmnpqrstuvwxyz23456789";
const MAX_CLOCK_SKEW_SECS: i64 = 120;
const DEFAULT_TTL_SECS: i64 = 86_400; // 24 hours
const MAX_TTL_SECS: i64 = 86_400;
const MIN_TTL_SECS: i64 = 60;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairInviteRecord {
    pub token: String,
    pub short_code: String,
    pub inviter_node_id: String,
    pub inviter_display_name: String,
    pub inviter_fingerprint: String,
    pub timestamp: DateTime<Utc>,
    pub ttl_secs: i64,
    pub expires_at: DateTime<Utc>,
    pub signature: String,
    #[serde(default)]
    pub revoked: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CreatePairInviteReq {
    pub inviter_node_id: String,
    pub display_name: String,
    pub timestamp: DateTime<Utc>,
    #[serde(default = "default_ttl")]
    pub ttl_secs: i64,
    pub signature: String,
}

fn default_ttl() -> i64 {
    DEFAULT_TTL_SECS
}

#[derive(Debug, Clone, Deserialize)]
pub struct TurnCredentialsReq {
    pub node_id: String,
    pub timestamp: DateTime<Utc>,
    pub signature: String,
}

pub fn node_fingerprint(node_id: &str) -> String {
    let digest = Sha256::digest(node_id.trim().as_bytes());
    format!("{:02X}-{:02X}", digest[0], digest[1])
}

pub fn format_short_code(code: &str) -> String {
    let clean: String = code
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if clean.len() == 6 {
        format!("{}-{}", &clean[0..3], &clean[3..6])
    } else {
        clean
    }
}

pub fn canonical_invite_bytes(
    inviter_node_id: &str,
    display_name: &str,
    timestamp: &DateTime<Utc>,
    ttl_secs: i64,
) -> Vec<u8> {
    format!(
        "pair_invite|{}|{}|{}|{}",
        inviter_node_id.trim(),
        display_name.trim(),
        timestamp.to_rfc3339(),
        ttl_secs
    )
    .into_bytes()
}

pub fn verify_pair_invite_record(rec: &PairInviteRecord) -> bool {
    let canonical = canonical_invite_bytes(
        &rec.inviter_node_id,
        &rec.inviter_display_name,
        &rec.timestamp,
        rec.ttl_secs,
    );
    NodeIdentity::verify_hex(&rec.inviter_node_id, &canonical, &rec.signature).unwrap_or(false)
}

pub fn canonical_turn_bytes(node_id: &str, timestamp: &DateTime<Utc>) -> Vec<u8> {
    format!("turn|{}|{}", node_id.trim(), timestamp.to_rfc3339()).into_bytes()
}

struct StoreInner {
    invites: Vec<PairInviteRecord>,
    create_hits: HashMap<String, VecDeque<DateTime<Utc>>>,
    lookup_hits: HashMap<String, VecDeque<DateTime<Utc>>>,
}

pub struct PairInviteStore {
    path: PathBuf,
    inner: Mutex<StoreInner>,
}

impl PairInviteStore {
    pub fn open(data_dir: &Path) -> Self {
        let path = data_dir.join("pair_invites.json");
        let invites: Vec<PairInviteRecord> = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        Self {
            path,
            inner: Mutex::new(StoreInner {
                invites,
                create_hits: HashMap::new(),
                lookup_hits: HashMap::new(),
            }),
        }
    }

    fn save_atomic(&self, invites: &[PairInviteRecord]) {
        if let Some(parent) = self.path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(invites) {
            let tmp = self
                .path
                .with_extension(format!("tmp.{}", uuid::Uuid::new_v4()));
            if fs::write(&tmp, json).is_ok() {
                let _ = fs::rename(&tmp, &self.path);
            }
        }
    }

    fn generate_random(alphabet: &[u8], len: usize) -> String {
        let mut rng = rand::thread_rng();
        (0..len)
            .map(|_| {
                let idx = rng.gen_range(0..alphabet.len());
                alphabet[idx] as char
            })
            .collect()
    }

    pub async fn create(
        &self,
        req: CreatePairInviteReq,
    ) -> Result<PairInviteRecord, (StatusCode, String)> {
        let node_id = req.inviter_node_id.trim().to_ascii_lowercase();
        if node_id.len() != 64 || !node_id.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err((
                StatusCode::BAD_REQUEST,
                "inviter_node_id must be 64-char hex Ed25519 key".to_string(),
            ));
        }
        let display_name = req.display_name.trim().to_string();
        if display_name.is_empty() || display_name.len() > 64 {
            return Err((
                StatusCode::BAD_REQUEST,
                "display_name must be 1..=64 characters".to_string(),
            ));
        }

        let now = Utc::now();
        let skew = (now - req.timestamp).num_seconds().abs();
        if skew > MAX_CLOCK_SKEW_SECS {
            return Err((
                StatusCode::BAD_REQUEST,
                "invite timestamp outside allowed clock-skew window".to_string(),
            ));
        }

        let ttl_secs = req.ttl_secs.clamp(MIN_TTL_SECS, MAX_TTL_SECS);
        let canonical = canonical_invite_bytes(&node_id, &display_name, &req.timestamp, ttl_secs);
        if !NodeIdentity::verify_hex(&node_id, &canonical, &req.signature).unwrap_or(false) {
            return Err((
                StatusCode::UNAUTHORIZED,
                "invalid ed25519 invite signature".to_string(),
            ));
        }

        let mut guard = self.inner.lock().await;

        // Rate-limit invite creation: max 15 per hour per node_id
        let hits = guard.create_hits.entry(node_id.clone()).or_default();
        let cutoff = now - Duration::hours(1);
        while hits.front().is_some_and(|t| *t < cutoff) {
            hits.pop_front();
        }
        if hits.len() >= 15 {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                "invite creation rate limit exceeded; try again later".to_string(),
            ));
        }
        hits.push_back(now);

        // Prune expired invites
        guard.invites.retain(|i| !i.revoked && i.expires_at > now);

        // Generate unique token and 6-char human code
        let mut token = Self::generate_random(TOKEN_ALPHABET, 10);
        while guard.invites.iter().any(|i| i.token == token) {
            token = Self::generate_random(TOKEN_ALPHABET, 10);
        }
        let mut short_code = Self::generate_random(SHORT_CODE_ALPHABET, 6);
        while guard.invites.iter().any(|i| i.short_code == short_code) {
            short_code = Self::generate_random(SHORT_CODE_ALPHABET, 6);
        }

        let record = PairInviteRecord {
            token,
            short_code,
            inviter_fingerprint: node_fingerprint(&node_id),
            inviter_node_id: node_id,
            inviter_display_name: display_name,
            timestamp: req.timestamp,
            ttl_secs,
            expires_at: req.timestamp + Duration::seconds(ttl_secs),
            signature: req.signature,
            revoked: false,
        };

        guard.invites.push(record.clone());
        self.save_atomic(&guard.invites);
        Ok(record)
    }

    pub async fn resolve(
        &self,
        token_or_code: &str,
        client_key: &str,
    ) -> Result<PairInviteRecord, (StatusCode, String)> {
        let now = Utc::now();
        let mut guard = self.inner.lock().await;

        // Rate-limit lookups: max 30 per minute per IP/client
        let hits = guard
            .lookup_hits
            .entry(client_key.to_string())
            .or_default();
        let cutoff = now - Duration::minutes(1);
        while hits.front().is_some_and(|t| *t < cutoff) {
            hits.pop_front();
        }
        if hits.len() >= 30 {
            return Err((
                StatusCode::TOO_MANY_REQUESTS,
                "too many invite lookups; wait a moment".to_string(),
            ));
        }
        hits.push_back(now);

        let raw = token_or_code.trim();
        let lower = raw.to_ascii_lowercase();
        let code_norm: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_uppercase())
            .collect();

        let found = guard.invites.iter().find(|i| {
            !i.revoked
                && i.expires_at > now
                && (i.token == lower || (!code_norm.is_empty() && i.short_code == code_norm))
        });

        match found {
            Some(rec) => Ok(rec.clone()),
            None => Err((
                StatusCode::NOT_FOUND,
                "invite not found or expired".to_string(),
            )),
        }
    }
}

pub fn default_stun_servers() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({ "urls": ["stun:stun.cloudflare.com:3478", "stun:stun.l.google.com:19302"] }),
    ]
}

/// Mint short-lived (10-minute) Cloudflare Calls TURN credentials if configured via
/// `CLOUDFLARE_TURN_TOKEN_ID` and `CLOUDFLARE_TURN_API_TOKEN`, otherwise return default STUN servers.
pub async fn mint_turn_credentials(
    http: &reqwest::Client,
    req: &TurnCredentialsReq,
) -> Result<serde_json::Value, (StatusCode, String)> {
    let node_id = req.node_id.trim().to_ascii_lowercase();
    if node_id.len() != 64 || !node_id.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err((StatusCode::BAD_REQUEST, "invalid node_id".to_string()));
    }
    let skew = (Utc::now() - req.timestamp).num_seconds().abs();
    if skew > MAX_CLOCK_SKEW_SECS {
        return Err((
            StatusCode::BAD_REQUEST,
            "turn request timestamp expired".to_string(),
        ));
    }
    let canonical = canonical_turn_bytes(&node_id, &req.timestamp);
    if !NodeIdentity::verify_hex(&node_id, &canonical, &req.signature).unwrap_or(false) {
        return Err((
            StatusCode::UNAUTHORIZED,
            "invalid ed25519 turn signature".to_string(),
        ));
    }

    let token_id = env::var("CLOUDFLARE_TURN_TOKEN_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let api_token = env::var("CLOUDFLARE_TURN_API_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut ice_servers = default_stun_servers();
    if let (Some(tid), Some(tok)) = (token_id, api_token) {
        let url = format!(
            "https://rtc.live.cloudflare.com/v1/turn/keys/{}/credentials/generate-ice-servers",
            tid
        );
        match http
            .post(&url)
            .bearer_auth(&tok)
            .json(&serde_json::json!({ "ttl": 600 }))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(body) = resp.json::<serde_json::Value>().await {
                    if let Some(arr) = body.get("iceServers").and_then(|v| v.as_array()) {
                        for item in arr {
                            ice_servers.push(item.clone());
                        }
                        return Ok(serde_json::json!({
                            "iceServers": ice_servers,
                            "turn_enabled": true,
                            "ttl": 600
                        }));
                    }
                }
            }
            Ok(resp) => {
                tracing::warn!(status = %resp.status(), "Cloudflare TURN credential request failed");
            }
            Err(e) => {
                tracing::warn!(error = %e, "Cloudflare TURN credential request error");
            }
        }
    }

    Ok(serde_json::json!({
        "iceServers": ice_servers,
        "turn_enabled": false,
        "ttl": 600
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn create_and_resolve_pair_invite() {
        let tmp = std::env::temp_dir().join(format!("fieldlog_pair_test_{}", uuid::Uuid::new_v4()));
        let identity = NodeIdentity::load_or_create(&tmp.join("identity.key")).unwrap();
        let store = PairInviteStore::open(&tmp);
        let ts = Utc::now();
        let node_id = identity.node_id();
        let canonical = canonical_invite_bytes(&node_id, "Alex", &ts, 86400);
        let sig = identity.sign_hex(&canonical);

        let rec = store
            .create(CreatePairInviteReq {
                inviter_node_id: node_id.clone(),
                display_name: "Alex".to_string(),
                timestamp: ts,
                ttl_secs: 86400,
                signature: sig,
            })
            .await
            .unwrap();

        assert_eq!(rec.short_code.len(), 6);
        assert!(verify_pair_invite_record(&rec));

        // Resolve by token
        let by_token = store.resolve(&rec.token, "127.0.0.1").await.unwrap();
        assert_eq!(by_token.inviter_node_id, node_id);

        // Resolve by hyphenated short code (case-insensitive)
        let formatted = format_short_code(&rec.short_code).to_lowercase();
        let by_code = store.resolve(&formatted, "127.0.0.1").await.unwrap();
        assert_eq!(by_code.token, rec.token);

        let _ = fs::remove_dir_all(&tmp);
    }
}
