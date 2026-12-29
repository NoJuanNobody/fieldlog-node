use crate::identity::NodeIdentity;
use crate::pair_invite::node_fingerprint;
use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use tokio::sync::{broadcast, Mutex};
use uuid::Uuid;

const MAX_CLOCK_SKEW_SECS: i64 = 120;
const CALL_SIGNAL_TTL_SECS: i64 = 60;
const PAIR_SIGNAL_TTL_SECS: i64 = 60 * 60 * 24 * 7; // 7 days
const DEDUP_MAX_IDS: usize = 2000;
const DEDUP_WINDOW_SECS: i64 = 600;

/// Transport-agnostic signed WebRTC & pairing signaling envelope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalEnvelope {
    pub id: String,
    pub call_id: String,
    pub from_id: String,
    pub to_id: String,
    /// "pair_request" | "pair_accept" | "pair_reject" | "pair_revoke"
    /// "offer" | "ringing" | "answer" | "ice" | "busy" | "decline" | "hangup" (legacy: "ring")
    pub kind: String,
    pub payload: Value,
    pub timestamp: DateTime<Utc>,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserProfile {
    pub display_name: String,
}

fn default_peer_status() -> String {
    "accepted".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerContact {
    pub node_id: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default = "default_peer_status")]
    pub status: String,
    #[serde(default)]
    pub signal_url: Option<String>,
    pub added_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_called_at: Option<DateTime<Utc>>,
}

impl PeerContact {
    pub fn effective_name(&self) -> String {
        self.display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                let short = &self.node_id[..self.node_id.len().min(6)];
                format!("Unknown ({})", short)
            })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalEvent {
    pub event_type: String,
    pub data: Value,
    pub timestamp: DateTime<Utc>,
}

struct QueuedEnvelope {
    env: SignalEnvelope,
    queued_at: DateTime<Utc>,
}

struct SeenTracker {
    order: VecDeque<(String, DateTime<Utc>)>,
    set: HashSet<String>,
}

impl SeenTracker {
    fn new() -> Self {
        Self {
            order: VecDeque::new(),
            set: HashSet::new(),
        }
    }

    fn insert_if_new(&mut self, id: &str) -> bool {
        let now = Utc::now();
        let cutoff = now - Duration::seconds(DEDUP_WINDOW_SECS);
        while let Some((_, ts)) = self.order.front() {
            if *ts < cutoff || self.order.len() >= DEDUP_MAX_IDS {
                if let Some((old_id, _)) = self.order.pop_front() {
                    self.set.remove(&old_id);
                }
            } else {
                break;
            }
        }
        if self.set.contains(id) {
            return false;
        }
        self.set.insert(id.to_string());
        self.order.push_back((id.to_string(), now));
        true
    }
}

pub struct SignalHub {
    identity: NodeIdentity,
    default_signal_url: RwLock<Option<String>>,
    relay_path: PathBuf,
    profile_path: PathBuf,
    profile_lock: Mutex<()>,
    /// In-memory mailbox per destination node_id (bounded ring buffer)
    mailboxes: Mutex<HashMap<String, VecDeque<QueuedEnvelope>>>,
    seen_ids: Mutex<SeenTracker>,
    peers_path: PathBuf,
    peers_lock: Mutex<()>,
    active_call_id: RwLock<Option<String>>,
    relay_online: RwLock<bool>,
    events_tx: broadcast::Sender<LocalEvent>,
}

impl SignalHub {
    pub fn new(data_dir: &Path, identity: NodeIdentity, default_signal_url: Option<String>) -> Self {
        let relay_path = data_dir.join("signal_relay.txt");
        let persisted = fs::read_to_string(&relay_path)
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let (events_tx, _) = broadcast::channel(256);
        Self {
            identity,
            default_signal_url: RwLock::new(persisted.or(default_signal_url)),
            relay_path,
            profile_path: data_dir.join("profile.json"),
            profile_lock: Mutex::new(()),
            mailboxes: Mutex::new(HashMap::new()),
            seen_ids: Mutex::new(SeenTracker::new()),
            peers_path: data_dir.join("peers.json"),
            peers_lock: Mutex::new(()),
            active_call_id: RwLock::new(None),
            relay_online: RwLock::new(true),
            events_tx,
        }
    }

    pub fn node_id(&self) -> String {
        self.identity.node_id()
    }

    pub fn fingerprint(&self) -> String {
        node_fingerprint(&self.identity.node_id())
    }

    pub fn sign_bytes_hex(&self, payload: &[u8]) -> String {
        self.identity.sign_hex(payload)
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<LocalEvent> {
        self.events_tx.subscribe()
    }

    pub fn emit_local_event(&self, event_type: &str, data: Value) {
        let _ = self.events_tx.send(LocalEvent {
            event_type: event_type.to_string(),
            data,
            timestamp: Utc::now(),
        });
    }

    pub fn set_active_call(&self, call_id: Option<String>) {
        if let Ok(mut g) = self.active_call_id.write() {
            *g = call_id;
        }
    }

    pub fn active_call(&self) -> Option<String> {
        self.active_call_id.read().ok().and_then(|g| g.clone())
    }

    pub fn set_relay_online(&self, online: bool) {
        let changed = {
            if let Ok(mut g) = self.relay_online.write() {
                let prev = *g;
                *g = online;
                prev != online
            } else {
                false
            }
        };
        if changed {
            self.emit_local_event(
                "relay_status",
                serde_json::json!({ "online": online }),
            );
        }
    }

    pub fn is_relay_online(&self) -> bool {
        self.relay_online.read().map(|g| *g).unwrap_or(true)
    }

    pub async fn get_profile(&self) -> UserProfile {
        let _g = self.profile_lock.lock().await;
        if let Ok(raw) = fs::read_to_string(&self.profile_path) {
            if let Ok(p) = serde_json::from_str::<UserProfile>(&raw) {
                return p;
            }
        }
        UserProfile {
            display_name: String::new(),
        }
    }

    pub async fn set_profile(&self, display_name: String) -> Result<UserProfile> {
        let _g = self.profile_lock.lock().await;
        let cleaned = display_name.trim().chars().take(64).collect::<String>();
        let profile = UserProfile {
            display_name: cleaned,
        };
        if let Some(parent) = self.profile_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = self
            .profile_path
            .with_extension(format!("tmp.{}", Uuid::new_v4()));
        fs::write(&tmp, serde_json::to_string_pretty(&profile)?)?;
        fs::rename(&tmp, &self.profile_path)?;
        Ok(profile)
    }

    pub fn default_signal_url(&self) -> Option<String> {
        self.default_signal_url.read().ok().and_then(|g| g.clone())
    }

    pub fn set_default_signal_url(&self, url: Option<String>) -> Result<Option<String>> {
        let cleaned = url
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        if let Some(ref u) = cleaned {
            fs::write(&self.relay_path, u)?;
        } else {
            let _ = fs::remove_file(&self.relay_path);
        }
        if let Ok(mut g) = self.default_signal_url.write() {
            *g = cleaned.clone();
        }
        Ok(cleaned)
    }

    /// Create and Ed25519-sign an outgoing signaling envelope from this node.
    pub fn sign_envelope(
        &self,
        to_id: String,
        call_id: String,
        kind: String,
        payload: Value,
    ) -> SignalEnvelope {
        let id = Uuid::new_v4().simple().to_string();
        let from_id = self.identity.node_id();
        let timestamp = Utc::now();
        let canonical = Self::canonical_bytes(&id, &call_id, &from_id, &to_id, &kind, &payload);
        let signature = self.identity.sign_hex(&canonical);
        SignalEnvelope {
            id,
            call_id,
            from_id,
            to_id,
            kind,
            payload,
            timestamp,
            signature,
        }
    }

    fn canonical_bytes(
        id: &str,
        call_id: &str,
        from_id: &str,
        to_id: &str,
        kind: &str,
        payload: &Value,
    ) -> Vec<u8> {
        format!(
            "{}|{}|{}|{}|{}|{}",
            id, call_id, from_id, to_id, kind, payload
        )
        .into_bytes()
    }

    /// Verify Ed25519 signature on an incoming envelope against `from_id`.
    pub fn verify_envelope(env: &SignalEnvelope) -> bool {
        let canonical = Self::canonical_bytes(
            &env.id,
            &env.call_id,
            &env.from_id,
            &env.to_id,
            &env.kind,
            &env.payload,
        );
        NodeIdentity::verify_hex(&env.from_id, &canonical, &env.signature).unwrap_or(false)
    }

    pub fn is_fresh_timestamp(ts: &DateTime<Utc>) -> bool {
        (Utc::now() - *ts).num_seconds().abs() <= MAX_CLOCK_SKEW_SECS
    }

    fn is_pairing_kind(kind: &str) -> bool {
        matches!(
            kind,
            "pair_request" | "pair_accept" | "pair_reject" | "pair_revoke"
        )
    }

    fn is_expired_in_queue(item: &QueuedEnvelope, now: DateTime<Utc>) -> bool {
        let ttl = if Self::is_pairing_kind(&item.env.kind) {
            PAIR_SIGNAL_TTL_SECS
        } else {
            CALL_SIGNAL_TTL_SECS
        };
        (now - item.queued_at).num_seconds() > ttl
    }

    /// Enqueue a signaling envelope into the relay mailbox for `env.to_id`.
    pub async fn enqueue(&self, env: SignalEnvelope) {
        let now = Utc::now();
        let mut map = self.mailboxes.lock().await;
        let q = map.entry(env.to_id.clone()).or_insert_with(VecDeque::new);
        q.retain(|item| !Self::is_expired_in_queue(item, now));
        if !q.iter().any(|item| item.env.id == env.id) {
            q.push_back(QueuedEnvelope {
                env,
                queued_at: now,
            });
        }
        while q.len() > 128 {
            q.pop_front();
        }
    }

    /// Drain all pending signaling envelopes for `node_id` (legacy v0.1.2 behavior).
    pub async fn drain(&self, node_id: &str) -> Vec<SignalEnvelope> {
        let now = Utc::now();
        let mut map = self.mailboxes.lock().await;
        match map.get_mut(node_id) {
            Some(q) => q
                .drain(..)
                .filter(|item| !Self::is_expired_in_queue(item, now))
                .map(|item| item.env)
                .collect(),
            None => Vec::new(),
        }
    }

    /// Non-destructive peek for ACK-based polling (`?peek=1`).
    pub async fn peek(&self, node_id: &str) -> Vec<SignalEnvelope> {
        let now = Utc::now();
        let mut map = self.mailboxes.lock().await;
        match map.get_mut(node_id) {
            Some(q) => {
                q.retain(|item| !Self::is_expired_in_queue(item, now));
                q.iter().map(|item| item.env.clone()).collect()
            }
            None => Vec::new(),
        }
    }

    /// Remove acknowledged envelope IDs from `node_id`'s mailbox.
    pub async fn ack(&self, node_id: &str, ids: &[String]) {
        if ids.is_empty() {
            return;
        }
        let id_set: HashSet<&str> = ids.iter().map(String::as_str).collect();
        let mut map = self.mailboxes.lock().await;
        if let Some(q) = map.get_mut(node_id) {
            q.retain(|item| !id_set.contains(item.env.id.as_str()));
        }
    }

    /// Record an envelope ID in the local dedup cache. Returns `true` if unseen.
    pub async fn mark_seen(&self, id: &str) -> bool {
        let mut tracker = self.seen_ids.lock().await;
        tracker.insert_if_new(id)
    }

    fn read_peers_sync(&self) -> Vec<PeerContact> {
        if let Ok(raw) = fs::read_to_string(&self.peers_path) {
            if let Ok(list) = serde_json::from_str::<Vec<PeerContact>>(&raw) {
                return list;
            }
        }
        Vec::new()
    }

    fn write_peers_sync(&self, list: &[PeerContact]) -> Result<()> {
        if let Some(parent) = self.peers_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = self
            .peers_path
            .with_extension(format!("tmp.{}", Uuid::new_v4()));
        fs::write(&tmp, serde_json::to_string_pretty(list)?)?;
        fs::rename(&tmp, &self.peers_path)?;
        Ok(())
    }

    pub async fn list_peers(&self) -> Vec<PeerContact> {
        let _g = self.peers_lock.lock().await;
        self.read_peers_sync()
    }

    pub async fn get_peer(&self, node_id: &str) -> Option<PeerContact> {
        let clean = node_id.trim().trim_start_matches("fl:");
        let _g = self.peers_lock.lock().await;
        self.read_peers_sync()
            .into_iter()
            .find(|p| p.node_id.eq_ignore_ascii_case(clean))
    }

    pub async fn upsert_peer(
        &self,
        node_id: String,
        signal_url: Option<String>,
    ) -> Result<Vec<PeerContact>> {
        self.upsert_peer_full(node_id, None, Some("accepted".to_string()), signal_url)
            .await
    }

    pub async fn upsert_peer_full(
        &self,
        node_id: String,
        display_name: Option<String>,
        status: Option<String>,
        signal_url: Option<String>,
    ) -> Result<Vec<PeerContact>> {
        let _g = self.peers_lock.lock().await;
        let mut list = self.read_peers_sync();
        let now = Utc::now();
        let cleaned_name = display_name
            .map(|s| s.trim().chars().take(64).collect::<String>())
            .filter(|s| !s.is_empty());

        if let Some(existing) = list
            .iter_mut()
            .find(|p| p.node_id.eq_ignore_ascii_case(&node_id))
        {
            if let Some(name) = cleaned_name {
                existing.display_name = Some(name);
            }
            if let Some(st) = status {
                if st == "accepted" && existing.accepted_at.is_none() {
                    existing.accepted_at = Some(now);
                }
                existing.status = st;
            }
            if signal_url.is_some() {
                existing.signal_url = signal_url;
            }
        } else {
            let st = status.unwrap_or_else(|| "accepted".to_string());
            let accepted_at = if st == "accepted" { Some(now) } else { None };
            list.push(PeerContact {
                node_id,
                display_name: cleaned_name,
                status: st,
                signal_url,
                added_at: now,
                accepted_at,
                last_called_at: None,
            });
        }
        self.write_peers_sync(&list)?;
        drop(_g);
        self.emit_local_event("peers_updated", serde_json::json!({ "peers": list }));
        Ok(list)
    }

    pub async fn mark_peer_called(&self, node_id: &str) -> Result<Vec<PeerContact>> {
        let clean = node_id.trim().trim_start_matches("fl:");
        let _g = self.peers_lock.lock().await;
        let mut list = self.read_peers_sync();
        let now = Utc::now();
        let mut changed = false;
        if let Some(existing) = list
            .iter_mut()
            .find(|p| p.node_id.eq_ignore_ascii_case(clean))
        {
            existing.last_called_at = Some(now);
            changed = true;
        }
        if changed {
            self.write_peers_sync(&list)?;
            drop(_g);
            self.emit_local_event("peers_updated", serde_json::json!({ "peers": list }));
        }
        Ok(list)
    }

    pub async fn remove_peer(&self, node_id: &str) -> Result<Vec<PeerContact>> {
        let clean = node_id.trim().trim_start_matches("fl:");
        let _g = self.peers_lock.lock().await;
        let mut list = self.read_peers_sync();
        list.retain(|p| !p.node_id.eq_ignore_ascii_case(clean));
        self.write_peers_sync(&list)?;
        drop(_g);
        self.emit_local_event("peers_updated", serde_json::json!({ "peers": list }));
        Ok(list)
    }

    /// Send a signed envelope via remote relay (if configured) or local mailbox.
    pub async fn send_signed(
        &self,
        http: &reqwest::Client,
        to_id: String,
        call_id: String,
        kind: String,
        payload: Value,
        relay_override: Option<String>,
    ) -> Result<SignalEnvelope> {
        let env = self.sign_envelope(to_id, call_id, kind, payload);
        let relay = relay_override
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.default_signal_url());

        if let Some(relay_base) = relay {
            let url = format!("{}/api/signal/send", relay_base.trim_end_matches('/'));
            let resp = http.post(&url).json(&env).send().await?;
            if !resp.status().is_success() {
                anyhow::bail!("remote signal relay returned {}", resp.status());
            }
        } else {
            self.enqueue(env.clone()).await;
        }
        Ok(env)
    }

    /// Process a verified incoming envelope on the local node: enforce block/consent rules,
    /// update `peers.json`, auto-reply `ringing` or `busy` for incoming offers, and fan out over SSE.
    pub async fn process_incoming_envelope(
        &self,
        http: &reqwest::Client,
        env: SignalEnvelope,
    ) {
        if !Self::verify_envelope(&env) {
            return;
        }
        if !self.mark_seen(&env.id).await {
            return;
        }

        let existing = self.get_peer(&env.from_id).await;
        if existing.as_ref().is_some_and(|p| p.status == "blocked") {
            // Silently drop all signals from blocked peers
            return;
        }

        match env.kind.as_str() {
            "pair_request" => {
                let name = env
                    .payload
                    .get("display_name")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let next_status = match existing.as_ref().map(|p| p.status.as_str()) {
                    Some("accepted") => "accepted",
                    _ => "pending_in",
                };
                let _ = self
                    .upsert_peer_full(
                        env.from_id.clone(),
                        name,
                        Some(next_status.to_string()),
                        None,
                    )
                    .await;
                self.emit_local_event("signal", serde_json::to_value(&env).unwrap_or_default());
            }
            "pair_accept" => {
                let name = env
                    .payload
                    .get("display_name")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let _ = self
                    .upsert_peer_full(
                        env.from_id.clone(),
                        name,
                        Some("accepted".to_string()),
                        None,
                    )
                    .await;
                self.emit_local_event("signal", serde_json::to_value(&env).unwrap_or_default());
            }
            "pair_reject" => {
                if existing
                    .as_ref()
                    .is_some_and(|p| p.status == "pending_out")
                {
                    let _ = self.remove_peer(&env.from_id).await;
                }
                self.emit_local_event("signal", serde_json::to_value(&env).unwrap_or_default());
            }
            "pair_revoke" => {
                let _ = self.remove_peer(&env.from_id).await;
                self.emit_local_event("signal", serde_json::to_value(&env).unwrap_or_default());
            }
            "offer" => {
                // If already in another active call, auto-reply busy without disturbing the user
                if let Some(active_id) = self.active_call() {
                    if active_id != env.call_id {
                        let _ = self
                            .send_signed(
                                http,
                                env.from_id.clone(),
                                env.call_id.clone(),
                                "busy".to_string(),
                                serde_json::json!({ "reason": "in_call" }),
                                None,
                            )
                            .await;
                        return;
                    }
                }
                let is_accepted = existing.as_ref().is_some_and(|p| p.status == "accepted");
                if is_accepted {
                    // Honest call state: acknowledge delivery immediately with signed `ringing`
                    let _ = self
                        .send_signed(
                            http,
                            env.from_id.clone(),
                            env.call_id.clone(),
                            "ringing".to_string(),
                            serde_json::json!({ "ts": Utc::now().to_rfc3339() }),
                            None,
                        )
                        .await;
                }
                let mut val = serde_json::to_value(&env).unwrap_or_default();
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("peer_accepted".to_string(), serde_json::json!(is_accepted));
                    if let Some(ref p) = existing {
                        obj.insert(
                            "peer_display_name".to_string(),
                            serde_json::json!(p.effective_name()),
                        );
                    }
                }
                self.emit_local_event("signal", val);
            }
            "hangup" | "decline" | "busy" => {
                if self.active_call().as_deref() == Some(env.call_id.as_str()) {
                    self.set_active_call(None);
                }
                self.emit_local_event("signal", serde_json::to_value(&env).unwrap_or_default());
            }
            _ => {
                self.emit_local_event("signal", serde_json::to_value(&env).unwrap_or_default());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn peers_backward_compat_and_blocking() {
        let tmp = std::env::temp_dir().join(format!("fieldlog_sig_test_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        // Write a legacy v0.1.2 peers.json without display_name or status
        let legacy_json = r#"[{"node_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","signal_url":null,"added_at":"2026-12-18T00:00:00Z"}]"#;
        fs::write(tmp.join("peers.json"), legacy_json).unwrap();

        let id = NodeIdentity::load_or_create(&tmp.join("identity.key")).unwrap();
        let hub = SignalHub::new(&tmp, id, None);
        let peers = hub.list_peers().await;
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0].status, "accepted");
        assert_eq!(peers[0].effective_name(), "Unknown (aaaaaa)");

        let _ = fs::remove_dir_all(&tmp);
    }
}
