use crate::identity::NodeIdentity;
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use tokio::sync::Mutex;
use uuid::Uuid;

/// Transport-agnostic signed WebRTC signaling envelope.
/// Can travel over this node's built-in relay, any remote HTTP relay (`FIELDLOG_SIGNAL_URL`),
/// or even out-of-band (QR / paste / TinCan).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalEnvelope {
    pub id: String,
    pub call_id: String,
    pub from_id: String,
    pub to_id: String,
    /// "offer" | "answer" | "ice" | "hangup" | "ring"
    pub kind: String,
    pub payload: Value,
    pub timestamp: DateTime<Utc>,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerContact {
    pub node_id: String,
    #[serde(default)]
    pub signal_url: Option<String>,
    pub added_at: DateTime<Utc>,
}

pub struct SignalHub {
    identity: NodeIdentity,
    default_signal_url: RwLock<Option<String>>,
    relay_path: PathBuf,
    /// In-memory mailbox per destination node_id (bounded ring buffer)
    mailboxes: Mutex<HashMap<String, VecDeque<SignalEnvelope>>>,
    peers_path: PathBuf,
    peers_lock: Mutex<()>,
}

impl SignalHub {
    pub fn new(data_dir: &Path, identity: NodeIdentity, default_signal_url: Option<String>) -> Self {
        let relay_path = data_dir.join("signal_relay.txt");
        let persisted = fs::read_to_string(&relay_path)
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        Self {
            identity,
            default_signal_url: RwLock::new(persisted.or(default_signal_url)),
            relay_path,
            mailboxes: Mutex::new(HashMap::new()),
            peers_path: data_dir.join("peers.json"),
            peers_lock: Mutex::new(()),
        }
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
            id,
            call_id,
            from_id,
            to_id,
            kind,
            payload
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

    /// Enqueue a signaling envelope into the local relay mailbox for `env.to_id`.
    pub async fn enqueue(&self, env: SignalEnvelope) {
        let mut map = self.mailboxes.lock().await;
        let q = map.entry(env.to_id.clone()).or_insert_with(VecDeque::new);
        q.push_back(env);
        while q.len() > 64 {
            q.pop_front();
        }
    }

    /// Drain all pending signaling envelopes for `node_id`.
    pub async fn drain(&self, node_id: &str) -> Vec<SignalEnvelope> {
        let mut map = self.mailboxes.lock().await;
        match map.get_mut(node_id) {
            Some(q) => q.drain(..).collect(),
            None => Vec::new(),
        }
    }

    pub async fn list_peers(&self) -> Vec<PeerContact> {
        let _g = self.peers_lock.lock().await;
        if let Ok(raw) = fs::read_to_string(&self.peers_path) {
            if let Ok(list) = serde_json::from_str::<Vec<PeerContact>>(&raw) {
                return list;
            }
        }
        Vec::new()
    }

    pub async fn upsert_peer(&self, node_id: String, signal_url: Option<String>) -> Result<Vec<PeerContact>> {
        let _g = self.peers_lock.lock().await;
        let mut list: Vec<PeerContact> = fs::read_to_string(&self.peers_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        if let Some(existing) = list.iter_mut().find(|p| p.node_id == node_id) {
            existing.signal_url = signal_url;
        } else {
            list.push(PeerContact {
                node_id,
                signal_url,
                added_at: Utc::now(),
            });
        }
        fs::write(&self.peers_path, serde_json::to_string_pretty(&list)?)?;
        Ok(list)
    }
}
