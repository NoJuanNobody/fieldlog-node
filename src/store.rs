use crate::identity::NodeIdentity;
use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use tokio::sync::Mutex;
use uuid::Uuid;

/// A single content-addressed chunk of a long-form video/audio journal entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRef {
    pub index: u64,
    pub sha256: String,
    pub bytes: u64,
    pub duration_ms: u64,
    pub saved_at: DateTime<Utc>,
}

/// Signed, content-addressed manifest for a video field log entry.
/// Designed for crash-safe long-form recording and future P2P/IPFS replication.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntryManifest {
    pub entry_id: String,
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_email: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub finalized: bool,
    pub mime_type: String,
    pub prev_hash: Option<String>,
    pub chunks: Vec<ChunkRef>,
    pub total_bytes: u64,
    pub total_duration_ms: u64,
    pub merkle_root: String,
    pub poster_sha256: Option<String>,
    #[serde(default)]
    pub transcript: Option<String>,
    #[serde(default)]
    pub transcript_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_mode: Option<String>,
    #[serde(default)]
    pub audio_sources: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub speakers: Vec<String>,
    pub manifest_hash: String,
    pub signature: String,
}

/// Append-only signed log event for decentralized sync between peer nodes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEvent {
    pub seq: u64,
    pub event_type: String,
    pub entry_id: String,
    pub manifest_hash: String,
    pub prev_event_hash: Option<String>,
    pub node_id: String,
    pub timestamp: DateTime<Utc>,
    pub event_hash: String,
    pub signature: String,
}

pub struct CasStore {
    root: PathBuf,
    blocks_dir: PathBuf,
    manifests_dir: PathBuf,
    log_path: PathBuf,
    identity: NodeIdentity,
    write_lock: Mutex<()>,
}

impl CasStore {
    pub fn open(root: impl AsRef<Path>, identity: NodeIdentity) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let blocks_dir = root.join("blocks");
        let manifests_dir = root.join("manifests");
        let log_path = root.join("log.jsonl");

        fs::create_dir_all(&blocks_dir)?;
        fs::create_dir_all(&manifests_dir)?;

        Ok(Self {
            root,
            blocks_dir,
            manifests_dir,
            log_path,
            identity,
            write_lock: Mutex::new(()),
        })
    }

    pub fn node_id(&self) -> String {
        self.identity.node_id()
    }

    pub fn data_dir(&self) -> &Path {
        &self.root
    }

    /// Compute sharded path for a SHA-256 content-addressed block: blocks/<aa>/<bb>/<hash>
    pub fn block_path(&self, sha256_hex: &str) -> Result<PathBuf> {
        if sha256_hex.len() != 64 || !sha256_hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(anyhow!("invalid sha256 hash"));
        }
        let p1 = &sha256_hex[0..2];
        let p2 = &sha256_hex[2..4];
        Ok(self.blocks_dir.join(p1).join(p2).join(sha256_hex))
    }

    /// Store raw bytes in the content-addressed block store (atomic write + dedup).
    pub async fn put_block(&self, data: &[u8]) -> Result<(String, u64)> {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let hash_hex = hex::encode(hasher.finalize());
        let path = self.block_path(&hash_hex)?;

        if !path.exists() {
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            // Write to temp file in same directory then rename for crash safety
            let tmp_path = path.with_extension(format!("tmp.{}", Uuid::new_v4()));
            tokio::fs::write(&tmp_path, data).await?;
            tokio::fs::rename(&tmp_path, &path).await?;
        }

        Ok((hash_hex, data.len() as u64))
    }

    /// Read raw bytes of a content-addressed block.
    pub async fn get_block(&self, sha256_hex: &str) -> Result<Vec<u8>> {
        let path = self.block_path(sha256_hex)?;
        let bytes = tokio::fs::read(&path)
            .await
            .with_context(|| format!("block {} not found", sha256_hex))?;
        Ok(bytes)
    }

    fn manifest_path(&self, entry_id: &str) -> Result<PathBuf> {
        if entry_id.is_empty()
            || !entry_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(anyhow!("invalid entry_id"));
        }
        Ok(self.manifests_dir.join(format!("{}.json", entry_id)))
    }

    /// Compute Merkle-style root hash over all chunk hashes in order.
    fn compute_merkle_root(chunks: &[ChunkRef]) -> String {
        if chunks.is_empty() {
            return hex::encode(Sha256::digest(b"empty"));
        }
        let mut level: Vec<[u8; 32]> = chunks
            .iter()
            .map(|c| {
                let mut h = Sha256::new();
                h.update(c.sha256.as_bytes());
                h.finalize().into()
            })
            .collect();

        while level.len() > 1 {
            let mut next = Vec::with_capacity((level.len() + 1) / 2);
            for pair in level.chunks(2) {
                let mut h = Sha256::new();
                h.update(pair[0]);
                h.update(pair.get(1).copied().unwrap_or(pair[0]));
                next.push(h.finalize().into());
            }
            level = next;
        }
        hex::encode(level[0])
    }

    fn sign_manifest(&self, manifest: &mut EntryManifest) {
        manifest.merkle_root = Self::compute_merkle_root(&manifest.chunks);
        let canonical = format!(
            "{}|{}|{}|{}|{}|{}|{}|{}",
            manifest.entry_id,
            manifest.node_id,
            manifest.created_at.to_rfc3339(),
            manifest.finalized,
            manifest.mime_type,
            manifest.prev_hash.as_deref().unwrap_or(""),
            manifest.merkle_root,
            manifest.total_bytes
        );
        manifest.manifest_hash = hex::encode(Sha256::digest(canonical.as_bytes()));
        manifest.signature = self.identity.sign_hex(manifest.manifest_hash.as_bytes());
    }

    fn read_last_log_event(&self) -> Result<Option<LogEvent>> {
        if !self.log_path.exists() {
            return Ok(None);
        }
        let content = fs::read_to_string(&self.log_path)?;
        let last_line = content.lines().rev().find(|l| !l.trim().is_empty());
        match last_line {
            Some(line) => Ok(Some(serde_json::from_str(line)?)),
            None => Ok(None),
        }
    }

    fn append_log_event(&self, event_type: &str, manifest: &EntryManifest) -> Result<LogEvent> {
        let last = self.read_last_log_event()?;
        let seq = last.as_ref().map(|e| e.seq + 1).unwrap_or(1);
        let prev_event_hash = last.map(|e| e.event_hash);
        let timestamp = Utc::now();

        let canonical = format!(
            "{}|{}|{}|{}|{}|{}|{}",
            seq,
            event_type,
            manifest.entry_id,
            manifest.manifest_hash,
            prev_event_hash.as_deref().unwrap_or(""),
            self.identity.node_id(),
            timestamp.to_rfc3339()
        );
        let event_hash = hex::encode(Sha256::digest(canonical.as_bytes()));
        let signature = self.identity.sign_hex(event_hash.as_bytes());

        let event = LogEvent {
            seq,
            event_type: event_type.to_string(),
            entry_id: manifest.entry_id.clone(),
            manifest_hash: manifest.manifest_hash.clone(),
            prev_event_hash,
            node_id: self.identity.node_id(),
            timestamp,
            event_hash,
            signature,
        };

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)?;
        writeln!(file, "{}", serde_json::to_string(&event)?)?;
        file.sync_all()?;
        Ok(event)
    }

    fn save_manifest_atomic(&self, manifest: &EntryManifest) -> Result<()> {
        let path = self.manifest_path(&manifest.entry_id)?;
        let tmp = path.with_extension(format!("tmp.{}", Uuid::new_v4()));
        let json = serde_json::to_string_pretty(manifest)?;
        fs::write(&tmp, json)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// Create a new video field-log entry ready to receive streaming chunks.
    pub async fn create_entry(
        &self,
        mime_type: String,
        audio_mode: Option<String>,
        audio_sources: Vec<String>,
        owner_email: Option<String>,
    ) -> Result<EntryManifest> {
        let _guard = self.write_lock.lock().await;
        let now = Utc::now();
        let prev_hash = self.read_last_log_event()?.map(|e| e.manifest_hash);
        let entry_id = format!(
            "log_{}_{}",
            now.format("%Y%m%d_%H%M%S"),
            &Uuid::new_v4().simple().to_string()[..8]
        );
        let normalized_owner = owner_email
            .map(|e| e.trim().to_ascii_lowercase())
            .filter(|e| !e.is_empty());

        let mut manifest = EntryManifest {
            entry_id,
            node_id: self.identity.node_id(),
            owner_email: normalized_owner,
            created_at: now,
            updated_at: now,
            finalized: false,
            mime_type,
            prev_hash,
            chunks: Vec::new(),
            total_bytes: 0,
            total_duration_ms: 0,
            merkle_root: String::new(),
            poster_sha256: None,
            transcript: None,
            transcript_status: None,
            audio_mode,
            audio_sources,
            speakers: Vec::new(),
            manifest_hash: String::new(),
            signature: String::new(),
        };

        self.sign_manifest(&mut manifest);
        self.save_manifest_atomic(&manifest)?;
        self.append_log_event("entry_created", &manifest)?;
        Ok(manifest)
    }

    /// Append a content-addressed video chunk to an active entry (crash-safe on every chunk).
    pub async fn append_chunk(
        &self,
        entry_id: &str,
        data: &[u8],
        duration_ms: u64,
    ) -> Result<(EntryManifest, ChunkRef)> {
        let (sha256, bytes) = self.put_block(data).await?;
        let _guard = self.write_lock.lock().await;

        let mut manifest = self.get_entry_sync(entry_id)?;
        let chunk = ChunkRef {
            index: manifest.chunks.len() as u64,
            sha256,
            bytes,
            duration_ms,
            saved_at: Utc::now(),
        };
        manifest.chunks.push(chunk.clone());
        manifest.total_bytes += bytes;
        manifest.total_duration_ms += duration_ms;
        manifest.updated_at = Utc::now();

        self.sign_manifest(&mut manifest);
        self.save_manifest_atomic(&manifest)?;
        Ok((manifest, chunk))
    }

    /// Save a visual poster frame (JPEG/WebP) for the zero-text gallery.
    pub async fn set_poster(&self, entry_id: &str, image_bytes: &[u8]) -> Result<EntryManifest> {
        let (sha256, _) = self.put_block(image_bytes).await?;
        let _guard = self.write_lock.lock().await;

        let mut manifest = self.get_entry_sync(entry_id)?;
        manifest.poster_sha256 = Some(sha256);
        manifest.updated_at = Utc::now();
        self.sign_manifest(&mut manifest);
        self.save_manifest_atomic(&manifest)?;
        Ok(manifest)
    }

    /// Mark an entry as finalized and write a signed commit event to the append-only log.
    pub async fn finalize_entry(&self, entry_id: &str) -> Result<EntryManifest> {
        let _guard = self.write_lock.lock().await;
        let mut manifest = self.get_entry_sync(entry_id)?;
        manifest.finalized = true;
        manifest.updated_at = Utc::now();
        self.sign_manifest(&mut manifest);
        self.save_manifest_atomic(&manifest)?;
        self.append_log_event("entry_finalized", &manifest)?;
        Ok(manifest)
    }

    /// Update the transcription status / text on an entry manifest and sign it.
    pub async fn set_transcript(
        &self,
        entry_id: &str,
        status: &str,
        transcript: Option<String>,
    ) -> Result<EntryManifest> {
        let _guard = self.write_lock.lock().await;
        let mut manifest = self.get_entry_sync(entry_id)?;
        manifest.transcript_status = Some(status.to_string());
        if let Some(t) = transcript {
            manifest.transcript = Some(t);
        }
        manifest.updated_at = Utc::now();
        self.sign_manifest(&mut manifest);
        self.save_manifest_atomic(&manifest)?;
        if status == "ready" {
            self.append_log_event("entry_transcribed", &manifest)?;
        }
        Ok(manifest)
    }

    fn get_entry_sync(&self, entry_id: &str) -> Result<EntryManifest> {
        let path = self.manifest_path(entry_id)?;
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("entry {} not found", entry_id))?;
        Ok(serde_json::from_str(&raw)?)
    }

    pub async fn get_entry(&self, entry_id: &str) -> Result<EntryManifest> {
        let _guard = self.write_lock.lock().await;
        self.get_entry_sync(entry_id)
    }

    /// Check whether `manifest` is accessible to `owner_email`.
    /// When `owner_email` is `None` (local single-user node), all entries are accessible.
    /// When `owner_email` is `Some(email)` (Cloud multi-user mode), only entries explicitly owned
    /// by `email` are accessible; legacy unowned entries (`owner_email: None`) are quarantined.
    pub fn is_entry_accessible(manifest: &EntryManifest, owner_email: Option<&str>) -> bool {
        match owner_email {
            None => true,
            Some(email) => manifest
                .owner_email
                .as_deref()
                .map(|o| o.eq_ignore_ascii_case(email))
                .unwrap_or(false),
        }
    }

    /// List all entries sorted newest-first, optionally scoped to `owner_email`.
    pub async fn list_entries_for_owner(&self, owner_email: Option<&str>) -> Result<Vec<EntryManifest>> {
        let _guard = self.write_lock.lock().await;
        let mut entries = Vec::new();
        for item in fs::read_dir(&self.manifests_dir)? {
            let item = item?;
            let path = item.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(raw) = fs::read_to_string(&path) {
                    if let Ok(m) = serde_json::from_str::<EntryManifest>(&raw) {
                        if Self::is_entry_accessible(&m, owner_email) {
                            entries.push(m);
                        }
                    }
                }
            }
        }
        entries.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        Ok(entries)
    }

    /// List all entries sorted newest-first (unscoped — for local-only operations).
    pub async fn list_entries(&self) -> Result<Vec<EntryManifest>> {
        self.list_entries_for_owner(None).await
    }

    /// Verify whether a content-addressed block belongs to at least one entry owned by `owner_email`.
    pub async fn owner_has_block(&self, owner_email: &str, sha256_hex: &str) -> Result<bool> {
        let entries = self.list_entries_for_owner(Some(owner_email)).await?;
        Ok(entries.iter().any(|m| {
            m.poster_sha256.as_deref() == Some(sha256_hex)
                || m.chunks.iter().any(|c| c.sha256 == sha256_hex)
        }))
    }

    /// Operator migration helper: assign all legacy unowned (`owner_email: None`) manifests
    /// to `target_email` and re-sign them atomically.
    pub async fn assign_unowned_entries(&self, target_email: &str) -> Result<usize> {
        let norm = target_email.trim().to_ascii_lowercase();
        if norm.is_empty() || !norm.contains('@') {
            return Err(anyhow!("invalid target owner email"));
        }
        let _guard = self.write_lock.lock().await;
        let mut migrated = 0usize;
        for item in fs::read_dir(&self.manifests_dir)? {
            let item = item?;
            let path = item.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(raw) = fs::read_to_string(&path) {
                    if let Ok(mut m) = serde_json::from_str::<EntryManifest>(&raw) {
                        if m.owner_email.is_none() {
                            m.owner_email = Some(norm.clone());
                            m.updated_at = Utc::now();
                            self.sign_manifest(&mut m);
                            self.save_manifest_atomic(&m)?;
                            migrated += 1;
                        }
                    }
                }
            }
        }
        Ok(migrated)
    }

    /// Read append-only signed log events since sequence number `since_seq` (for future P2P sync).
    pub async fn read_sync_log(&self, since_seq: u64) -> Result<Vec<LogEvent>> {
        let _guard = self.write_lock.lock().await;
        if !self.log_path.exists() {
            return Ok(Vec::new());
        }
        let content = fs::read_to_string(&self.log_path)?;
        let mut events = Vec::new();
        for line in content.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(ev) = serde_json::from_str::<LogEvent>(line) {
                if ev.seq > since_seq {
                    events.push(ev);
                }
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cas_store_chunks_merkle_and_signature() {
        let tmp_dir = std::env::temp_dir().join(format!("fieldlog_test_{}", Uuid::new_v4()));
        let identity = NodeIdentity::load_or_create(&tmp_dir.join("identity.key")).unwrap();
        let store = CasStore::open(&tmp_dir, identity).unwrap();

        let entry = store
            .create_entry(
                "video/webm".to_string(),
                Some("mic+headphones".to_string()),
                vec!["mic".to_string()],
                Some("alice@example.com".to_string()),
            )
            .await
            .unwrap();
        assert!(!entry.finalized);
        assert_eq!(entry.owner_email.as_deref(), Some("alice@example.com"));

        // Verify owner scoping & quarantine
        let alice_list = store.list_entries_for_owner(Some("alice@example.com")).await.unwrap();
        assert_eq!(alice_list.len(), 1);
        let bob_list = store.list_entries_for_owner(Some("bob@example.com")).await.unwrap();
        assert_eq!(bob_list.len(), 0);

        // Legacy unowned entry is quarantined in Cloud mode until migrated
        let unowned = store
            .create_entry("video/webm".to_string(), None, vec![], None)
            .await
            .unwrap();
        assert!(unowned.owner_email.is_none());
        assert_eq!(store.list_entries_for_owner(Some("alice@example.com")).await.unwrap().len(), 1);
        assert_eq!(store.list_entries_for_owner(Some("bob@example.com")).await.unwrap().len(), 0);
        assert_eq!(store.list_entries_for_owner(None).await.unwrap().len(), 2);

        let migrated = store.assign_unowned_entries("alice@example.com").await.unwrap();
        assert_eq!(migrated, 1);
        assert_eq!(store.list_entries_for_owner(Some("alice@example.com")).await.unwrap().len(), 2);

        let (m1, c1) = store
            .append_chunk(&entry.entry_id, b"chunk-one-bytes", 5000)
            .await
            .unwrap();
        assert_eq!(c1.index, 0);
        assert_eq!(m1.total_bytes, 15);

        let (m2, c2) = store
            .append_chunk(&entry.entry_id, b"chunk-two-bytes!", 5000)
            .await
            .unwrap();
        assert_eq!(c2.index, 1);
        assert_eq!(m2.total_bytes, 31);

        let finalized = store.finalize_entry(&entry.entry_id).await.unwrap();
        assert!(finalized.finalized);
        assert_eq!(finalized.chunks.len(), 2);

        // Verify cryptographic signature
        let ok = NodeIdentity::verify_hex(
            &finalized.node_id,
            finalized.manifest_hash.as_bytes(),
            &finalized.signature,
        )
        .unwrap();
        assert!(ok);

        // Verify sync log has creation + unowned creation + finalization events
        let events = store.read_sync_log(0).await.unwrap();
        assert_eq!(events.len(), 3);

        // Verify block retrieval
        let raw = store.get_block(&c1.sha256).await.unwrap();
        assert_eq!(raw, b"chunk-one-bytes");

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
