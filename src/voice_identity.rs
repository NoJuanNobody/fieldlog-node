use crate::proc_supervisor::{ProcessCategory, ProcessSupervisor};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::RwLock;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::Mutex;
use tracing::{info, warn};
use uuid::Uuid;

const VOICEPRINTS_FILE: &str = "voiceprints.json";
const VOICEPRINTS_VERSION: u32 = 1;

/// Cosine similarity thresholds (tuned for 512-dim WeSpeaker / 3D-Speaker ONNX embeddings).
pub const CONFIDENT_THRESHOLD: f32 = 0.72;
pub const UNCERTAIN_THRESHOLD: f32 = 0.58;
pub const GUEST_CLUSTER_THRESHOLD: f32 = 0.68;
pub const EMA_ADAPT_THRESHOLD: f32 = 0.80;
pub const EMA_ALPHA: f32 = 0.05;
pub const MIN_VOICED_FOR_DECISION_SEC: f32 = 0.80;
pub const MIN_VOICED_FOR_EMA_SEC: f32 = 2.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerProfile {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub is_owner: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_voice: Option<String>,
    pub embedding: Vec<f32>,
    pub sample_count: u32,
    pub created_at: String,
    pub updated_at: String,
}

/// Safe public projection of a speaker profile (never exposes raw biometric floats).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerPublic {
    pub id: String,
    pub name: String,
    pub is_owner: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preferred_voice: Option<String>,
    pub sample_count: u32,
    pub embedding_dim: usize,
    pub created_at: String,
    pub updated_at: String,
}

impl From<&SpeakerProfile> for SpeakerPublic {
    fn from(p: &SpeakerProfile) -> Self {
        Self {
            id: p.id.clone(),
            name: p.name.clone(),
            is_owner: p.is_owner,
            preferred_voice: p.preferred_voice.clone(),
            sample_count: p.sample_count,
            embedding_dim: p.embedding.len(),
            created_at: p.created_at.clone(),
            updated_at: p.updated_at.clone(),
        }
    }
}

#[derive(Debug, Clone)]
struct GuestCluster {
    id: String,
    name: String,
    embedding: Vec<f32>,
    turn_count: u32,
    last_seen_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuestPublic {
    pub id: String,
    pub name: String,
    pub turn_count: u32,
    pub last_seen_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerMatch {
    pub speaker_id: String,
    pub speaker_name: String,
    pub confidence: f32,
    pub is_enrolled: bool,
    pub is_uncertain: bool,
    pub inherited: bool,
    pub voiced_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerScore {
    pub speaker_id: String,
    pub speaker_name: String,
    pub score: f32,
    pub is_enrolled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedVoiceprints {
    version: u32,
    speakers: Vec<SpeakerProfile>,
}

#[derive(Default)]
struct RegistryState {
    speakers: Vec<SpeakerProfile>,
    guests: Vec<GuestCluster>,
    next_guest_num: u32,
    last_speaker: Option<SpeakerMatch>,
}

struct EmbedWorker {
    supervisor_id: String,
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Drop for EmbedWorker {
    fn drop(&mut self) {
        if !self.supervisor_id.is_empty() {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let id = std::mem::take(&mut self.supervisor_id);
                handle.spawn(async move {
                    ProcessSupervisor::global().mark_exited(&id, None).await;
                });
            }
        }
    }
}

pub struct VoiceIdentityEngine {
    voiceprints_path: PathBuf,
    python_bin: PathBuf,
    worker_script: PathBuf,
    model_path: PathBuf,
    ffmpeg_bin: String,
    enabled: bool,
    state: RwLock<RegistryState>,
    worker: Mutex<Option<EmbedWorker>>,
}

impl VoiceIdentityEngine {
    pub fn open(data_dir: &Path) -> Result<Self> {
        fs::create_dir_all(data_dir)
            .with_context(|| format!("failed creating data dir at {}", data_dir.display()))?;
        let voiceprints_path = data_dir.join(VOICEPRINTS_FILE);

        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        let diarization_dir = PathBuf::from(&home).join(".local/share/fieldlog/diarization");

        let python_bin = env::var("FIELDLOG_SPEAKER_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|_| diarization_dir.join("runtime/bin/python"));

        let model_path = env::var("FIELDLOG_SPEAKER_EMBED_MODEL")
            .map(PathBuf::from)
            .unwrap_or_else(|_| diarization_dir.join("embed.onnx"));

        let worker_script = env::var("FIELDLOG_SPEAKER_WORKER_SCRIPT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let dev_path = PathBuf::from(&home)
                    .join("dev/fieldlog-node/scripts/speaker_embed_worker.py");
                if dev_path.exists() {
                    dev_path
                } else {
                    PathBuf::from("scripts/speaker_embed_worker.py")
                }
            });

        let ffmpeg_bin = env::var("FFMPEG_BIN").unwrap_or_else(|_| "ffmpeg".to_string());
        let enabled = python_bin.exists() && model_path.exists() && worker_script.exists();

        let mut initial_speakers = Vec::new();
        if voiceprints_path.exists() {
            match fs::read_to_string(&voiceprints_path)
                .ok()
                .and_then(|raw| serde_json::from_str::<PersistedVoiceprints>(&raw).ok())
            {
                Some(persisted) => {
                    initial_speakers = persisted.speakers;
                }
                None => {
                    warn!(
                        path = %voiceprints_path.display(),
                        "could not parse existing voiceprints.json; starting empty"
                    );
                }
            }
        }

        if enabled {
            info!(
                model = %model_path.display(),
                enrolled = initial_speakers.len(),
                "Voiceprint Identity engine ready (512-dim ONNX)"
            );
        } else {
            warn!(
                python = %python_bin.display(),
                model = %model_path.display(),
                script = %worker_script.display(),
                "Voiceprint Identity runtime/model missing; live speaker recognition disabled"
            );
        }

        Ok(Self {
            voiceprints_path,
            python_bin,
            worker_script,
            model_path,
            ffmpeg_bin,
            enabled,
            state: RwLock::new(RegistryState {
                speakers: initial_speakers,
                guests: Vec::new(),
                next_guest_num: 1,
                last_speaker: None,
            }),
            worker: Mutex::new(None),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn voiceprints_path(&self) -> &Path {
        &self.voiceprints_path
    }

    pub fn enrolled_count(&self) -> usize {
        self.state.read().map(|s| s.speakers.len()).unwrap_or(0)
    }

    fn persist_speakers(&self, speakers: &[SpeakerProfile]) -> Result<()> {
        let payload = PersistedVoiceprints {
            version: VOICEPRINTS_VERSION,
            speakers: speakers.to_vec(),
        };
        let json = serde_json::to_string_pretty(&payload)?;
        let tmp = self
            .voiceprints_path
            .with_extension(format!("json.tmp.{}", Uuid::new_v4()));
        fs::write(&tmp, json.as_bytes())
            .with_context(|| format!("failed writing {}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
        }
        fs::rename(&tmp, &self.voiceprints_path)
            .with_context(|| format!("failed replacing {}", self.voiceprints_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.voiceprints_path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    fn spawn_worker(&self) -> Result<EmbedWorker> {
        let (supervisor_id, mut child) = ProcessSupervisor::global()
            .command(
                ProcessCategory::Vad,
                "speaker-embed-worker",
                &self.python_bin,
            )
            .arg(&self.worker_script)
            .env("FIELDLOG_SPEAKER_EMBED_MODEL", &self.model_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("missing speaker embed worker stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("missing speaker embed worker stdout"))?;

        Ok(EmbedWorker {
            supervisor_id,
            child,
            stdin,
            stdout,
        })
    }

    /// Decode arbitrary container bytes (WebM/Opus/WAV/M4A) into 16kHz mono f32le PCM bytes via ffmpeg.
    async fn decode_to_pcm_f32_bytes(&self, audio_bytes: &[u8]) -> Result<Vec<u8>> {
        if audio_bytes.len() < 128 {
            return Err(anyhow!("audio payload too short"));
        }
        let tmp_in = env::temp_dir().join(format!("fieldlog_vp_{}.bin", Uuid::new_v4()));
        tokio::fs::write(&tmp_in, audio_bytes).await?;

        let out = ProcessSupervisor::global()
            .command(ProcessCategory::Media, "voiceprint-pcm-decode", &self.ffmpeg_bin)
            .arg("-nostdin")
            .arg("-v")
            .arg("error")
            .arg("-i")
            .arg(&tmp_in)
            .arg("-vn")
            .arg("-ac")
            .arg("1")
            .arg("-ar")
            .arg("16000")
            .arg("-f")
            .arg("f32le")
            .arg("pipe:1")
            .output()
            .await;

        let _ = tokio::fs::remove_file(&tmp_in).await;
        let out = out.context("ffmpeg decode failed for voiceprint")?;
        if !out.status.success() || out.stdout.is_empty() {
            return Err(anyhow!("ffmpeg could not decode audio for voiceprint"));
        }
        Ok(out.stdout)
    }

    /// Extract an L2-normalized embedding and estimated voiced duration from 16kHz mono f32le PCM bytes.
    pub async fn extract_embedding_from_pcm_bytes(&self, pcm_bytes: &[u8]) -> Result<Option<(Vec<f32>, f32)>> {
        if !self.enabled || pcm_bytes.len() < 16_000 {
            return Ok(None);
        }

        let mut guard = self.worker.lock().await;
        if guard.is_none() {
            *guard = Some(self.spawn_worker()?);
        }

        if let Some(w) = guard.as_mut() {
            let len_u32 = pcm_bytes.len() as u32;
            let write_ok = w.stdin.write_all(&len_u32.to_le_bytes()).await.is_ok()
                && w.stdin.write_all(pcm_bytes).await.is_ok()
                && w.stdin.flush().await.is_ok();

            if write_ok {
                let mut hdr = [0u8; 12];
                if w.stdout.read_exact(&mut hdr).await.is_ok() {
                    let status = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
                    let dim = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                    let voiced_sec = f32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
                    if status == 0 && dim > 0 && dim <= 4096 {
                        let mut vec_bytes = vec![0u8; dim * 4];
                        if w.stdout.read_exact(&mut vec_bytes).await.is_ok() {
                            let vec: Vec<f32> = vec_bytes
                                .chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            return Ok(Some((l2_normalize(&vec), voiced_sec)));
                        }
                    } else if status == 1 {
                        return Ok(None);
                    }
                }
            }

            // Worker failed/exited; reset so next turn respawns cleanly
            if let Some(mut dead) = guard.take() {
                let code = dead.child.try_wait().ok().flatten().and_then(|s| s.code());
                let id = std::mem::take(&mut dead.supervisor_id);
                drop(dead);
                ProcessSupervisor::global().mark_exited(&id, code).await;
            }
        }

        Ok(None)
    }

    /// Identify the speaker from raw audio container bytes (WebM/Opus/WAV).
    pub async fn identify_audio_bytes(&self, audio_bytes: &[u8]) -> Result<Option<SpeakerMatch>> {
        if !self.enabled {
            return Ok(None);
        }
        let pcm_bytes = match self.decode_to_pcm_f32_bytes(audio_bytes).await {
            Ok(b) => b,
            Err(_) => return Ok(None),
        };
        let Some((embedding, voiced_sec)) = self.extract_embedding_from_pcm_bytes(&pcm_bytes).await? else {
            return Ok(self.inherit_last_speaker(0.0));
        };
        Ok(Some(self.match_embedding(&embedding, voiced_sec)))
    }

    /// Score raw audio bytes against all enrolled profiles + active guests without mutating state.
    pub async fn score_audio_bytes(&self, audio_bytes: &[u8]) -> Result<(Option<SpeakerMatch>, Vec<SpeakerScore>)> {
        if !self.enabled {
            return Err(anyhow!("Voiceprint engine unavailable (embed.onnx missing)"));
        }
        let pcm_bytes = self.decode_to_pcm_f32_bytes(audio_bytes).await?;
        let Some((embedding, voiced_sec)) = self.extract_embedding_from_pcm_bytes(&pcm_bytes).await? else {
            return Ok((None, Vec::new()));
        };

        let guard = self.state.read().map_err(|_| anyhow!("lock poisoned"))?;
        let mut scores = Vec::new();
        for p in &guard.speakers {
            scores.push(SpeakerScore {
                speaker_id: p.id.clone(),
                speaker_name: p.name.clone(),
                score: cosine(&embedding, &p.embedding),
                is_enrolled: true,
            });
        }
        for g in &guard.guests {
            scores.push(SpeakerScore {
                speaker_id: g.id.clone(),
                speaker_name: g.name.clone(),
                score: cosine(&embedding, &g.embedding),
                is_enrolled: false,
            });
        }
        scores.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        let top_match = scores.first().map(|top| SpeakerMatch {
            speaker_id: top.speaker_id.clone(),
            speaker_name: top.speaker_name.clone(),
            confidence: top.score,
            is_enrolled: top.is_enrolled && top.score >= UNCERTAIN_THRESHOLD,
            is_uncertain: top.score < CONFIDENT_THRESHOLD,
            inherited: false,
            voiced_sec,
        });
        Ok((top_match, scores))
    }

    fn inherit_last_speaker(&self, voiced_sec: f32) -> Option<SpeakerMatch> {
        let guard = self.state.read().ok()?;
        guard.last_speaker.as_ref().map(|prev| SpeakerMatch {
            speaker_id: prev.speaker_id.clone(),
            speaker_name: prev.speaker_name.clone(),
            confidence: prev.confidence,
            is_enrolled: prev.is_enrolled,
            is_uncertain: true,
            inherited: true,
            voiced_sec,
        })
    }

    /// Core matching logic (pure in-memory, testable directly with synthetic vectors).
    pub fn match_embedding(&self, embedding: &[f32], voiced_sec: f32) -> SpeakerMatch {
        let norm_emb = l2_normalize(embedding);
        let now = Utc::now().to_rfc3339();
        let mut persist_snapshot: Option<Vec<SpeakerProfile>> = None;

        let result = {
            let mut guard = self.state.write().expect("voice identity lock poisoned");

            // Short-utterance guard: avoid flipping speaker on brief "yeah"/"ok" interjections
            if voiced_sec < MIN_VOICED_FOR_DECISION_SEC {
                if let Some(prev) = &guard.last_speaker {
                    return SpeakerMatch {
                        speaker_id: prev.speaker_id.clone(),
                        speaker_name: prev.speaker_name.clone(),
                        confidence: prev.confidence,
                        is_enrolled: prev.is_enrolled,
                        is_uncertain: true,
                        inherited: true,
                        voiced_sec,
                    };
                }
            }

            // 1. Compare against enrolled speakers
            let mut best_enrolled: Option<(usize, f32)> = None;
            for (idx, spk) in guard.speakers.iter().enumerate() {
                let s = cosine(&norm_emb, &spk.embedding);
                if best_enrolled.map(|(_, bs)| s > bs).unwrap_or(true) {
                    best_enrolled = Some((idx, s));
                }
            }

            if let Some((idx, score)) = best_enrolled {
                if score >= CONFIDENT_THRESHOLD {
                    // Optional slow EMA adaptation for high-confidence, longer utterances
                    if score >= EMA_ADAPT_THRESHOLD && voiced_sec >= MIN_VOICED_FOR_EMA_SEC {
                        let spk = &mut guard.speakers[idx];
                        spk.embedding = ema_update(&spk.embedding, &norm_emb, EMA_ALPHA);
                        spk.updated_at = now.clone();
                        persist_snapshot = Some(guard.speakers.clone());
                    }
                    let spk = &guard.speakers[idx];
                    let m = SpeakerMatch {
                        speaker_id: spk.id.clone(),
                        speaker_name: spk.name.clone(),
                        confidence: score,
                        is_enrolled: true,
                        is_uncertain: false,
                        inherited: false,
                        voiced_sec,
                    };
                    guard.last_speaker = Some(m.clone());
                    m
                } else if score >= UNCERTAIN_THRESHOLD {
                    let spk = &guard.speakers[idx];
                    let m = SpeakerMatch {
                        speaker_id: spk.id.clone(),
                        speaker_name: spk.name.clone(),
                        confidence: score,
                        is_enrolled: true,
                        is_uncertain: true,
                        inherited: false,
                        voiced_sec,
                    };
                    guard.last_speaker = Some(m.clone());
                    m
                } else {
                    Self::match_or_create_guest(&mut guard, &norm_emb, voiced_sec, &now)
                }
            } else {
                Self::match_or_create_guest(&mut guard, &norm_emb, voiced_sec, &now)
            }
        };

        if let Some(snapshot) = persist_snapshot {
            if let Err(e) = self.persist_speakers(&snapshot) {
                warn!(error = %e, "failed persisting EMA-updated voiceprint");
            }
        }

        result
    }

    fn match_or_create_guest(
        guard: &mut RegistryState,
        norm_emb: &[f32],
        voiced_sec: f32,
        now: &str,
    ) -> SpeakerMatch {
        let mut best_guest: Option<(usize, f32)> = None;
        for (idx, g) in guard.guests.iter().enumerate() {
            let s = cosine(norm_emb, &g.embedding);
            if best_guest.map(|(_, bs)| s > bs).unwrap_or(true) {
                best_guest = Some((idx, s));
            }
        }

        let m = if let Some((idx, score)) = best_guest.filter(|(_, s)| *s >= GUEST_CLUSTER_THRESHOLD) {
            let g = &mut guard.guests[idx];
            g.embedding = running_centroid(&g.embedding, g.turn_count, norm_emb);
            g.turn_count = g.turn_count.saturating_add(1);
            g.last_seen_at = now.to_string();
            SpeakerMatch {
                speaker_id: g.id.clone(),
                speaker_name: g.name.clone(),
                confidence: score,
                is_enrolled: false,
                is_uncertain: false,
                inherited: false,
                voiced_sec,
            }
        } else {
            let num = guard.next_guest_num;
            guard.next_guest_num = guard.next_guest_num.saturating_add(1);
            let id = format!("guest_{}", num);
            let name = format!("Guest {}", num);
            guard.guests.push(GuestCluster {
                id: id.clone(),
                name: name.clone(),
                embedding: norm_emb.to_vec(),
                turn_count: 1,
                last_seen_at: now.to_string(),
            });
            SpeakerMatch {
                speaker_id: id,
                speaker_name: name,
                confidence: 1.0,
                is_enrolled: false,
                is_uncertain: false,
                inherited: false,
                voiced_sec,
            }
        };

        guard.last_speaker = Some(m.clone());
        m
    }

    /// Enroll a new speaker or add a refining sample to an existing speaker from raw audio bytes.
    pub async fn enroll_audio_bytes(
        &self,
        name: &str,
        speaker_id: Option<&str>,
        is_owner: bool,
        preferred_voice: Option<String>,
        audio_bytes: &[u8],
    ) -> Result<SpeakerPublic> {
        if !self.enabled {
            return Err(anyhow!(
                "Local speaker embedding model unavailable (~/.local/share/fieldlog/diarization/embed.onnx)"
            ));
        }
        let pcm_bytes = self.decode_to_pcm_f32_bytes(audio_bytes).await?;
        let (embedding, voiced_sec) = self
            .extract_embedding_from_pcm_bytes(&pcm_bytes)
            .await?
            .ok_or_else(|| anyhow!("Not enough clear speech detected — speak for at least 1.5 seconds"))?;
        if voiced_sec < 0.4 {
            return Err(anyhow!("Audio sample too quiet or short ({:.2}s voiced)", voiced_sec));
        }
        self.enroll_embedding(name, speaker_id, is_owner, preferred_voice, &embedding)
    }

    /// Enroll or refine a speaker profile using an already-computed embedding vector.
    pub fn enroll_embedding(
        &self,
        name: &str,
        speaker_id: Option<&str>,
        is_owner: bool,
        preferred_voice: Option<String>,
        embedding: &[f32],
    ) -> Result<SpeakerPublic> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("speaker name cannot be empty"));
        }
        let norm_emb = l2_normalize(embedding);
        let now = Utc::now().to_rfc3339();

        let (public, snapshot) = {
            let mut guard = self.state.write().map_err(|_| anyhow!("lock poisoned"))?;

            if is_owner {
                for s in guard.speakers.iter_mut() {
                    s.is_owner = false;
                }
            }

            let existing_idx = if let Some(id) = speaker_id.filter(|s| !s.trim().is_empty()) {
                guard.speakers.iter().position(|s| s.id == id)
            } else {
                guard
                    .speakers
                    .iter()
                    .position(|s| s.name.eq_ignore_ascii_case(trimmed))
            };

            let public = if let Some(idx) = existing_idx {
                let spk = &mut guard.speakers[idx];
                spk.name = trimmed.to_string();
                if is_owner {
                    spk.is_owner = true;
                }
                if let Some(v) = preferred_voice {
                    spk.preferred_voice = Some(v);
                }
                spk.embedding = running_centroid(&spk.embedding, spk.sample_count, &norm_emb);
                spk.sample_count = spk.sample_count.saturating_add(1);
                spk.updated_at = now;
                SpeakerPublic::from(&*spk)
            } else {
                let id = speaker_id
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| sanitize_id(s))
                    .unwrap_or_else(|| format!("spk_{}", &Uuid::new_v4().simple().to_string()[..8]));
                let profile = SpeakerProfile {
                    id,
                    name: trimmed.to_string(),
                    is_owner,
                    preferred_voice,
                    embedding: norm_emb,
                    sample_count: 1,
                    created_at: now.clone(),
                    updated_at: now,
                };
                let pub_view = SpeakerPublic::from(&profile);
                guard.speakers.push(profile);
                pub_view
            };
            (public, guard.speakers.clone())
        };

        self.persist_speakers(&snapshot)?;
        Ok(public)
    }

    /// Promote an active session guest cluster (`guest_1`, or the most recent guest if None) to a persistent voiceprint.
    pub fn promote_guest(
        &self,
        guest_id: Option<&str>,
        name: &str,
        is_owner: bool,
    ) -> Result<SpeakerPublic> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("name is required"));
        }

        let guest = {
            let mut guard = self.state.write().map_err(|_| anyhow!("lock poisoned"))?;
            let idx = if let Some(gid) = guest_id.filter(|s| !s.trim().is_empty()) {
                guard
                    .guests
                    .iter()
                    .position(|g| g.id.eq_ignore_ascii_case(gid) || g.name.eq_ignore_ascii_case(gid))
            } else {
                guard.guests.len().checked_sub(1)
            };
            let idx = idx.ok_or_else(|| anyhow!("no matching guest speaker in current session"))?;
            guard.guests.remove(idx)
        };

        let enrolled = self.enroll_embedding(trimmed, None, is_owner, None, &guest.embedding)?;

        if let Ok(mut guard) = self.state.write() {
            if let Some(last) = guard.last_speaker.as_mut() {
                if last.speaker_id == guest.id {
                    last.speaker_id = enrolled.id.clone();
                    last.speaker_name = enrolled.name.clone();
                    last.is_enrolled = true;
                }
            }
        }
        Ok(enrolled)
    }

    pub fn list_speakers(&self) -> (Vec<SpeakerPublic>, Vec<GuestPublic>) {
        let Ok(guard) = self.state.read() else {
            return (Vec::new(), Vec::new());
        };
        let enrolled = guard.speakers.iter().map(SpeakerPublic::from).collect();
        let guests = guard
            .guests
            .iter()
            .map(|g| GuestPublic {
                id: g.id.clone(),
                name: g.name.clone(),
                turn_count: g.turn_count,
                last_seen_at: g.last_seen_at.clone(),
            })
            .collect();
        (enrolled, guests)
    }

    pub fn update_speaker(
        &self,
        speaker_id: &str,
        name: Option<String>,
        is_owner: Option<bool>,
        preferred_voice: Option<String>,
    ) -> Result<SpeakerPublic> {
        let (public, snapshot) = {
            let mut guard = self.state.write().map_err(|_| anyhow!("lock poisoned"))?;
            if is_owner == Some(true) {
                for s in guard.speakers.iter_mut() {
                    s.is_owner = false;
                }
            }
            let spk = guard
                .speakers
                .iter_mut()
                .find(|s| s.id == speaker_id || s.name.eq_ignore_ascii_case(speaker_id))
                .ok_or_else(|| anyhow!("speaker '{}' not found", speaker_id))?;
            if let Some(n) = name.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
                spk.name = n;
            }
            if let Some(owner) = is_owner {
                spk.is_owner = owner;
            }
            if let Some(v) = preferred_voice {
                let v = v.trim().to_string();
                spk.preferred_voice = if v.is_empty() { None } else { Some(v) };
            }
            spk.updated_at = Utc::now().to_rfc3339();
            (SpeakerPublic::from(&*spk), guard.speakers.clone())
        };
        self.persist_speakers(&snapshot)?;
        Ok(public)
    }

    pub fn delete_speaker(&self, speaker_id: &str) -> Result<bool> {
        let (removed, snapshot) = {
            let mut guard = self.state.write().map_err(|_| anyhow!("lock poisoned"))?;
            let before = guard.speakers.len();
            guard.speakers.retain(|s| s.id != speaker_id);
            (guard.speakers.len() < before, guard.speakers.clone())
        };
        if removed {
            self.persist_speakers(&snapshot)?;
        }
        Ok(removed)
    }

    pub fn reset_session(&self) {
        if let Ok(mut guard) = self.state.write() {
            guard.guests.clear();
            guard.next_guest_num = 1;
            guard.last_speaker = None;
        }
    }

    /// Compact roster block injected into AgentHarness system prompt so the AI tracks speakers naturally.
    pub fn prompt_context_block(&self) -> Option<String> {
        let (enrolled, guests) = self.list_speakers();
        if enrolled.is_empty() && guests.is_empty() {
            return None;
        }
        let mut lines = vec![
            "\n\nVOICEPRINT IDENTITY (LOCAL): Incoming user messages may be prefixed with `[Speaker: <name> ...]` from local voiceprint recognition. Keep track of who is speaking, address people by name naturally, and remember who said what. If a user tells you who a `Guest N` is (e.g. \"that was Marcus\"), call `enroll_guest_speaker` to save their voiceprint permanently.".to_string()
        ];
        if !enrolled.is_empty() {
            let roster: Vec<String> = enrolled
                .iter()
                .map(|s| {
                    if s.is_owner {
                        format!("{} (owner, id={})", s.name, s.id)
                    } else {
                        format!("{} (id={})", s.name, s.id)
                    }
                })
                .collect();
            lines.push(format!("Enrolled speakers: {}", roster.join(", ")));
        }
        if !guests.is_empty() {
            let g_list: Vec<String> = guests
                .iter()
                .map(|g| format!("{} ({} turns, id={})", g.name, g.turn_count, g.id))
                .collect();
            lines.push(format!("Active unidentified guests this session: {}", g_list.join(", ")));
        }
        Some(lines.join("\n"))
    }
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm < 1e-9 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / norm).collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-9 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

fn running_centroid(existing: &[f32], count: u32, incoming: &[f32]) -> Vec<f32> {
    if existing.len() != incoming.len() {
        return l2_normalize(incoming);
    }
    let c = count.max(1) as f32;
    let merged: Vec<f32> = existing
        .iter()
        .zip(incoming.iter())
        .map(|(e, n)| (e * c + n) / (c + 1.0))
        .collect();
    l2_normalize(&merged)
}

fn ema_update(existing: &[f32], incoming: &[f32], alpha: f32) -> Vec<f32> {
    if existing.len() != incoming.len() {
        return l2_normalize(incoming);
    }
    let merged: Vec<f32> = existing
        .iter()
        .zip(incoming.iter())
        .map(|(e, n)| e * (1.0 - alpha) + n * alpha)
        .collect();
    l2_normalize(&merged)
}

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    if cleaned.is_empty() {
        format!("spk_{}", &Uuid::new_v4().simple().to_string()[..8])
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_engine() -> (PathBuf, VoiceIdentityEngine) {
        let dir = env::temp_dir().join(format!("fieldlog-vp-test-{}", Uuid::new_v4()));
        let eng = VoiceIdentityEngine::open(&dir).unwrap();
        (dir, eng)
    }

    fn basis_vec(dim: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[idx] = 1.0;
        v
    }

    #[test]
    fn enroll_match_guest_and_promote_roundtrip() {
        let (dir, eng) = tmp_engine();
        let v_alex = basis_vec(16, 0);
        let v_marcus = basis_vec(16, 1);

        // Enroll Alejandro
        let p = eng
            .enroll_embedding("Alejandro", Some("alejandro"), true, None, &v_alex)
            .unwrap();
        assert_eq!(p.name, "Alejandro");
        assert!(p.is_owner);

        // Confident match
        let m1 = eng.match_embedding(&v_alex, 2.5);
        assert_eq!(m1.speaker_name, "Alejandro");
        assert!(m1.is_enrolled);
        assert!(!m1.is_uncertain);
        assert!(m1.confidence > 0.99);

        // Unknown speaker creates Guest 1
        let m2 = eng.match_embedding(&v_marcus, 2.0);
        assert_eq!(m2.speaker_id, "guest_1");
        assert_eq!(m2.speaker_name, "Guest 1");
        assert!(!m2.is_enrolled);

        // Short utterance (<0.8s) inherits previous speaker (Guest 1)
        let m_short = eng.match_embedding(&v_alex, 0.3);
        assert!(m_short.inherited);
        assert_eq!(m_short.speaker_id, "guest_1");

        // Promote Guest 1 -> Marcus
        let promoted = eng.promote_guest(Some("guest_1"), "Marcus", false).unwrap();
        assert_eq!(promoted.name, "Marcus");

        // Reload from disk and verify persistence + 0600 permissions
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(eng.voiceprints_path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let reloaded = VoiceIdentityEngine::open(&dir).unwrap();
        assert_eq!(reloaded.enrolled_count(), 2);
        let m3 = reloaded.match_embedding(&v_marcus, 1.5);
        assert_eq!(m3.speaker_name, "Marcus");
        assert!(m3.is_enrolled);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn uncertain_band_does_not_create_guest() {
        let (dir, eng) = tmp_engine();
        let v_a = basis_vec(16, 0);
        eng.enroll_embedding("Alejandro", None, true, None, &v_a).unwrap();

        // Construct a vector with cosine similarity ~0.65 (between 0.58 and 0.72)
        let mut v_mid = vec![0.0f32; 16];
        v_mid[0] = 0.65;
        v_mid[1] = (1.0f32 - 0.65 * 0.65).sqrt();

        let m = eng.match_embedding(&v_mid, 1.5);
        assert_eq!(m.speaker_name, "Alejandro");
        assert!(m.is_enrolled);
        assert!(m.is_uncertain);
        let (_, guests) = eng.list_speakers();
        assert!(guests.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
