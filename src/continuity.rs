use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use tokio::sync::Mutex;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub id: String,
    pub title: String,
    pub summary: String,
    #[serde(default)]
    pub last_prompt: String,
    #[serde(default)]
    pub last_reply: String,
    #[serde(default)]
    pub cwd: String,
    /// "paused" | "resumed" | "done"
    pub status: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct LastVisitState {
    reviewed_at: String,
    entries_count: usize,
    transcripts_count: usize,
    runs_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActivityChange {
    pub new_videos: i64,
    pub new_voice_turns: i64,
    pub new_agent_runs: i64,
    pub since: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReturnVisitBrief {
    pub generated_at: String,
    pub idle_minutes: i64,
    pub last_activity_at: Option<String>,
    pub where_you_were: String,
    pub last_prompt: String,
    pub last_reply: String,
    pub active_checkpoints: Vec<Checkpoint>,
    pub changes: ActivityChange,
    pub top_topics: Vec<String>,
    pub totals: serde_json::Value,
}

pub struct ContinuityStore {
    data_dir: PathBuf,
    checkpoints_path: PathBuf,
    visit_path: PathBuf,
    lock: Mutex<()>,
}

impl ContinuityStore {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            data_dir: data_dir.to_path_buf(),
            checkpoints_path: data_dir.join("checkpoints.json"),
            visit_path: data_dir.join("last_visit.json"),
            lock: Mutex::new(()),
        }
    }

    fn read_checkpoints_sync(&self) -> Vec<Checkpoint> {
        if let Ok(raw) = fs::read_to_string(&self.checkpoints_path) {
            if let Ok(list) = serde_json::from_str::<Vec<Checkpoint>>(&raw) {
                return list;
            }
        }
        Vec::new()
    }

    fn write_checkpoints_sync(&self, list: &[Checkpoint]) -> Result<()> {
        fs::create_dir_all(&self.data_dir)?;
        fs::write(&self.checkpoints_path, serde_json::to_string_pretty(list)?)?;
        Ok(())
    }

    fn read_last_visit_sync(&self) -> Option<LastVisitState> {
        fs::read_to_string(&self.visit_path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
    }

    fn read_last_jsonl_entry(path: &Path) -> (usize, Option<Value>) {
        let Ok(raw) = fs::read_to_string(path) else {
            return (0, None);
        };
        let mut count = 0usize;
        let mut last: Option<Value> = None;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                count += 1;
                last = Some(v);
            }
        }
        (count, last)
    }

    fn load_top_graph_topics(&self) -> Vec<String> {
        // Optional zero-LLM enrichment from compiled Graphify labels if present
        let labels_path = self
            .data_dir
            .parent()
            .unwrap_or(&self.data_dir)
            .join("graphify-out/.graphify_labels.json");
        let Ok(raw) = fs::read_to_string(&labels_path) else {
            return Vec::new();
        };
        let Ok(map) = serde_json::from_str::<serde_json::Map<String, Value>>(&raw) else {
            return Vec::new();
        };
        let mut items: Vec<(usize, String)> = map
            .into_iter()
            .filter_map(|(k, v)| {
                let idx = k.parse::<usize>().ok()?;
                let label = v.as_str()?.trim().to_string();
                if label.is_empty() { None } else { Some((idx, label)) }
            })
            .collect();
        items.sort_by_key(|(idx, _)| *idx);
        items.into_iter().take(6).map(|(_, l)| l).collect()
    }

    pub async fn list_checkpoints(&self) -> Vec<Checkpoint> {
        let _g = self.lock.lock().await;
        let mut list = self.read_checkpoints_sync();
        list.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        list
    }

    pub async fn save_checkpoint(
        &self,
        title: Option<String>,
        summary: Option<String>,
        cwd: Option<String>,
        tags: Vec<String>,
    ) -> Result<Checkpoint> {
        let _g = self.lock.lock().await;
        let (_, last_run) = Self::read_last_jsonl_entry(&self.data_dir.join("agent_runs.jsonl"));
        let (_, last_turn) = Self::read_last_jsonl_entry(&self.data_dir.join("transcripts.jsonl"));

        let last_prompt = last_run
            .as_ref()
            .and_then(|v| v["prompt"].as_str())
            .or_else(|| last_turn.as_ref().and_then(|v| v["user"].as_str()))
            .unwrap_or("")
            .trim()
            .to_string();
        let last_reply = last_run
            .as_ref()
            .and_then(|v| v["reply"].as_str())
            .or_else(|| last_turn.as_ref().and_then(|v| v["assistant"].as_str()))
            .unwrap_or("")
            .trim()
            .to_string();

        let derived_title = title
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if !last_prompt.is_empty() && last_prompt != "(voice)" {
                    let short: String = last_prompt.chars().take(64).collect();
                    short
                } else {
                    format!("Checkpoint {}", Utc::now().format("%b %d %H:%M"))
                }
            });

        let derived_summary = summary
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if !last_reply.is_empty() {
                    last_reply.chars().take(240).collect()
                } else {
                    "Paused active FieldLog thread for later resumption.".to_string()
                }
            });

        let now = Utc::now().to_rfc3339();
        let cp = Checkpoint {
            id: format!("cp_{}", &Uuid::new_v4().simple().to_string()[..8]),
            title: derived_title,
            summary: derived_summary,
            last_prompt: last_prompt.chars().take(300).collect(),
            last_reply: last_reply.chars().take(400).collect(),
            cwd: cwd.unwrap_or_else(|| "~/dev".to_string()),
            status: "paused".to_string(),
            tags,
            created_at: now.clone(),
            updated_at: now,
        };

        let mut list = self.read_checkpoints_sync();
        list.push(cp.clone());
        if list.len() > 60 {
            let drain = list.len() - 60;
            list.drain(0..drain);
        }
        self.write_checkpoints_sync(&list)?;
        Ok(cp)
    }

    pub async fn set_status(&self, id: &str, status: &str) -> Result<Option<Checkpoint>> {
        let _g = self.lock.lock().await;
        let mut list = self.read_checkpoints_sync();
        let mut updated: Option<Checkpoint> = None;
        for cp in &mut list {
            if cp.id == id {
                cp.status = status.to_string();
                cp.updated_at = Utc::now().to_rfc3339();
                updated = Some(cp.clone());
                break;
            }
        }
        if updated.is_some() {
            self.write_checkpoints_sync(&list)?;
        }
        Ok(updated)
    }

    pub async fn delete_checkpoint(&self, id: &str) -> Result<bool> {
        let _g = self.lock.lock().await;
        let mut list = self.read_checkpoints_sync();
        let before = list.len();
        list.retain(|cp| cp.id != id);
        let removed = list.len() != before;
        if removed {
            self.write_checkpoints_sync(&list)?;
        }
        Ok(removed)
    }

    pub async fn mark_reviewed(&self, entries_count: usize) -> Result<()> {
        let _g = self.lock.lock().await;
        let (runs_count, _) = Self::read_last_jsonl_entry(&self.data_dir.join("agent_runs.jsonl"));
        let (transcripts_count, _) =
            Self::read_last_jsonl_entry(&self.data_dir.join("transcripts.jsonl"));
        let state = LastVisitState {
            reviewed_at: Utc::now().to_rfc3339(),
            entries_count,
            transcripts_count,
            runs_count,
        };
        fs::create_dir_all(&self.data_dir)?;
        fs::write(&self.visit_path, serde_json::to_string_pretty(&state)?)?;
        Ok(())
    }

    /// 100% deterministic, zero-LLM Return Visit brief built straight from local state.
    pub async fn build_return_brief(&self, entries_count: usize) -> ReturnVisitBrief {
        let _g = self.lock.lock().await;
        let now = Utc::now();
        let (runs_count, last_run) =
            Self::read_last_jsonl_entry(&self.data_dir.join("agent_runs.jsonl"));
        let (transcripts_count, last_turn) =
            Self::read_last_jsonl_entry(&self.data_dir.join("transcripts.jsonl"));

        let run_ts = last_run
            .as_ref()
            .and_then(|v| v["timestamp"].as_str())
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc));
        let turn_ts = last_turn
            .as_ref()
            .and_then(|v| v["timestamp"].as_str())
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| dt.with_timezone(&Utc));

        let (last_dt, last_prompt, last_reply) = match (run_ts, turn_ts) {
            (Some(rt), Some(tt)) if rt >= tt => (
                Some(rt),
                last_run.as_ref().and_then(|v| v["prompt"].as_str()).unwrap_or("").to_string(),
                last_run.as_ref().and_then(|v| v["reply"].as_str()).unwrap_or("").to_string(),
            ),
            (_, Some(tt)) => (
                Some(tt),
                last_turn.as_ref().and_then(|v| v["user"].as_str()).unwrap_or("").to_string(),
                last_turn.as_ref().and_then(|v| v["assistant"].as_str()).unwrap_or("").to_string(),
            ),
            (Some(rt), None) => (
                Some(rt),
                last_run.as_ref().and_then(|v| v["prompt"].as_str()).unwrap_or("").to_string(),
                last_run.as_ref().and_then(|v| v["reply"].as_str()).unwrap_or("").to_string(),
            ),
            (None, None) => (None, String::new(), String::new()),
        };

        let idle_minutes = last_dt
            .map(|dt| (now - dt).num_minutes().max(0))
            .unwrap_or(0);

        let mut active_checkpoints: Vec<Checkpoint> = self
            .read_checkpoints_sync()
            .into_iter()
            .filter(|cp| cp.status != "done")
            .collect();
        active_checkpoints.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));

        let prev = self.read_last_visit_sync();
        let changes = if let Some(p) = prev {
            ActivityChange {
                new_videos: (entries_count as i64 - p.entries_count as i64).max(0),
                new_voice_turns: (transcripts_count as i64 - p.transcripts_count as i64).max(0),
                new_agent_runs: (runs_count as i64 - p.runs_count as i64).max(0),
                since: Some(p.reviewed_at),
            }
        } else {
            ActivityChange {
                new_videos: entries_count as i64,
                new_voice_turns: transcripts_count as i64,
                new_agent_runs: runs_count as i64,
                since: None,
            }
        };

        let where_you_were = if let Some(cp) = active_checkpoints.first() {
            format!("Paused on \"{}\" — {}", cp.title, cp.summary)
        } else if !last_prompt.is_empty() && last_prompt != "(voice)" {
            let p: String = last_prompt.chars().take(110).collect();
            format!("Last thread: \"{}\"", p)
        } else if !last_reply.is_empty() {
            let r: String = last_reply.chars().take(140).collect();
            format!("Last assistant reply: {}", r)
        } else {
            "Ready for a fresh FieldLog session.".to_string()
        };

        ReturnVisitBrief {
            generated_at: now.to_rfc3339(),
            idle_minutes,
            last_activity_at: last_dt.map(|dt| dt.to_rfc3339()),
            where_you_were,
            last_prompt: last_prompt.chars().take(220).collect(),
            last_reply: last_reply.chars().take(320).collect(),
            active_checkpoints,
            changes,
            top_topics: self.load_top_graph_topics(),
            totals: serde_json::json!({
                "videos": entries_count,
                "voice_turns": transcripts_count,
                "agent_runs": runs_count
            }),
        }
    }
}
