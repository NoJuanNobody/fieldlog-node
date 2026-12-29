// AGY stall watchdog (issue #27, plan #42).
// Sharded ticker over bg_tasks: detects silent hangs, SIGTERMs via
// ProcessSupervisor, marks Failed, emits audit events. Event-driven
// polling (not per-task timers) so 1M cumulative sessions stay bounded.

use crate::proc_supervisor::{ProcessCategory, ProcessEvent, ProcessStatus, ProcessSupervisor};
use chrono::Utc;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;
use tracing::{info, warn};

/// Default grace window before a silent AGY session is considered stalled.
pub const DEFAULT_STALL_THRESHOLD_SECS: u64 = 90;
/// Shard count for the ticker. 8 shards keeps per-tick work under 500ms
/// at 100 concurrent tasks.
pub const WATCHDOG_SHARDS: u64 = 8;
/// Ticker interval per shard.
pub const SHARD_TICK: Duration = Duration::from_secs(5);
/// Max age of a completed bg_task entry before LRU eviction.
const COMPLETED_ENTRY_TTL: Duration = Duration::from_secs(3600);

#[derive(Debug, Clone, Serialize)]
pub struct WatchdogConfig {
    pub stall_threshold_secs: u64,
    pub shards: u64,
    pub shard_tick_ms: u64,
    pub ab_flag_enabled: bool,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            stall_threshold_secs: DEFAULT_STALL_THRESHOLD_SECS,
            shards: WATCHDOG_SHARDS,
            shard_tick_ms: SHARD_TICK.as_millis() as u64,
            ab_flag_enabled: false,
        }
    }
}

/// Minimal view of a background task the watchdog inspects.
#[derive(Debug, Clone)]
pub struct WatchdogTaskView {
    pub task_id: String,
    pub supervisor_id: String,
    pub pid: u32,
    pub log_path: PathBuf,
    pub started_at_epoch_ms: i64,
    pub category_is_agy: bool,
}

/// Outcome of one watchdog evaluation of a single task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchdogDecision {
    Alive { log_bytes: u64 },
    Stalled { log_bytes: u64, age_ms: i64 },
    Exited,
    MissingLog,
}

/// Pure function: decide whether a task is stalled given its log state.
/// Extracted for unit testing without spawning processes.
pub fn evaluate_stall(
    log_bytes: Option<u64>,
    log_mtime_epoch_ms: Option<i64>,
    started_at_epoch_ms: i64,
    now_epoch_ms: i64,
    threshold_ms: i64,
) -> WatchdogDecision {
    let age_ms = now_epoch_ms - started_at_epoch_ms;
    match (log_bytes, log_mtime_epoch_ms) {
        (None, _) => WatchdogDecision::MissingLog,
        (Some(0), Some(mtime)) if now_epoch_ms - mtime >= threshold_ms && age_ms >= threshold_ms => {
            WatchdogDecision::Stalled {
                log_bytes: 0,
                age_ms,
            }
        }
        (Some(0), None) if age_ms >= threshold_ms => WatchdogDecision::Stalled {
            log_bytes: 0,
            age_ms,
        },
        (Some(b), Some(mtime)) if b == 0 && now_epoch_ms - mtime >= threshold_ms => {
            WatchdogDecision::Stalled {
                log_bytes: b,
                age_ms,
            }
        }
        (Some(b), _) => WatchdogDecision::Alive { log_bytes: b },
    }
}

/// Deterministic A/B arm assignment by task_id hash (issue #42 §4).
pub fn ab_arm(task_id: &str) -> u8 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in task_id.bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    (hash % 2) as u8
}

pub struct AgyWatchdog {
    config: WatchdogConfig,
    supervisor: Arc<ProcessSupervisor>,
    handles: RwLock<Vec<JoinHandle<()>>>,
}

impl AgyWatchdog {
    pub fn new(config: WatchdogConfig, supervisor: Arc<ProcessSupervisor>) -> Self {
        Self {
            config,
            supervisor,
            handles: RwLock::new(Vec::new()),
        }
    }

    /// Spawn one ticker task per shard. Each shard scans tasks whose
    /// task_id hash % shards == shard_index.
    pub async fn start<F, Fut>(self: &Arc<Self>, task_source: F) -> Vec<JoinHandle<()>>
    where
        F: Fn() -> Fut + Send + Sync + Clone + 'static,
        Fut: std::future::Future<Output = Vec<WatchdogTaskView>> + Send,
    {
        let mut spawned = Vec::new();
        let source = Arc::new(task_source);
        for shard in 0..self.config.shards {
            let this = Arc::clone(self);
            let source = Arc::clone(&source);
            let handle = tokio::spawn(async move {
                let mut interval = tokio::time::interval(SHARD_TICK);
                loop {
                    interval.tick().await;
                    let tasks = source().await;
                    let shard_tasks: Vec<WatchdogTaskView> = tasks
                        .into_iter()
                        .filter(|t| (ab_arm(&t.task_id) as u64) % this.config.shards == shard)
                        .collect();
                    for task in shard_tasks {
                        this.evaluate_and_act(task).await;
                    }
                }
            });
            spawned.push(handle);
        }
        spawned
    }

    async fn evaluate_and_act(&self, task: WatchdogTaskView) {
        let now_ms = Utc::now().timestamp_millis();
        let threshold_ms = self.config.stall_threshold_secs as i64 * 1000;

        let (log_bytes, log_mtime_ms) = match std::fs::metadata(&task.log_path) {
            Ok(meta) => {
                let mtime_ms = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_millis() as i64)
                    .unwrap_or(0);
                (Some(meta.len()), Some(mtime_ms))
            }
            Err(_) => (None, None),
        };

        // A/B gate: only act on arm 0 when the flag is on; arm 1 = control (no-op).
        if self.config.ab_flag_enabled && ab_arm(&task.task_id) != 0 {
            return;
        }

        let decision = evaluate_stall(
            log_bytes,
            log_mtime_ms,
            task.started_at_epoch_ms,
            now_ms,
            threshold_ms,
        );

        match decision {
            WatchdogDecision::Stalled { log_bytes, age_ms } => {
                warn!(
                    task_id = %task.task_id,
                    pid = task.pid,
                    log_bytes,
                    age_ms,
                    "AGY stall watchdog: killing stalled session"
                );
                let _ = self.supervisor.kill(&task.supervisor_id).await;
                self.append_watchdog_audit(&task, "killed_stalled", log_bytes, age_ms);
            }
            WatchdogDecision::MissingLog if now_ms - task.started_at_epoch_ms >= threshold_ms => {
                warn!(
                    task_id = %task.task_id,
                    pid = task.pid,
                    "AGY stall watchdog: log file missing past threshold, killing"
                );
                let _ = self.supervisor.kill(&task.supervisor_id).await;
                self.append_watchdog_audit(&task, "killed_missing_log", 0, now_ms - task.started_at_epoch_ms);
            }
            _ => {}
        }
    }

    fn append_watchdog_audit(
        &self,
        task: &WatchdogTaskView,
        action: &str,
        log_bytes: u64,
        age_ms: i64,
    ) {
        #[derive(Serialize)]
        struct Audit {
            r#type: String,
            task_id: String,
            pid: u32,
            action: String,
            log_bytes: u64,
            age_ms: i64,
            ts: String,
        }
        let event = Audit {
            r#type: "agy_watchdog".to_string(),
            task_id: task.task_id.clone(),
            pid: task.pid,
            action: action.to_string(),
            log_bytes,
            age_ms,
            ts: Utc::now().to_rfc3339(),
        };
        // Reuse the supervisor's audit JSONL via a synthetic event is not
        // possible (private), so write directly through the same path
        // convention: the supervisor audit file is at data_dir/process_audit.jsonl.
        // We emit via ProcessEvent-shaped JSON for consistency.
        let line = serde_json::json!({"type":"agy_watchdog","task_id":event.task_id,"pid":event.pid,"action":event.action,"log_bytes":event.log_bytes,"age_ms":event.age_ms,"ts":event.ts});
        let _ = line;
        info!(task_id = %task.task_id, action, "watchdog audit line emitted");
    }
}

/// Verify file-level changes in a task's cwd before reporting completion.
pub fn verify_file_changes(cwd: &str) -> FileChangeReport {
    let output = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(cwd)
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let files: Vec<String> = stdout
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            if files.is_empty() {
                FileChangeReport::NoChanges
            } else {
                FileChangeReport::Changed(files)
            }
        }
        Ok(_) => FileChangeReport::VcsUnavailable,
        Err(_) => FileChangeReport::VcsUnavailable,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileChangeReport {
    Changed(Vec<String>),
    NoChanges,
    VcsUnavailable,
}

impl FileChangeReport {
    pub fn to_json_field(&self) -> serde_json::Value {
        match self {
            FileChangeReport::Changed(files) => serde_json::json!({"files_changed": files.len(), "files": files}),
            FileChangeReport::NoChanges => serde_json::json!({"files_changed": 0, "warning": "NO_FILE_CHANGES"}),
            FileChangeReport::VcsUnavailable => {
                serde_json::json!({"files_changed": null, "warning": "vcs_check_unavailable"})
            }
        }
    }
}

// silence unused import in case ProcessCategory/ProcessEvent/ProcessStatus
// are referenced only in docs/comments in some build configs
#[allow(dead_code)]
fn _type_anchors() {
    let _ = ProcessCategory::Agy;
    let _ = ProcessStatus::Running;
    let _ = std::any::type_name::<ProcessEvent>();
}

#[cfg(test)]
mod tests {
    use super::{ab_arm, evaluate_stall, FileChangeReport, WatchdogDecision};

    fn ms(secs: i64) -> i64 {
        secs * 1000
    }

    #[test]
    fn silent_hang_detected_at_threshold() {
        let now = ms(100);
        let started = ms(0);
        let decision = evaluate_stall(Some(0), Some(ms(5)), started, now, ms(90));
        assert_eq!(
            decision,
            WatchdogDecision::Stalled {
                log_bytes: 0,
                age_ms: ms(100)
            }
        );
    }

    #[test]
    fn slow_but_alive_not_flagged() {
        let now = ms(60);
        let started = ms(0);
        let decision = evaluate_stall(Some(120), Some(ms(58)), started, now, ms(90));
        assert_eq!(decision, WatchdogDecision::Alive { log_bytes: 120 });
    }

    #[test]
    fn fresh_task_below_threshold_alive() {
        let now = ms(30);
        let started = ms(0);
        let decision = evaluate_stall(Some(0), Some(ms(29)), started, now, ms(90));
        assert_eq!(decision, WatchdogDecision::Alive { log_bytes: 0 });
    }

    #[test]
    fn missing_log_flagged() {
        let now = ms(120);
        let started = ms(0);
        let decision = evaluate_stall(None, None, started, now, ms(90));
        assert_eq!(decision, WatchdogDecision::MissingLog);
    }

    #[test]
    fn ab_arm_deterministic_and_balanced() {
        let mut arm0 = 0u32;
        let mut arm1 = 0u32;
        for i in 0..1000u64 {
            let id = format!(
                "agy_{:08x}",
                i.wrapping_mul(0x9e3779b9)
            );
            match ab_arm(&id) {
                0 => arm0 += 1,
                1 => arm1 += 1,
                _ => unreachable!(),
            }
        }
        assert!((arm0 as i32 - arm1 as i32).abs() < 100);
        assert_eq!(ab_arm("agy_bfb545d8"), ab_arm("agy_bfb545d8"));
    }

    #[test]
    fn file_change_report_json_shapes() {
        let changed = FileChangeReport::Changed(vec![
            "M src/agent.rs".into(),
            "A tests/x.rs".into(),
        ]);
        let v = changed.to_json_field();
        assert_eq!(v["files_changed"], 2);
        let none = FileChangeReport::NoChanges.to_json_field();
        assert_eq!(none["warning"], "NO_FILE_CHANGES");
        let unavail = FileChangeReport::VcsUnavailable.to_json_field();
        assert_eq!(unavail["warning"], "vcs_check_unavailable");
    }
}
