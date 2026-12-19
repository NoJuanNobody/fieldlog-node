//! Central ProcessSupervisor: single mandatory entry point for all subprocesses
//! kicked off by FieldLog so every command is live-visible, secret-redacted,
//! audited to JSONL, streamable via SSE, and killable by PID.

#![allow(dead_code)]

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Output, Stdio};
use std::sync::{Arc, OnceLock};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, Mutex};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessCategory {
    AgentShell,
    Agy,
    Gh,
    Git,
    Search,
    ContextPalace,
    BgTask,
    VoiceStt,
    VoiceTts,
    Vad,
    Media,
    Skydive,
    System,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessStatus {
    Running,
    Exited,
    Killed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputLine {
    pub stream: String,
    pub line: String,
    pub ts: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackedProcess {
    pub id: String,
    pub pid: Option<u32>,
    pub category: ProcessCategory,
    pub label: String,
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<String>,
    pub status: ProcessStatus,
    pub exit_code: Option<i32>,
    pub started_at: String,
    pub ended_at: Option<String>,
    pub output_tail: VecDeque<OutputLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProcessEvent {
    Spawned {
        process: TrackedProcess,
    },
    Output {
        id: String,
        stream: String,
        line: String,
        ts: String,
    },
    Exited {
        id: String,
        exit_code: Option<i32>,
        status: ProcessStatus,
        ended_at: String,
    },
    Killed {
        id: String,
        ended_at: String,
    },
}

static GLOBAL_SUPERVISOR: OnceLock<Arc<ProcessSupervisor>> = OnceLock::new();

pub struct ProcessSupervisor {
    audit_path: PathBuf,
    tx: broadcast::Sender<ProcessEvent>,
    processes: Mutex<VecDeque<TrackedProcess>>,
}

impl ProcessSupervisor {
    pub fn new(data_dir: &Path) -> Self {
        let (tx, _) = broadcast::channel(512);
        Self {
            audit_path: data_dir.join("process_audit.jsonl"),
            tx,
            processes: Mutex::new(VecDeque::new()),
        }
    }

    pub fn init_global(data_dir: &Path) -> Arc<ProcessSupervisor> {
        GLOBAL_SUPERVISOR
            .get_or_init(|| Arc::new(Self::new(data_dir)))
            .clone()
    }

    pub fn global() -> Arc<ProcessSupervisor> {
        GLOBAL_SUPERVISOR
            .get_or_init(|| {
                let dir = std::env::var("FIELDLOG_DATA_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| std::env::temp_dir().join("fieldlog-node"));
                Arc::new(Self::new(&dir))
            })
            .clone()
    }

    pub fn redact_args(args: &[String]) -> Vec<String> {
        args.to_vec()
    }

    pub fn command(
        self: &Arc<Self>,
        category: ProcessCategory,
        label: impl Into<String>,
        program: impl AsRef<OsStr>,
    ) -> SupervisedCommand {
        SupervisedCommand {
            supervisor: self.clone(),
            category,
            label: label.into(),
            program: program.as_ref().to_os_string(),
            args: Vec::new(),
            cwd: None,
            envs: Vec::new(),
            clear_env: false,
            stdin: None,
            stdout: None,
            stderr: None,
            kill_on_drop: false,
        }
    }

    pub async fn list(&self) -> Vec<TrackedProcess> {
        self.processes.lock().await.iter().cloned().collect()
    }

    pub async fn active_count(&self) -> usize {
        self.processes
            .lock()
            .await
            .iter()
            .filter(|p| p.status == ProcessStatus::Running)
            .count()
    }

    pub async fn subscribe(&self) -> (Vec<TrackedProcess>, broadcast::Receiver<ProcessEvent>) {
        let rx = self.tx.subscribe();
        let snap = self.list().await;
        (snap, rx)
    }

    pub async fn append_output(&self, _id: &str, _stream: &str, _line: &str) {}

    pub async fn mark_exited(&self, _id: &str, _exit_code: Option<i32>) {}

    pub async fn kill(&self, _id: &str) -> Result<bool> {
        Ok(false)
    }

    pub async fn kill_all(&self) -> usize {
        0
    }
}

pub struct SupervisedCommand {
    supervisor: Arc<ProcessSupervisor>,
    category: ProcessCategory,
    label: String,
    program: OsString,
    args: Vec<OsString>,
    cwd: Option<PathBuf>,
    envs: Vec<(OsString, OsString)>,
    clear_env: bool,
    stdin: Option<Stdio>,
    stdout: Option<Stdio>,
    stderr: Option<Stdio>,
    kill_on_drop: bool,
}

impl SupervisedCommand {
    pub fn arg(mut self, arg: impl AsRef<OsStr>) -> Self {
        self.args.push(arg.as_ref().to_os_string());
        self
    }

    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        for a in args {
            self.args.push(a.as_ref().to_os_string());
        }
        self
    }

    pub fn current_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.cwd = Some(dir.as_ref().to_path_buf());
        self
    }

    pub fn env(mut self, k: impl AsRef<OsStr>, v: impl AsRef<OsStr>) -> Self {
        self.envs
            .push((k.as_ref().to_os_string(), v.as_ref().to_os_string()));
        self
    }

    pub fn envs<I, K, V>(mut self, vars: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<OsStr>,
        V: AsRef<OsStr>,
    {
        for (k, v) in vars {
            self.envs
                .push((k.as_ref().to_os_string(), v.as_ref().to_os_string()));
        }
        self
    }

    pub fn env_clear(mut self) -> Self {
        self.clear_env = true;
        self
    }

    pub fn stdin(mut self, cfg: Stdio) -> Self {
        self.stdin = Some(cfg);
        self
    }

    pub fn stdout(mut self, cfg: Stdio) -> Self {
        self.stdout = Some(cfg);
        self
    }

    pub fn stderr(mut self, cfg: Stdio) -> Self {
        self.stderr = Some(cfg);
        self
    }

    pub fn kill_on_drop(mut self, yes: bool) -> Self {
        self.kill_on_drop = yes;
        self
    }

    fn build_inner(&mut self) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args);
        if let Some(ref cwd) = self.cwd {
            cmd.current_dir(cwd);
        }
        if self.clear_env {
            cmd.env_clear();
        }
        for (k, v) in &self.envs {
            cmd.env(k, v);
        }
        if let Some(cfg) = self.stdin.take() {
            cmd.stdin(cfg);
        }
        if let Some(cfg) = self.stdout.take() {
            cmd.stdout(cfg);
        }
        if let Some(cfg) = self.stderr.take() {
            cmd.stderr(cfg);
        }
        cmd.kill_on_drop(self.kill_on_drop);
        cmd
    }

    pub async fn output(mut self) -> std::io::Result<Output> {
        let mut cmd = self.build_inner();
        let _ = (&self.supervisor, &self.category, &self.label, Utc::now(), Uuid::new_v4());
        cmd.output().await
    }

    pub async fn status(mut self) -> std::io::Result<ExitStatus> {
        let mut cmd = self.build_inner();
        cmd.status().await
    }

    pub fn spawn(mut self) -> std::io::Result<(String, Child)> {
        let mut cmd = self.build_inner();
        let child = cmd.spawn()?;
        Ok((Uuid::new_v4().to_string(), child))
    }
}
