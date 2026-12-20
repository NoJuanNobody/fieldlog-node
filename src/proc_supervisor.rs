//! Central ProcessSupervisor: single mandatory entry point for all subprocesses
//! kicked off by FieldLog so every command is live-visible, secret-redacted,
//! audited to JSONL, streamable via SSE, and killable by PID.

#![allow(dead_code)]

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Output, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::broadcast;
use uuid::Uuid;

const MAX_TRACKED_PROCESSES: usize = 128;
const MAX_OUTPUT_TAIL_LINES: usize = 200;

#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(unix)]
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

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
        const SECRET_FLAGS: &[&str] = &[
            "--api-key",
            "--apikey",
            "--token",
            "--access-token",
            "--auth-token",
            "--password",
            "--passwd",
            "--secret",
            "--client-secret",
        ];
        const SECRET_KEY_SUBSTRINGS: &[&str] = &["KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH"];

        let mut out = Vec::with_capacity(args.len());
        let mut next_redacted = false;
        let mut next_is_header = false;

        for arg in args {
            if next_redacted {
                out.push("[REDACTED]".to_string());
                next_redacted = false;
                continue;
            }

            if next_is_header {
                next_is_header = false;
                if let Some(colon) = arg.find(':') {
                    let header_name = &arg[..colon];
                    let header_val = &arg[colon + 1..];
                    let name_upper = header_name.trim().to_ascii_uppercase();
                    let val_lower = header_val.to_ascii_lowercase();
                    if name_upper == "AUTHORIZATION"
                        || val_lower.contains("bearer ")
                        || SECRET_KEY_SUBSTRINGS.iter().any(|k| name_upper.contains(k))
                    {
                        out.push(format!("{}: [REDACTED]", header_name));
                        continue;
                    }
                }
                out.push(redact_inline(arg));
                continue;
            }

            let arg_lower = arg.to_ascii_lowercase();
            if arg == "-H" || arg_lower == "--header" {
                out.push(arg.clone());
                next_is_header = true;
                continue;
            }

            if SECRET_FLAGS.contains(&arg_lower.as_str()) {
                out.push(arg.clone());
                next_redacted = true;
                continue;
            }

            if let Some(eq_idx) = arg.find('=') {
                let key = &arg[..eq_idx];
                let key_upper = key.to_ascii_uppercase();
                if !key.is_empty() && SECRET_KEY_SUBSTRINGS.iter().any(|k| key_upper.contains(k)) {
                    out.push(format!("{}=[REDACTED]", key));
                    continue;
                }
            }

            out.push(redact_inline(arg));
        }

        out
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

    fn append_audit(&self, event: &ProcessEvent) {
        if let Some(parent) = self.audit_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(line) = serde_json::to_string(event) {
            if let Ok(mut file) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.audit_path)
            {
                let _ = writeln!(file, "{}", line);
            }
        }
    }

    fn register_spawn(
        &self,
        pid: Option<u32>,
        category: ProcessCategory,
        label: String,
        program: String,
        raw_args: &[String],
        cwd: Option<String>,
    ) -> String {
        let id = Uuid::new_v4().to_string();
        let tracked = TrackedProcess {
            id: id.clone(),
            pid,
            category,
            label,
            program,
            args: Self::redact_args(raw_args),
            cwd,
            status: ProcessStatus::Running,
            exit_code: None,
            started_at: Utc::now().to_rfc3339(),
            ended_at: None,
            output_tail: VecDeque::new(),
        };

        {
            let mut guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            guard.push_back(tracked.clone());
            while guard.len() > MAX_TRACKED_PROCESSES {
                if let Some(idx) = guard.iter().position(|p| p.status != ProcessStatus::Running) {
                    guard.remove(idx);
                } else {
                    guard.pop_front();
                }
            }
        }

        let event = ProcessEvent::Spawned { process: tracked };
        let _ = self.tx.send(event.clone());
        self.append_audit(&event);
        id
    }

    pub async fn list(&self) -> Vec<TrackedProcess> {
        let guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().cloned().collect()
    }

    pub async fn active_count(&self) -> usize {
        let guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .filter(|p| p.status == ProcessStatus::Running)
            .count()
    }

    pub async fn subscribe(&self) -> (Vec<TrackedProcess>, broadcast::Receiver<ProcessEvent>) {
        let rx = self.tx.subscribe();
        let snap = self.list().await;
        (snap, rx)
    }

    pub async fn append_output(&self, id: &str, stream: &str, line: &str) {
        let ts = Utc::now().to_rfc3339();
        {
            let mut guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(proc) = guard.iter_mut().find(|p| p.id == id) {
                proc.output_tail.push_back(OutputLine {
                    stream: stream.to_string(),
                    line: line.to_string(),
                    ts: ts.clone(),
                });
                while proc.output_tail.len() > MAX_OUTPUT_TAIL_LINES {
                    proc.output_tail.pop_front();
                }
            }
        }

        let _ = self.tx.send(ProcessEvent::Output {
            id: id.to_string(),
            stream: stream.to_string(),
            line: line.to_string(),
            ts,
        });
    }

    pub async fn mark_exited(&self, id: &str, exit_code: Option<i32>) {
        let ended_at = Utc::now().to_rfc3339();
        let status = match exit_code {
            Some(0) => ProcessStatus::Exited,
            _ => ProcessStatus::Failed,
        };

        let updated = {
            let mut guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(proc) = guard.iter_mut().find(|p| p.id == id) {
                if proc.status != ProcessStatus::Running {
                    false
                } else {
                    proc.status = status;
                    proc.exit_code = exit_code;
                    proc.ended_at = Some(ended_at.clone());
                    true
                }
            } else {
                false
            }
        };

        if updated {
            let event = ProcessEvent::Exited {
                id: id.to_string(),
                exit_code,
                status,
                ended_at,
            };
            let _ = self.tx.send(event.clone());
            self.append_audit(&event);
        }
    }

    pub async fn kill(&self, id: &str) -> Result<bool> {
        let ended_at = Utc::now().to_rfc3339();
        let pid_opt = {
            let mut guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(proc) = guard.iter_mut().find(|p| p.id == id) {
                if proc.status != ProcessStatus::Running {
                    return Ok(false);
                }
                proc.status = ProcessStatus::Killed;
                proc.ended_at = Some(ended_at.clone());
                proc.pid
            } else {
                return Ok(false);
            }
        };

        #[cfg(unix)]
        if let Some(pid) = pid_opt {
            if pid > 0 && pid <= i32::MAX as u32 {
                // SAFETY: POSIX kill(2) with SIGTERM on a valid positive PID.
                unsafe {
                    kill(pid as i32, SIGTERM);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = pid_opt;

        let event = ProcessEvent::Killed {
            id: id.to_string(),
            ended_at,
        };
        let _ = self.tx.send(event.clone());
        self.append_audit(&event);
        Ok(true)
    }

    pub async fn kill_all(&self) -> usize {
        let running_ids: Vec<String> = {
            let guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .iter()
                .filter(|p| p.status == ProcessStatus::Running)
                .map(|p| p.id.clone())
                .collect()
        };

        let mut killed = 0;
        for id in running_ids {
            if let Ok(true) = self.kill(&id).await {
                killed += 1;
            }
        }
        killed
    }
}

fn redact_inline(input: &str) -> String {
    const PREFIXES: &[&str] = &["sk-", "ghp_", "gho_", "ghs_", "ghu_", "github_pat_"];
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;

    while i < len {
        let at_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();

        // Check for "Bearer <token>" (case-insensitive)
        if at_boundary && i + 6 < len && input[i..i + 6].eq_ignore_ascii_case("bearer") {
            let mut ws_end = i + 6;
            while ws_end < len && (bytes[ws_end] == b' ' || bytes[ws_end] == b'\t') {
                ws_end += 1;
            }
            if ws_end > i + 6 {
                let mut tok_end = ws_end;
                while tok_end < len
                    && !bytes[tok_end].is_ascii_whitespace()
                    && !matches!(
                        bytes[tok_end],
                        b'\'' | b'"' | b',' | b';' | b')' | b']' | b'}'
                    )
                {
                    tok_end += 1;
                }
                if tok_end > ws_end {
                    out.push_str(&input[i..ws_end]);
                    out.push_str("[REDACTED]");
                    i = tok_end;
                    continue;
                }
            }
        }

        // Check for known inline token prefixes (sk-..., ghp_..., etc.)
        if at_boundary {
            let mut matched = false;
            for pfx in PREFIXES {
                if input[i..].starts_with(pfx) {
                    let tok_start = i + pfx.len();
                    let mut tok_end = tok_start;
                    while tok_end < len
                        && (bytes[tok_end].is_ascii_alphanumeric()
                            || bytes[tok_end] == b'_'
                            || bytes[tok_end] == b'-')
                    {
                        tok_end += 1;
                    }
                    if tok_end - tok_start >= 4 {
                        out.push_str("[REDACTED]");
                        i = tok_end;
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                continue;
            }
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

async fn read_stream_and_forward<R>(
    reader: Option<R>,
    supervisor: Arc<ProcessSupervisor>,
    id: String,
    stream_name: &'static str,
) -> std::io::Result<Vec<u8>>
where
    R: AsyncRead + Unpin,
{
    let Some(mut reader) = reader else {
        return Ok(Vec::new());
    };

    let mut raw = Vec::new();
    let mut line_buf = Vec::new();
    let mut chunk = [0u8; 4096];

    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let slice = &chunk[..n];
        raw.extend_from_slice(slice);
        line_buf.extend_from_slice(slice);

        while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = line_buf.drain(..=pos).collect();
            // Strip trailing '\n' and optional '\r'
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes).into_owned();
            supervisor.append_output(&id, stream_name, &line).await;
        }
    }

    if !line_buf.is_empty() {
        if line_buf.last() == Some(&b'\r') {
            line_buf.pop();
        }
        let line = String::from_utf8_lossy(&line_buf).into_owned();
        supervisor.append_output(&id, stream_name, &line).await;
    }

    Ok(raw)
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

    fn register_child(&self, child: &Child) -> String {
        let program = self.program.to_string_lossy().into_owned();
        let raw_args: Vec<String> = self
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let cwd = self.cwd.as_ref().map(|p| p.to_string_lossy().into_owned());
        self.supervisor.register_spawn(
            child.id(),
            self.category,
            self.label.clone(),
            program,
            &raw_args,
            cwd,
        )
    }

    pub async fn output(mut self) -> std::io::Result<Output> {
        let stdin_was_none = self.stdin.is_none();
        let mut cmd = self.build_inner();
        if stdin_was_none {
            cmd.stdin(Stdio::null());
        }
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let mut child = cmd.spawn()?;
        let id = self.register_child(&child);

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let stdout_fut = read_stream_and_forward(
            stdout_pipe,
            self.supervisor.clone(),
            id.clone(),
            "stdout",
        );
        let stderr_fut = read_stream_and_forward(
            stderr_pipe,
            self.supervisor.clone(),
            id.clone(),
            "stderr",
        );
        let wait_fut = child.wait();

        let (stdout_res, stderr_res, status_res) = tokio::join!(stdout_fut, stderr_fut, wait_fut);
        let stdout = stdout_res?;
        let stderr = stderr_res?;
        let status = status_res?;

        self.supervisor.mark_exited(&id, status.code()).await;

        Ok(Output {
            status,
            stdout,
            stderr,
        })
    }

    pub async fn status(mut self) -> std::io::Result<ExitStatus> {
        let mut cmd = self.build_inner();
        let mut child = cmd.spawn()?;
        let id = self.register_child(&child);
        let status = child.wait().await?;
        self.supervisor.mark_exited(&id, status.code()).await;
        Ok(status)
    }

    pub fn spawn(mut self) -> std::io::Result<(String, Child)> {
        let mut cmd = self.build_inner();
        let child = cmd.spawn()?;
        let id = self.register_child(&child);
        Ok((id, child))
    }

    /// Synchronous `output()` for call sites that cannot `.await` (for example
    /// CoreAudio device discovery inside a std `RwLock` critical section).
    pub fn output_blocking(mut self) -> std::io::Result<Output> {
        let stdin_was_none = self.stdin.is_none();
        let mut cmd = std::process::Command::new(&self.program);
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
        if stdin_was_none {
            cmd.stdin(Stdio::null());
        } else if let Some(cfg) = self.stdin.take() {
            cmd.stdin(cfg);
        }
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let child = cmd.spawn()?;
        let id = self.register_child_std(&child);
        let output = child.wait_with_output()?;

        self.supervisor
            .record_captured_output_blocking(&id, "stdout", &output.stdout);
        self.supervisor
            .record_captured_output_blocking(&id, "stderr", &output.stderr);
        self.supervisor
            .mark_exited_blocking(&id, output.status.code());
        Ok(output)
    }
}

impl ProcessSupervisor {
    fn record_captured_output_blocking(&self, id: &str, stream: &str, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let text = String::from_utf8_lossy(bytes);
        for line in text.lines() {
            let ts = Utc::now().to_rfc3339();
            {
                let mut guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(proc) = guard.iter_mut().find(|p| p.id == id) {
                    proc.output_tail.push_back(OutputLine {
                        stream: stream.to_string(),
                        line: line.to_string(),
                        ts: ts.clone(),
                    });
                    while proc.output_tail.len() > MAX_OUTPUT_TAIL_LINES {
                        proc.output_tail.pop_front();
                    }
                }
            }
            let _ = self.tx.send(ProcessEvent::Output {
                id: id.to_string(),
                stream: stream.to_string(),
                line: line.to_string(),
                ts,
            });
        }
    }

    fn mark_exited_blocking(&self, id: &str, exit_code: Option<i32>) {
        let ended_at = Utc::now().to_rfc3339();
        let status = match exit_code {
            Some(0) => ProcessStatus::Exited,
            _ => ProcessStatus::Failed,
        };

        let updated = {
            let mut guard = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(proc) = guard.iter_mut().find(|p| p.id == id) {
                if proc.status != ProcessStatus::Running {
                    false
                } else {
                    proc.status = status;
                    proc.exit_code = exit_code;
                    proc.ended_at = Some(ended_at.clone());
                    true
                }
            } else {
                false
            }
        };

        if updated {
            let event = ProcessEvent::Exited {
                id: id.to_string(),
                exit_code,
                status,
                ended_at,
            };
            let _ = self.tx.send(event.clone());
            self.append_audit(&event);
        }
    }
}

impl SupervisedCommand {
    fn register_child_std(&self, child: &std::process::Child) -> String {
        let program = self.program.to_string_lossy().into_owned();
        let raw_args: Vec<String> = self
            .args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let cwd = self.cwd.as_ref().map(|p| p.to_string_lossy().into_owned());
        self.supervisor.register_spawn(
            Some(child.id()),
            self.category,
            self.label.clone(),
            program,
            &raw_args,
            cwd,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fieldlog-proc-supervisor-{}-{}",
            tag,
            Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_redact_args_flags_env_headers_and_inline() {
        let args: Vec<String> = vec![
            "--api-key",
            "super-secret-key",
            "--token",
            "tok_999",
            "--password",
            "hunter2",
            "--secret",
            "my-secret",
            "--api-key=inline_flag_secret",
            "OPENAI_API_KEY=sk-proj-1234567890",
            "GITHUB_TOKEN=ghp_abcdef123456",
            "DB_PASSWORD=pa55w0rd",
            "MY_AUTH=xyz",
            "NORMAL_VAR=hello",
            "-H",
            "Authorization: Bearer eyJhbGciOi.secret.sig",
            "-H",
            "Content-Type: application/json",
            "echo",
            "token is sk-proj-abcdef123456 and ghp_9876543210ab and Bearer my-jwt-token",
            "disk-01",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let redacted = ProcessSupervisor::redact_args(&args);

        assert_eq!(redacted[0], "--api-key");
        assert_eq!(redacted[1], "[REDACTED]");
        assert_eq!(redacted[2], "--token");
        assert_eq!(redacted[3], "[REDACTED]");
        assert_eq!(redacted[4], "--password");
        assert_eq!(redacted[5], "[REDACTED]");
        assert_eq!(redacted[6], "--secret");
        assert_eq!(redacted[7], "[REDACTED]");
        assert_eq!(redacted[8], "--api-key=[REDACTED]");
        assert_eq!(redacted[9], "OPENAI_API_KEY=[REDACTED]");
        assert_eq!(redacted[10], "GITHUB_TOKEN=[REDACTED]");
        assert_eq!(redacted[11], "DB_PASSWORD=[REDACTED]");
        assert_eq!(redacted[12], "MY_AUTH=[REDACTED]");
        assert_eq!(redacted[13], "NORMAL_VAR=hello");
        assert_eq!(redacted[14], "-H");
        assert_eq!(redacted[15], "Authorization: [REDACTED]");
        assert_eq!(redacted[16], "-H");
        assert_eq!(redacted[17], "Content-Type: application/json");
        assert_eq!(redacted[18], "echo");
        assert_eq!(
            redacted[19],
            "token is [REDACTED] and [REDACTED] and Bearer [REDACTED]"
        );
        assert_eq!(redacted[20], "disk-01");
    }

    #[tokio::test]
    async fn test_command_output_streams_events_and_audits() {
        let dir = temp_test_dir("output");
        let sup = Arc::new(ProcessSupervisor::new(&dir));
        let (initial, mut rx) = sup.subscribe().await;
        assert!(initial.is_empty());

        let out = sup
            .command(ProcessCategory::AgentShell, "echo-test", "/bin/sh")
            .args([
                "-c",
                "echo hello_stdout; echo hello_stderr >&2; exit 0",
            ])
            .output()
            .await
            .expect("output should succeed");

        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout), "hello_stdout\n");
        assert_eq!(String::from_utf8_lossy(&out.stderr), "hello_stderr\n");

        // Drain broadcast events and verify Spawned, Output (stdout & stderr), Exited
        let mut saw_spawned = false;
        let mut saw_stdout = false;
        let mut saw_stderr = false;
        let mut saw_exited = false;
        let mut proc_id = String::new();

        while let Ok(ev) = rx.try_recv() {
            match ev {
                ProcessEvent::Spawned { process } => {
                    saw_spawned = true;
                    proc_id = process.id.clone();
                    assert_eq!(process.label, "echo-test");
                    assert_eq!(process.status, ProcessStatus::Running);
                }
                ProcessEvent::Output {
                    id, stream, line, ..
                } => {
                    assert_eq!(id, proc_id);
                    if stream == "stdout" && line == "hello_stdout" {
                        saw_stdout = true;
                    }
                    if stream == "stderr" && line == "hello_stderr" {
                        saw_stderr = true;
                    }
                }
                ProcessEvent::Exited {
                    id,
                    exit_code,
                    status,
                    ..
                } => {
                    assert_eq!(id, proc_id);
                    assert_eq!(exit_code, Some(0));
                    assert_eq!(status, ProcessStatus::Exited);
                    saw_exited = true;
                }
                ProcessEvent::Killed { .. } => {}
            }
        }

        assert!(saw_spawned, "expected Spawned event");
        assert!(saw_stdout, "expected stdout Output event");
        assert!(saw_stderr, "expected stderr Output event");
        assert!(saw_exited, "expected Exited event");

        // Verify registry state
        let list = sup.list().await;
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].status, ProcessStatus::Exited);
        assert_eq!(list[0].exit_code, Some(0));
        assert_eq!(list[0].output_tail.len(), 2);
        assert_eq!(sup.active_count().await, 0);

        // Verify JSONL audit file was written with valid JSON lines
        let audit_path = dir.join("process_audit.jsonl");
        let content = std::fs::read_to_string(&audit_path).expect("audit file should exist");
        let lines: Vec<&str> = content.lines().collect();
        assert!(
            lines.len() >= 2,
            "expected at least Spawned and Exited audit lines, got {}",
            lines.len()
        );
        for line in lines {
            let parsed: serde_json::Value =
                serde_json::from_str(line).expect("audit line should be valid JSON");
            assert!(parsed.get("type").is_some());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_spawn_and_kill_terminates_process() {
        let dir = temp_test_dir("kill");
        let sup = Arc::new(ProcessSupervisor::new(&dir));
        let (_snap, mut rx) = sup.subscribe().await;

        let (id, mut child) = sup
            .command(ProcessCategory::BgTask, "sleep-test", "/bin/sleep")
            .arg("10")
            .spawn()
            .expect("spawn should succeed");

        assert_eq!(sup.active_count().await, 1);

        let killed = sup.kill(&id).await.expect("kill should succeed");
        assert!(killed);
        assert_eq!(sup.active_count().await, 0);

        // Child should exit promptly after SIGTERM
        let wait_res = tokio::time::timeout(Duration::from_secs(3), child.wait())
            .await
            .expect("child should exit after SIGTERM")
            .expect("wait should succeed");
        assert!(!wait_res.success());

        // Verify registry status is Killed
        let list = sup.list().await;
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, id);
        assert_eq!(list[0].status, ProcessStatus::Killed);

        // Verify Killed event emitted
        let mut saw_killed = false;
        while let Ok(ev) = rx.try_recv() {
            if let ProcessEvent::Killed { id: ev_id, .. } = ev {
                if ev_id == id {
                    saw_killed = true;
                }
            }
        }
        assert!(saw_killed, "expected ProcessEvent::Killed");

        // Second kill on already-killed process returns false
        assert!(!sup.kill(&id).await.unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_kill_all_terminates_multiple_processes() {
        let dir = temp_test_dir("kill-all");
        let sup = Arc::new(ProcessSupervisor::new(&dir));

        let (_id1, mut c1) = sup
            .command(ProcessCategory::BgTask, "sleep-1", "/bin/sleep")
            .arg("10")
            .spawn()
            .expect("spawn 1 should succeed");
        let (_id2, mut c2) = sup
            .command(ProcessCategory::BgTask, "sleep-2", "/bin/sleep")
            .arg("10")
            .spawn()
            .expect("spawn 2 should succeed");

        assert_eq!(sup.active_count().await, 2);

        let count = sup.kill_all().await;
        assert_eq!(count, 2);
        assert_eq!(sup.active_count().await, 0);

        // Reap both children promptly
        let _ = tokio::time::timeout(Duration::from_secs(3), c1.wait())
            .await
            .expect("c1 should exit");
        let _ = tokio::time::timeout(Duration::from_secs(3), c2.wait())
            .await
            .expect("c2 should exit");

        let list = sup.list().await;
        assert_eq!(list.len(), 2);
        assert!(list.iter().all(|p| p.status == ProcessStatus::Killed));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
