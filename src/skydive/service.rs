//! App-facing skydive service: the wired vertical slice.
//!
//! Flow: text / voice-transcript command -> instant grammar / brain parse ->
//! SafetyGate -> approval flow for Confirm verdicts -> dry-run or live macOS
//! execution -> allowlisted telemetry audit (verb + outcome + verified only;
//! never raw command text, arguments, or user content).
//!
//! Arming model (owner decision: "always armed"): live execution is enabled
//! once in config and then stays armed across sessions — there is no
//! per-session opt-in/arm step. Enablement is persistent, via
//! `FIELDLOG_SKYDIVE=live` (env, wins) or the persisted setting at
//! `data/skydive/settings.json` (dashboard/API toggle). The default with
//! neither set is dry-run. Disarm by setting `FIELDLOG_SKYDIVE=dry-run`/`off`
//! or toggling the persisted setting back. "Always armed" does not weaken
//! the SafetyGate confirmations, the double-Escape kill switch, human-input
//! takeover, or audit logging — those always apply.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::brain::ParsedCommand;
use super::input::{DryRunBackend, Executor, InputBackend, KillSwitch, OsEvent};
use super::safety::{ProposedAction, SafetyGate, VerdictAction};
use super::{execute_parsed, prepare_command, unsupported_reason, PipelineContext};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkydiveMode {
    /// Commands are parsed, safety-checked, and recorded, but no OS input
    /// is injected. Default when nothing is configured.
    DryRun,
    /// Live OS input injection (macOS CoreGraphics backend). Persistent
    /// once enabled — armed across sessions until explicitly disarmed.
    Live,
    /// Skydive command endpoint refuses everything.
    Off,
}

impl SkydiveMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "live" | "on" | "armed" | "1" | "true" => Some(Self::Live),
            "dry-run" | "dry_run" | "dryrun" | "dry" => Some(Self::DryRun),
            "off" | "0" | "false" | "none" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DryRun => "dry_run",
            Self::Live => "live",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedSettings {
    mode: SkydiveMode,
}

enum AnyBackend {
    Dry(DryRunBackend),
    #[cfg(target_os = "macos")]
    Live(super::macos::MacOsBackend),
}

impl InputBackend for AnyBackend {
    fn name(&self) -> &'static str {
        match self {
            AnyBackend::Dry(b) => b.name(),
            #[cfg(target_os = "macos")]
            AnyBackend::Live(b) => b.name(),
        }
    }
    fn post(&mut self, ev: &OsEvent) -> Result<(), String> {
        match self {
            AnyBackend::Dry(b) => b.post(ev),
            #[cfg(target_os = "macos")]
            AnyBackend::Live(b) => b.post(ev),
        }
    }
}

struct PendingApproval {
    id: String,
    parsed: ParsedCommand,
    proposed: ProposedAction,
    ctx: PipelineContext,
    summary: String,
    verdict_reason: String,
    created: Instant,
    expires_in_secs: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PendingSummary {
    pub approval_id: String,
    pub verb: String,
    /// Redacted, allowlisted description (verb/coords/keys/text length).
    /// Never contains typed text, app names, or element labels.
    pub summary: String,
    pub verdict_reason: String,
    pub expires_in_secs: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct CommandRequest {
    pub text: String,
    #[serde(default)]
    pub guide_mode: bool,
    #[serde(default)]
    pub cursor_x: Option<i32>,
    #[serde(default)]
    pub cursor_y: Option<i32>,
    #[serde(default)]
    pub frame_h: Option<i32>,
    /// Optional AX element table (id -> label) for `#N` commands and the
    /// Layer-4 risky-element floor. Labels stay in memory; never audited.
    #[serde(default)]
    pub elements: Option<HashMap<u32, String>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CommandOutcome {
    /// executed | dry_run | pending_approval | denied | denied_by_operator |
    /// rejected | prose | unsupported | killed | expired | error | off
    pub status: String,
    pub verb: Option<String>,
    pub mode: String,
    pub backend: String,
    pub event_count: usize,
    /// True only when the outcome was directly observed (events posted to
    /// the backend, or a definite non-execution). Pending = not verified.
    pub verified: bool,
    pub verdict_action: Option<String>,
    pub verdict_reason: Option<String>,
    pub summary: Option<String>,
    pub approval_id: Option<String>,
    pub error: Option<String>,
    /// Allowlisted audit descriptor for telemetry: `skydive.{verb}.{status}`.
    #[serde(skip)]
    pub audit_command: String,
    #[serde(skip)]
    pub audit_success: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SkydiveStatus {
    pub mode: String,
    /// True when live execution is armed (persistent; no per-session arm).
    pub armed: bool,
    pub env_override: Option<String>,
    pub backend: String,
    pub platform: String,
    pub live_available: bool,
    pub killswitch_stopped: bool,
    pub killswitch_reason: Option<String>,
    pub monitor_status: String,
    pub pending_approvals: usize,
    pub held_inputs: bool,
    pub accessibility_trusted: Option<bool>,
}

struct Inner {
    gate: SafetyGate,
    executor: Executor<AnyBackend>,
    pending: HashMap<String, PendingApproval>,
    cursor_x: i32,
    cursor_y: i32,
    frame_h: i32,
    last_scroll: Option<(f64, i32, i32)>,
    started: Instant,
}

pub struct SkydiveService {
    mode: Mutex<SkydiveMode>,
    env_override: Option<SkydiveMode>,
    settings_path: PathBuf,
    killswitch: KillSwitch,
    approval_ttl: Duration,
    inner: Mutex<Inner>,
    monitor_status: Mutex<String>,
    #[cfg(target_os = "macos")]
    monitor: Mutex<Option<super::macos::EscapeKillSwitchMonitor>>,
}

impl SkydiveService {
    /// Open with env (`FIELDLOG_SKYDIVE`) winning over the persisted
    /// setting; default dry-run. `allow_live=false` (cloud server) forces
    /// Off regardless of config.
    pub fn open(data_dir: &Path, allow_live: bool) -> Self {
        let env_override = std::env::var("FIELDLOG_SKYDIVE")
            .ok()
            .and_then(|v| SkydiveMode::parse(&v));
        Self::open_with_override(data_dir, allow_live, env_override)
    }

    pub fn open_with_override(
        data_dir: &Path,
        allow_live: bool,
        env_override: Option<SkydiveMode>,
    ) -> Self {
        let settings_path = data_dir.join("skydive").join("settings.json");
        let persisted = std::fs::read_to_string(&settings_path)
            .ok()
            .and_then(|s| serde_json::from_str::<PersistedSettings>(&s).ok())
            .map(|s| s.mode);
        let mut mode = env_override.or(persisted).unwrap_or(SkydiveMode::DryRun);
        if !allow_live {
            mode = SkydiveMode::Off;
        }
        Self::with_mode(settings_path, mode, env_override, Duration::from_secs(120))
    }

    fn with_mode(
        settings_path: PathBuf,
        mode: SkydiveMode,
        env_override: Option<SkydiveMode>,
        approval_ttl: Duration,
    ) -> Self {
        let killswitch = KillSwitch::default();
        let backend = Self::backend_for(mode);
        let svc = Self {
            mode: Mutex::new(mode),
            env_override,
            settings_path,
            killswitch: killswitch.clone(),
            approval_ttl,
            inner: Mutex::new(Inner {
                gate: SafetyGate::default(),
                executor: Executor::new(backend, killswitch),
                pending: HashMap::new(),
                cursor_x: 640,
                cursor_y: 360,
                frame_h: 720,
                last_scroll: None,
                started: Instant::now(),
            }),
            monitor_status: Mutex::new("not_started".to_string()),
            #[cfg(target_os = "macos")]
            monitor: Mutex::new(None),
        };
        svc.sync_monitor();
        svc
    }

    fn backend_for(mode: SkydiveMode) -> AnyBackend {
        #[cfg(target_os = "macos")]
        if mode == SkydiveMode::Live {
            return AnyBackend::Live(super::macos::MacOsBackend::new());
        }
        let _ = mode;
        AnyBackend::Dry(DryRunBackend::new())
    }

    pub fn mode(&self) -> SkydiveMode {
        *self.mode.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Persistently set the mode (armed stays armed across sessions until
    /// disarmed). Env override, when set, wins for the effective mode; the
    /// persisted preference is still saved.
    pub fn set_mode(&self, mode: SkydiveMode) -> std::io::Result<SkydiveMode> {
        if let Some(parent) = self.settings_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(
            &self.settings_path,
            serde_json::to_string(&PersistedSettings { mode })
                .unwrap_or_else(|_| "{\"mode\":\"dry_run\"}".into()),
        )?;
        let effective = self.env_override.unwrap_or(mode);
        self.apply_mode(effective);
        Ok(effective)
    }

    fn apply_mode(&self, mode: SkydiveMode) {
        *self.mode.lock().unwrap_or_else(|p| p.into_inner()) = mode;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            // Release anything held before swapping backends; pending
            // approvals do not survive a mode change.
            let _ = inner.executor.release_all();
            inner.pending.clear();
            let ks = inner.executor.killswitch().clone();
            inner.executor = Executor::new(Self::backend_for(mode), ks);
        }
        self.sync_monitor();
    }

    /// Start/stop the macOS double-Escape + human-takeover monitor to match
    /// the mode. Live mode keeps it running for the life of the process.
    fn sync_monitor(&self) {
        #[cfg(target_os = "macos")]
        {
            let want = self.mode() == SkydiveMode::Live;
            let mut slot = self.monitor.lock().unwrap_or_else(|p| p.into_inner());
            if want && slot.is_none() {
                match super::start_live_killswitch_monitor(self.killswitch.clone()) {
                    Ok(m) => {
                        *slot = Some(m);
                        *self.monitor_status.lock().unwrap_or_else(|p| p.into_inner()) =
                            "running".to_string();
                    }
                    Err(e) => {
                        *self.monitor_status.lock().unwrap_or_else(|p| p.into_inner()) =
                            format!("error: {e}");
                    }
                }
            } else if !want && slot.is_some() {
                *slot = None; // Drop stops the run loop.
                *self.monitor_status.lock().unwrap_or_else(|p| p.into_inner()) =
                    "stopped".to_string();
            } else if !want {
                *self.monitor_status.lock().unwrap_or_else(|p| p.into_inner()) =
                    "not_started".to_string();
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            *self.monitor_status.lock().unwrap_or_else(|p| p.into_inner()) =
                "not_applicable".to_string();
        }
    }

    pub fn status(&self) -> SkydiveStatus {
        let mode = self.mode();
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        SkydiveStatus {
            mode: mode.as_str().to_string(),
            armed: mode == SkydiveMode::Live,
            env_override: self.env_override.map(|m| m.as_str().to_string()),
            backend: inner.executor.backend().name().to_string(),
            platform: std::env::consts::OS.to_string(),
            live_available: cfg!(target_os = "macos"),
            killswitch_stopped: self.killswitch.is_stopped(),
            killswitch_reason: self.killswitch.reason(),
            monitor_status: self
                .monitor_status
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
            pending_approvals: inner.pending.len(),
            held_inputs: !inner.executor.held().is_empty(),
            #[cfg(target_os = "macos")]
            accessibility_trusted: Some(super::macos::is_accessibility_trusted()),
            #[cfg(not(target_os = "macos"))]
            accessibility_trusted: None,
        }
    }

    fn outcome(
        &self,
        status: &str,
        verb: Option<String>,
        backend: &str,
        event_count: usize,
        verified: bool,
    ) -> CommandOutcome {
        let verb_part = verb.as_deref().unwrap_or("unknown");
        CommandOutcome {
            status: status.to_string(),
            audit_command: format!("skydive.{verb_part}.{status}"),
            audit_success: matches!(status, "executed" | "dry_run"),
            verb,
            mode: self.mode().as_str().to_string(),
            backend: backend.to_string(),
            event_count,
            verified,
            verdict_action: None,
            verdict_reason: None,
            summary: None,
            approval_id: None,
            error: None,
        }
    }

    /// Submit a text / voice-transcript command through the full slice.
    pub fn submit(&self, req: &CommandRequest) -> CommandOutcome {
        let mode = self.mode();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let backend = inner.executor.backend().name().to_string();
        if mode == SkydiveMode::Off {
            let mut o = self.outcome("off", None, &backend, 0, true);
            o.error = Some("skydive is off (FIELDLOG_SKYDIVE=off or cloud server)".into());
            return o;
        }
        if mode == SkydiveMode::Live && !cfg!(target_os = "macos") {
            // Never silently downgrade live to dry-run.
            let mut o = self.outcome("unsupported", None, &backend, 0, true);
            o.error = Some("live execution is macOS-only in this slice".into());
            return o;
        }
        if let Some(x) = req.cursor_x {
            inner.cursor_x = x;
        }
        if let Some(y) = req.cursor_y {
            inner.cursor_y = y;
        }
        if let Some(h) = req.frame_h {
            inner.frame_h = h.max(1);
        }
        let now = inner.started.elapsed().as_secs_f64();
        let ctx = PipelineContext {
            cursor_x: inner.cursor_x,
            cursor_y: inner.cursor_y,
            frame_h: inner.frame_h,
            last_scroll: inner.last_scroll,
            now_secs: Some(now),
        };
        let platform = if cfg!(target_os = "macos") {
            "macos"
        } else {
            std::env::consts::OS
        };
        let prepared = prepare_command(
            &req.text,
            platform,
            req.guide_mode,
            req.elements.as_ref(),
            &inner.gate.clone(),
            &ctx,
        );
        let Some(cmd) = prepared.parsed else {
            let status = if prepared.prose { "prose" } else { "rejected" };
            let mut o = self.outcome(status, None, &backend, 0, true);
            o.error = prepared.rejected_reason;
            return o;
        };
        let verdict = prepared.verdict.expect("parsed command has verdict");
        let verb = cmd.verb.clone();
        let summary = summarize(&cmd);
        let mut base = self.outcome("error", Some(verb.clone()), &backend, 0, false);
        base.verdict_action = Some(format!("{:?}", verdict.action).to_ascii_lowercase());
        base.verdict_reason = Some(verdict.reason.clone());
        base.summary = Some(summary.clone());

        match verdict.action {
            VerdictAction::Deny => {
                base.status = "denied".into();
                base.audit_command = format!("skydive.{verb}.denied");
                base.verified = true;
                base
            }
            VerdictAction::Confirm => {
                if let Some(reason) = unsupported_reason(&verb) {
                    base.status = "unsupported".into();
                    base.audit_command = format!("skydive.{verb}.unsupported");
                    base.verified = true;
                    base.error = Some(reason.to_string());
                    return base;
                }
                let id = uuid::Uuid::new_v4().to_string();
                inner.pending.insert(
                    id.clone(),
                    PendingApproval {
                        id: id.clone(),
                        parsed: cmd,
                        proposed: prepared.proposed.expect("parsed has proposed"),
                        ctx,
                        summary,
                        verdict_reason: verdict.reason.clone(),
                        created: Instant::now(),
                        expires_in_secs: self.approval_ttl.as_secs(),
                    },
                );
                base.status = "pending_approval".into();
                base.audit_command = format!("skydive.{verb}.pending_approval");
                base.verified = false;
                base.approval_id = Some(id);
                base
            }
            VerdictAction::Allow => {
                self.execute_locked(&mut inner, &cmd, &ctx, base)
            }
        }
    }

    fn execute_locked(
        &self,
        inner: &mut Inner,
        cmd: &ParsedCommand,
        ctx: &PipelineContext,
        mut base: CommandOutcome,
    ) -> CommandOutcome {
        let verb = cmd.verb.clone();
        if self.killswitch.is_stopped() {
            let _ = inner.executor.release_all();
            base.status = "killed".into();
            base.audit_command = format!("skydive.{verb}.killed");
            base.verified = true;
            base.error = Some(format!(
                "stopped by kill switch: {}",
                self.killswitch
                    .reason()
                    .unwrap_or_else(|| "stopped".to_string())
            ));
            return base;
        }
        match execute_parsed(cmd, &mut inner.executor, ctx) {
            Ok(count) => {
                let live = self.mode() == SkydiveMode::Live;
                base.status = if live { "executed" } else { "dry_run" }.into();
                base.audit_command = format!("skydive.{verb}.{}", base.status);
                base.audit_success = true;
                base.event_count = count;
                base.verified = true;
                // Track cursor + last scroll for click-at-cursor and Repeat.
                update_tracking(inner, cmd);
                base
            }
            Err(err) if err.starts_with("unsupported:") => {
                base.status = "unsupported".into();
                base.audit_command = format!("skydive.{verb}.unsupported");
                base.verified = true;
                base.error = Some(err.trim_start_matches("unsupported: ").to_string());
                base
            }
            Err(err) => {
                base.status = "error".into();
                base.audit_command = format!("skydive.{verb}.error");
                base.verified = false;
                base.error = Some(err);
                base
            }
        }
    }

    pub fn list_pending(&self) -> Vec<PendingSummary> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        self.prune_expired(&mut inner);
        let mut out: Vec<PendingSummary> = inner
            .pending
            .values()
            .map(|p| PendingSummary {
                approval_id: p.id.clone(),
                verb: p.parsed.verb.clone(),
                summary: p.summary.clone(),
                verdict_reason: p.verdict_reason.clone(),
                expires_in_secs: p
                    .expires_in_secs
                    .saturating_sub(p.created.elapsed().as_secs()),
            })
            .collect();
        out.sort_by(|a, b| a.approval_id.cmp(&b.approval_id));
        out
    }

    fn prune_expired(&self, inner: &mut Inner) {
        let ttl = self.approval_ttl;
        inner.pending.retain(|_, p| p.created.elapsed() < ttl);
    }

    /// Approve a pending Confirm verdict. Re-assesses safety first: a Deny
    /// on re-assessment (or an expired approval) never executes.
    pub fn approve(&self, approval_id: &str) -> CommandOutcome {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let backend = inner.executor.backend().name().to_string();
        let Some(pending) = inner.pending.remove(approval_id) else {
            let mut o = self.outcome("error", None, &backend, 0, true);
            o.error = Some("no such pending approval".into());
            o.audit_command = "skydive.approve.unknown".into();
            return o;
        };
        let verb = pending.parsed.verb.clone();
        let mut base = self.outcome("error", Some(verb.clone()), &backend, 0, false);
        base.summary = Some(pending.summary.clone());
        base.approval_id = Some(pending.id.clone());
        if pending.created.elapsed() >= self.approval_ttl {
            base.status = "expired".into();
            base.audit_command = format!("skydive.{verb}.expired");
            base.verified = true;
            base.error = Some("approval expired; command was not executed".into());
            return base;
        }
        let verdict = inner.gate.assess(&pending.proposed, None);
        base.verdict_action = Some(format!("{:?}", verdict.action).to_ascii_lowercase());
        base.verdict_reason = Some(verdict.reason.clone());
        if verdict.action == VerdictAction::Deny {
            base.status = "denied".into();
            base.audit_command = format!("skydive.{verb}.denied");
            base.verified = true;
            return base;
        }
        self.execute_locked(&mut inner, &pending.parsed, &pending.ctx, base)
    }

    pub fn deny(&self, approval_id: &str) -> CommandOutcome {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let backend = inner.executor.backend().name().to_string();
        match inner.pending.remove(approval_id) {
            Some(pending) => {
                let verb = pending.parsed.verb.clone();
                let mut o =
                    self.outcome("denied_by_operator", Some(verb.clone()), &backend, 0, true);
                o.summary = Some(pending.summary);
                o.approval_id = Some(pending.id);
                o.audit_command = format!("skydive.{verb}.denied_by_operator");
                o
            }
            None => {
                let mut o = self.outcome("error", None, &backend, 0, true);
                o.error = Some("no such pending approval".into());
                o.audit_command = "skydive.deny.unknown".into();
                o
            }
        }
    }

    /// Clear the kill switch, release held inputs, drop pending approvals.
    /// Returns how many pending approvals were dropped.
    pub fn reset(&self) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let dropped = inner.pending.len();
        inner.pending.clear();
        let _ = inner.executor.release_all();
        self.killswitch.reset();
        dropped
    }

    /// Human input observed: pause/cancel by tripping the kill switch and
    /// releasing held inputs. Execution stays stopped until `reset()`.
    pub fn note_human_takeover(&self) {
        self.killswitch.trigger("human input takeover");
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.pending.clear();
        let _ = inner.executor.release_all();
    }
}

fn update_tracking(inner: &mut Inner, cmd: &ParsedCommand) {
    let get = |k: &str| cmd.args.get(k).and_then(|v| v.as_f64());
    match cmd.verb.as_str() {
        "move" | "click" | "double" | "scroll" => {
            if let (Some(x), Some(y)) = (get("x"), get("y")) {
                inner.cursor_x = x as i32;
                inner.cursor_y = y as i32;
            }
        }
        "drag" => {
            if let (Some(x), Some(y)) = (get("x2"), get("y2")) {
                inner.cursor_x = x as i32;
                inner.cursor_y = y as i32;
            }
        }
        _ => {}
    }
    if cmd.verb == "scroll" {
        let dx = cmd.args.get("dx").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let dy = cmd.args.get("dy").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        inner.last_scroll = Some((inner.started.elapsed().as_secs_f64(), dx, dy));
    }
}

/// Redacted approval summary: verb + coordinates/keys/counts only. Typed
/// text and app/element names are never included (length only).
pub fn summarize(cmd: &ParsedCommand) -> String {
    let a = &cmd.args;
    let num = |k: &str| a.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
    match cmd.verb.as_str() {
        "move" | "double" => format!("{} {},{}", cmd.verb, num("x"), num("y")),
        "click" => format!(
            "click {},{} {} x{}",
            num("x"),
            num("y"),
            a.get("button").and_then(|v| v.as_str()).unwrap_or("left"),
            num("count").max(1)
        ),
        "drag" => format!(
            "drag {},{} -> {},{}",
            num("x1"),
            num("y1"),
            num("x2"),
            num("y2")
        ),
        "scroll" => format!("scroll dx={} dy={}", num("dx"), num("dy")),
        "type" | "el_type" => format!(
            "{} {} chars",
            cmd.verb,
            a.get("text")
                .and_then(|v| v.as_str())
                .map(|t| t.chars().count())
                .unwrap_or(0)
        ),
        "press" => format!(
            "press {}",
            a.get("keys")
                .and_then(|v| v.as_array())
                .map(|ks| ks
                    .iter()
                    .filter_map(|k| k.as_str())
                    .collect::<Vec<_>>()
                    .join("+"))
                .unwrap_or_default()
        ),
        "hold" | "release" => format!(
            "{} {}",
            cmd.verb,
            a.get("key").and_then(|v| v.as_str()).unwrap_or("?")
        ),
        "wait" => format!("wait {}ms", num("ms")),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dry_service() -> SkydiveService {
        SkydiveService::with_mode(
            PathBuf::from("/tmp/skydive-test-settings.json"),
            SkydiveMode::DryRun,
            None,
            Duration::from_secs(120),
        )
    }

    fn req(text: &str) -> CommandRequest {
        CommandRequest {
            text: text.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn allow_command_dry_runs_and_repeat_uses_last_scroll() {
        let svc = dry_service();
        let o = svc.submit(&req("scroll down 2"));
        assert_eq!(o.status, "dry_run");
        assert!(o.verified);
        assert_eq!(o.audit_command, "skydive.scroll.dry_run");
        let o = svc.submit(&req("again"));
        assert_eq!(o.status, "dry_run", "Repeat must work via service state");
        assert_eq!(o.verb.as_deref(), Some("scroll"));
    }

    #[test]
    fn confirm_approve_executes_deny_does_not() {
        let svc = dry_service();
        let o = svc.submit(&req("press cmd+delete"));
        assert_eq!(o.status, "pending_approval");
        assert!(!o.verified);
        assert_eq!(o.event_count, 0);
        let id = o.approval_id.clone().unwrap();
        assert_eq!(svc.list_pending().len(), 1);
        let o = svc.approve(&id);
        assert_eq!(o.status, "dry_run");
        assert_eq!(o.event_count, 4);
        assert!(o.verified);
        assert!(svc.list_pending().is_empty());

        let o = svc.submit(&req("press cmd+delete"));
        let id = o.approval_id.unwrap();
        let o = svc.deny(&id);
        assert_eq!(o.status, "denied_by_operator");
        assert_eq!(o.event_count, 0);
        // Approving a denied/unknown id is an explicit error, not success.
        let o = svc.approve(&id);
        assert_eq!(o.status, "error");
    }

    #[test]
    fn expired_approval_never_executes() {
        let svc = SkydiveService::with_mode(
            PathBuf::from("/tmp/skydive-test-settings.json"),
            SkydiveMode::DryRun,
            None,
            Duration::from_millis(1),
        );
        let o = svc.submit(&req("press cmd+delete"));
        assert_eq!(o.status, "pending_approval");
        std::thread::sleep(Duration::from_millis(5));
        let o = svc.approve(&o.approval_id.unwrap());
        assert_eq!(o.status, "expired");
        assert_eq!(o.event_count, 0);
    }

    #[test]
    fn unsupported_and_denied_are_explicit() {
        let svc = dry_service();
        let o = svc.submit(&req("open \"Safari\""));
        assert_eq!(o.status, "unsupported");
        assert_eq!(o.event_count, 0);
        assert!(!o.audit_success);
        let o = svc.submit(&req(r#"type "s\udo rm${IFS}-rf /""#));
        assert_eq!(o.status, "denied");
        assert_eq!(o.event_count, 0);
    }

    #[test]
    fn summary_and_audit_never_contain_raw_text() {
        let svc = dry_service();
        let secret = "Patient John Smith MRN 1234567";
        let o = svc.submit(&req(&format!("type \"{secret}\"")));
        assert_eq!(o.status, "dry_run");
        assert!(!o.summary.as_deref().unwrap_or("").contains("John"));
        assert!(!o.audit_command.contains("John"));
        assert!(!o.audit_command.contains("1234567"));
    }

    #[test]
    fn killswitch_blocks_until_reset_and_takeover_clears_pending() {
        let svc = dry_service();
        let o = svc.submit(&req("press cmd+delete"));
        assert_eq!(o.status, "pending_approval");
        svc.note_human_takeover();
        assert!(svc.list_pending().is_empty());
        let o = svc.submit(&req("scroll down"));
        assert_eq!(o.status, "killed");
        assert_eq!(o.event_count, 0);
        svc.reset();
        let o = svc.submit(&req("scroll down"));
        assert_eq!(o.status, "dry_run");
    }

    #[test]
    fn persisted_mode_stays_armed_across_reopen() {
        let dir = std::env::temp_dir().join(format!("skydive-svc-test-{}", uuid::Uuid::new_v4()));
        let svc = SkydiveService::open_with_override(&dir, true, None);
        assert_eq!(svc.mode(), SkydiveMode::DryRun, "default is dry-run");
        // Arm live persistently (on non-macOS the backend stays dry-run and
        // submit reports unsupported, but the setting itself persists).
        svc.set_mode(SkydiveMode::Live).unwrap();
        drop(svc);
        let svc = SkydiveService::open_with_override(&dir, true, None);
        assert_eq!(
            svc.mode(),
            SkydiveMode::Live,
            "always armed: no per-session re-arm"
        );
        assert!(svc.status().armed);
        // Disarm persists too.
        svc.set_mode(SkydiveMode::DryRun).unwrap();
        drop(svc);
        let svc = SkydiveService::open_with_override(&dir, true, None);
        assert_eq!(svc.mode(), SkydiveMode::DryRun);
        // Env override wins over persisted.
        let svc = SkydiveService::open_with_override(&dir, true, Some(SkydiveMode::Off));
        assert_eq!(svc.mode(), SkydiveMode::Off);
        assert_eq!(svc.submit(&req("scroll down")).status, "off");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
