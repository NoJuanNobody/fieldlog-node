//! Open-Skydive voice-and-screen control, 4-layer safety gate, tagged OS input,
//! live macOS CoreGraphics backend, and streaming line-command brain adapted for FieldLog.
//!
//! Wired into the app via [`service::SkydiveService`] (`/api/skydive/*`, `/skydive` page):
//! text/voice-transcript command -> instant grammar / brain parse -> SafetyGate ->
//! approval for Confirm verdicts -> dry-run or live macOS execution -> telemetry audit.

#![allow(dead_code)]

pub mod brain;
pub mod input;
pub mod macos;
pub mod safety;
pub mod service;
pub mod voice_fastpath;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use brain::{parse_command_line, ParseOutcome, ParsedCommand};
use input::{DryRunBackend, Executor, InputBackend, KillSwitch, MouseButton, OsEvent, OUR_TAG};
use safety::{ProposedAction, SafetyGate, Verdict, VerdictAction};
use voice_fastpath::{intent_to_command_line, match_instant, InstantIntent};

/// Caller-supplied execution context. Previously the pipeline hardcoded a
/// 640x360 cursor, a 720px frame, and no last-scroll state, which made
/// click-at-cursor aim at a fixed point, page scrolls use a fixed frame,
/// and the instant-grammar `Repeat` intent unreachable.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineContext {
    pub cursor_x: i32,
    pub cursor_y: i32,
    pub frame_h: i32,
    /// `(timestamp_secs, dx, dy)` of the last executed scroll, for Repeat.
    pub last_scroll: Option<(f64, i32, i32)>,
    pub now_secs: Option<f64>,
}

impl Default for PipelineContext {
    fn default() -> Self {
        Self {
            cursor_x: 640,
            cursor_y: 360,
            frame_h: 720,
            last_scroll: None,
            now_secs: None,
        }
    }
}

/// Terminal status of a pipeline evaluation. `executed`/`dry_run` are the
/// only statuses that mean events were posted to a backend; everything else
/// is an explicit non-execution (never a silent no-op reported as success).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStatus {
    Executed,
    DryRun,
    PendingApproval,
    Denied,
    Rejected,
    Prose,
    Unsupported,
    Killed,
    Error,
}

/// End-to-end evaluation result for a spoken or typed FieldLog command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineEvaluation {
    pub input_text: String,
    pub matched_instant: Option<InstantIntent>,
    pub command_line: Option<String>,
    pub parsed: Option<ParsedCommand>,
    pub rejected_reason: Option<String>,
    pub verdict: Option<Verdict>,
    pub dry_run_events: Vec<OsEvent>,
    #[serde(default)]
    pub backend_name: String,
    #[serde(default)]
    pub execution_error: Option<String>,
    #[serde(default = "default_status")]
    pub status: PipelineStatus,
    #[serde(default)]
    pub unsupported_reason: Option<String>,
    #[serde(default)]
    pub event_count: usize,
}

fn default_status() -> PipelineStatus {
    PipelineStatus::Error
}

/// A parsed + safety-assessed command that has not executed yet. The service
/// layer holds these for Confirm verdicts until an operator approves/denies.
#[derive(Debug, Clone)]
pub struct PreparedCommand {
    pub matched_instant: Option<InstantIntent>,
    pub command_line: Option<String>,
    pub parsed: Option<ParsedCommand>,
    pub proposed: Option<ProposedAction>,
    pub rejected_reason: Option<String>,
    pub verdict: Option<Verdict>,
    pub prose: bool,
}

/// Parse + assess only; never executes.
pub fn prepare_command(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    ctx: &PipelineContext,
) -> PreparedCommand {
    let matched_instant = match_instant(text, ctx.last_scroll, ctx.now_secs, platform);
    let candidate_line = matched_instant
        .as_ref()
        .map(|intent| intent_to_command_line(intent, ctx.cursor_x, ctx.cursor_y, ctx.frame_h))
        .unwrap_or_else(|| text.to_string());

    match parse_command_line(&candidate_line, elements, guide_mode, None) {
        ParseOutcome::Command(cmd) => {
            let proposed = ProposedAction {
                verb: cmd.verb.clone(),
                raw: cmd.raw.clone(),
                text: cmd
                    .args
                    .get("text")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                keys: cmd
                    .args
                    .get("keys")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|k| k.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default(),
                // brain.rs stores the element label under "element" (the
                // pipeline previously read "element_label", so the Layer-4
                // risky-element floor never saw a target via this path).
                target_element: cmd
                    .args
                    .get("element")
                    .or_else(|| cmd.args.get("element_label"))
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                context: text.to_string(),
            };
            let verdict = gate.assess(&proposed, None);
            PreparedCommand {
                matched_instant,
                command_line: Some(candidate_line),
                parsed: Some(cmd),
                proposed: Some(proposed),
                rejected_reason: None,
                verdict: Some(verdict),
                prose: false,
            }
        }
        ParseOutcome::Rejected { reason, .. } => PreparedCommand {
            matched_instant,
            command_line: Some(candidate_line),
            parsed: None,
            proposed: None,
            rejected_reason: Some(reason),
            verdict: None,
            prose: false,
        },
        ParseOutcome::Prose(_) => PreparedCommand {
            matched_instant,
            command_line: None,
            parsed: None,
            proposed: None,
            rejected_reason: None,
            verdict: None,
            prose: true,
        },
    }
}

/// Why a verb cannot execute in this slice, if it cannot. Verbs that parse
/// but have no executor must surface this explicitly — never silent no-op.
pub fn unsupported_reason(verb: &str) -> Option<&'static str> {
    match verb {
        "move" | "click" | "double" | "drag" | "scroll" | "type" | "press" | "hold"
        | "release" | "wait" => None,
        "open" | "close" => {
            Some("open/close app launching is not implemented in this slice")
        }
        "say" | "done" => Some("say/done have no executor in this slice"),
        "point" | "point_at" | "el_point" | "circle" | "arrow" | "highlight" | "clear"
        | "inspect" | "copy" => {
            Some("guide/perception verbs need the overlay/perception phase")
        }
        "el_press" | "el_type" | "el_focus" | "focus" => {
            Some("element verbs need the perception phase (no element coordinates)")
        }
        _ => Some("unknown verb has no executor"),
    }
}

/// Execute an already-assessed command. Caller is responsible for the
/// SafetyGate verdict (Allow, or Confirm + operator approval).
/// Returns the number of events posted.
pub fn execute_parsed<B: InputBackend>(
    cmd: &ParsedCommand,
    executor: &mut Executor<B>,
    ctx: &PipelineContext,
) -> Result<usize, String> {
    if let Some(reason) = unsupported_reason(&cmd.verb) {
        return Err(format!("unsupported: {reason}"));
    }
    if cmd.verb == "release"
        && cmd.args.get("key").and_then(|v| v.as_str()) == Some("all")
    {
        if executor.killswitch().is_stopped() {
            // release_all is cleanup; do it even when stopped.
            return Ok(executor.release_all().len());
        }
        return Ok(executor.release_all().len());
    }
    let events = command_to_events_with_context(cmd, ctx)?;
    executor.execute(&events)
}

/// Evaluates and executes a voice/text request through any [`InputBackend`]:
/// 1. `InstantGrammar` (zero-latency deterministic bypass)
/// 2. `LineParser` (lenient DSL validation + Guide-mode guard)
/// 3. 4-Layer `SafetyGate` (obfuscation-aware deny, confirm rules, risk floor)
/// 4. `Executor<B>` (checks `KillSwitch`, posts tagged OS events, releases held inputs on stop/error)
///
/// Confirm verdicts do NOT execute here; they return
/// [`PipelineStatus::PendingApproval`] for the service layer's approval flow.
pub fn evaluate_with_backend<B: InputBackend>(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    executor: &mut Executor<B>,
) -> PipelineEvaluation {
    evaluate_with_backend_ctx(
        text,
        platform,
        guide_mode,
        elements,
        gate,
        executor,
        &PipelineContext::default(),
    )
}

pub fn evaluate_with_backend_ctx<B: InputBackend>(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    executor: &mut Executor<B>,
    ctx: &PipelineContext,
) -> PipelineEvaluation {
    let backend_name = executor.backend().name().to_string();
    let prepared = prepare_command(text, platform, guide_mode, elements, gate, ctx);
    let mut eval = PipelineEvaluation {
        input_text: text.to_string(),
        matched_instant: prepared.matched_instant,
        command_line: prepared.command_line,
        parsed: prepared.parsed.clone(),
        rejected_reason: prepared.rejected_reason,
        verdict: prepared.verdict.clone(),
        dry_run_events: Vec::new(),
        backend_name: backend_name.clone(),
        execution_error: None,
        status: PipelineStatus::Error,
        unsupported_reason: None,
        event_count: 0,
    };

    let Some(cmd) = prepared.parsed else {
        eval.status = if prepared.prose {
            PipelineStatus::Prose
        } else {
            PipelineStatus::Rejected
        };
        return eval;
    };
    let verdict = prepared.verdict.expect("parsed command has a verdict");
    match verdict.action {
        VerdictAction::Deny => eval.status = PipelineStatus::Denied,
        VerdictAction::Confirm => {
            if let Some(reason) = unsupported_reason(&cmd.verb) {
                eval.status = PipelineStatus::Unsupported;
                eval.unsupported_reason = Some(reason.to_string());
            } else {
                eval.status = PipelineStatus::PendingApproval;
            }
        }
        VerdictAction::Allow => {
            if executor.killswitch().is_stopped() {
                eval.status = PipelineStatus::Killed;
                eval.execution_error = Some(format!(
                    "stopped by kill switch: {}",
                    executor
                        .killswitch()
                        .reason()
                        .unwrap_or_else(|| "stopped".to_string())
                ));
                return eval;
            }
            match command_to_events_with_context(&cmd, ctx) {
                Err(err) => {
                    eval.status = PipelineStatus::Unsupported;
                    eval.unsupported_reason = Some(err);
                }
                Ok(events) => match executor.execute(&events) {
                    Ok(posted) => {
                        eval.event_count = posted;
                        eval.dry_run_events = events.into_iter().take(posted).collect();
                        eval.status = if backend_name == "dry-run" {
                            PipelineStatus::DryRun
                        } else {
                            PipelineStatus::Executed
                        };
                    }
                    Err(err) => {
                        eval.status = PipelineStatus::Error;
                        eval.execution_error = Some(err);
                    }
                },
            }
        }
    }
    eval
}

/// Evaluates a voice/text request in dry-run mode using [`DryRunBackend`] without injecting OS input.
pub fn evaluate_dry_run(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    killswitch: &KillSwitch,
) -> PipelineEvaluation {
    evaluate_dry_run_ctx(
        text,
        platform,
        guide_mode,
        elements,
        gate,
        killswitch,
        &PipelineContext::default(),
    )
}

pub fn evaluate_dry_run_ctx(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    killswitch: &KillSwitch,
    ctx: &PipelineContext,
) -> PipelineEvaluation {
    let mut exec = Executor::new(DryRunBackend::new(), killswitch.clone());
    let mut eval =
        evaluate_with_backend_ctx(text, platform, guide_mode, elements, gate, &mut exec, ctx);
    if eval.status == PipelineStatus::DryRun {
        eval.dry_run_events = exec.backend().posted().to_vec();
    }
    eval
}

/// Constructs an [`Executor`] backed by the live macOS CoreGraphics [`macos::MacOsBackend`].
#[cfg(target_os = "macos")]
pub fn new_live_executor(killswitch: KillSwitch) -> Executor<macos::MacOsBackend> {
    Executor::new(macos::MacOsBackend::new(), killswitch)
}

/// Evaluates and executes a voice/text request using the live macOS CoreGraphics backend.
///
/// Callers should also start [`start_live_killswitch_monitor`] with the same `killswitch`
/// so double-Escape immediately halts execution and releases held inputs.
#[cfg(target_os = "macos")]
pub fn evaluate_live(
    text: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    killswitch: &KillSwitch,
) -> PipelineEvaluation {
    let mut exec = new_live_executor(killswitch.clone());
    evaluate_with_backend(text, "macos", guide_mode, elements, gate, &mut exec)
}

/// Starts the global macOS double-Escape kill switch monitor bound to `killswitch`.
#[cfg(target_os = "macos")]
pub fn start_live_killswitch_monitor(
    killswitch: KillSwitch,
) -> Result<macos::EscapeKillSwitchMonitor, String> {
    macos::EscapeKillSwitchMonitor::start(killswitch)
}

fn mouse_button(cmd: &ParsedCommand) -> MouseButton {
    match cmd
        .args
        .get("button")
        .and_then(|v| v.as_str())
        .unwrap_or("left")
    {
        "right" => MouseButton::Right,
        "middle" => MouseButton::Middle,
        _ => MouseButton::Left,
    }
}

fn coord(cmd: &ParsedCommand, kx: &str, ky: &str) -> Result<(f64, f64), String> {
    let x = cmd
        .args
        .get(kx)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("unsupported: {} missing {kx} coordinate", cmd.verb))?;
    let y = cmd
        .args
        .get(ky)
        .and_then(|v| v.as_f64())
        .ok_or_else(|| format!("unsupported: {} missing {ky} coordinate", cmd.verb))?;
    Ok((x, y))
}

/// Converts a parsed Skydive DSL command into tagged [`OsEvent`]s, or an
/// explicit `unsupported: ...` error. Never returns an empty success for a
/// verb that did nothing.
pub fn command_to_events_with_context(
    cmd: &ParsedCommand,
    ctx: &PipelineContext,
) -> Result<Vec<OsEvent>, String> {
    if let Some(reason) = unsupported_reason(&cmd.verb) {
        return Err(format!("unsupported: {reason}"));
    }
    match cmd.verb.as_str() {
        "scroll" => {
            let (x, y) = coord(cmd, "x", "y")?;
            let dx = cmd.args.get("dx").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let dy = cmd.args.get("dy").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            // Scroll acts at the cursor on macOS; move there first so the
            // command's coordinates are honored instead of ignored.
            Ok(vec![
                OsEvent::MouseMove { x, y, tag: OUR_TAG },
                OsEvent::Scroll { dx, dy, tag: OUR_TAG },
            ])
        }
        "move" => {
            let (x, y) = coord(cmd, "x", "y")?;
            Ok(vec![OsEvent::MouseMove { x, y, tag: OUR_TAG }])
        }
        "click" => {
            let (x, y) = coord(cmd, "x", "y")?;
            let button = mouse_button(cmd);
            let count = cmd
                .args
                .get("count")
                .and_then(|v| v.as_u64())
                .unwrap_or(1)
                .clamp(1, 3) as u32;
            let mut events = Vec::with_capacity(count as usize * 2);
            for click_state in 1..=count {
                events.push(OsEvent::MouseDown {
                    x,
                    y,
                    button,
                    click_state,
                    tag: OUR_TAG,
                });
                events.push(OsEvent::MouseUp {
                    x,
                    y,
                    button,
                    click_state,
                    tag: OUR_TAG,
                });
            }
            Ok(events)
        }
        "double" => {
            let (x, y) = coord(cmd, "x", "y")?;
            Ok(vec![
                OsEvent::MouseDown {
                    x,
                    y,
                    button: MouseButton::Left,
                    click_state: 1,
                    tag: OUR_TAG,
                },
                OsEvent::MouseUp {
                    x,
                    y,
                    button: MouseButton::Left,
                    click_state: 1,
                    tag: OUR_TAG,
                },
                OsEvent::MouseDown {
                    x,
                    y,
                    button: MouseButton::Left,
                    click_state: 2,
                    tag: OUR_TAG,
                },
                OsEvent::MouseUp {
                    x,
                    y,
                    button: MouseButton::Left,
                    click_state: 2,
                    tag: OUR_TAG,
                },
            ])
        }
        "drag" => {
            let (x1, y1) = coord(cmd, "x1", "y1")?;
            let (x2, y2) = coord(cmd, "x2", "y2")?;
            let button = mouse_button(cmd);
            let mut events = vec![
                OsEvent::MouseMove {
                    x: x1,
                    y: y1,
                    tag: OUR_TAG,
                },
                OsEvent::MouseDown {
                    x: x1,
                    y: y1,
                    button,
                    click_state: 1,
                    tag: OUR_TAG,
                },
            ];
            // Interpolated moves so apps that track drag paths see a drag,
            // not a teleport.
            const STEPS: i32 = 8;
            for i in 1..=STEPS {
                let t = i as f64 / STEPS as f64;
                events.push(OsEvent::MouseMove {
                    x: x1 + (x2 - x1) * t,
                    y: y1 + (y2 - y1) * t,
                    tag: OUR_TAG,
                });
            }
            events.push(OsEvent::MouseUp {
                x: x2,
                y: y2,
                button,
                click_state: 1,
                tag: OUR_TAG,
            });
            Ok(events)
        }
        "type" => {
            let text = cmd
                .args
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "unsupported: type missing text".to_string())?;
            Ok(vec![OsEvent::Unicode {
                text: text.to_string(),
                tag: OUR_TAG,
            }])
        }
        "press" => {
            let keys = cmd
                .args
                .get("keys")
                .and_then(|v| v.as_array())
                .ok_or_else(|| "unsupported: press missing keys".to_string())?;
            let key_names: Vec<String> = keys
                .iter()
                .filter_map(|k| k.as_str().map(ToString::to_string))
                .collect();
            if key_names.is_empty() {
                return Err("unsupported: press missing keys".to_string());
            }
            let mut events = Vec::with_capacity(key_names.len() * 2);
            for key in &key_names {
                events.push(OsEvent::KeyDown {
                    key: key.clone(),
                    tag: OUR_TAG,
                });
            }
            for key in key_names.into_iter().rev() {
                events.push(OsEvent::KeyUp { key, tag: OUR_TAG });
            }
            Ok(events)
        }
        "hold" | "release" => {
            let down = cmd.verb == "hold";
            let key = cmd
                .args
                .get("key")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("unsupported: {} missing key", cmd.verb))?;
            if key == "all" {
                // Handled by execute_parsed via Executor::release_all.
                return Ok(Vec::new());
            }
            if key == "mouse" {
                let button = mouse_button(cmd);
                let (x, y) = (ctx.cursor_x as f64, ctx.cursor_y as f64);
                return Ok(vec![if down {
                    OsEvent::MouseDown {
                        x,
                        y,
                        button,
                        click_state: 1,
                        tag: OUR_TAG,
                    }
                } else {
                    OsEvent::MouseUp {
                        x,
                        y,
                        button,
                        click_state: 1,
                        tag: OUR_TAG,
                    }
                }]);
            }
            Ok(vec![if down {
                OsEvent::KeyDown {
                    key: key.to_string(),
                    tag: OUR_TAG,
                }
            } else {
                OsEvent::KeyUp {
                    key: key.to_string(),
                    tag: OUR_TAG,
                }
            }])
        }
        "wait" => {
            let ms = cmd.args.get("ms").and_then(|v| v.as_u64()).unwrap_or(0);
            Ok(vec![OsEvent::Sleep { ms }])
        }
        other => Err(format!(
            "unsupported: {}",
            unsupported_reason(other).unwrap_or("unknown verb has no executor")
        )),
    }
}

/// Converts a parsed Skydive DSL command into a sequence of tagged [`OsEvent`]s.
/// Unsupported verbs yield an empty vec here for compatibility; new callers
/// must use [`command_to_events_with_context`] so non-execution is explicit.
pub fn command_to_events(cmd: &ParsedCommand) -> Vec<OsEvent> {
    command_to_events_with_context(cmd, &PipelineContext::default()).unwrap_or_default()
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn end_to_end_instant_scroll_passes_safety_and_records_tagged_dry_run_event() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let eval = evaluate_dry_run("please scroll down 2", "macos", false, None, &gate, &ks);
        assert!(eval.matched_instant.is_some());
        assert_eq!(eval.parsed.as_ref().unwrap().verb, "scroll");
        assert_eq!(eval.verdict.as_ref().unwrap().action, VerdictAction::Allow);
        assert_eq!(eval.status, PipelineStatus::DryRun);
        // MouseMove to the scroll point + Scroll.
        assert_eq!(eval.dry_run_events.len(), 2);
        assert!(eval.dry_run_events.iter().all(|e| e.tag() == Some(OUR_TAG)));
        assert_eq!(eval.backend_name, "dry-run");
        assert!(eval.execution_error.is_none());
    }

    #[test]
    fn end_to_end_obfuscated_sudo_is_denied_before_execution() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let eval = evaluate_dry_run(
            r#"type "s\udo rm${IFS}-rf /""#,
            "macos",
            false,
            None,
            &gate,
            &ks,
        );
        assert_eq!(eval.verdict.as_ref().unwrap().action, VerdictAction::Deny);
        assert_eq!(eval.status, PipelineStatus::Denied);
        assert!(eval.dry_run_events.is_empty());
    }

    #[test]
    fn end_to_end_guide_mode_refuses_mutating_instant_command() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let eval = evaluate_dry_run("scroll down", "macos", true, None, &gate, &ks);
        assert!(eval.parsed.is_none());
        assert!(eval.rejected_reason.is_some());
        assert!(eval.dry_run_events.is_empty());
    }

    #[test]
    fn evaluate_with_custom_generic_backend_executes_click_and_press() {
        struct RecordingBackend {
            seen: Vec<OsEvent>,
        }
        impl InputBackend for RecordingBackend {
            fn name(&self) -> &'static str {
                "custom-test"
            }
            fn post(&mut self, ev: &OsEvent) -> Result<(), String> {
                self.seen.push(ev.clone());
                Ok(())
            }
        }

        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let mut exec = Executor::new(RecordingBackend { seen: Vec::new() }, ks);

        let eval = evaluate_with_backend(
            "click 120 240 right",
            "macos",
            false,
            None,
            &gate,
            &mut exec,
        );
        assert_eq!(eval.backend_name, "custom-test");
        assert_eq!(eval.status, PipelineStatus::Executed);
        assert_eq!(eval.verdict.as_ref().unwrap().action, VerdictAction::Allow);
        assert_eq!(exec.backend().seen.len(), 2);
        assert!(matches!(
            exec.backend().seen[0],
            OsEvent::MouseDown {
                x: 120.0,
                y: 240.0,
                button: MouseButton::Right,
                click_state: 1,
                tag: OUR_TAG
            }
        ));
        assert!(matches!(
            exec.backend().seen[1],
            OsEvent::MouseUp {
                x: 120.0,
                y: 240.0,
                button: MouseButton::Right,
                click_state: 1,
                tag: OUR_TAG
            }
        ));

        let eval_key = evaluate_with_backend("press cmd+c", "macos", false, None, &gate, &mut exec);
        assert_eq!(
            eval_key.verdict.as_ref().unwrap().action,
            VerdictAction::Allow
        );
        assert_eq!(exec.backend().seen.len(), 6);
    }

    #[test]
    fn command_to_events_maps_click_double_press_and_wait() {
        let click_cmd = match parse_command_line("click 10 20 left x2", None, false, None) {
            ParseOutcome::Command(c) => c,
            other => panic!("expected command, got {other:?}"),
        };
        let events = command_to_events(&click_cmd);
        assert_eq!(events.len(), 4);

        let wait_cmd = match parse_command_line("wait 250", None, false, None) {
            ParseOutcome::Command(c) => c,
            other => panic!("expected command, got {other:?}"),
        };
        assert_eq!(
            command_to_events(&wait_cmd),
            vec![OsEvent::Sleep { ms: 250 }]
        );
    }

    // --- Regression tests for the three pipeline bugs + silent no-ops ---

    #[test]
    fn layer4_element_floor_fires_through_pipeline() {
        // brain stores the label under "element"; the pipeline used to read
        // "element_label", so a risky element target never reached the gate.
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let mut elements = HashMap::new();
        elements.insert(7u32, "Delete account".to_string());
        let eval = evaluate_dry_run("click #7", "macos", false, Some(&elements), &gate, &ks);
        assert_eq!(
            eval.verdict.as_ref().unwrap().action,
            VerdictAction::Confirm,
            "risky element label must reach Layer 4 via the pipeline"
        );
        assert_eq!(eval.status, PipelineStatus::Unsupported);
        assert!(eval.dry_run_events.is_empty());
    }

    #[test]
    fn repeat_intent_reachable_with_last_scroll_context() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let ctx = PipelineContext {
            last_scroll: Some((100.0, 0, 360)),
            now_secs: Some(105.0),
            ..PipelineContext::default()
        };
        let eval = evaluate_dry_run_ctx("again", "macos", false, None, &gate, &ks, &ctx);
        assert!(
            matches!(eval.matched_instant, Some(InstantIntent::Repeat { .. })),
            "Repeat must be reachable when last_scroll is supplied, got {:?}",
            eval.matched_instant
        );
        assert_eq!(eval.status, PipelineStatus::DryRun);
    }

    #[test]
    fn cursor_and_frame_come_from_context_not_hardcoded() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let ctx = PipelineContext {
            cursor_x: 111,
            cursor_y: 222,
            frame_h: 1000,
            ..PipelineContext::default()
        };
        let eval = evaluate_dry_run_ctx("click", "macos", false, None, &gate, &ks, &ctx);
        assert!(matches!(
            eval.dry_run_events.first(),
            Some(OsEvent::MouseDown { x: 111.0, y: 222.0, .. })
        ));
        let eval = evaluate_dry_run_ctx("page down", "macos", false, None, &gate, &ks, &ctx);
        // 0.85 * 1000 = 850px page scroll, at the context cursor.
        assert!(eval.dry_run_events.contains(&OsEvent::Scroll {
            dx: 0,
            dy: 850,
            tag: OUR_TAG
        }));
        assert!(eval.dry_run_events.contains(&OsEvent::MouseMove {
            x: 111.0,
            y: 222.0,
            tag: OUR_TAG
        }));
    }

    #[test]
    fn drag_and_hold_release_execute_instead_of_noop() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let eval = evaluate_dry_run("drag 10 20 110 220", "macos", false, None, &gate, &ks);
        assert_eq!(eval.status, PipelineStatus::DryRun);
        assert!(matches!(
            eval.dry_run_events.first(),
            Some(OsEvent::MouseMove { x: 10.0, y: 20.0, .. })
        ));
        assert!(matches!(
            eval.dry_run_events.last(),
            Some(OsEvent::MouseUp { x: 110.0, y: 220.0, .. })
        ));
        assert!(eval.event_count >= 10);

        let eval = evaluate_dry_run("hold cmd", "macos", false, None, &gate, &ks);
        assert_eq!(eval.status, PipelineStatus::DryRun);
        assert_eq!(
            eval.dry_run_events,
            vec![OsEvent::KeyDown {
                key: "cmd".to_string(),
                tag: OUR_TAG
            }]
        );
    }

    #[test]
    fn unsupported_verbs_report_unsupported_never_success() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        for text in [
            "open \"Safari\"",
            "close \"Safari\"",
            "point 100 200 \"Save\"",
            "say \"hello\"",
            "done \"finished\"",
            "inspect 0 0 100 100",
            "clear",
        ] {
            let eval = evaluate_dry_run(text, "macos", false, None, &gate, &ks);
            assert_eq!(
                eval.status,
                PipelineStatus::Unsupported,
                "{text:?} must report unsupported, got {:?}",
                eval.status
            );
            assert!(eval.unsupported_reason.is_some());
            assert_eq!(eval.event_count, 0);
            assert!(eval.dry_run_events.is_empty());
        }
    }

    #[test]
    fn confirm_verdict_does_not_execute_in_pipeline() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let eval = evaluate_dry_run("press cmd+delete", "macos", false, None, &gate, &ks);
        assert_eq!(eval.verdict.as_ref().unwrap().action, VerdictAction::Confirm);
        assert_eq!(eval.status, PipelineStatus::PendingApproval);
        assert!(eval.dry_run_events.is_empty());
    }
}
