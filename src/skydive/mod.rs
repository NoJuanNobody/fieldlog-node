//! Open-Skydive voice-and-screen control, 4-layer safety gate, tagged OS input,
//! live macOS CoreGraphics backend, and streaming line-command brain adapted for FieldLog.

#![allow(dead_code)]

pub mod brain;
pub mod input;
pub mod macos;
pub mod safety;
pub mod voice_fastpath;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use brain::{parse_command_line, ParseOutcome, ParsedCommand};
use input::{DryRunBackend, Executor, InputBackend, KillSwitch, MouseButton, OsEvent, OUR_TAG};
use safety::{ProposedAction, SafetyGate, Verdict, VerdictAction};
use voice_fastpath::{intent_to_command_line, match_instant, InstantIntent};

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
}

/// Evaluates and executes a voice/text request through any [`InputBackend`]:
/// 1. `InstantGrammar` (zero-latency deterministic bypass)
/// 2. `LineParser` (lenient DSL validation + Guide-mode guard)
/// 3. 4-Layer `SafetyGate` (obfuscation-aware deny, confirm rules, risk floor)
/// 4. `Executor<B>` (checks `KillSwitch`, posts tagged OS events, releases held inputs on stop/error)
pub fn evaluate_with_backend<B: InputBackend>(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    executor: &mut Executor<B>,
) -> PipelineEvaluation {
    let backend_name = executor.backend().name().to_string();
    let matched_instant = match_instant(text, None, None, platform);
    let candidate_line = matched_instant
        .as_ref()
        .map(|intent| intent_to_command_line(intent, 640, 360, 720))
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
                target_element: cmd
                    .args
                    .get("element_label")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string),
                context: text.to_string(),
            };
            let verdict = gate.assess(&proposed, None);
            let mut planned_events = Vec::new();
            let mut execution_error = None;
            if verdict.action == VerdictAction::Allow && !executor.killswitch().is_stopped() {
                let events = command_to_events(&cmd);
                if !events.is_empty() {
                    match executor.execute(&events) {
                        Ok(posted_count) => {
                            planned_events = events.into_iter().take(posted_count).collect();
                        }
                        Err(err) => {
                            execution_error = Some(err);
                        }
                    }
                }
            }
            PipelineEvaluation {
                input_text: text.to_string(),
                matched_instant,
                command_line: Some(candidate_line),
                parsed: Some(cmd),
                rejected_reason: None,
                verdict: Some(verdict),
                dry_run_events: planned_events,
                backend_name,
                execution_error,
            }
        }
        ParseOutcome::Rejected { reason, .. } => PipelineEvaluation {
            input_text: text.to_string(),
            matched_instant,
            command_line: Some(candidate_line),
            parsed: None,
            rejected_reason: Some(reason),
            verdict: None,
            dry_run_events: Vec::new(),
            backend_name,
            execution_error: None,
        },
        ParseOutcome::Prose(_) => PipelineEvaluation {
            input_text: text.to_string(),
            matched_instant,
            command_line: None,
            parsed: None,
            rejected_reason: None,
            verdict: None,
            dry_run_events: Vec::new(),
            backend_name,
            execution_error: None,
        },
    }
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
    let mut exec = Executor::new(DryRunBackend::new(), killswitch.clone());
    let mut eval = evaluate_with_backend(text, platform, guide_mode, elements, gate, &mut exec);
    eval.dry_run_events = exec.backend().posted().to_vec();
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

/// Converts a parsed Skydive DSL command into a sequence of tagged [`OsEvent`]s.
pub fn command_to_events(cmd: &ParsedCommand) -> Vec<OsEvent> {
    match cmd.verb.as_str() {
        "scroll" => {
            let dx = cmd.args.get("dx").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let dy = cmd.args.get("dy").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            vec![OsEvent::Scroll {
                dx,
                dy,
                tag: OUR_TAG,
            }]
        }
        "move" => {
            let Some(x) = cmd.args.get("x").and_then(|v| v.as_f64()) else {
                return Vec::new();
            };
            let Some(y) = cmd.args.get("y").and_then(|v| v.as_f64()) else {
                return Vec::new();
            };
            vec![OsEvent::MouseMove { x, y, tag: OUR_TAG }]
        }
        "click" => {
            let Some(x) = cmd.args.get("x").and_then(|v| v.as_f64()) else {
                return Vec::new();
            };
            let Some(y) = cmd.args.get("y").and_then(|v| v.as_f64()) else {
                return Vec::new();
            };
            let button = match cmd
                .args
                .get("button")
                .and_then(|v| v.as_str())
                .unwrap_or("left")
            {
                "right" => MouseButton::Right,
                "middle" => MouseButton::Middle,
                _ => MouseButton::Left,
            };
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
            events
        }
        "double" => {
            let Some(x) = cmd.args.get("x").and_then(|v| v.as_f64()) else {
                return Vec::new();
            };
            let Some(y) = cmd.args.get("y").and_then(|v| v.as_f64()) else {
                return Vec::new();
            };
            vec![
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
            ]
        }
        "type" => {
            let Some(text) = cmd.args.get("text").and_then(|v| v.as_str()) else {
                return Vec::new();
            };
            vec![OsEvent::Unicode {
                text: text.to_string(),
                tag: OUR_TAG,
            }]
        }
        "press" => {
            let Some(keys) = cmd.args.get("keys").and_then(|v| v.as_array()) else {
                return Vec::new();
            };
            let key_names: Vec<String> = keys
                .iter()
                .filter_map(|k| k.as_str().map(ToString::to_string))
                .collect();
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
            events
        }
        "wait" => {
            let ms = cmd.args.get("ms").and_then(|v| v.as_u64()).unwrap_or(0);
            vec![OsEvent::Sleep { ms }]
        }
        _ => Vec::new(),
    }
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
        assert_eq!(eval.dry_run_events.len(), 1);
        assert_eq!(eval.dry_run_events[0].tag(), Some(OUR_TAG));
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
}
