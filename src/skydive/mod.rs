//! Open-Skydive voice-and-screen control, 4-layer safety gate, tagged OS input,
//! and streaming line-command brain adapted for FieldLog.

#![allow(dead_code)]

pub mod brain;
pub mod input;
pub mod safety;
pub mod voice_fastpath;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use brain::{parse_command_line, ParseOutcome, ParsedCommand};
use input::{DryRunBackend, Executor, KillSwitch, OsEvent, OUR_TAG};
use safety::{ProposedAction, SafetyGate, Verdict, VerdictAction};
use voice_fastpath::{intent_to_command_line, match_instant, InstantIntent};

/// End-to-end dry-run evaluation result for a spoken or typed FieldLog command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineEvaluation {
    pub input_text: String,
    pub matched_instant: Option<InstantIntent>,
    pub command_line: Option<String>,
    pub parsed: Option<ParsedCommand>,
    pub rejected_reason: Option<String>,
    pub verdict: Option<Verdict>,
    pub dry_run_events: Vec<OsEvent>,
}

/// Evaluates a voice/text request through:
/// 1. `InstantGrammar` (zero-latency deterministic bypass)
/// 2. `LineParser` (lenient DSL validation + Guide-mode guard)
/// 3. 4-Layer `SafetyGate` (obfuscation-aware deny, confirm rules, risk floor)
/// 4. `Executor<DryRunBackend>` (plans tagged OS events without injecting input)
pub fn evaluate_dry_run(
    text: &str,
    platform: &str,
    guide_mode: bool,
    elements: Option<&HashMap<u32, String>>,
    gate: &SafetyGate,
    killswitch: &KillSwitch,
) -> PipelineEvaluation {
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
            let mut dry_run_events = Vec::new();
            if verdict.action == VerdictAction::Allow && !killswitch.is_stopped() {
                let mut exec = Executor::new(DryRunBackend::new(), killswitch.clone());
                if let Some(ev) = command_to_preview_event(&cmd) {
                    let _ = exec.execute_one(&ev);
                    dry_run_events = exec.backend().posted().to_vec();
                }
            }
            PipelineEvaluation {
                input_text: text.to_string(),
                matched_instant,
                command_line: Some(candidate_line),
                parsed: Some(cmd),
                rejected_reason: None,
                verdict: Some(verdict),
                dry_run_events,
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
        },
        ParseOutcome::Prose(_) => PipelineEvaluation {
            input_text: text.to_string(),
            matched_instant,
            command_line: None,
            parsed: None,
            rejected_reason: None,
            verdict: None,
            dry_run_events: Vec::new(),
        },
    }
}

fn command_to_preview_event(cmd: &ParsedCommand) -> Option<OsEvent> {
    match cmd.verb.as_str() {
        "scroll" => {
            let dx = cmd.args.get("dx").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            let dy = cmd.args.get("dy").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
            Some(OsEvent::Scroll {
                dx,
                dy,
                tag: OUR_TAG,
            })
        }
        "move" => {
            let x = cmd.args.get("x").and_then(|v| v.as_f64())?;
            let y = cmd.args.get("y").and_then(|v| v.as_f64())?;
            Some(OsEvent::MouseMove { x, y, tag: OUR_TAG })
        }
        "type" => {
            let text = cmd.args.get("text").and_then(|v| v.as_str())?.to_string();
            Some(OsEvent::Unicode { text, tag: OUR_TAG })
        }
        _ => None,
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
    }

    #[test]
    fn end_to_end_obfuscated_sudo_is_denied_before_execution() {
        let gate = SafetyGate::default();
        let ks = KillSwitch::default();
        let eval = evaluate_dry_run(r#"type "s\udo rm${IFS}-rf /""#, "macos", false, None, &gate, &ks);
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
}
