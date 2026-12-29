// Behavioral tests for AGY stall watchdog (issue #27, plan in #42).
// Test-first: these stubs must fail to compile / fail assertions until
// the watchdog implementation lands on branch agy-watchdog-stall-detection.

use std::time::Duration;

/// Silent hang: AGY process alive, zero output for 30s+ → watchdog SIGTERMs
/// and marks task Failed, not Running.
#[test]
fn silent_hang_killed_and_marked_failed() {
    // TODO: spawn mocked AGY binary that never writes to stdout/stderr.
    // Start delegate_to_agy with stall_threshold = 30s.
    // Assert: after ~30s, process receives SIGTERM, BgTaskEntry status = Failed,
    // ProcessSupervisor emits ProcessEvent::Killed, audit JSONL has entry.
    unimplemented!(
        "silent_hang_killed_and_marked_failed: awaiting watchdog impl"
    );
}

/// Slow-but-alive: AGY emits output at 60s (within extended grace) → not killed.
#[test]
fn slow_but_alive_not_killed() {
    // TODO: mocked AGY writes a heartbeat line at t=60s.
    // stall_threshold = 90s. Assert task survives and status stays Running.
    unimplemented!(
        "slow_but_alive_not_killed: awaiting watchdog impl"
    );
}

/// Fast completion: output within 5s → clean exit, no watchdog intervention.
#[test]
fn fast_completion_clean_exit() {
    // TODO: mocked AGY exits 0 with output in 5s.
    // Assert: no SIGTERM, status Exited, files_changed reported.
    unimplemented!(
        "fast_completion_clean_exit: awaiting watchdog impl"
    );
}

/// False-positive guard: long legit task with periodic heartbeats survives
/// a threshold shorter than total runtime.
#[test]
fn heartbeat_keeps_long_task_alive() {
    // TODO: mocked AGY writes a line every 20s for 5 minutes.
    // stall_threshold = 90s. Assert: zero kills across the run.
    unimplemented!(
        "heartbeat_keeps_long_task_alive: awaiting watchdog impl"
    );
}

/// print-timeout override: per-call arg overrides the 120s default.
#[test]
fn print_timeout_override_respected() {
    // TODO: pass print_timeout=30 via delegate_to_agy args.
    // Assert: AGY CLI invoked with --print-timeout 30, not 0 or 120.
    unimplemented!(
        "print_timeout_override_respected: awaiting watchdog impl"
    );
}

/// Grace window math: threshold must be > 0 and <= some sane max (e.g. 600s).
#[test]
fn stall_threshold_bounds() {
    let min = Duration::from_secs(10);
    let max = Duration::from_secs(600);
    let default = Duration::from_secs(90);
    assert!(default >= min && default <= max);
}
