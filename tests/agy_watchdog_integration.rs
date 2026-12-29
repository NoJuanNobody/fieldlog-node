// Integration tests: full spawn → stall → SIGTERM → audit → UI event path.
// Uses a mocked AGY binary (scripts/mock_agy_silent.sh) checked into repo.

use std::process::Command;

/// End-to-end: spawn mocked silent AGY through ProcessSupervisor category Agy,
/// let the watchdog fire, then verify the audit JSONL line and the SSE event.
#[test]
fn spawn_stall_kill_audit_and_ui_event() {
    // TODO:
    // 1. Write mock binary to temp dir that sleeps forever with no output.
    // 2. Point AGY_BIN env at it, call delegate_to_agy handler.
    // 3. Advance watchdog ticker (or sleep past grace window in test clock).
    // 4. Assert process_audit.jsonl contains a Killed event for the task id.
    // 5. Assert /api/processes or SSE stream surfaces status=failed.
    unimplemented!(
        "spawn_stall_kill_audit_and_ui_event: awaiting watchdog + mock binary"
    );
}

/// Watchdog shard tick completes under 500ms with 100 tracked tasks (scale target).
#[test]
fn shard_tick_under_budget_at_100_tasks() {
    // TODO: seed bg_tasks with 100 synthetic entries, run one shard tick,
    // measure elapsed. Assert < 500ms on reference hardware.
    unimplemented!(
        "shard_tick_under_budget_at_100_tasks: awaiting sharded ticker impl"
    );
}

/// Audit JSONL rotation: 10MB segment rolls over without dropping events.
#[test]
fn audit_rotation_at_10mb() {
    // TODO: generate >10MB of audit events, assert new segment file created
    // and no events lost between segments.
    unimplemented!(
        "audit_rotation_at_10mb: awaiting audit writer rotation"
    );
}

/// Load burst: 100 AGY spawns in 1 second, all tracked, none dropped.
#[test]
fn burst_100_spawns_all_tracked() {
    // TODO: fire 100 delegate_to_agy calls concurrently (JoinSet),
    // assert bg_tasks len == 100 and all PIDs visible in supervisor.
    unimplemented!(
        "burst_100_spawns_all_tracked: awaiting concurrent spawn safety"
    );
}
