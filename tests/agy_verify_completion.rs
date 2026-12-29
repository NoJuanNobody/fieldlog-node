// File-level verification before reporting AGY task completion (issue #5 rule).
// Never claim completion without verified state.

use std::process::Command;

/// On completion, run git status --porcelain in task cwd; report files_changed.
#[test]
fn completion_reports_files_changed() {
    // TODO: mocked AGY creates a file in cwd then exits 0.
    // Assert completion payload includes files_changed >= 1 and the path.
    unimplemented!(
        "completion_reports_files_changed: awaiting verify-on-complete hook"
    );
}

/// AGY exits 0 but touches nothing → NO_FILE_CHANGES warning, not silent success.
#[test]
fn zero_file_changes_emits_warning() {
    // TODO: mocked AGY exits 0 with empty diff.
    // Assert payload contains warning "NO_FILE_CHANGES" and does not say completed.
    unimplemented!(
        "zero_file_changes_emits_warning: awaiting verify-on-complete hook"
    );
}

/// git status check itself failing (not a git repo) → soft warning, not hard error.
#[test]
fn vcs_check_failure_is_soft_warning() {
    // TODO: point cwd at a non-git directory.
    // Assert completion still reported with warning "vcs_check_unavailable".
    unimplemented!(
        "vcs_check_failure_is_soft_warning: awaiting verify-on-complete hook"
    );
}

/// A/B arm split: task_id hash determines arm deterministically, 50/50.
#[test]
fn ab_arm_deterministic_by_task_id_hash() {
    // TODO: implement hash(task_id) % 2 == arm. Run 1000 synthetic ids,
    // assert split is within 45-55%.
    unimplemented!(
        "ab_arm_deterministic_by_task_id_hash: awaiting feature flag module"
    );
}
