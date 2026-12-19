#!/usr/bin/env bash
set -euo pipefail

# Enforce that all subprocesses go through ProcessSupervisor (src/proc_supervisor.rs).
# Fails with exit code 1 if `Command::new` appears in `src/` outside
# `src/proc_supervisor.rs` and `src/shell.rs`.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if command -v rg >/dev/null 2>&1; then
    MATCHES="$(rg -n 'Command::new' src/ --glob '!proc_supervisor.rs' --glob '!shell.rs' --glob '!src/proc_supervisor.rs' --glob '!src/shell.rs' || true)"
else
    MATCHES="$(grep -rn 'Command::new' src/ --exclude='proc_supervisor.rs' --exclude='shell.rs' || true)"
fi

if [[ -n "$MATCHES" ]]; then
    echo "ERROR: Raw Command::new usage found outside src/proc_supervisor.rs and src/shell.rs:" >&2
    echo "$MATCHES" >&2
    exit 1
fi

echo "OK: No raw Command::new calls found outside allowed files."
exit 0
