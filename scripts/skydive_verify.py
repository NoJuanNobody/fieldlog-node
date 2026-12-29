#!/usr/bin/env python3
"""SkyDive DSL Verification Loop.

Systematically tests every CORE_VERB through the fieldlog-node --skydive dry-run
pipeline with multiple input shapes (label-based, coordinate-based, element-ID,
malformed) and records pass/fail with rejection reasons. Re-run after fixes to
diff against the baseline JSON report.

Usage:
    python3 scripts/skydive_verify.py [--binary PATH] [--report PATH]
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CORE_VERBS = [
    "move", "click", "double", "drag", "scroll", "type", "press", "hold",
    "release", "wait", "inspect", "open", "close", "copy", "say", "done",
    "point", "focus", "circle", "arrow", "highlight", "clear",
]

# Each entry: (verb, list of (variant_name, command_string))
TEST_MATRIX = [
    ("move", [
        ("coords", "move 100 200"),
        ("norm1000", "move 500 500"),
        ("label", 'move "First Name"'),
        ("malformed", "move"),
    ]),
    ("click", [
        ("coords", "click 100 200"),
        ("label", 'click "First Name"'),
        ("element_id", "click #12"),
        ("malformed", "click"),
    ]),
    ("double", [
        ("coords", "double 100 200"),
        ("label", 'double "Submit"'),
        ("element_id", "double #3"),
        ("malformed", "double"),
    ]),
    ("drag", [
        ("coords", "drag 100 200 300 400"),
        ("label", 'drag "First Name" "Employer"'),
        ("malformed_short", "drag 100 200"),
        ("malformed", "drag"),
    ]),
    ("scroll", [
        ("coords_delta", "scroll 500 500 0 300"),
        ("direction", "scroll down 300"),
        ("label", 'scroll "Notes Block 1" down'),
        ("malformed", "scroll"),
    ]),
    ("type", [
        ("bare", 'type "Alejandro"'),
        ("element", 'type #5 "Alejandro"'),
        ("label", 'type "First Name" "Alejandro"'),
        ("malformed", "type"),
    ]),
    ("press", [
        ("key", "press enter"),
        ("keys", "press cmd+c"),
        ("element", "press #5 enter"),
        ("malformed", "press"),
    ]),
    ("hold", [
        ("key", "hold shift"),
        ("element", "hold #5"),
        ("malformed", "hold"),
    ]),
    ("release", [
        ("key", "release shift"),
        ("bare", "release"),
        ("malformed", "release extra"),
    ]),
    ("wait", [
        ("seconds", "wait 2"),
        ("ms", "wait 500ms"),
        ("malformed", "wait"),
    ]),
    ("inspect", [
        ("region", "inspect 0 0 800 600"),
        ("label", 'inspect "First Name"'),
        ("malformed", "inspect"),
    ]),
    ("open", [
        ("path", "open web/skydive-stress-form.html"),
        ("url", "open https://example.com"),
        ("malformed", "open"),
    ]),
    ("close", [
        ("bare", "close"),
        ("target", "close window"),
        ("malformed", "close extra args here"),
    ]),
    ("copy", [
        ("bare", "copy"),
        ("element", "copy #5"),
        ("malformed", "copy extra"),
    ]),
    ("say", [
        ("text", 'say "SkyDive test complete"'),
        ("malformed", "say"),
    ]),
    ("done", [
        ("bare", "done"),
        ("malformed", "done extra"),
    ]),
    ("point", [
        ("coords", "point 100 200"),
        ("label", 'point "Employer"'),
        ("element_id", "point #7"),
        ("malformed", "point"),
    ]),
    ("focus", [
        ("element_id", "focus #5"),
        ("label", 'focus "Current Employer"'),
        ("malformed", "focus"),
    ]),
    ("circle", [
        ("coords_r", "circle 100 200 50"),
        ("label", 'circle "Employer"'),
        ("malformed", "circle"),
    ]),
    ("arrow", [
        ("coords", "arrow 100 200 300 400"),
        ("label", 'arrow "First Name" "Employer"'),
        ("malformed", "arrow"),
    ]),
    ("highlight", [
        ("coords_wh", "highlight 100 200 300 100"),
        ("label", 'highlight "Job Title"'),
        ("malformed", "highlight"),
    ]),
    ("clear", [
        ("bare", "clear"),
        ("target", "clear overlays"),
        ("malformed", "clear extra"),
    ]),
]


def run_dry_run(binary: Path, cmd: str) -> dict:
    """Run one SkyDive command in dry-run mode and return parsed JSON."""
    try:
        result = subprocess.run(
            [str(binary), "--skydive", cmd, "--dry-run"],
            capture_output=True, text=True, timeout=30,
            cwd=binary.parent,
        )
        stdout = result.stdout.strip()
        # Find the JSON object in stdout (may be preceded by other output)
        start = stdout.find("{")
        if start == -1:
            return {"error": "no JSON in output", "raw": stdout[:500]}
        return json.loads(stdout[start:])
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except json.JSONDecodeError as e:
        return {"error": f"json decode: {e}", "raw": stdout[:500]}
    except Exception as e:
        return {"error": str(e)}


def evaluate(verb: str, variant: str, cmd: str, result: dict) -> dict:
    """Classify a single test result."""
    if "error" in result:
        return {"status": "ERROR", "detail": result["error"]}
    rejected = result.get("rejected_reason")
    verdict = result.get("verdict") or {}
    action = verdict.get("action", "unknown") if isinstance(verdict, dict) else "unknown"
    events = result.get("dry_run_events", []) or []
    if rejected:
        return {"status": "REJECTED", "reason": rejected, "action": action}
    if action == "allow":
        return {"status": "PASS", "events": len(events), "action": action}
    return {"status": "UNEXPECTED", "action": action, "events": len(events)}


def main():
    parser = argparse.ArgumentParser(description="SkyDive DSL verification loop")
    parser.add_argument("--binary", default="target/debug/fieldlog-node",
                        help="Path to fieldlog-node binary")
    parser.add_argument("--report", default="scripts/skydive_verify_report.json",
                        help="Output JSON report path")
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    if not binary.exists():
        print(f"Binary not found: {binary}", file=sys.stderr)
        print("Build first: cargo build", file=sys.stderr)
        sys.exit(1)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "binary": str(binary),
        "verbs_tested": CORE_VERBS,
        "results": {},
        "summary": {"PASS": 0, "REJECTED": 0, "ERROR": 0, "UNEXPECTED": 0},
    }

    total = sum(len(v) for _, v in TEST_MATRIX)
    done = 0
    for verb, variants in TEST_MATRIX:
        report["results"][verb] = {}
        for variant_name, cmd in variants:
            done += 1
            print(f"[{done}/{total}] {verb:10s} {variant_name:16s} {cmd[:50]}", flush=True)
            raw = run_dry_run(binary, cmd)
            outcome = evaluate(verb, variant_name, cmd, raw)
            report["results"][verb][variant_name] = {
                "command": cmd,
                "outcome": outcome,
            }
            report["summary"][outcome["status"]] = (
                report["summary"].get(outcome["status"], 0) + 1
            )

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))

    print("\n=== SUMMARY ===")
    for k, v in report["summary"].items():
        print(f"  {k}: {v}")
    print(f"\nReport written to {report_path}")

    # Print rejected cases for quick triage
    print("\n=== REJECTED / ERROR CASES ===")
    for verb, variants in report["results"].items():
        for vname, data in variants.items():
            o = data["outcome"]
            if o["status"] in ("REJECTED", "ERROR", "UNEXPECTED"):
                print(f"  {verb:10s} {vname:16s} -> {o['status']}: {o.get('reason', o.get('detail', ''))}")


if __name__ == "__main__":
    main()