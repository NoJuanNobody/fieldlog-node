#!/usr/bin/env python3
"""Compile FieldLog JSONL logs, manifests, memory, and notes into a structured
Markdown corpus ready for Graphify GraphRAG extraction and Context Palace sync.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CORPUS_DIR = DATA_DIR / "graphrag_corpus"

SESSION_GAP_SECONDS = 20 * 60  # 20-minute gap starts a new session doc

# Defensive secret redaction so API keys/tokens never enter compiled Markdown
SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.]{20,}\b", re.IGNORECASE),
]


def redact(text: str) -> str:
    out = text or ""
    for pat in SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out


def parse_ts(ts_str: str | None) -> datetime:
    if not ts_str:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    s = ts_str.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def group_into_sessions(
    items: list[dict[str, Any]], ts_key: str = "timestamp", max_items_per_doc: int = 80
) -> list[list[dict[str, Any]]]:
    if not items:
        return []
    ordered = sorted(items, key=lambda x: parse_ts(x.get(ts_key)))
    sessions: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    last_dt: datetime | None = None
    for item in ordered:
        dt = parse_ts(item.get(ts_key))
        if cur and (
            (last_dt is not None and (dt - last_dt).total_seconds() > SESSION_GAP_SECONDS)
            or len(cur) >= max_items_per_doc
        ):
            sessions.append(cur)
            cur = []
        cur.append(item)
        last_dt = dt
    if cur:
        sessions.append(cur)
    return sessions


def compile_transcripts(out_dir: Path) -> int:
    rows = load_jsonl(DATA_DIR / "transcripts.jsonl")
    sessions = group_into_sessions(rows, ts_key="timestamp", max_items_per_doc=75)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, sess in enumerate(sessions, start=1):
        start_ts = sess[0].get("timestamp", "")
        end_ts = sess[-1].get("timestamp", "")
        dt = parse_ts(start_ts)
        fname = f"transcript_{idx:02d}_{dt.strftime('%Y%m%d_%H%M')}.md"
        lines = [
            "---",
            f"captured_at: {start_ts}",
            f"ended_at: {end_ts}",
            "source_type: fieldlog_voice_transcript",
            f"turn_count: {len(sess)}",
            "---",
            "",
            f"# FieldLog Voice Session {idx:02d} ({dt.strftime('%Y-%m-%d %H:%M UTC')})",
            "",
        ]
        for turn in sess:
            t_str = parse_ts(turn.get("timestamp")).strftime("%H:%M:%S")
            user = redact(str(turn.get("user", "")).strip())
            asst = redact(str(turn.get("assistant", "")).strip())
            if not user and not asst:
                continue
            lines.append(f"### [{t_str}]")
            if user:
                lines.append(f"- **User:** {user}")
            if asst:
                lines.append(f"- **FieldLog:** {asst}")
            lines.append("")
        (out_dir / fname).write_text("\n".join(lines), encoding="utf-8")
    return len(sessions)


def compile_agent_runs(out_dir: Path) -> int:
    rows = load_jsonl(DATA_DIR / "agent_runs.jsonl")
    sessions = group_into_sessions(rows, ts_key="timestamp", max_items_per_doc=65)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, sess in enumerate(sessions, start=1):
        start_ts = sess[0].get("timestamp", "")
        end_ts = sess[-1].get("timestamp", "")
        dt = parse_ts(start_ts)
        fname = f"agent_runs_{idx:02d}_{dt.strftime('%Y%m%d_%H%M')}.md"
        lines = [
            "---",
            f"captured_at: {start_ts}",
            f"ended_at: {end_ts}",
            "source_type: fieldlog_agent_runs",
            f"run_count: {len(sess)}",
            "---",
            "",
            f"# FieldLog Agent Runs Session {idx:02d} ({dt.strftime('%Y-%m-%d %H:%M UTC')})",
            "",
        ]
        for run in sess:
            t_str = parse_ts(run.get("timestamp")).strftime("%H:%M:%S")
            run_id = run.get("run_id", "")
            model = run.get("model", "")
            prompt = redact(str(run.get("prompt", "")).strip())
            reply = redact(str(run.get("reply", "")).strip())
            tools = run.get("tools_used") or []
            lines.append(f"### [{t_str}] {run_id} ({model})")
            if prompt:
                lines.append(f"- **Prompt:** {prompt}")
            if tools:
                tool_summaries = []
                for t in tools[:8]:
                    t_name = t.get("tool", "unknown")
                    t_ok = "ok" if t.get("ok") else "err"
                    args = t.get("args") or {}
                    arg_str = ", ".join(
                        f"{k}={redact(str(v))[:80]}" for k, v in list(args.items())[:3]
                    )
                    tool_summaries.append(f"`{t_name}({arg_str})` [{t_ok}]")
                lines.append(f"- **Tools:** {'; '.join(tool_summaries)}")
            if reply:
                lines.append(f"- **Reply:** {reply}")
            lines.append("")
        (out_dir / fname).write_text("\n".join(lines), encoding="utf-8")
    return len(sessions)


def compile_manifests_and_memory(out_dir: Path) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Persistent agent memory
    mem_path = DATA_DIR / "agent_memory.json"
    mem_count = 0
    if mem_path.exists():
        mems = json.loads(mem_path.read_text(encoding="utf-8"))
        mem_count = len(mems)
        lines = [
            "---",
            "source_type: fieldlog_agent_memory",
            f"fact_count: {mem_count}",
            "---",
            "",
            "# FieldLog Persistent Memory Facts",
            "",
        ]
        for m in mems:
            tags = ", ".join(m.get("tags") or [])
            lines.append(f"## {m.get('key', 'fact')}")
            lines.append(f"- **Value:** {redact(str(m.get('value', '')))}")
            if tags:
                lines.append(f"- **Tags:** {tags}")
            lines.append(f"- **Updated:** {m.get('updated_at', '')}")
            lines.append("")
        (out_dir / "persistent_memory.md").write_text("\n".join(lines), encoding="utf-8")

    # 2. Video manifests (especially any with transcripts or summaries)
    manifests_dir = DATA_DIR / "manifests"
    manifest_files = sorted(manifests_dir.glob("*.json")) if manifests_dir.exists() else []
    lines = [
        "---",
        "source_type: fieldlog_video_manifests",
        f"entry_count: {len(manifest_files)}",
        "---",
        "",
        "# FieldLog Video Recording Manifests & Transcripts",
        "",
    ]
    transcribed_count = 0
    for mf in manifest_files:
        try:
            m = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        eid = m.get("entry_id", mf.stem)
        created = m.get("created_at", "")
        chunks = m.get("chunks") or []
        total_bytes = sum(c.get("bytes", 0) for c in chunks)
        transcript = (m.get("transcript") or "").strip()
        status = m.get("transcript_status") or ("transcribed" if transcript else "untranscribed")
        lines.append(f"## {eid}")
        lines.append(
            f"- **Created:** {created} | **Chunks:** {len(chunks)} | **Size:** {total_bytes // 1024} KB | **Status:** {status}"
        )
        if transcript:
            transcribed_count += 1
            lines.append(f"- **Transcript:** {redact(transcript)}")
        lines.append("")
    (out_dir / "video_manifests.md").write_text("\n".join(lines), encoding="utf-8")

    # 3. Notes
    notes_dir = DATA_DIR / "notes"
    if notes_dir.exists():
        notes_out = out_dir / "notes"
        notes_out.mkdir(parents=True, exist_ok=True)
        for nf in sorted(notes_dir.glob("*.md")):
            shutil.copy2(nf, notes_out / nf.name)

    return len(manifest_files), transcribed_count


def main() -> None:
    if CORPUS_DIR.exists():
        shutil.rmtree(CORPUS_DIR)
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    t_docs = compile_transcripts(CORPUS_DIR / "transcripts")
    r_docs = compile_agent_runs(CORPUS_DIR / "agent_runs")
    m_count, m_transcribed = compile_manifests_and_memory(CORPUS_DIR / "meta")

    all_md = list(CORPUS_DIR.rglob("*.md"))
    total_words = sum(len(p.read_text(encoding="utf-8", errors="ignore").split()) for p in all_md)
    print(
        json.dumps(
            {
                "corpus_dir": str(CORPUS_DIR),
                "transcript_session_docs": t_docs,
                "agent_run_session_docs": r_docs,
                "manifests_indexed": m_count,
                "manifests_with_transcript": m_transcribed,
                "total_md_files": len(all_md),
                "total_words": total_words,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
