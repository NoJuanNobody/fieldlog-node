#!/usr/bin/env python3
"""Sync FieldLog voice transcripts, agent runs, video transcripts, and compiled
Graphify GraphRAG nodes/edges into Context Palace (~/.context_palace/context_lake.db).
Idempotent: safe to re-run after new FieldLog sessions or Graphify rebuilds.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, "/Users/alejandrolondono/dev/20_agent-skills-and-infra/context-palace")
from context_palace.lake import ContextLake
from context_palace.models import AgentSession

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
GRAPH_JSON = REPO_ROOT / "graphify-out" / "graph.json"
DEFAULT_DB = Path.home() / ".context_palace" / "context_lake.db"


def parse_ts(ts_str: str | None) -> float:
    if not ts_str:
        return datetime.now(timezone.utc).timestamp()
    s = str(ts_str).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return datetime.now(timezone.utc).timestamp()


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


def sync_turns(lake: ContextLake) -> dict[str, int]:
    now = datetime.now(timezone.utc).timestamp()
    counts: dict[str, int] = {}

    # 1. Voice transcripts
    t_rows = load_jsonl(DATA_DIR / "transcripts.jsonl")
    voice_turns: list[dict[str, Any]] = []
    tid = 1
    for r in t_rows:
        ts = parse_ts(r.get("timestamp"))
        u = str(r.get("user", "")).strip()
        a = str(r.get("assistant", "")).strip()
        if u and u != "(voice)":
            voice_turns.append({"turn_id": tid, "role": "user", "content": u, "timestamp": ts})
            tid += 1
        if a:
            voice_turns.append({"turn_id": tid, "role": "assistant", "content": a, "timestamp": ts})
            tid += 1
    lake.upsert_agent_session(
        AgentSession(
            agent_id="fieldlog-voice",
            harness_type="fieldlog",
            model_id="openai-realtime-voice",
            max_context_tokens=128000,
            used_tokens=sum(len(t["content"]) // 4 for t in voice_turns[-40:]),
            transcript_path=str(DATA_DIR / "transcripts.jsonl"),
            last_processed_turn=len(voice_turns),
            updated_at=now,
        )
    )
    counts["voice_turns"] = lake.record_chat_turns("fieldlog-voice", voice_turns)

    # 2. Agent runs
    r_rows = load_jsonl(DATA_DIR / "agent_runs.jsonl")
    run_turns: list[dict[str, Any]] = []
    tid = 1
    for r in r_rows:
        ts = parse_ts(r.get("timestamp"))
        prompt = str(r.get("prompt", "")).strip()
        reply = str(r.get("reply", "")).strip()
        tools = [t.get("tool", "") for t in (r.get("tools_used") or []) if t.get("tool")]
        if prompt:
            run_turns.append({"turn_id": tid, "role": "user", "content": prompt, "timestamp": ts})
            tid += 1
        if reply or tools:
            prefix = f"[tools: {', '.join(tools[:6])}] " if tools else ""
            run_turns.append(
                {"turn_id": tid, "role": "assistant", "content": f"{prefix}{reply}", "timestamp": ts}
            )
            tid += 1
    lake.upsert_agent_session(
        AgentSession(
            agent_id="fieldlog-agent",
            harness_type="fieldlog",
            model_id="gpt-4o-mini",
            max_context_tokens=128000,
            used_tokens=sum(len(t["content"]) // 4 for t in run_turns[-40:]),
            transcript_path=str(DATA_DIR / "agent_runs.jsonl"),
            last_processed_turn=len(run_turns),
            updated_at=now,
        )
    )
    counts["agent_run_turns"] = lake.record_chat_turns("fieldlog-agent", run_turns)

    # 3. Transcribed video manifests
    manifests_dir = DATA_DIR / "manifests"
    video_turns: list[dict[str, Any]] = []
    tid = 1
    if manifests_dir.exists():
        for mf in sorted(manifests_dir.glob("*.json")):
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            tr = (m.get("transcript") or "").strip()
            if not tr:
                continue
            eid = m.get("entry_id", mf.stem)
            ts = parse_ts(m.get("created_at"))
            video_turns.append(
                {"turn_id": tid, "role": "user", "content": f"[{eid}] {tr}", "timestamp": ts}
            )
            tid += 1
    lake.upsert_agent_session(
        AgentSession(
            agent_id="fieldlog-video",
            harness_type="fieldlog",
            model_id="whisper-local",
            max_context_tokens=128000,
            used_tokens=0,
            transcript_path=str(manifests_dir),
            last_processed_turn=len(video_turns),
            updated_at=now,
        )
    )
    counts["video_manifest_turns"] = lake.record_chat_turns("fieldlog-video", video_turns)
    return counts


def sync_graphrag(lake: ContextLake) -> dict[str, int]:
    if not GRAPH_JSON.exists():
        return {"concepts_synced": 0, "edges_synced": 0}
    data = json.loads(GRAPH_JSON.read_text(encoding="utf-8"))
    nodes = data.get("nodes", [])
    links = data.get("links", data.get("edges", []))

    id_to_cp_node_id: dict[str, str] = {}
    concepts_synced = 0
    for n in nodes:
        gid = str(n.get("id", "")).strip()
        if not gid:
            continue
        label = str(n.get("label", gid)).strip()
        ftype = str(n.get("file_type", "concept")).strip()
        src = str(n.get("source_file", "")).strip()
        comm = n.get("community")
        rationale = str(n.get("rationale", "") or "").strip()
        canonical = f"fieldlog_{gid}"
        category = {
            "code": "architecture",
            "rationale": "decision",
            "document": "fact",
            "paper": "fact",
            "concept": "architecture",
        }.get(ftype, "fact")
        summary_parts = [f"FieldLog GraphRAG node ({ftype})"]
        if comm is not None:
            summary_parts.append(f"community={comm}")
        if src:
            summary_parts.append(f"source={src}")
        summary = " | ".join(summary_parts)
        value = f"{label}" + (f" — {rationale}" if rationale else f" (from {src})")

        existing = lake.get_concept(canonical)
        if existing:
            lake.update_concept(
                existing.node_id,
                new_value=value,
                summary=summary,
                confidence=0.9,
                source_agent_id="fieldlog-graphrag",
                provenance_type="agent_turn",
            )
            id_to_cp_node_id[gid] = existing.node_id
        else:
            created = lake.create_concept(
                canonical_name=canonical,
                category=category,
                value=value,
                summary=summary,
                confidence=0.9,
                source_agent_id="fieldlog-graphrag",
                provenance_type="agent_turn",
            )
            id_to_cp_node_id[gid] = created.node_id
        concepts_synced += 1

    # Sync edges (dedupe against existing edges)
    existing_edges = {
        (e.source_id, e.target_id, e.relation_type) for e in lake.list_edges(active_only=True)
    }
    edges_synced = 0
    for e in links:
        src_id = id_to_cp_node_id.get(str(e.get("source", "")))
        tgt_id = id_to_cp_node_id.get(str(e.get("target", "")))
        if not src_id or not tgt_id or src_id == tgt_id:
            continue
        rel = str(e.get("relation", "conceptually_related_to"))
        weight = float(e.get("confidence_score", e.get("weight", 0.85)) or 0.85)
        key = (src_id, tgt_id, rel)
        if key in existing_edges:
            continue
        lake.add_edge(
            source_id=src_id,
            target_id=tgt_id,
            relation_type=rel,
            weight=weight,
            source_agent_id="fieldlog-graphrag",
        )
        existing_edges.add(key)
        edges_synced += 1

    return {"concepts_synced": concepts_synced, "edges_synced": edges_synced}


def main() -> None:
    lake = ContextLake(str(DEFAULT_DB))
    try:
        turn_stats = sync_turns(lake)
        graph_stats = sync_graphrag(lake)
        fts_stats = lake.rebuild_fts_index()
        print(
            json.dumps(
                {
                    "db": str(DEFAULT_DB),
                    "turns": turn_stats,
                    "graphrag": graph_stats,
                    "fts_rebuilt": fts_stats,
                },
                indent=2,
            )
        )
    finally:
        lake.close()


if __name__ == "__main__":
    main()
