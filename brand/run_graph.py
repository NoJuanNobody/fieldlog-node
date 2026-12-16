#!/usr/bin/env python3
"""Executable DAG runner for the FIELDLOG Brand & EPK Production Graph.
Validates acyclic topological order, computes SHA-256 content hashes for produced assets,
and writes a verifiable execution state ledger to brand/graph_state.json.
"""
import hashlib
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRAPH_PATH = ROOT / "brand" / "graph.json"
STATE_PATH = ROOT / "brand" / "graph_state.json"


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def topo_sort(nodes: list[dict]) -> list[dict]:
    by_id = {n["id"]: n for n in nodes}
    indeg = {n["id"]: len(n.get("depends_on", [])) for n in nodes}
    children: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for n in nodes:
        for dep in n.get("depends_on", []):
            if dep not in by_id:
                raise ValueError(f"Unknown dependency {dep} in {n['id']}")
            children[dep].append(n["id"])

    q = deque([nid for nid, d in indeg.items() if d == 0])
    order = []
    while q:
        cur = q.popleft()
        order.append(by_id[cur])
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                q.append(ch)

    if len(order) != len(nodes):
        raise ValueError("Cycle detected in brand production graph!")
    return order


def run() -> None:
    graph = json.loads(GRAPH_PATH.read_text())
    ordered = topo_sort(graph["nodes"])
    results = []

    print(f"=== {graph['name']} ({graph['graph_id']}) ===")
    for idx, node in enumerate(ordered, 1):
        out_path = ROOT / node["output"]
        digest = sha256_file(out_path)
        state = "VERIFIED" if digest else node.get("status", "pending").upper()
        results.append(
            {
                "step": idx,
                "id": node["id"],
                "stage": node["stage"],
                "title": node["title"],
                "depends_on": node.get("depends_on", []),
                "output": node["output"],
                "state": state,
                "sha256": digest,
            }
        )
        hash_short = digest[:12] if digest else "—"
        print(f"  [{idx}] {node['id']:24s} | {state:17s} | sha256:{hash_short} | {node['output']}")

    ledger = {
        "graph_id": graph["graph_id"],
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "valid_dag": True,
        "node_count": len(results),
        "verified_count": sum(1 for r in results if r["state"] == "VERIFIED"),
        "nodes": results,
    }
    STATE_PATH.write_text(json.dumps(ledger, indent=2) + "\n")
    print(f"\nGraph verified: {ledger['verified_count']}/{ledger['node_count']} nodes hashed -> {STATE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
