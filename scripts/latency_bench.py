#!/usr/bin/env python3
"""
FieldLog vs. Grok Bot — End-to-End Latency & Resource Benchmark Harness.

Measures:
  1. Control-plane ping (/api/node/info)
  2. Text/Agent turn latency (/api/agent/run)
  3. Full Voice turn latency (/api/voice/turn: Audio -> STT -> LLM -> TTS)
  4. Grok API (api.x.ai or OpenRouter x-ai/grok-3-mini) if XAI_API_KEY / OPENROUTER_API_KEY is set
  5. Live process footprint comparison (fieldlog-node vs. Grok Bot.app)

Usage:
  python3 scripts/latency_bench.py --runs 3 --out /tmp/fieldlog_bench.json
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


PROMPT = "Reply in one short sentence: confirm you are online and ready."
SPOKEN_PROMPT = "Hello FieldLog, confirm in one short sentence that you are online."


def pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(samples: List[float]) -> Dict[str, float]:
    if not samples:
        return {"count": 0, "min_ms": 0.0, "p50_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(samples),
        "min_ms": round(min(samples), 1),
        "p50_ms": round(statistics.median(samples), 1),
        "mean_ms": round(statistics.mean(samples), 1),
        "p95_ms": round(pct(samples, 95), 1),
        "max_ms": round(max(samples), 1),
    }


def make_test_wav(path: pathlib.Path) -> pathlib.Path:
    if path.exists() and path.stat().st_size > 1000:
        return path
    aiff = path.with_suffix(".aiff")
    subprocess.run(["say", "-o", str(aiff), SPOKEN_PROMPT], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    aiff.unlink(missing_ok=True)
    return path


def http_timed(
    url: str,
    method: str = "GET",
    data: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
            body = resp.read()
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "status": resp.status,
                "ttfb_ms": round(ttfb_ms, 1),
                "total_ms": round(total_ms, 1),
                "bytes": len(body),
                "content_type": resp.headers.get("Content-Type", ""),
                "body_preview": body[:160].decode("utf-8", errors="ignore") if "json" in resp.headers.get("Content-Type", "") else "",
            }
    except urllib.error.HTTPError as e:
        total_ms = (time.perf_counter() - t0) * 1000.0
        err_body = e.read().decode("utf-8", errors="ignore")[:200]
        return {"ok": False, "status": e.code, "total_ms": round(total_ms, 1), "error": err_body}
    except Exception as e:
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {"ok": False, "status": 0, "total_ms": round(total_ms, 1), "error": str(e)}


def bench_stream_ttfa(base: str, wav_bytes: bytes, runs: int) -> Dict[str, Any]:
    ttfa_samples, total_samples = [], []
    errors = []
    for i in range(runs):
        req = urllib.request.Request(
            f"{base}/api/voice/turn/stream",
            data=wav_bytes,
            method="POST",
            headers={"Content-Type": "audio/wav"},
        )
        t0 = time.perf_counter()
        ttfa_ms = None
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                buf = bytearray()
                while True:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= 5:
                        kind = buf[0]
                        plen = int.from_bytes(buf[1:5], "big")
                        if len(buf) < 5 + plen:
                            break
                        del buf[: 5 + plen]
                        if kind == 2 and ttfa_ms is None:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                total_ms = (time.perf_counter() - t0) * 1000.0
                if ttfa_ms is not None:
                    ttfa_samples.append(ttfa_ms)
                total_samples.append(total_ms)
        except Exception as e:
            errors.append(f"stream[{i}]: {e}")
    return {
        "ttfa": summarize(ttfa_samples),
        "total": summarize(total_samples),
        "errors": errors,
    }


def bench_fieldlog(name: str, base_url: str, wav_bytes: bytes, runs: int) -> Dict[str, Any]:
    base = base_url.rstrip("/")
    info_samples, agent_samples, voice_samples = [], [], []
    voice_ttfb_samples = []
    errors = []
    capabilities = {}

    # 1. Control-plane ping (/api/node/info)
    for i in range(runs):
        res = http_timed(f"{base}/api/node/info")
        if res["ok"]:
            info_samples.append(res["total_ms"])
            if i == 0 and res["body_preview"]:
                try:
                    full = urllib.request.urlopen(f"{base}/api/node/info", timeout=10).read()
                    capabilities = json.loads(full).get("voice", {})
                except Exception:
                    pass
        else:
            errors.append(f"info[{i}]: {res.get('error')}")

    # 2. Agent text turn (/api/agent/run)
    payload = json.dumps({"prompt": PROMPT}).encode("utf-8")
    for i in range(runs):
        res = http_timed(
            f"{base}/api/agent/run",
            method="POST",
            data=payload,
            headers={"Content-Type": "application/json"},
            timeout=60,
        )
        if res["ok"]:
            agent_samples.append(res["total_ms"])
        else:
            errors.append(f"agent[{i}]: {res.get('status')} {res.get('error')}")

    # 3. End-to-end Voice turn (/api/voice/turn)
    for i in range(runs):
        res = http_timed(
            f"{base}/api/voice/turn",
            method="POST",
            data=wav_bytes,
            headers={"Content-Type": "audio/wav"},
            timeout=90,
        )
        if res["ok"]:
            voice_samples.append(res["total_ms"])
            voice_ttfb_samples.append(res["ttfb_ms"])
        else:
            errors.append(f"voice[{i}]: {res.get('status')} {res.get('error')}")

    # 4. Streaming Voice turn TTFA (/api/voice/turn/stream)
    stream_res = bench_stream_ttfa(base, wav_bytes, runs)

    return {
        "target": name,
        "base_url": base,
        "capabilities": capabilities,
        "ping_info": summarize(info_samples),
        "agent_text_turn": summarize(agent_samples),
        "voice_turn_total": summarize(voice_samples),
        "voice_turn_ttfb": summarize(voice_ttfb_samples),
        "voice_turn_stream_ttfa": stream_res["ttfa"],
        "voice_turn_stream_total": stream_res["total"],
        "errors": errors + stream_res["errors"],
    }


def bench_grok_api(runs: int) -> Dict[str, Any]:
    xai_key = os.environ.get("XAI_API_KEY", "").strip()
    or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    if xai_key:
        url = "https://api.x.ai/v1/chat/completions"
        model = os.environ.get("XAI_MODEL", "grok-3-mini")
        headers = {"Authorization": f"Bearer {xai_key}", "Content-Type": "application/json"}
        mode = f"live-xai ({model})"
    elif or_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        model = os.environ.get("GROK_OPENROUTER_MODEL", "x-ai/grok-3-mini")
        headers = {"Authorization": f"Bearer {or_key}", "Content-Type": "application/json"}
        mode = f"live-openrouter ({model})"
    else:
        return {
            "target": "Grok Bot / xAI Grok",
            "mode": "unconfigured (set XAI_API_KEY or OPENROUTER_API_KEY to run live API probe)",
            "chat_turn": summarize([]),
            "note": "Grok Bot.app uses authenticated Electron IPC + streaming WebRTC/SSE; set XAI_API_KEY for live xAI API head-to-head.",
        }

    samples = []
    errors = []
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 64,
    }).encode("utf-8")

    for i in range(runs):
        res = http_timed(url, method="POST", data=body, headers=headers, timeout=60)
        if res["ok"]:
            samples.append(res["total_ms"])
        else:
            errors.append(f"grok[{i}]: {res.get('status')} {res.get('error')}")

    return {
        "target": "Grok Bot / xAI Grok",
        "mode": mode,
        "chat_turn": summarize(samples),
        "errors": errors,
    }


def measure_process_footprint() -> Dict[str, Any]:
    def rss_for(pattern: str) -> Dict[str, Any]:
        out = subprocess.run(["ps", "-axo", "pid,rss,pcpu,comm,args"], capture_output=True, text=True).stdout
        procs = []
        total_kb = 0
        for line in out.splitlines()[1:]:
            if pattern.lower() in line.lower() and "latency_bench" not in line.lower():
                parts = line.split(None, 4)
                if len(parts) >= 4:
                    rss_kb = int(parts[1])
                    total_kb += rss_kb
                    procs.append({"pid": int(parts[0]), "rss_mb": round(rss_kb / 1024.0, 1)})
        return {"process_count": len(procs), "total_rss_mb": round(total_kb / 1024.0, 1)}

    return {
        "fieldlog_node": rss_for("fieldlog-node"),
        "fieldlog_app": rss_for("FieldLog.app"),
        "grok_bot_app": rss_for("Grok Bot.app"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="FieldLog vs. Grok Bot latency benchmark harness")
    ap.add_argument("--local-url", default="http://127.0.0.1:8787")
    ap.add_argument("--railway-url", default="https://fieldlog-web-production.up.railway.app")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    wav_path = pathlib.Path(tempfile.gettempdir()) / "fieldlog_bench_sample.wav"
    make_test_wav(wav_path)
    wav_bytes = wav_path.read_bytes()

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs": args.runs,
        "sample_wav_bytes": len(wav_bytes),
        "fieldlog_local": bench_fieldlog("FieldLog Local", args.local_url, wav_bytes, args.runs),
        "fieldlog_railway": bench_fieldlog("FieldLog Railway", args.railway_url, wav_bytes, args.runs),
        "grok_api": bench_grok_api(args.runs),
        "process_footprint": measure_process_footprint(),
    }

    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(results, indent=2))

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
