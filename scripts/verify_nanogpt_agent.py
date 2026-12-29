#!/usr/bin/env python3
"""End-to-end verification loop for FieldLog's NanoGPT agent (text, tools, VAD, streaming voice, UI/Swift bridge).

Usage:
    python3 scripts/verify_nanogpt_agent.py [--base-url http://127.0.0.1:8787] [--timeout 45]
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_BIN = Path("/Applications/FieldLog.app/Contents/MacOS/FieldLog")
NODE_BIN = Path("/Applications/FieldLog.app/Contents/MacOS/fieldlog-node")


def http_json(url: str, method: str = "GET", payload=None, timeout: int = 30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_raw(url: str, method: str = "GET", data: bytes = None, content_type: str = None, timeout: int = 30):
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def synth_speech_16k(text: str, out_wav: Path, out_f32: Path):
    aiff = out_wav.with_suffix(".aiff")
    subprocess.run(["say", "-o", str(aiff), text], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-f", "f32le", str(out_f32)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def run_checks(base_url: str, timeout: int):
    results = []

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")

    # 1. Node info & NanoGPT config
    active_model = None
    try:
        _, info = http_json(f"{base_url}/api/node/info", timeout=10)
        _, cfg = http_json(f"{base_url}/api/llm/config", timeout=10)
        enabled = bool(info.get("agent_harness_enabled"))
        prov = cfg.get("active_provider")
        configured = bool(cfg.get("nanogpt_configured"))
        active_model = cfg.get("nanogpt_model")
        ok = enabled and prov == "nanogpt" and configured and bool(active_model)
        record(
            "config_nanogpt",
            ok,
            f"enabled={enabled}, active_provider={prov}, configured={configured}, model={active_model}",
        )
    except Exception as e:
        record("config_nanogpt", False, f"error: {e}")

    # 2. Direct /api/agent/run text reply
    try:
        t0 = time.time()
        _, run = http_json(
            f"{base_url}/api/agent/run",
            method="POST",
            payload={"prompt": "Reply with the single word OK."},
            timeout=timeout,
        )
        dt = time.time() - t0
        reply = (run.get("reply") or "").strip()
        model = run.get("model")
        ok = bool(reply) and (not active_model or model == active_model)
        record("agent_text_turn", ok, f"reply={reply!r}, model={model}, latency={dt:.2f}s")
    except Exception as e:
        record("agent_text_turn", False, f"error: {e}")

    # 3. Direct /api/agent/run tool call
    try:
        t0 = time.time()
        nonce = int(time.time())
        _, run = http_json(
            f"{base_url}/api/agent/run",
            method="POST",
            payload={"prompt": f"Use run_command to execute `echo verify_{nonce}` and reply with the exact output."},
            timeout=timeout,
        )
        dt = time.time() - t0
        reply = (run.get("reply") or "").strip()
        tools = run.get("tools_used") or []
        used_tool = any(t.get("tool") in ("run_command", "harness_shell_run") and t.get("ok") for t in tools)
        ok = bool(reply) and used_tool and f"verify_{nonce}" in reply
        record(
            "agent_tool_turn",
            ok,
            f"tools={[t.get('tool') for t in tools]}, reply={reply[:80]!r}, latency={dt:.2f}s",
        )
    except Exception as e:
        record("agent_tool_turn", False, f"error: {e}")

    # 4 & 5. Neural VAD + Streaming Voice Turn
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "speech.wav"
        f32_path = Path(td) / "speech.f32"
        synth_speech_16k("Hello FieldLog, say okay in one word.", wav_path, f32_path)
        wav_bytes = wav_path.read_bytes()
        f32_bytes = f32_path.read_bytes()

        # 4. VAD test (1536 float32 samples = 6144 bytes per frame, matching NativeMicCapture)
        try:
            http_raw(f"{base_url}/api/voice/vad/reset", method="POST", timeout=10)
            frame_bytes = 1536 * 4
            probs = []
            had_bad = False
            for off in range(0, min(len(f32_bytes), frame_bytes * 25), frame_bytes):
                chunk = f32_bytes[off : off + frame_bytes]
                if len(chunk) < frame_bytes:
                    break
                _, raw = http_raw(
                    f"{base_url}/api/voice/vad",
                    method="POST",
                    data=chunk,
                    content_type="application/octet-stream",
                    timeout=10,
                )
                d = json.loads(raw.decode("utf-8"))
                p = d.get("prob")
                if p is None or not isinstance(p, (int, float)) or math.isnan(p):
                    had_bad = True
                else:
                    probs.append(float(p))
            max_p = max(probs) if probs else 0.0
            ok = (not had_bad) and len(probs) >= 3 and max_p >= 0.45
            record("neural_vad_speech", ok, f"frames={len(probs)}, max_prob={max_p:.3f}, had_bad={had_bad}")
        except Exception as e:
            record("neural_vad_speech", False, f"error: {e}")

        # 5. Streaming voice turn (/api/voice/turn/stream)
        try:
            t0 = time.time()
            _, raw = http_raw(
                f"{base_url}/api/voice/turn/stream?voice=sage",
                method="POST",
                data=wav_bytes,
                content_type="application/octet-stream",
                timeout=timeout,
            )
            dt = time.time() - t0
            idx = 0
            pcm_bytes = 0
            transcript = ""
            reply_text = ""
            got_done = False
            while idx + 5 <= len(raw):
                kind = raw[idx]
                plen = struct.unpack(">I", raw[idx + 1 : idx + 5])[0]
                payload = raw[idx + 5 : idx + 5 + plen]
                idx += 5 + plen
                if kind in (1, 3):
                    evt = json.loads(payload.decode("utf-8", "replace"))
                    if evt.get("type") == "transcript" and evt.get("text"):
                        transcript = evt["text"]
                    elif evt.get("type") == "sentence" and evt.get("text"):
                        reply_text += (" " if reply_text else "") + evt["text"]
                    elif evt.get("type") == "done":
                        got_done = True
                        if evt.get("reply"):
                            reply_text = evt["reply"]
                elif kind == 2:
                    pcm_bytes += len(payload)
            ok = bool(transcript) and bool(reply_text) and got_done and pcm_bytes >= 4000
            record(
                "voice_turn_stream",
                ok,
                f"transcript={transcript!r}, reply={reply_text[:60]!r}, pcm_bytes={pcm_bytes}, done={got_done}, latency={dt:.2f}s",
            )
        except Exception as e:
            record("voice_turn_stream", False, f"error: {e}")

    # 6. Live served web UI contract checks (catches stale binary & native mic dead-end bugs)
    try:
        _, html_bytes = http_raw(f"{base_url}/", timeout=10)
        html = html_bytes.decode("utf-8", "replace")
        has_vad_finally = "finally" in html[html.find("async function scoreNeuralVad") : html.find("async function scoreNeuralVad") + 900]
        has_native_watchdog = "nativeMicPackets" in html
        has_speaker_flag = "__fieldlogOutputIsOpenSpeaker" in html
        ok = has_vad_finally and has_native_watchdog and has_speaker_flag
        record(
            "live_web_ui_bridge",
            ok,
            f"vad_finally={has_vad_finally}, native_mic_watchdog={has_native_watchdog}, speaker_flag={has_speaker_flag}",
        )
    except Exception as e:
        record("live_web_ui_bridge", False, f"error: {e}")

    # 7. VoiceEngine NanoGPT fallback wiring check
    try:
        voice_rs = (REPO_ROOT / "src" / "voice.rs").read_text(encoding="utf-8")
        has_voice_nanogpt = "nanogpt_key" in voice_rs and "call_nanogpt" in voice_rs
        record("voice_engine_nanogpt", has_voice_nanogpt, f"nanogpt_in_voice_rs={has_voice_nanogpt}")
    except Exception as e:
        record("voice_engine_nanogpt", False, f"error: {e}")

    # 8. Swift NativeMicCapture resilience check
    try:
        swift_src = (REPO_ROOT / "macos" / "FieldLogApp.swift").read_text(encoding="utf-8")
        has_multich = "channelCount" in swift_src and "bestCh" in swift_src
        has_cfg_obs = "AVAudioEngineConfigurationChange" in swift_src
        has_open_speaker = "__fieldlogOutputIsOpenSpeaker" in swift_src
        ok = has_multich and has_cfg_obs and has_open_speaker
        record(
            "swift_native_mic_resilience",
            ok,
            f"multichannel={has_multich}, route_change_observer={has_cfg_obs}, open_speaker_var={has_open_speaker}",
        )
    except Exception as e:
        record("swift_native_mic_resilience", False, f"error: {e}")

    # 9. Installed binaries up-to-date with source files
    try:
        src_files = [
            REPO_ROOT / "src" / "agent.rs",
            REPO_ROOT / "src" / "voice.rs",
            REPO_ROOT / "src" / "main.rs",
            REPO_ROOT / "web" / "index.html",
        ]
        newest_src = max(p.stat().st_mtime for p in src_files if p.exists())
        swift_mtime = (REPO_ROOT / "macos" / "FieldLogApp.swift").stat().st_mtime
        node_mtime = NODE_BIN.stat().st_mtime if NODE_BIN.exists() else 0
        app_mtime = APP_BIN.stat().st_mtime if APP_BIN.exists() else 0
        node_fresh = node_mtime >= newest_src
        app_fresh = app_mtime >= swift_mtime
        ok = node_fresh and app_fresh
        record("installed_binaries_fresh", ok, f"node_fresh={node_fresh}, app_fresh={app_fresh}")
    except Exception as e:
        record("installed_binaries_fresh", False, f"error: {e}")

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.")
    return passed == total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8787")
    ap.add_argument("--timeout", type=int, default=45)
    ap.add_argument("--loop", action="store_true", help="Retry until all checks pass or max-iters reached")
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=3.0)
    args = ap.parse_args()

    iters = args.max_iters if args.loop else 1
    for i in range(1, iters + 1):
        if iters > 1:
            print(f"=== Verification Iteration {i}/{iters} ===")
        if run_checks(args.base_url, args.timeout):
            sys.exit(0)
        if i < iters:
            time.sleep(args.sleep)
    sys.exit(1)


if __name__ == "__main__":
    main()
