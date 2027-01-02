#!/usr/bin/env python3
"""End-to-end verification loop for FieldLog's NanoGPT agent (text, tools, VAD, streaming voice, UI/Swift bridge).

Usage:
    python3 scripts/verify_nanogpt_agent.py [--base-url http://127.0.0.1:8787] [--timeout 45]
"""
import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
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


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _resolve_node_binary(explicit_bin: str = None) -> Path:
    candidates = []
    if explicit_bin:
        candidates.append(Path(explicit_bin))
    candidates.extend([
        REPO_ROOT / "target" / "debug" / "fieldlog-node",
        REPO_ROOT / "target" / "release" / "fieldlog-node",
        NODE_BIN,
    ])
    for p in candidates:
        if p.exists() and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError(f"No executable fieldlog-node binary found in {[str(c) for c in candidates]}")


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _select_loud_speech_frames(f32_bytes: bytes, frame_samples: int = 1536, count: int = 3):
    frame_bytes = frame_samples * 4
    scored = []
    for off in range(0, len(f32_bytes) - frame_bytes + 1, frame_bytes):
        chunk = f32_bytes[off : off + frame_bytes]
        samples = struct.unpack(f"<{frame_samples}f", chunk)
        rms = math.sqrt(sum(s * s for s in samples) / frame_samples)
        scored.append((rms, off, chunk))
    if not scored:
        raise RuntimeError("synthesized speech fixture is shorter than one VAD frame")
    best_idx = max(range(len(scored)), key=lambda i: scored[i][0])
    # Return a contiguous window starting at the loudest frame (or slightly before)
    start = max(0, min(best_idx, len(scored) - count))
    return [scored[i][2] for i in range(start, min(len(scored), start + count))]


def run_barge_in_test(
    bin_path: str = None,
    offset_ms: int = 160,
    max_halt_ms: float = 150.0,
    timeout: int = 30,
):
    """Spawn a fresh fieldlog-node pipeline, start paced TTS playback, inject a speech frame
    at a known offset mid-playback, and assert adaptive ducking + TTS halt within 150ms."""
    node_bin = _resolve_node_binary(bin_path)
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory(prefix="fieldlog_barge_in_") as td:
        td_path = Path(td)
        wav_path = td_path / "barge_speech.wav"
        f32_path = td_path / "barge_speech.f32"
        synth_speech_16k("Stop talking right now, I want to interrupt.", wav_path, f32_path)
        speech_frames = _select_loud_speech_frames(f32_path.read_bytes())
        silence_frame = b"\x00" * (1536 * 4)

        env = os.environ.copy()
        env.pop("PORT", None)
        env.pop("RAILWAY_PUBLIC_DOMAIN", None)
        env["FIELDLOG_BIND"] = f"127.0.0.1:{port}"
        env["FIELDLOG_DATA_DIR"] = str(td_path / "data")
        env["FIELDLOG_VAD_SCRIPT"] = str(REPO_ROOT / "scripts" / "vad_worker.py")

        proc = subprocess.Popen(
            [str(node_bin)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            # Wait for spawned pipeline to come up
            deadline = time.monotonic() + min(timeout, 20)
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return False, f"spawned fieldlog-node exited early with code {proc.returncode}"
                try:
                    status, _ = http_json(f"{base_url}/api/node/info", timeout=2)
                    if status == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.1)
            if not ready:
                return False, f"spawned fieldlog-node at {base_url} did not become ready"

            # Pre-warm Silero VAD sidecar so cold-start latency doesn't pollute the 150ms budget
            http_raw(
                f"{base_url}/api/voice/vad",
                method="POST",
                data=silence_frame,
                content_type="application/octet-stream",
                timeout=15,
            )
            http_raw(f"{base_url}/api/voice/vad/reset", method="POST", timeout=5)

            first_pcm_evt = threading.Event()
            stream_done_evt = threading.Event()
            stream_state = {
                "pcm_chunks": 0,
                "pcm_bytes": 0,
                "barge_in_event": None,
                "done_event": None,
                "halt_ts": None,
                "error": None,
            }

            tts_payload = json.dumps(
                {
                    "text": (
                        "This is a multi sentence spoken response used to verify real time barge in "
                        "actuation during active playback. When the user begins speaking mid sentence, "
                        "the pipeline should duck smoothly through the adaptive audio router and halt "
                        "streaming well within one hundred fifty milliseconds."
                    ),
                    "pace_realtime": True,
                }
            ).encode("utf-8")

            def stream_reader():
                try:
                    req = urllib.request.Request(
                        f"{base_url}/api/voice/tts/stream",
                        data=tts_payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        while True:
                            hdr = _read_exact(resp, 5)
                            if len(hdr) < 5:
                                break
                            kind = hdr[0]
                            plen = struct.unpack(">I", hdr[1:5])[0]
                            payload = _read_exact(resp, plen) if plen > 0 else b""
                            if kind == 2:
                                stream_state["pcm_chunks"] += 1
                                stream_state["pcm_bytes"] += len(payload)
                                if not first_pcm_evt.is_set():
                                    first_pcm_evt.set()
                            elif kind in (1, 3):
                                try:
                                    evt = json.loads(payload.decode("utf-8", "replace"))
                                except Exception:
                                    evt = {}
                                if evt.get("type") == "barge_in":
                                    stream_state["barge_in_event"] = evt
                                elif evt.get("type") == "done":
                                    stream_state["done_event"] = evt
                                    stream_state["halt_ts"] = time.monotonic()
                                    break
                    if stream_state["halt_ts"] is None:
                        stream_state["halt_ts"] = time.monotonic()
                except Exception as e:
                    stream_state["error"] = str(e)
                    stream_state["halt_ts"] = time.monotonic()
                finally:
                    stream_done_evt.set()

            t = threading.Thread(target=stream_reader, daemon=True)
            t.start()

            if not first_pcm_evt.wait(timeout=min(timeout, 20)):
                return False, f"TTS stream did not emit PCM frames (err={stream_state['error']})"

            # Wait known offset mid-playback before injecting speech frame
            time.sleep(offset_ms / 1000.0)
            if stream_done_evt.is_set():
                return False, "TTS stream finished before speech frame injection offset"

            inject_ts = time.monotonic()
            vad_resp = {}
            for frame in speech_frames:
                _, raw = http_raw(
                    f"{base_url}/api/voice/vad",
                    method="POST",
                    data=frame,
                    content_type="application/octet-stream",
                    timeout=5,
                )
                vad_resp = json.loads(raw.decode("utf-8"))
                if vad_resp.get("barge_in_triggered") or vad_resp.get("speech"):
                    break

            if not stream_done_evt.wait(timeout=5.0):
                return False, "TTS stream did not halt within 5s of VAD speech injection"

            halt_ms = (stream_state["halt_ts"] - inject_ts) * 1000.0
            barge_evt = stream_state["barge_in_event"] or {}
            done_evt = stream_state["done_event"] or {}
            ducking_db = barge_evt.get("ducking_db", vad_resp.get("ducking_db", 0.0))
            interrupted = bool(done_evt.get("interrupted"))
            barge_fired = bool(vad_resp.get("barge_in_triggered")) or bool(barge_evt)

            ok = (
                stream_state["error"] is None
                and barge_fired
                and interrupted
                and isinstance(ducking_db, (int, float))
                and ducking_db < 0.0
                and halt_ms <= max_halt_ms
            )
            detail = (
                f"halt_ms={halt_ms:.1f}ms (limit={max_halt_ms:.0f}ms), "
                f"offset_ms={offset_ms}, vad_prob={vad_resp.get('prob', 0.0):.3f}, "
                f"ducking_db={ducking_db}, interrupted={interrupted}, "
                f"pcm_chunks={stream_state['pcm_chunks']}, err={stream_state['error']}"
            )
            return ok, detail
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def run_checks(base_url: str, timeout: int, bin_path: str = None):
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

    # 10. Barge-in actuation test (spawn pipeline, start TTS, inject speech frame, assert halt <= 150ms)
    try:
        ok, detail = run_barge_in_test(bin_path=bin_path, timeout=timeout)
        record("barge_in_actuation_150ms", ok, detail)
    except Exception as e:
        record("barge_in_actuation_150ms", False, f"error: {e}")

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
    ap.add_argument("--barge-in-only", action="store_true", help="Run only the spawned-pipeline barge-in actuation test")
    ap.add_argument("--bin", default=None, help="Path to fieldlog-node binary for spawned barge-in test")
    args = ap.parse_args()

    if args.barge_in_only:
        ok, detail = run_barge_in_test(bin_path=args.bin, timeout=args.timeout)
        print(f"[{'PASS' if ok else 'FAIL'}] barge_in_actuation_150ms: {detail}")
        sys.exit(0 if ok else 1)

    iters = args.max_iters if args.loop else 1
    for i in range(1, iters + 1):
        if iters > 1:
            print(f"=== Verification Iteration {i}/{iters} ===")
        if run_checks(args.base_url, args.timeout, bin_path=args.bin):
            sys.exit(0)
        if i < iters:
            time.sleep(args.sleep)
    sys.exit(1)


if __name__ == "__main__":
    main()
