#!/usr/bin/env python3
"""Separate foreground speech from background/ducked music before Whisper STT.

Uses the local Silero VAD v5 ONNX model (~2.1 MB) to distinguish spoken human
dialogue from instrumental/ducked music beds. Non-speech musical passages and
ducked music pauses are smoothly gated to silence so Whisper transcribes only
proper spoken information without lyric hallucinations.

Usage:
  speech_isolate.py <input_16k_mono.wav> <output_16k_mono.wav> [--threshold 0.45]

Stdout JSON:
  {"speech_sec": 12.4, "total_sec": 30.0, "music_stripped_sec": 17.6, "segments": 4}
"""
import argparse
import json
import os
import sys
import wave
import numpy as np
import onnxruntime as ort


def read_wav_f32(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, sr


def write_wav_f32(path: str, samples: np.ndarray, sr: int = 16000) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def isolate_speech(
    samples: np.ndarray,
    model_path: str,
    threshold: float = 0.45,
    min_speech_frames: int = 5,   # ~160ms minimum speech burst
    pre_pad_frames: int = 8,      # ~256ms before speech
    post_pad_frames: int = 11,    # ~352ms after speech
    merge_gap_frames: int = 12,   # ~384ms bridge short pauses between words
) -> tuple[np.ndarray, dict]:
    frame_size = 512  # 32ms @ 16kHz
    total_samples = len(samples)
    total_sec = total_samples / 16000.0
    n_frames = total_samples // frame_size
    if n_frames == 0:
        return samples, {
            "speech_sec": 0.0,
            "total_sec": round(total_sec, 3),
            "music_stripped_sec": round(total_sec, 3),
            "segments": 0,
        }

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, 64), dtype=np.float32)
    sr = np.array(16000, dtype=np.int64)

    probs = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        frame = samples[i * frame_size : (i + 1) * frame_size].reshape(1, frame_size)
        inp = np.concatenate([context, frame], axis=1)
        out, state = session.run(None, {"input": inp, "state": state, "sr": sr})
        context = frame[:, -64:]
        probs[i] = float(out[0][0])

    # Identify contiguous raw speech regions above threshold
    active = probs >= threshold
    raw_regions: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if (i - start) >= min_speech_frames:
                raw_regions.append((start, i))
            start = None
    if start is not None and (n_frames - start) >= min_speech_frames:
        raw_regions.append((start, n_frames))

    if not raw_regions:
        # Pure music / noise — return silence so Whisper doesn't hallucinate lyrics
        return np.zeros_like(samples), {
            "speech_sec": 0.0,
            "total_sec": round(total_sec, 3),
            "music_stripped_sec": round(total_sec, 3),
            "segments": 0,
        }

    # Expand with pre/post padding and merge overlapping or close segments
    padded: list[list[int]] = []
    for s, e in raw_regions:
        ps = max(0, s - pre_pad_frames)
        pe = min(n_frames, e + post_pad_frames)
        if padded and ps <= padded[-1][1] + merge_gap_frames:
            padded[-1][1] = max(padded[-1][1], pe)
        else:
            padded.append([ps, pe])

    # Build smooth cosine-faded gain mask so words are never hard-clipped
    mask = np.zeros(total_samples, dtype=np.float32)
    fade_samples = min(320, frame_size)  # 20ms smooth fade
    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
    fade_out = fade_in[::-1]

    speech_frames = 0
    for s, e in padded:
        speech_frames += e - s
        s_idx = s * frame_size
        e_idx = min(total_samples, e * frame_size)
        mask[s_idx:e_idx] = 1.0
        seg_len = e_idx - s_idx
        f = min(fade_samples, seg_len // 2)
        if f > 0:
            mask[s_idx : s_idx + f] = fade_in[:f]
            mask[e_idx - f : e_idx] = np.minimum(mask[e_idx - f : e_idx], fade_out[:f])

    isolated = samples * mask
    speech_sec = (speech_frames * frame_size) / 16000.0
    stripped_sec = max(0.0, total_sec - speech_sec)

    return isolated, {
        "speech_sec": round(speech_sec, 3),
        "total_sec": round(total_sec, 3),
        "music_stripped_sec": round(stripped_sec, 3),
        "segments": len(padded),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolate speech from ducked/background music")
    parser.add_argument("input_wav")
    parser.add_argument("output_wav")
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()

    model_path = os.environ.get(
        "SILERO_VAD_MODEL",
        os.path.expanduser("~/.cache/fieldlog/silero_vad.onnx"),
    )
    if not os.path.exists(model_path):
        print(json.dumps({"error": f"model not found: {model_path}"}))
        return 2

    samples, sr = read_wav_f32(args.input_wav)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {sr} Hz")

    isolated, stats = isolate_speech(samples, model_path, threshold=args.threshold)
    write_wav_f32(args.output_wav, isolated, 16000)
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
