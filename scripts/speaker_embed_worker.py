#!/usr/bin/env python3
"""Warm local speaker embedding worker using sherpa_onnx (embed.onnx, 512-dim).

Binary stdin/stdout framing (matching scripts/vad_worker.py):
  Request:  [u32_le byte_len][f32_le 16kHz mono PCM bytes]
  Response: [u32_le status][u32_le dim][f32_le voiced_sec][f32_le * dim]
    status: 0 = ok, 1 = too short or silent, 2 = error
"""
import os
import struct
import sys
import numpy as np
import sherpa_onnx as so

SAMPLE_RATE = 16000
MIN_SAMPLES = int(SAMPLE_RATE * 0.25)  # 250ms minimum to compute an embedding


def load_extractor(model_path: str):
    cfg = so.SpeakerEmbeddingExtractorConfig(
        model=model_path,
        num_threads=min(4, os.cpu_count() or 2),
        debug=False,
        provider="cpu",
    )
    if not cfg.validate():
        raise RuntimeError(f"Invalid speaker embedding model config: {model_path}")
    return so.SpeakerEmbeddingExtractor(cfg)


def estimate_voiced_sec(samples: np.ndarray) -> float:
    """Fast frame-energy voiced duration estimate (20ms frames)."""
    frame_len = SAMPLE_RATE // 50  # 320 samples = 20ms
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return 0.0
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    # Adaptive noise floor capped at 0.025 so continuous loud speech isn't gated out
    noise_floor = float(np.percentile(rms, 15))
    gate = max(0.006, min(noise_floor * 1.5, 0.025))
    voiced_frames = int(np.sum(rms >= gate))
    return voiced_frames * 0.02


def main():
    model_path = os.environ.get(
        "FIELDLOG_SPEAKER_EMBED_MODEL",
        os.path.expanduser("~/.local/share/fieldlog/diarization/embed.onnx"),
    )
    extractor = load_extractor(model_path)
    dim = extractor.dim

    # Warm up ONNX session once at startup with 0.5s of low-level noise
    try:
        warm = extractor.create_stream()
        warm.accept_waveform(SAMPLE_RATE, np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
        warm.input_finished()
        if extractor.is_ready(warm):
            _ = extractor.compute(warm)
    except Exception:
        pass

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        hdr = stdin.read(4)
        if not hdr or len(hdr) < 4:
            break
        (nbytes,) = struct.unpack("<I", hdr)
        if nbytes == 0:
            stdout.write(struct.pack("<IIf", 1, 0, 0.0))
            stdout.flush()
            continue

        buf = bytearray()
        while len(buf) < nbytes:
            chunk = stdin.read(nbytes - len(buf))
            if not chunk:
                return
            buf.extend(chunk)

        try:
            samples = np.frombuffer(buf, dtype="<f4")
            if len(samples) < MIN_SAMPLES or float(np.max(np.abs(samples))) < 0.003:
                stdout.write(struct.pack("<IIf", 1, 0, 0.0))
                stdout.flush()
                continue

            voiced_sec = estimate_voiced_sec(samples)
            stream = extractor.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            stream.input_finished()
            if not extractor.is_ready(stream):
                stdout.write(struct.pack("<IIf", 1, 0, voiced_sec))
                stdout.flush()
                continue

            vec = np.asarray(extractor.compute(stream), dtype="<f4")
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8 or len(vec) != dim:
                stdout.write(struct.pack("<IIf", 1, 0, voiced_sec))
                stdout.flush()
                continue
            vec = (vec / norm).astype("<f4")
            stdout.write(struct.pack("<IIf", 0, dim, voiced_sec))
            stdout.write(vec.tobytes())
            stdout.flush()
        except Exception:
            stdout.write(struct.pack("<IIf", 2, 0, 0.0))
            stdout.flush()


if __name__ == "__main__":
    main()
