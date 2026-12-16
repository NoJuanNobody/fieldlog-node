#!/usr/bin/env python3
"""Persistent Silero VAD v5 ONNX worker for real-time neural audio ducking & barge-in.

Protocol (binary over stdin/stdout):
  Request:  uint32 little-endian byte_len (0 = reset RNN state), followed by float32 16kHz mono PCM bytes.
  Response: float32 little-endian max speech probability [0.0, 1.0].
"""
import os
import struct
import sys
import numpy as np
import onnxruntime as ort

MODEL_PATH = os.environ.get(
    "SILERO_VAD_MODEL",
    os.path.expanduser("~/.cache/fieldlog/silero_vad.onnx"),
)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
opts.log_severity_level = 3

session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
state = np.zeros((2, 1, 128), dtype=np.float32)
context = np.zeros((1, 64), dtype=np.float32)
sr = np.array(16000, dtype=np.int64)

stdin = sys.stdin.buffer
stdout = sys.stdout.buffer

while True:
    header = stdin.read(4)
    if len(header) < 4:
        break
    (byte_len,) = struct.unpack("<I", header)
    if byte_len == 0:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        stdout.write(struct.pack("<f", 0.0))
        stdout.flush()
        continue

    raw = stdin.read(byte_len)
    if len(raw) < byte_len:
        break

    samples = np.frombuffer(raw, dtype=np.float32)
    max_prob = 0.0
    # Score in 512-sample (32ms @ 16kHz) frames with 64-sample Silero v5 context
    n_frames = len(samples) // 512
    for i in range(n_frames):
        frame = samples[i * 512 : (i + 1) * 512].reshape(1, 512)
        inp = np.concatenate([context, frame], axis=1)
        out, state = session.run(None, {"input": inp, "state": state, "sr": sr})
        context = frame[:, -64:]
        prob = float(out[0][0])
        if prob > max_prob:
            max_prob = prob

    stdout.write(struct.pack("<f", max_prob))
    stdout.flush()
