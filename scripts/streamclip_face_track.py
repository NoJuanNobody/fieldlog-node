#!/usr/bin/env python3
"""
FieldLog StreamClip Face-Tracking Crop Analyzer (MediaPipe + OpenCV).

Inspired by NaufalRizqullah/opensource-clipping and kleZ799/clipmint.
Samples frames from a video clip, detects faces via MediaPipe FaceDetection,
applies exponential moving average (EMA) smoothing to find the optimal 9:16
vertical crop center, and emits a single JSON object on stdout.

If mediapipe or opencv-python is not installed, gracefully emits a centered
fallback JSON object so the Rust renderer can proceed without failing.
"""

import json
import sys


def emit(payload: dict) -> None:
    print(json.dumps(payload))


def analyze_video(video_path: str, sample_fps: float = 2.0) -> dict:
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        return {
            "face_detected": False,
            "crop_x_ratio": 0.5,
            "crop_y_ratio": 0.5,
            "samples": 0,
            "method": "center_fallback",
            "reason": f"missing_dependency: {exc}",
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "face_detected": False,
            "crop_x_ratio": 0.5,
            "crop_y_ratio": 0.5,
            "samples": 0,
            "method": "center_fallback",
            "reason": "failed_to_open_video",
        }

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    step = max(1, int(round(fps / max(0.5, sample_fps))))

    mp_face = mp.solutions.face_detection
    xs = []
    ys = []
    ema_x = None
    ema_y = None
    alpha = 0.35

    frame_idx = 0
    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = detector.process(rgb)
                if res.detections:
                    # Pick the largest / most prominent face
                    best = max(
                        res.detections,
                        key=lambda d: d.location_data.relative_bounding_box.width
                        * d.location_data.relative_bounding_box.height,
                    )
                    box = best.location_data.relative_bounding_box
                    cx = max(0.0, min(1.0, box.xmin + box.width * 0.5))
                    cy = max(0.0, min(1.0, box.ymin + box.height * 0.5))
                    if ema_x is None:
                        ema_x, ema_y = cx, cy
                    else:
                        ema_x = alpha * cx + (1.0 - alpha) * ema_x
                        ema_y = alpha * cy + (1.0 - alpha) * ema_y
                    xs.append(ema_x)
                    ys.append(ema_y)
            frame_idx += 1

    cap.release()

    if not xs:
        return {
            "face_detected": False,
            "crop_x_ratio": 0.5,
            "crop_y_ratio": 0.5,
            "source_w": width,
            "source_h": height,
            "samples": 0,
            "method": "mediapipe_no_face_fallback",
        }

    avg_x = sum(xs) / len(xs)
    avg_y = sum(ys) / len(ys)
    return {
        "face_detected": True,
        "crop_x_ratio": round(avg_x, 4),
        "crop_y_ratio": round(avg_y, 4),
        "source_w": width,
        "source_h": height,
        "samples": len(xs),
        "method": "mediapipe",
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        emit(
            {
                "face_detected": False,
                "crop_x_ratio": 0.5,
                "crop_y_ratio": 0.5,
                "method": "error",
                "reason": "usage: streamclip_face_track.py <video_path>",
            }
        )
        sys.exit(0)
    emit(analyze_video(sys.argv[1]))
