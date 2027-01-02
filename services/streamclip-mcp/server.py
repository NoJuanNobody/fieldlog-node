#!/usr/bin/env python3
"""
FieldLog StreamClip MCP Server (`streamclip`)

Zero-dependency Python 3 stdio JSON-RPC 2.0 MCP server exposing the 6 StreamClip tools:
  - start_stream_monitor
  - stop_stream_monitor
  - get_clip_queue
  - approve_clip
  - publish_clip
  - list_published

Talks to the local FieldLog node (FIELDLOG_URL, default http://127.0.0.1:8787).
All FFmpeg and rendering subprocesses run under FieldLog's ProcessSupervisor so
nothing ever runs headlessly — everything is visible in the Harness UI.
"""

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

FIELDLOG_URL = os.environ.get("FIELDLOG_URL", "http://127.0.0.1:8787").rstrip("/")
LOCAL_TOKEN = os.environ.get("FIELDLOG_LOCAL_TOKEN", "").strip()

SERVER_INFO = {
    "name": "streamclip",
    "version": "0.1.0",
}

TOOLS = [
    {
        "name": "start_stream_monitor",
        "description": (
            "Start monitoring a live stream (SRT, RTMP, or local recording file tail) "
            "with a rolling 10-minute FFmpeg ring buffer and multi-signal AI moment detection "
            "(audio loudness spikes, visual scene detection, Whisper + Ollama hook scoring, chat velocity)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_url": {
                    "type": "string",
                    "description": "SRT URL (srt://...), RTMP URL (rtmp://...), or local video file path to tail.",
                },
                "source_mode": {
                    "type": "string",
                    "enum": ["srt", "rtmp", "file_tail", "obs_replay"],
                    "description": "Optional explicit ingest mode (auto-detected from source_url if omitted).",
                },
                "ring_duration_sec": {
                    "type": "integer",
                    "default": 600,
                    "description": "Rolling ring buffer duration in seconds (default 600 = 10 minutes).",
                },
                "segment_duration_sec": {
                    "type": "integer",
                    "default": 10,
                    "description": "Duration of each ring buffer MPEG-TS segment in seconds.",
                },
                "pre_roll_sec": {
                    "type": "integer",
                    "default": 15,
                    "description": "Pre-roll context before trigger timestamp in seconds.",
                },
                "post_roll_sec": {
                    "type": "integer",
                    "default": 10,
                    "description": "Post-roll context after trigger timestamp in seconds.",
                },
                "score_threshold": {
                    "type": "number",
                    "default": 0.62,
                    "description": "Composite AI excitement threshold (0.0-1.0) to trigger auto-clipping.",
                },
                "crop_layout": {
                    "type": "string",
                    "enum": ["face_track", "center", "split_screen"],
                    "default": "face_track",
                    "description": "9:16 vertical reframe mode (MediaPipe face tracking, center crop, or webcam/gameplay split).",
                },
                "burn_subtitles": {
                    "type": "boolean",
                    "default": True,
                    "description": "Burn kinetic Whisper subtitles into the rendered 9:16 clip.",
                },
                "manual_approval_required": {
                    "type": "boolean",
                    "default": True,
                    "description": "Stage clips in manual-approval review queue before social posting.",
                },
                "auto_publish_platforms": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["tiktok", "instagram"]},
                    "description": "Optional platforms to auto-publish to when manual_approval_required is false.",
                },
            },
            "required": ["source_url"],
        },
    },
    {
        "name": "stop_stream_monitor",
        "description": "Stop the active live stream monitor and cleanly terminate its supervised FFmpeg ring-buffer process.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_clip_queue",
        "description": "List detected and rendered vertical clips in the StreamClip queue, optionally filtered by status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": [
                        "queued",
                        "rendering",
                        "pending_review",
                        "approved",
                        "publishing",
                        "published",
                        "manual_upload_required",
                        "rejected",
                        "failed",
                    ],
                    "description": "Optional clip status filter.",
                },
            },
        },
    },
    {
        "name": "approve_clip",
        "description": "Approve a pending clip in the queue (and optionally update its social caption) so it is ready to publish.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "clip_id": {
                    "type": "string",
                    "description": "ID of the clip to approve (e.g. clip_a1b2c3d4).",
                },
                "caption": {
                    "type": "string",
                    "description": "Optional updated caption/hashtags for social posting.",
                },
            },
            "required": ["clip_id"],
        },
    },
    {
        "name": "publish_clip",
        "description": (
            "Publish a rendered 9:16 clip directly to TikTok (Content Posting API v2) and/or "
            "Instagram Reels (Graph API v21.0). Automatically falls back to the manual-approval review "
            "folder if platform API credentials or app review are pending."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "clip_id": {
                    "type": "string",
                    "description": "ID of the clip to publish.",
                },
                "platform": {
                    "type": "string",
                    "enum": ["tiktok", "instagram", "both"],
                    "default": "tiktok",
                    "description": "Target social platform.",
                },
                "caption": {
                    "type": "string",
                    "description": "Optional caption override.",
                },
                "privacy_level": {
                    "type": "string",
                    "enum": ["PUBLIC_TO_EVERYONE", "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"],
                    "default": "SELF_ONLY",
                    "description": "TikTok privacy level when direct_post is true.",
                },
                "direct_post": {
                    "type": "boolean",
                    "default": False,
                    "description": "Use TikTok direct publish endpoint (true) or drafts inbox endpoint (false).",
                },
                "public_base_url": {
                    "type": "string",
                    "description": "Optional public HTTPS base URL override for Instagram Reels video_url.",
                },
            },
            "required": ["clip_id"],
        },
    },
    {
        "name": "list_published",
        "description": "List clips that have been published to TikTok/Instagram or staged in the manual-approval review bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def http_json(method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
    url = f"{FIELDLOG_URL}{path}"
    headers = {"Accept": "application/json"}
    if LOCAL_TOKEN:
        headers["X-FieldLog-Local-Token"] = LOCAL_TOKEN
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"FieldLog HTTP {exc.code} on {method} {path}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach FieldLog node at {FIELDLOG_URL} ({exc.reason}). "
            "Ensure fieldlog-node is running."
        ) from exc


def dispatch_tool(name: str, args: Dict[str, Any]) -> Any:
    if name == "start_stream_monitor":
        return http_json("POST", "/api/streamclip/monitor/start", args)
    if name == "stop_stream_monitor":
        return http_json("POST", "/api/streamclip/monitor/stop", {})
    if name == "get_clip_queue":
        status = args.get("status")
        qs = f"?status={urllib.parse.quote(status)}" if status else ""
        return http_json("GET", f"/api/streamclip/queue{qs}")
    if name == "approve_clip":
        clip_id = urllib.parse.quote(str(args["clip_id"]))
        body = {}
        if args.get("caption"):
            body["caption"] = args["caption"]
        return http_json("POST", f"/api/streamclip/clips/{clip_id}/approve", body)
    if name == "publish_clip":
        clip_id = urllib.parse.quote(str(args["clip_id"]))
        body = {
            "platform": args.get("platform", "tiktok"),
            "direct_post": bool(args.get("direct_post", False)),
        }
        if args.get("caption"):
            body["caption"] = args["caption"]
        if args.get("privacy_level"):
            body["privacy_level"] = args["privacy_level"]
        if args.get("public_base_url"):
            body["public_base_url"] = args["public_base_url"]
        return http_json("POST", f"/api/streamclip/clips/{clip_id}/publish", body)
    if name == "list_published":
        return http_json("GET", "/api/streamclip/published")
    raise ValueError(f"Unknown tool: {name}")


def send_response(msg: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def handle_request(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOLS},
        }
    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}
        try:
            result = dispatch_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(result, indent=2)}
                    ],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            send_response(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            )
            continue
        resp = handle_request(req)
        if resp is not None:
            send_response(resp)


if __name__ == "__main__":
    main()
