---
name: streamclip
description: Operate FieldLog's live stream AI clipping and direct social publishing pipeline (SRT/RTMP/file-tail 10-minute ring buffer, multi-signal AI moment detection, 9:16 MediaPipe face-tracked vertical reframe with kinetic Whisper subtitles, TikTok Content Posting API & Instagram Graph API Reels publishing with manual-approval fallback queue).
---

# StreamClip — Live Stream AI Clipping Pipeline

Use this skill whenever the user wants to monitor a live stream or recording, detect exciting moments automatically, render 9:16 vertical clips with burned-in subtitles, review/approve clips, or publish directly to TikTok and Instagram Reels via FieldLog.

## Visibility Rule (No Headless Sessions)

All FFmpeg ring-buffer ingestors, loudness/scene detectors, MediaPipe face trackers, and vertical renderers run through FieldLog's `ProcessSupervisor`. Never launch background clipping loops headlessly outside FieldLog — every active job must remain visible and killable in the FieldLog Harness (`/harness`).

## MCP Server (`streamclip`)

Server binary: `services/streamclip-mcp/server.py` (talks to `FIELDLOG_URL`, default `http://127.0.0.1:8787`).

Available tools:
1. `start_stream_monitor(source_url, ...)` — Connects to `srt://`, `rtmp://`, or a local file path, maintains a rolling 10-minute MPEG-TS ring buffer (`60 × 10s`), and scores each segment across:
   - Audio loudness/peak spikes (FFmpeg `volumedetect` + `ebur128`)
   - Visual scene-change motion (FFmpeg `select='gt(scene,0.22)'`)
   - Speech semantics (local `whisper-cli` transcription + Ollama LLM hook strength scoring)
   - Chat velocity (optional via `POST /api/streamclip/chat-signal`)
2. `stop_stream_monitor()` — Stops the monitor and terminates its supervised FFmpeg ingest process.
3. `get_clip_queue(status?)` — Lists clips in `rendering`, `pending_review`, `approved`, `published`, `manual_upload_required`, or `failed` states.
4. `approve_clip(clip_id, caption?)` — Approves a pending clip and optionally updates its social caption.
5. `publish_clip(clip_id, platform, caption?, privacy_level?, direct_post?)` — Uploads directly to TikTok Content Posting API v2 (`direct` or `inbox`) and/or Instagram Graph API v21.0 Reels. When API review or credentials are pending, automatically stages a complete review bundle (`<clip_id>.mp4`, `<clip_id>.ass`, `manifest.json`) under `data/streamclip/review/<clip_id>/`.
6. `list_published()` — Lists published clips and their platform receipts / review bundle paths.

## Voice Commands

FieldLog's voice command router (`POST /api/streamclip/voice-command`) supports:
- `"clip that"` — Immediately slices and renders a vertical clip from the rolling ring buffer.
- `"post the last clip to TikTok"` / `"post the last clip to Instagram"` — Publishes the latest clip in the queue.
- `"show me the queue"` — Summarizes and lists the current StreamClip queue.

## Required Environment Variables (Optional — Fallback Queue Works Without Them)

Store in `~/.config/fieldlog/env`:
- `TIKTOK_ACCESS_TOKEN` — OAuth token for TikTok Content Posting API v2
- `INSTAGRAM_ACCESS_TOKEN` — Meta Graph API token with `instagram_content_publish`
- `INSTAGRAM_ACCOUNT_ID` — Instagram Business/Creator IG User ID
- `FIELDLOG_PUBLIC_URL` — Public `https://` URL reachable by Meta for Reels ingestion
- `OLLAMA_URL` / `FIELDLOG_OLLAMA_AGENT_MODEL` — Local Ollama endpoint for LLM hook scoring
- `WHISPER_MODEL` — Path to local `ggml-*.bin` model for `whisper-cli`
