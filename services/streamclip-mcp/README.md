# StreamClip MCP Server (`streamclip`)

Stdio JSON-RPC 2.0 MCP server for FieldLog's Live Stream AI Clipping Pipeline (issue #76).

## Tools Exposed

| Tool | Description |
|------|-------------|
| `start_stream_monitor` | Start SRT/RTMP/file-tail ingestion with a rolling 10-minute FFmpeg ring buffer & multi-signal AI detector |
| `stop_stream_monitor` | Stop the active monitor and kill its supervised FFmpeg process |
| `get_clip_queue` | List queued, rendering, pending-review, approved, and failed clips |
| `approve_clip` | Approve a clip (and optionally edit its caption) for social publishing |
| `publish_clip` | Post a 9:16 clip directly to TikTok (Content Posting API v2) and/or Instagram Reels (Graph API v21.0), with automatic manual-approval review bundle fallback |
| `list_published` | List published clips and manual-review receipts |

## MCP Client Configuration

```json
{
  "mcpServers": {
    "streamclip": {
      "command": "python3",
      "args": ["/path/to/fieldlog-node/services/streamclip-mcp/server.py"],
      "env": {
        "FIELDLOG_URL": "http://127.0.0.1:8787"
      }
    }
  }
}
```
