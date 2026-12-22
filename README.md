# FieldLog Node (`fieldlog-node`)

A lightweight, open-source **Rust IoT node** for a zero-text, video-and-voice AI-assisted field journal built on a decentralized-ready storage layer.

## Quick Install (macOS — Intel & Apple Silicon)
```bash
curl -fsSL https://raw.githubusercontent.com/NoJuanNobody/fieldlog-node/main/install.sh | bash
```
Installs `FieldLog.app`, the prebuilt `fieldlog-node` binary, local Whisper transcription (`ffmpeg`, `whisper-cpp`, `ggml-base.en.bin`), and optionally configures a cloud OpenAI / OpenRouter key (or local Ollama).

## Core Architecture
- **Ed25519 Node Identity (`data/identity.key`)**: Auto-generated cryptographic identity signing every journal manifest and append-only log event.
- **Content-Addressed SHA-256 Chunk Store (`data/blocks/<aa>/<bb>/<sha256>`)**: Streams long-form video recordings in 5-second crash-safe chunks with Merkle-root manifests (`data/manifests/*.json`) and a signed replication log (`data/log.jsonl`), ready for future IPFS / P2P peer sync.
- **Hybrid Open-Source Voice Companion**: Local `whisper-cli` (STT) → Local **Ollama** (`qwen2.5:3b`) with optional **OpenRouter** cloud fallback → Local **Kokoro-82M** (`kokoro-say`) neural TTS.
- **Zero-Text UI**: Single embedded HTML/JS interface with 3 icon-only controls (Vault, Record Field Log, Talk to AI).

## Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `FIELDLOG_BIND` | `0.0.0.0:8787` | HTTP bind address |
| `FIELDLOG_DATA_DIR` | `./data` | Storage root for identity, CAS blocks, manifests, and log |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local LLM model |
| `OPENROUTER_API_KEY` | *(unset)* | Optional cloud LLM fallback key |
| `OPENROUTER_MODEL` | `meta-llama/llama-3.1-8b-instruct:free` | Cloud fallback model |
| `PREFER_CLOUD_LLM` | `false` | Set `1` to try OpenRouter before Ollama |
| `WHISPER_MODEL` | *(auto-discovered)* | Path to `ggml-*.bin` Whisper model |
| `KOKORO_VOICE` | `af_heart` | Kokoro-82M voice name |
| `FIELDLOG_TELEMETRY` | *(unset = opt-in via dashboard)* | `local` forces local telemetry on; `off` is a kill switch overriding the dashboard toggle |

## Running Locally
```bash
cargo run --release
# Open http://localhost:8787
```

## IoT Cross-Compilation (e.g., Raspberry Pi / ARM64 Linux)
Uses `rustls-tls` (zero OpenSSL dependency) and `opt-level = "z"` + LTO:
```bash
cargo build --release --target aarch64-unknown-linux-gnu
```

## Telemetry (local-first, PHI-free)

Datadog-style observability that never leaves the node: usage heat map
(weekday × hour), top commands, error rate, latency (avg/p95), structured
error logs, and an append-only audit trail of mutating actions with
directly-observed (`verified`) outcomes. Dashboard: `http://localhost:8787/telemetry`
(summary API: `GET /api/telemetry/summary`).

- **Off by default (opt-in).** Turn it on with the dashboard toggle
  (persisted in `data/telemetry/settings.json`) or `FIELDLOG_TELEMETRY=local`.
  `FIELDLOG_TELEMETRY=off` is a kill switch that overrides the toggle.
  There is no remote shipping — no endpoint exists to send data to.
- **Collected (allowlist only):** timestamp, event kind
  (`app_start`/`http_request`/`audit`/`log`), command = method + route
  template (e.g. `GET /api/entries/{id}`), outcome, HTTP status, duration
  (ms + bucket), app version, OS family, random per-boot session ID, and
  for audits a `verified` flag / for logs a level. The event schema rejects
  unknown fields, and every string passes a PHI/PII scrubber first.
- **Never collected:** PHI/PII or user content of any kind — no query
  strings, request/response bodies, headers, raw command arguments, file
  paths, names, emails, IPs, location, or device identifiers.
- **Storage & retention:** append-only JSONL at
  `data/telemetry/events.jsonl`. Retention is **permanent** — no automatic
  rotation or expiry. Export (`GET /api/telemetry/export`) and delete
  (`DELETE /api/telemetry/events`, or the dashboard button) are manual
  operator actions only; a purge leaves one audit entry recording that it
  happened. Telemetry/dashboard requests themselves are not recorded.
