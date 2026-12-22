# FieldLog Mobile

Offline-first Flutter field journal for iPhone (primary) and Android. It brings Alejandro's zero-text FieldLog video and voice journal to the phone and can optionally sync with a self-hosted [`fieldlog-node`](https://github.com/NoJuanNobody/fieldlog-node).

Recording, vault playback, and cryptographic verification work with no network. Sync and Talk to AI use a paired node or, for voice, an optional OpenRouter / OpenAI-compatible API key.

## What it does

- **Zero-text home**: Vault, Record Field Log, Talk to AI, a node/sync status pill, and Settings.
- **Crash-safe recording**: camera + mic, default 5-second chunks, poster frame, live chunk counter, and recovery of unfinished entries after a kill or battery loss.
- **Local CAS layout** compatible with `fieldlog-node`:
  - `blocks/<aa>/<bb>/<sha256>`
  - `manifests/<entry_id>.json`
  - append-only `log.jsonl`
- **Ed25519 identity** stored in the platform keystore (`flutter_secure_storage`) with an app-private `identity.key` fallback. Every manifest and log event is signed.
- **Vault**: posters, duration, chunk count, Merkle + signature verification, playback, transcript, sync badge, share/export zip.
- **Talk to AI**:
  - paired node: `POST /api/voice/turn` and `POST /api/voice/reset`
  - standalone: on-device speech recognition, OpenAI-compatible chat completions, on-device TTS
  - offline: spoken fallback; recording and vault stay available
- **Optional sync**: push finalized local entries and pull remote metadata/blocks without blocking capture.

## Architecture

```
UI (Home / Record / Vault / Voice / Settings)
        │
AppController  ── settings, recovery, auto-sync
        │
CasStore + NodeIdentity     SyncEngine ── FieldLogClient ── fieldlog-node
        │                         │
   local journal              persistent sync_state.json
```

Canonical signing matches `fieldlog-node`:

- Merkle leaves are SHA-256 of each chunk hash hex string; empty entries hash `empty`.
- Manifest hash covers `entry_id|node_id|created_at|finalized|mime_type|prev_hash|merkle_root|total_bytes`.
- JSON timestamps use `Z`; the signed form uses chrono RFC 3339 (`+00:00`).
- The Ed25519 signature is over the manifest/event hash hex bytes.

`POST /api/entries` on the node allocates a remote `entry_id`. Mobile keeps a local→remote map in `sync_state.json` and then uploads chunks (`x-duration-ms`), poster, and finalize.

Auth headers sent when a token is configured:

- `X-FieldLog-Local-Token` (what local Mac nodes check)
- `Authorization: Bearer <token>`

## Run on iPhone

Requirements: macOS, Xcode, Flutter 3.50+, a development team.

```bash
cd mobile
flutter pub get
open ios/Runner.xcworkspace
```

In Xcode:

1. Select the **Runner** target → **Signing & Capabilities**.
2. Choose your Team. The bundle id is `com.fieldlog.fieldlogMobile`.
3. Connect the iPhone, trust the developer certificate if prompted, then:

```bash
flutter run -d <iphone-id>
```

First launch asks for Camera, Microphone, Speech Recognition, and Local Network. Allow Local Network if you sync to a LAN node such as `http://192.168.x.x:8787`.

`Info.plist` includes `NSCameraUsageDescription`, `NSMicrophoneUsageDescription`, `NSSpeechRecognitionUsageDescription`, `NSLocalNetworkUsageDescription`, `NSPhotoLibraryAddUsageDescription`, and `NSAppTransportSecurity` / `NSAllowsLocalNetworking` so HTTP LAN sync is allowed.

This Linux workspace can run `flutter test` and `flutter analyze`. It cannot produce a signed iOS build.

## Run on Android

```bash
flutter run -d <android-id>
```

The manifest requests `CAMERA`, `RECORD_AUDIO`, `INTERNET`, and `ACCESS_NETWORK_STATE`. Cleartext HTTP is enabled for LAN `fieldlog-node` URLs.

## Pair with fieldlog-node

1. Start the node on a Mac or Railway (`FIELDLOG_BIND=0.0.0.0:8787`).
2. On the phone, open Settings and set Base URL:
   - LAN: `http://192.168.x.x:8787`
   - Railway: `https://<your-app>.up.railway.app`
3. If the node was started with `FIELDLOG_LOCAL_TOKEN`, paste that token.
4. Tap **Test connection** (`GET /api/node/info`).
5. Leave **Auto-sync** on, or use **Sync now**. Enable **Wi-Fi only** to skip cellular.

Push sequence for each finalized local entry:

1. `POST /api/entries`
2. `POST /api/entries/{id}/chunks` for each chunk
3. `POST /api/entries/{id}/poster`
4. `POST /api/entries/{id}/finalize`

Pull uses `GET /api/entries`, `GET /api/sync/log`, and `GET /api/blocks/{sha256}`.

Standalone Talk to AI (no Mac required): save an OpenRouter or OpenAI-compatible key, base URL, and model. The phone does STT and TTS locally.

## Tests

```bash
flutter analyze
flutter test
```

Unit tests cover identity, CAS layout, Merkle roots, manifest signing, crash recovery, and the sync client (push, retry, pull) against an in-memory mock node. Widget tests cover the home screen, vault verification UI, voice companion, and settings.
