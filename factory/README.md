# FieldLog desktop review factory

This job builds a desktop experiment without applying the desktop policy to the network server. The only direct application change is support for the optional audio mode already expected by the entry API.

From this directory on macOS, use Python 3.11+, Rust, Git, Node 22+, curl and cached Cargo dependencies.

```sh
python3 -m unittest test_factory
python3 factory.py queue
python3 factory.py status
```

Each job copies src, web and Cargo inputs to .work, applies a scoped patch, checks reviewed hashes and runs offline Rust tests, a debug build and a temporary loopback server. Run cargo fetch --locked against the held candidate if needed after reviewing dependency changes. OSV receives public crate names and versions. The runner checks CISA KEV and writes a source archive and report under runs. Neither is published automatically.

Inspect changes before updating reviewed_base or reviewed_patch in jobs/adaptive.json. These hashes detect drift inside a trusted checkout. They are not a security boundary. Never run a queue from an untrusted branch. Optional agent jobs with an agent instruction instead of a patch require an explicit --agent flag, may incur usage and stop before compilation for source review. Use a disposable runner for external code.

## Desktop experiment

The candidate binds only to loopback. A single local user is trusted when allowlisting is disabled. With an allowlist, set FIELDLOG_INVITE_CODE. The shared code does not provide individual identity. The candidate restricts agent tools to list_field_logs and rejects foreign browser origins. Do not deploy this profile to a cloud service.

Set FIELDLOG_RT_DAILY_CENTS to a daily threshold in cents. Zero forces Economy. Unset disables the switch. Estimates use browser-reported Realtime token counts with a UTC reset and a rolling 1,024-ID duplicate check. These reports can be incomplete. This is not a billing cap. Economy routes streaming turns through configured text generation and local speech. STT, text and other endpoints may still incur charges. No seamless history transfer is guaranteed.

## Voice comparison

In voice-lab run npm ci and node test.mjs with Chrome installed. The test mocks API responses. For live use run npm start with a local ~/.config/fieldlog/env containing OPENAI_API_KEY and Kokoro installed at ~/.local/bin/kokoro-say. Keep the dashboard link private. Running trials sends the input to OpenAI and incurs charges. Record one clip, run both engines, score B and export JSON. Scores stay in browser storage. The exported scores exclude recordings and transcripts.

From factory run python3 factory.py run adaptive --measurements /path/to/voice-trials.json. Review thresholds are 20 distinct pairs, 80% estimated savings, 95% completion, mean quality of 4/5 and median time ratio at most 2. Scores are self-reported and isolated from live sessions. Missing evidence, advisories and incomplete feeds block promotion.

## Defensive review

Seven synthetic fixtures test whether static checks flag removed controls or a dummy secret. HTTP checks cover foreign origin denial, duplicate receipts, tier transitions and restart persistence. Static checks cannot prove that a control is effective. Review the diff independently before promotion. Remaining candidate findings include Chrono maintenance (RUSTSEC-2026-0543) and a curve25519-dalek backend advisory (RUSTSEC-2026-0620). Check the current run report for updates. No automatic release action is available.
