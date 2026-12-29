//! Local-first telemetry, structured logs, and audit trail.
//!
//! Privacy contract (hard rule): **no PHI/PII and no user content, ever.**
//! Events are a typed, allowlisted schema — there is no free-text field.
//! Command usage is recorded as a route template / command ID plus outcome
//! and duration only: never query strings, bodies, headers, raw arguments,
//! file paths, names, emails, IPs, or location. Any string that does enter
//! an event passes through [`scrub_text`] / [`sanitize_command`] first.
//!
//! Storage is a local append-only JSONL file under the data dir. Nothing is
//! shipped anywhere: there is no remote endpoint in this module. Retention
//! is permanent by owner decision — no automatic rotation or expiry.
//! Export and delete are manual operator actions only.
//!
//! Consent: telemetry is OFF by default. It turns on only via the dashboard
//! toggle (persisted in `telemetry/settings.json`) or
//! `FIELDLOG_TELEMETRY=local`. `FIELDLOG_TELEMETRY=off` is a kill switch
//! that overrides the persisted setting.

use chrono::{Datelike, TimeZone, Timelike, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    AppStart,
    HttpRequest,
    Audit,
    Log,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Success,
    ClientError,
    ServerError,
}

impl Outcome {
    pub fn from_status(status: u16) -> Self {
        match status {
            400..=499 => Outcome::ClientError,
            500..=599 => Outcome::ServerError,
            _ => Outcome::Success,
        }
    }
    pub fn is_error(&self) -> bool {
        !matches!(self, Outcome::Success)
    }
}

/// The complete allowlist of fields that may ever be recorded.
/// `deny_unknown_fields` makes any extra field a hard parse error, so a
/// future change cannot silently start collecting something new.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub ts_unix_ms: i64,
    pub kind: EventKind,
    /// Route template / command ID only, e.g. `GET /api/entries/{id}`.
    pub command: String,
    pub outcome: Outcome,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub status: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub duration_ms: Option<u64>,
    pub duration_bucket: String,
    pub app_version: String,
    pub os_family: String,
    /// Random per-boot ID; not derived from any user/device identity.
    pub session_id: String,
    /// Log level for `Log` events (`info`/`warn`/`error`); otherwise absent.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub level: Option<String>,
    /// For audit events: whether the outcome was directly observed
    /// (e.g. an HTTP response status), not merely delegated/assumed.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub verified: Option<bool>,
}

pub fn duration_bucket(duration_ms: Option<u64>) -> String {
    match duration_ms {
        None => "none".into(),
        Some(d) if d < 10 => "lt_10ms".into(),
        Some(d) if d < 100 => "10_100ms".into(),
        Some(d) if d < 1_000 => "100ms_1s".into(),
        Some(d) if d < 10_000 => "1_10s".into(),
        Some(_) => "gt_10s".into(),
    }
}

fn os_family() -> String {
    // Compile-time OS family only (e.g. "macos", "linux"). No hostname,
    // no device model/serial.
    std::env::consts::OS.to_string()
}

impl Event {
    fn base(kind: EventKind, command: &str, outcome: Outcome, session_id: &str) -> Self {
        Event {
            ts_unix_ms: Utc::now().timestamp_millis(),
            kind,
            command: sanitize_command(command),
            outcome,
            status: None,
            duration_ms: None,
            duration_bucket: duration_bucket(None),
            app_version: APP_VERSION.to_string(),
            os_family: os_family(),
            session_id: session_id.to_string(),
            level: None,
            verified: None,
        }
    }

    pub fn http(
        ts_unix_ms: i64,
        command: &str,
        status: u16,
        duration_ms: u64,
        session_id: &str,
    ) -> Self {
        let mut e = Self::base(
            EventKind::HttpRequest,
            command,
            Outcome::from_status(status),
            session_id,
        );
        e.ts_unix_ms = ts_unix_ms;
        e.status = Some(status);
        e.duration_ms = Some(duration_ms);
        e.duration_bucket = duration_bucket(Some(duration_ms));
        e
    }
}

// ---------------------------------------------------------------------------
// PHI/PII scrubber (defense in depth — events have no free-text field, but
// every string that enters an event passes through here first).
// ---------------------------------------------------------------------------

const STREET_SUFFIXES: &[&str] = &[
    "st", "street", "ave", "avenue", "rd", "road", "blvd", "boulevard", "ln", "lane", "dr",
    "drive", "ct", "court", "pl", "place", "hwy", "highway", "trl", "trail", "cir", "circle",
];

const LABELS: &[&str] = &[
    "mrn", "ssn", "dob", "phone", "email", "address", "name", "patient", "member", "account",
    "insurance", "diagnosis",
];

fn core(token: &str) -> &str {
    token.trim_matches(|c: char| !c.is_alphanumeric() && c != '@' && c != '-' && c != '/')
}

fn is_titlecase(token: &str) -> bool {
    let t = core(token);
    let mut chars = t.chars();
    match chars.next() {
        Some(first) if first.is_ascii_uppercase() => {
            t.len() >= 2 && chars.all(|c| c.is_ascii_lowercase())
        }
        _ => false,
    }
}

fn digit_count(s: &str) -> usize {
    s.chars().filter(|c| c.is_ascii_digit()).count()
}

fn looks_like_date(t: &str) -> bool {
    // 01/02/1980, 1980-01-02, 1.2.1980 style groupings.
    let groups: Vec<&str> = t.split(['/', '-', '.']).collect();
    groups.len() == 3
        && groups.iter().all(|g| !g.is_empty() && g.chars().all(|c| c.is_ascii_digit()))
        && digit_count(t) >= 6
}

fn looks_like_ipv4(t: &str) -> bool {
    let groups: Vec<&str> = t.split('.').collect();
    groups.len() == 4
        && groups
            .iter()
            .all(|g| !g.is_empty() && g.len() <= 3 && g.chars().all(|c| c.is_ascii_digit()))
}

/// Redact PHI/PII-like content from a string. Deliberately aggressive:
/// telemetry has no legitimate need for names, dates, numbers, addresses,
/// emails, phone numbers, IDs, URLs, IPs, or filesystem paths.
pub fn scrub_text(input: &str) -> String {
    let tokens: Vec<&str> = input.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let token = tokens[i];
        let c = core(token);
        let lower = c.to_ascii_lowercase();

        // Labelled values: "MRN: 1234567", "Patient: John Smith", ...
        if LABELS.contains(&lower.trim_end_matches(':')) {
            out.push("[redacted]".to_string());
            // Skip the label's value (up to two tokens for names/addresses).
            i += 1;
            let mut skipped = 0;
            while i < tokens.len() && skipped < 2 {
                let next = core(tokens[i]);
                if is_titlecase(next) || digit_count(next) > 0 || next.contains('@') {
                    i += 1;
                    skipped += 1;
                } else {
                    break;
                }
            }
            continue;
        }

        // Street address: <number> <words...> <suffix> [City]
        if !c.is_empty()
            && c.chars().all(|ch| ch.is_ascii_digit())
            && c.len() <= 6
            && tokens.len() > i + 2
        {
            let mut suffix_at = None;
            for j in (i + 1)..usize::min(i + 5, tokens.len()) {
                if STREET_SUFFIXES.contains(&core(tokens[j]).to_ascii_lowercase().as_str()) {
                    suffix_at = Some(j);
                    break;
                }
            }
            if let Some(j) = suffix_at {
                out.push("[redacted-address]".to_string());
                i = j + 1;
                // Swallow a following Titlecase city token too.
                if i < tokens.len() && is_titlecase(tokens[i]) {
                    i += 1;
                }
                continue;
            }
        }

        // Person name: two or more consecutive Titlecase words.
        if is_titlecase(token) && i + 1 < tokens.len() && is_titlecase(tokens[i + 1]) {
            out.push("[redacted-name]".to_string());
            while i < tokens.len() && is_titlecase(tokens[i]) {
                i += 1;
            }
            continue;
        }

        let redacted = if c.contains('@') && c.contains('.') {
            Some("[redacted-email]")
        } else if lower.starts_with("http://") || lower.starts_with("https://") {
            Some("[redacted-url]")
        } else if c.starts_with("/Users/")
            || c.starts_with("/home/")
            || c.starts_with("/private/")
            || c.starts_with("/var/")
            || c.starts_with("/tmp/")
            || (c.len() > 2 && c.as_bytes()[1] == b':' && c.as_bytes()[2] == b'\\')
        {
            Some("[redacted-path]")
        } else if looks_like_ipv4(c) {
            Some("[redacted-ip]")
        } else if looks_like_date(c) {
            Some("[redacted-date]")
        } else if digit_count(c) >= 7
            && c.chars()
                .all(|ch| ch.is_ascii_digit() || "-().+".contains(ch))
        {
            // Phone numbers, SSNs, MRNs, account numbers.
            Some("[redacted-number]")
        } else if digit_count(c) >= 6 && c.chars().filter(|ch| ch.is_ascii_alphabetic()).count() >= 1
        {
            // Alphanumeric IDs such as MRN1234567 / AB123456.
            Some("[redacted-id]")
        } else {
            None
        };

        match redacted {
            Some(r) => out.push(r.to_string()),
            None => out.push(token.to_string()),
        }
        i += 1;
    }
    out.join(" ")
}

/// Reduce a command/route identifier to a safe allowlisted form: scrubbed,
/// restricted charset, length-capped. Route templates such as
/// `GET /api/entries/{id}` pass through unchanged; anything resembling a
/// value (email, ID, path with user data) is redacted or dropped.
pub fn sanitize_command(input: &str) -> String {
    let scrubbed = scrub_text(input);
    let mut cleaned: String = scrubbed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || " /_:.{}-[]".contains(*c))
        .collect();
    cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.len() > 120 {
        cleaned.truncate(120);
    }
    if cleaned.is_empty() {
        "unknown".to_string()
    } else {
        cleaned
    }
}

// ---------------------------------------------------------------------------
// Local append-only store + consent control.
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize, Deserialize)]
struct Settings {
    enabled: bool,
}

pub struct Telemetry {
    dir: PathBuf,
    enabled: AtomicBool,
    /// `Some(true/false)` when FIELDLOG_TELEMETRY forces the state.
    env_override: Option<bool>,
    session_id: String,
    write_lock: Mutex<()>,
}

impl Telemetry {
    pub fn open(data_dir: &Path) -> Self {
        let env_override = match std::env::var("FIELDLOG_TELEMETRY") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "off" | "0" | "false" | "none" => Some(false),
                "local" | "on" | "1" | "true" => Some(true),
                _ => None,
            },
            Err(_) => None,
        };
        Self::open_with_override(data_dir, env_override)
    }

    pub fn open_with_override(data_dir: &Path, env_override: Option<bool>) -> Self {
        let dir = data_dir.join("telemetry");
        let persisted = std::fs::read_to_string(dir.join("settings.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Settings>(&s).ok())
            .map(|s| s.enabled)
            .unwrap_or(false); // opt-in: OFF by default
        Telemetry {
            dir,
            enabled: AtomicBool::new(env_override.unwrap_or(persisted)),
            env_override,
            session_id: uuid::Uuid::new_v4().to_string(),
            write_lock: Mutex::new(()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    pub fn env_override(&self) -> Option<bool> {
        self.env_override
    }

    /// Persist the operator's opt-in/opt-out. Returns the effective state.
    /// When the env kill switch/force is set it wins and this is a no-op
    /// for the effective state (the persisted preference is still saved).
    pub fn set_enabled(&self, enabled: bool) -> std::io::Result<bool> {
        std::fs::create_dir_all(&self.dir)?;
        let settings = Settings { enabled };
        std::fs::write(
            self.dir.join("settings.json"),
            serde_json::to_string(&settings).unwrap_or_else(|_| "{\"enabled\":false}".into()),
        )?;
        let effective = self.env_override.unwrap_or(enabled);
        self.enabled.store(effective, Ordering::Relaxed);
        // Audit the consent change itself (command ID only, no identity),
        // even when turning off, so the trail shows when collection stopped.
        let mut e = Event::base(
            EventKind::Audit,
            if enabled {
                "telemetry.enable"
            } else {
                "telemetry.disable"
            },
            Outcome::Success,
            &self.session_id,
        );
        e.verified = Some(true);
        self.append(&e);
        Ok(effective)
    }

    fn events_path(&self) -> PathBuf {
        self.dir.join("events.jsonl")
    }

    fn append(&self, event: &Event) {
        let Ok(line) = serde_json::to_string(event) else {
            return;
        };
        let _guard = self.write_lock.lock().unwrap_or_else(|p| p.into_inner());
        if std::fs::create_dir_all(&self.dir).is_err() {
            return;
        }
        // Append-only. No rotation, no expiry: retention is permanent.
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.events_path())
        {
            let _ = writeln!(f, "{line}");
        }
    }

    fn record(&self, event: Event) {
        if self.is_enabled() {
            self.append(&event);
        }
    }

    pub fn record_app_start(&self) {
        let mut e = Event::base(
            EventKind::AppStart,
            "app.start",
            Outcome::Success,
            &self.session_id,
        );
        e.verified = Some(true);
        self.record(e);
    }

    /// Record one HTTP request by route template only. Mutating requests
    /// additionally produce an audit entry whose `verified` flag reflects
    /// the directly observed response status; 5xx also produce a log entry.
    pub fn record_http(&self, method: &str, route_template: &str, status: u16, duration_ms: u64) {
        if !self.is_enabled() {
            return;
        }
        let command = format!("{method} {route_template}");
        self.append(&Event::http(
            Utc::now().timestamp_millis(),
            &command,
            status,
            duration_ms,
            &self.session_id,
        ));
        if matches!(method, "POST" | "PUT" | "PATCH" | "DELETE") {
            let mut audit = Event::base(
                EventKind::Audit,
                &command,
                Outcome::from_status(status),
                &self.session_id,
            );
            audit.status = Some(status);
            audit.duration_ms = Some(duration_ms);
            audit.duration_bucket = duration_bucket(Some(duration_ms));
            audit.verified = Some(true);
            self.append(&audit);
        }
        if status >= 500 {
            let mut log = Event::base(
                EventKind::Log,
                &command,
                Outcome::ServerError,
                &self.session_id,
            );
            log.status = Some(status);
            log.level = Some("error".to_string());
            self.append(&log);
        }
    }

    /// Record an allowlisted audit entry for a non-HTTP command (e.g.
    /// skydive: `skydive.{verb}.{status}`). The command ID is sanitized;
    /// callers must pass verb/outcome identifiers only — never raw command
    /// text, arguments, or user content.
    pub fn record_audit_command(
        &self,
        command: &str,
        success: bool,
        verified: bool,
        duration_ms: u64,
    ) {
        if !self.is_enabled() {
            return;
        }
        // Strict identifier shape only: anything else (spaces, uppercase,
        // free text) is refused outright rather than scrubbed-and-kept.
        let command = if !command.is_empty()
            && command
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "._-".contains(c))
        {
            command
        } else {
            "audit.invalid_command"
        };
        let mut e = Event::base(
            EventKind::Audit,
            command,
            if success {
                Outcome::Success
            } else {
                Outcome::ClientError
            },
            &self.session_id,
        );
        e.duration_ms = Some(duration_ms);
        e.duration_bucket = duration_bucket(Some(duration_ms));
        e.verified = Some(verified);
        self.append(&e);
    }

    pub fn read_events(&self) -> Vec<Event> {
        let Ok(content) = std::fs::read_to_string(self.events_path()) else {
            return Vec::new();
        };
        content
            .lines()
            .filter_map(|l| serde_json::from_str::<Event>(l).ok())
            .collect()
    }

    /// Manual export: the raw local JSONL (already PHI-free by schema).
    pub fn export_jsonl(&self) -> String {
        std::fs::read_to_string(self.events_path()).unwrap_or_default()
    }

    /// Manual delete only — never called automatically. Leaves a single
    /// audit entry recording that the operator purged the store.
    pub fn purge(&self) -> std::io::Result<()> {
        let _guard = self.write_lock.lock().unwrap_or_else(|p| p.into_inner());
        match std::fs::remove_file(self.events_path()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        drop(_guard);
        let mut e = Event::base(
            EventKind::Audit,
            "telemetry.purge",
            Outcome::Success,
            &self.session_id,
        );
        e.verified = Some(true);
        self.append(&e);
        Ok(())
    }

    pub fn summary(&self) -> Summary {
        let mut s = summarize_events(&self.read_events());
        s.enabled = self.is_enabled();
        s.env_override = self.env_override;
        s
    }
}

// ---------------------------------------------------------------------------
// Aggregation: top commands, error rate, latency, usage heat map.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct CommandStat {
    pub command: String,
    pub count: u64,
    pub errors: u64,
    pub avg_duration_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct HeatCell {
    /// 0 = Monday .. 6 = Sunday (UTC).
    pub weekday: u32,
    /// 0..=23 (UTC).
    pub hour: u32,
    pub command: String,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub enabled: bool,
    pub env_override: Option<bool>,
    pub total_events: u64,
    pub http_requests: u64,
    pub errors: u64,
    pub error_rate: f64,
    pub avg_duration_ms: f64,
    pub p95_duration_ms: u64,
    pub top_commands: Vec<CommandStat>,
    /// [weekday Mon..Sun][hour 0..23] request counts, UTC.
    pub heatmap: [[u64; 24]; 7],
    pub heatmap_by_command: Vec<HeatCell>,
    pub recent_audits: Vec<Event>,
    pub recent_logs: Vec<Event>,
}

pub fn summarize_events(events: &[Event]) -> Summary {
    let http: Vec<&Event> = events
        .iter()
        .filter(|e| e.kind == EventKind::HttpRequest)
        .collect();
    let errors = http.iter().filter(|e| e.outcome.is_error()).count() as u64;
    let mut durations: Vec<u64> = http.iter().filter_map(|e| e.duration_ms).collect();
    durations.sort_unstable();
    let avg_duration_ms = if durations.is_empty() {
        0.0
    } else {
        durations.iter().sum::<u64>() as f64 / durations.len() as f64
    };
    let p95_duration_ms = if durations.is_empty() {
        0
    } else {
        let idx = ((durations.len() as f64 * 0.95).ceil() as usize).saturating_sub(1);
        durations[idx.min(durations.len() - 1)]
    };

    // (count, errors, duration_sum, duration_n)
    let mut by_command: BTreeMap<&str, (u64, u64, u64, u64)> = BTreeMap::new();
    let mut heatmap = [[0u64; 24]; 7];
    let mut heat_by_command: BTreeMap<(u32, u32, &str), u64> = BTreeMap::new();
    for e in &http {
        let entry = by_command.entry(e.command.as_str()).or_default();
        entry.0 += 1;
        if e.outcome.is_error() {
            entry.1 += 1;
        }
        if let Some(d) = e.duration_ms {
            entry.2 += d;
            entry.3 += 1;
        }
        if let Some(dt) = Utc.timestamp_millis_opt(e.ts_unix_ms).single() {
            let weekday = dt.weekday().num_days_from_monday();
            let hour = dt.hour();
            heatmap[weekday as usize][hour as usize] += 1;
            *heat_by_command
                .entry((weekday, hour, e.command.as_str()))
                .or_default() += 1;
        }
    }

    let mut top_commands: Vec<CommandStat> = by_command
        .into_iter()
        .map(|(command, (count, errors, dur_sum, dur_n))| CommandStat {
            command: command.to_string(),
            count,
            errors,
            avg_duration_ms: if dur_n == 0 {
                0.0
            } else {
                dur_sum as f64 / dur_n as f64
            },
        })
        .collect();
    top_commands.sort_by(|a, b| b.count.cmp(&a.count).then(a.command.cmp(&b.command)));
    top_commands.truncate(50);

    let heatmap_by_command = heat_by_command
        .into_iter()
        .map(|((weekday, hour, command), count)| HeatCell {
            weekday,
            hour,
            command: command.to_string(),
            count,
        })
        .collect();

    let recent = |kind: EventKind| -> Vec<Event> {
        events
            .iter()
            .rev()
            .filter(|e| e.kind == kind)
            .take(50)
            .cloned()
            .collect()
    };

    Summary {
        enabled: false,
        env_override: None,
        total_events: events.len() as u64,
        http_requests: http.len() as u64,
        errors,
        error_rate: if http.is_empty() {
            0.0
        } else {
            errors as f64 / http.len() as f64
        },
        avg_duration_ms,
        p95_duration_ms,
        top_commands,
        heatmap,
        heatmap_by_command,
        recent_audits: recent(EventKind::Audit),
        recent_logs: recent(EventKind::Log),
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubber_removes_phi_like_fixtures() {
        let input = "Patient John Smith MRN: MRN-1234567 email john.smith@example.com \
                     phone 555-123-4567 DOB 01/02/1980 ssn 123-45-6789 \
                     address 123 Main Street Springfield ip 192.168.1.42 \
                     file /Users/johnsmith/notes/visit.txt \
                     url https://example.com/records?id=9876543";
        let out = scrub_text(input);
        for forbidden in [
            "John",
            "Smith",
            "1234567",
            "john.smith@example.com",
            "555-123-4567",
            "01/02/1980",
            "123-45-6789",
            "Main",
            "Springfield",
            "192.168.1.42",
            "johnsmith",
            "9876543",
            "example.com",
        ] {
            assert!(
                !out.contains(forbidden),
                "scrubbed output leaked {forbidden:?}: {out}"
            );
        }
    }

    #[test]
    fn scrubber_keeps_route_templates_and_command_ids() {
        assert_eq!(
            sanitize_command("GET /api/entries/{id}"),
            "GET /api/entries/{id}"
        );
        assert_eq!(sanitize_command("POST /api/agent/run"), "POST /api/agent/run");
        // A value smuggled into a command string is redacted.
        let out = sanitize_command("GET /api/entries/john.smith@example.com");
        assert!(!out.contains("john.smith"), "leaked email: {out}");
    }

    #[test]
    fn event_schema_is_allowlist_only() {
        let e = Event::http(0, "GET /api/entries/{id}", 200, 42, "session-1");
        let v = serde_json::to_value(&e).unwrap();
        let keys: std::collections::BTreeSet<&str> =
            v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        let expected: std::collections::BTreeSet<&str> = [
            "ts_unix_ms",
            "kind",
            "command",
            "outcome",
            "status",
            "duration_ms",
            "duration_bucket",
            "app_version",
            "os_family",
            "session_id",
        ]
        .into_iter()
        .collect();
        assert_eq!(keys, expected);

        // Any extra field (e.g. someone trying to add PHI) is rejected.
        let mut poisoned = v.clone();
        poisoned
            .as_object_mut()
            .unwrap()
            .insert("patient_name".into(), serde_json::json!("John Smith"));
        assert!(serde_json::from_value::<Event>(poisoned).is_err());
    }

    #[test]
    fn aggregation_top_commands_errors_latency_and_heatmap() {
        // 2026-12-21 is a Monday. 14:30 UTC -> weekday 0, hour 14.
        let monday_1430 = Utc
            .with_ymd_and_hms(2026, 12, 21, 14, 30, 0)
            .unwrap()
            .timestamp_millis();
        let tuesday_0900 = Utc
            .with_ymd_and_hms(2026, 12, 22, 9, 0, 0)
            .unwrap()
            .timestamp_millis();
        let events = vec![
            Event::http(monday_1430, "GET /api/entries", 200, 100, "s"),
            Event::http(monday_1430, "GET /api/entries", 200, 300, "s"),
            Event::http(monday_1430, "POST /api/agent/run", 500, 1000, "s"),
            Event::http(tuesday_0900, "GET /api/entries", 404, 50, "s"),
        ];
        let s = summarize_events(&events);
        assert_eq!(s.http_requests, 4);
        assert_eq!(s.errors, 2);
        assert!((s.error_rate - 0.5).abs() < f64::EPSILON);
        assert_eq!(s.top_commands[0].command, "GET /api/entries");
        assert_eq!(s.top_commands[0].count, 3);
        assert_eq!(s.top_commands[0].errors, 1);
        assert_eq!(s.heatmap[0][14], 3, "Monday 14:00 UTC cell");
        assert_eq!(s.heatmap[1][9], 1, "Tuesday 09:00 UTC cell");
        assert!(s
            .heatmap_by_command
            .iter()
            .any(|c| c.weekday == 0 && c.hour == 14 && c.command == "POST /api/agent/run" && c.count == 1));
        assert_eq!(s.p95_duration_ms, 1000);
    }

    #[test]
    fn store_is_opt_in_persists_and_purges_manually() {
        let dir = std::env::temp_dir().join(format!("fieldlog-telemetry-test-{}", uuid::Uuid::new_v4()));
        // Default: OFF (opt-in), records nothing.
        let t = Telemetry::open_with_override(&dir, None);
        assert!(!t.is_enabled());
        t.record_http("GET", "/api/entries", 200, 10);
        assert_eq!(t.summary().http_requests, 0);

        // Opt in: persisted across reopen; mutating request adds an audit.
        assert!(t.set_enabled(true).unwrap());
        t.record_http("POST", "/api/entries", 201, 25);
        t.record_http("GET", "/api/entries/{id}", 500, 25);
        let s = t.summary();
        assert_eq!(s.http_requests, 2);
        assert_eq!(s.errors, 1);
        assert_eq!(s.recent_audits.len(), 2); // telemetry.enable + POST audit
        assert_eq!(s.recent_logs.len(), 1); // 5xx log entry
        assert!(t.export_jsonl().contains("/api/entries"));

        let reopened = Telemetry::open_with_override(&dir, None);
        assert!(reopened.is_enabled(), "consent persisted");

        // Env kill switch overrides persisted consent.
        let killed = Telemetry::open_with_override(&dir, Some(false));
        assert!(!killed.is_enabled());

        // Manual purge removes history, leaving only the purge audit entry.
        reopened.purge().unwrap();
        let after = reopened.summary();
        assert_eq!(after.http_requests, 0);
        assert_eq!(after.total_events, 1);
        assert_eq!(after.recent_audits[0].command, "telemetry.purge");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skydive_audit_command_contains_no_raw_text_or_phi() {
        let dir =
            std::env::temp_dir().join(format!("fieldlog-telemetry-test-{}", uuid::Uuid::new_v4()));
        let t = Telemetry::open_with_override(&dir, Some(true));
        // Even if a caller smuggled user content into the command ID, the
        // sanitizer must strip it; legitimate skydive IDs pass through.
        t.record_audit_command("skydive.type.dry_run", true, true, 12);
        t.record_audit_command(
            "skydive.type.Patient John Smith MRN 1234567",
            false,
            true,
            3,
        );
        let exported = t.export_jsonl();
        assert!(exported.contains("skydive.type.dry_run"));
        for forbidden in ["John", "Smith", "1234567", "Patient"] {
            assert!(
                !exported.contains(forbidden),
                "audit export leaked {forbidden:?}: {exported}"
            );
        }
        let audits: Vec<_> = t
            .read_events()
            .into_iter()
            .filter(|e| e.kind == EventKind::Audit)
            .collect();
        assert_eq!(audits.len(), 2);
        assert_eq!(audits[0].verified, Some(true));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
