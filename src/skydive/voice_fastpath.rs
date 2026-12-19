//! Adaptive EnergyVAD, zero-latency InstantGrammar, pinned SHA-256 LocalSttCatalog,
//! and PartialIntentTracker.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// 1. Adaptive EnergyVAD
// ---------------------------------------------------------------------------

/// Compute RMS level in dBFS for 16-bit signed PCM samples.
/// Returns `-120.0` for empty or all-zero buffers.
pub fn rms_dbfs(pcm_i16: &[i16]) -> f64 {
    if pcm_i16.is_empty() {
        return -120.0;
    }
    let acc: f64 = pcm_i16
        .iter()
        .map(|&s| {
            let v = s as f64;
            v * v
        })
        .sum::<f64>()
        / (pcm_i16.len() as f64);
    if acc <= 0.0 {
        return -120.0;
    }
    20.0 * (acc.sqrt() / 32768.0).log10()
}

/// Event emitted by [`EnergyVad`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VadEvent {
    Start { t: f64 },
    Speech { pcm: Vec<i16>, t: f64 },
    End { pcm: Vec<i16>, t: f64 },
}

impl VadEvent {
    /// Stream timestamp in seconds when this event was emitted.
    pub fn t(&self) -> f64 {
        match self {
            VadEvent::Start { t } => *t,
            VadEvent::Speech { t, .. } => *t,
            VadEvent::End { t, .. } => *t,
        }
    }

    /// Accumulated PCM samples attached to this event (empty for `Start`).
    pub fn pcm(&self) -> &[i16] {
        match self {
            VadEvent::Start { .. } => &[],
            VadEvent::Speech { pcm, .. } => pcm,
            VadEvent::End { pcm, .. } => pcm,
        }
    }
}

const PRE_ROLL_CHUNKS: usize = 10;

/// Energy-based Voice Activity Detector with adaptive noise floor, pre-roll
/// ring buffer, and hangover smoothing.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    pub rate: u32,
    pub margin_db: f64,
    pub min_db: f64,
    pub start_ms: u32,
    pub hangover_ms: u32,
    pub max_utterance_s: f64,
    pub noise_db: f64,
    voiced_samples: usize,
    silent_samples: usize,
    active: bool,
    buf: Vec<i16>,
    pre: VecDeque<Vec<i16>>,
    total_samples: u64,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self {
            rate: 16_000,
            margin_db: 12.0,
            min_db: -45.0,
            start_ms: 90,
            hangover_ms: 500,
            max_utterance_s: 20.0,
            noise_db: -60.0,
            voiced_samples: 0,
            silent_samples: 0,
            active: false,
            buf: Vec::new(),
            pre: VecDeque::with_capacity(PRE_ROLL_CHUNKS),
            total_samples: 0,
        }
    }
}

impl EnergyVad {
    /// Create an `EnergyVad` with default parameters (16 kHz, 90 ms start, 500 ms hangover).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an `EnergyVad` configured for a specific sample rate.
    pub fn with_rate(rate: u32) -> Self {
        Self {
            rate: rate.max(1),
            ..Self::default()
        }
    }

    /// Duration of trailing silence in milliseconds during an active utterance.
    pub fn silence_ms(&self) -> f64 {
        (self.silent_samples as f64) * 1000.0 / (self.rate.max(1) as f64)
    }

    /// Whether an utterance is currently active.
    pub fn is_active(&self) -> bool {
        self.active
    }

    fn current_t(&self) -> f64 {
        (self.total_samples as f64) / (self.rate.max(1) as f64)
    }

    /// Feed a chunk of 16-bit PCM samples and return any emitted VAD events.
    pub fn feed(&mut self, samples: &[i16]) -> Vec<VadEvent> {
        if samples.is_empty() {
            return Vec::new();
        }
        let n = samples.len();
        self.total_samples += n as u64;
        let db = rms_dbfs(samples);
        let threshold = self.min_db.max(self.noise_db + self.margin_db);
        let voiced = db > threshold;

        if !voiced && !self.active {
            self.noise_db = 0.95 * self.noise_db + 0.05 * db;
        }

        let t = self.current_t();
        let mut out = Vec::new();

        if !self.active {
            if self.pre.len() >= PRE_ROLL_CHUNKS {
                self.pre.pop_front();
            }
            self.pre.push_back(samples.to_vec());
            self.voiced_samples = if voiced { self.voiced_samples + n } else { 0 };
            if (self.voiced_samples as u64) * 1000 >= (self.start_ms as u64) * (self.rate as u64) {
                self.active = true;
                self.silent_samples = 0;
                self.buf.clear();
                for chunk in &self.pre {
                    self.buf.extend_from_slice(chunk);
                }
                out.push(VadEvent::Start { t });
            }
            return out;
        }

        self.buf.extend_from_slice(samples);
        self.silent_samples = if voiced { 0 } else { self.silent_samples + n };
        out.push(VadEvent::Speech {
            pcm: self.buf.clone(),
            t,
        });

        let hangover_reached =
            (self.silent_samples as u64) * 1000 >= (self.hangover_ms as u64) * (self.rate as u64);
        let max_len_reached = (self.buf.len() as f64) / (self.rate as f64) >= self.max_utterance_s;

        if hangover_reached || max_len_reached {
            let final_pcm = std::mem::take(&mut self.buf);
            out.push(VadEvent::End { pcm: final_pcm, t });
            self.active = false;
            self.voiced_samples = 0;
            self.pre.clear();
        }

        out
    }

    /// Flush any in-progress utterance at end-of-stream.
    pub fn flush(&mut self) -> Option<VadEvent> {
        if self.active && !self.buf.is_empty() {
            self.active = false;
            self.voiced_samples = 0;
            self.pre.clear();
            let pcm = std::mem::take(&mut self.buf);
            Some(VadEvent::End {
                pcm,
                t: self.current_t(),
            })
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-latency InstantGrammar
// ---------------------------------------------------------------------------

pub const REPEAT_WINDOW_S: f64 = 15.0;
pub const NOTCH_PX: i32 = 120;
pub const DEFAULT_NOTCHES: i32 = 3;
pub const MAX_NOTCHES: i32 = 30;
pub const MAX_OPEN_CHARS: usize = 60;
pub const PAGE_FRACTION: f64 = 0.85;
pub const MAX_PAGES: i32 = 10;
pub const MAX_TYPE_CHARS: usize = 2000;

/// Matched zero-latency instant intent parsed before any LLM call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InstantIntent {
    Open { name: String },
    Scroll { dx: i32, dy: i32, pages: f64 },
    Press { keys: Vec<String> },
    Click { button: String, count: u32 },
    Type { text: String },
    Repeat { dx: i32, dy: i32, scale: f64 },
}

const TASKY_WORDS: &[&str] = &[
    "and", "then", "in", "into", "on", "onto", "to", "with", "for", "from", "at", "about",
    "after", "before", "until", "so", "that", "which", "if",
];

const ARTICLES: &[&str] = &["a", "an", "the", "my", "some", "this", "that", "new"];

const OPEN_BLOCKED_NAMES: &[&str] = &[
    "tab",
    "window",
    "it",
    "this",
    "that",
    "up",
    "a new tab",
    "new tab",
];

fn has_tasky_content(s: &str) -> bool {
    if s.chars().any(|c| matches!(c, ',' | ';' | ':' | '!' | '?')) {
        return true;
    }
    for word in split_alnum_words(s) {
        if TASKY_WORDS.contains(&word.as_str()) {
            return true;
        }
    }
    false
}

fn starts_with_article(s: &str) -> bool {
    let first = s
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .find(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase());
    matches!(first.as_deref(), Some(w) if ARTICLES.contains(&w))
}

fn split_alnum_words(s: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn is_valid_open_name(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            c.is_alphanumeric() || matches!(c, '_' | ' ' | '.' | '\'' | '&' | '+' | '~' | '/' | '-')
        })
}

fn clean_utterance(text: &str) -> String {
    let mut s = text.trim().replace('’', "'");
    let mut had_question_prefix = false;

    // Strip polite prefixes repeatedly (case-insensitive).
    loop {
        let lower = s.to_ascii_lowercase();
        let mut stripped = None;
        for prefix in &[
            "please",
            "hey fieldlog",
            "hey openskydive",
            "openskydive",
            "can you",
            "could you",
        ] {
            if let Some(rest) = lower.strip_prefix(prefix) {
                let first_char = rest.chars().next();
                let valid_sep = match *prefix {
                    "hey fieldlog" | "hey openskydive" | "openskydive" => {
                        matches!(first_char, Some(c) if c == ',' || c.is_whitespace())
                    }
                    _ => matches!(first_char, Some(c) if c.is_whitespace()),
                };
                if valid_sep {
                    if *prefix == "can you" || *prefix == "could you" {
                        had_question_prefix = true;
                    }
                    let tail = &s[prefix.len()..];
                    let trimmed = tail.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
                    stripped = Some(trimmed.to_string());
                    break;
                }
            }
        }
        match stripped {
            Some(next) => s = next,
            None => break,
        }
    }

    // Strip trailing `please` with optional comma and trailing `.` / `!` / `?`.
    let trimmed_end = s.trim_end_matches(|c: char| matches!(c, '.' | '!' | '?') || c.is_whitespace());
    let lower_end = trimmed_end.to_ascii_lowercase();
    if let Some(prefix_len) = lower_end.strip_suffix("please").map(|p| p.len()) {
        let before = &trimmed_end[..prefix_len];
        if before.ends_with(|c: char| c.is_whitespace()) {
            let without_please = before.trim_end().trim_end_matches(',').trim_end();
            s = without_please.to_string();
        }
    }

    s.trim_end_matches(|c: char| {
        c == ' ' || c == '.' || c == '!' || (had_question_prefix && c == '?')
    })
    .trim()
    .to_string()
}

fn unquote_instant(s: &str) -> Option<&str> {
    let s = s.trim();
    let mut chars = s.chars();
    let first = chars.next()?;
    let last = chars.next_back()?;
    if (first == '"' && last == '"')
        || (first == '\'' && last == '\'')
        || (first == '“' && (last == '”' || last == '“'))
    {
        let start = first.len_utf8();
        let end = s.len() - last.len_utf8();
        Some(&s[start..end])
    } else {
        None
    }
}

fn strip_ci_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn strip_ci_suffix<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    if s.len() >= suffix.len() && s[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix) {
        Some(&s[..s.len() - suffix.len()])
    } else {
        None
    }
}

fn parse_word_number(token: &str) -> Option<i32> {
    match token {
        "a" | "one" | "1" => Some(1),
        "two" | "2" => Some(2),
        "three" | "3" => Some(3),
        "four" | "4" => Some(4),
        "five" | "5" => Some(5),
        _ => {
            if token.len() <= 2 && token.bytes().all(|b| b.is_ascii_digit()) {
                token.parse::<i32>().ok()
            } else {
                None
            }
        }
    }
}

fn parse_page_scroll(low: &str) -> Option<InstantIntent> {
    let tokens: Vec<&str> = low.split_whitespace().collect();
    if tokens.len() < 4 {
        return None;
    }
    if !matches!(tokens[0], "scroll" | "go" | "move") {
        return None;
    }
    let sign = match tokens[1] {
        "up" => -1.0,
        "down" => 1.0,
        _ => return None,
    };
    let last = *tokens.last()?;
    if !matches!(last, "page" | "pages" | "screen" | "screens") {
        return None;
    }
    let mut mid = &tokens[2..tokens.len() - 1];
    if mid.first() == Some(&"by") {
        mid = &mid[1..];
    }
    if mid.is_empty() {
        return None;
    }
    if mid[0] == "half" {
        let rest = &mid[1..];
        let valid_tail = rest.is_empty() || rest == ["a"] || rest == ["of", "a"];
        if valid_tail {
            return Some(InstantIntent::Scroll {
                dx: 0,
                dy: 0,
                pages: sign * 0.5,
            });
        }
        return None;
    }
    let n = parse_word_number(mid[0])?;
    if !(1..=MAX_PAGES).contains(&n) {
        return None;
    }
    let rest = &mid[1..];
    let valid_adj = rest.is_empty() || (rest.len() == 1 && matches!(rest[0], "full" | "whole" | "entire"));
    if !valid_adj {
        return None;
    }
    Some(InstantIntent::Scroll {
        dx: 0,
        dy: 0,
        pages: sign * (n as f64),
    })
}

fn parse_notch_scroll(low: &str) -> Option<InstantIntent> {
    let tokens: Vec<&str> = low.split_whitespace().collect();
    if tokens.len() < 2 || tokens[0] != "scroll" {
        return None;
    }
    let sign = match tokens[1] {
        "up" => -1,
        "down" => 1,
        _ => return None,
    };
    let rest = &tokens[2..];
    if rest.is_empty() {
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: sign * DEFAULT_NOTCHES * NOTCH_PX,
            pages: 0.0,
        });
    }
    if rest == ["a", "lot"] {
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: sign * 8 * NOTCH_PX,
            pages: 0.0,
        });
    }
    if rest == ["more"] {
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: sign * DEFAULT_NOTCHES * NOTCH_PX,
            pages: 0.0,
        });
    }
    if rest == ["a", "little"] || rest == ["a", "bit"] || rest == ["a", "little", "bit"] {
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: sign * NOTCH_PX,
            pages: 0.0,
        });
    }

    let num_slice = if rest.first() == Some(&"by") {
        &rest[1..]
    } else {
        rest
    };
    if num_slice.is_empty() || num_slice.len() > 2 {
        return None;
    }
    let num_tok = num_slice[0];
    if !(1..=3).contains(&num_tok.len()) || !num_tok.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let notches = num_tok.parse::<i32>().ok()?;
    if !(1..=MAX_NOTCHES).contains(&notches) {
        return None;
    }
    if num_slice.len() == 2 && !matches!(num_slice[1], "times" | "notches" | "steps" | "lines") {
        return None;
    }
    Some(InstantIntent::Scroll {
        dx: 0,
        dy: sign * notches * NOTCH_PX,
        pages: 0.0,
    })
}

fn parse_another_page(low: &str) -> Option<bool> {
    let tokens: Vec<&str> = low.split_whitespace().collect();
    if tokens == ["another"] || tokens == ["another", "one"] {
        return Some(false);
    }
    let rest = if tokens.first() == Some(&"another") || tokens.first() == Some(&"next") {
        &tokens[1..]
    } else if tokens.len() >= 2 && tokens[0] == "one" && tokens[1] == "more" {
        &tokens[2..]
    } else {
        return None;
    };
    let tail = if rest.first() == Some(&"full") {
        &rest[1..]
    } else {
        rest
    };
    if tail == ["page"] || tail == ["screen"] {
        Some(true)
    } else {
        None
    }
}

fn parse_tab(low: &str) -> Option<&'static str> {
    let tokens: Vec<&str> = low.split_whitespace().collect();
    let mut i = 0;
    if tokens.get(i..i + 2) == Some(&["go", "to"][..])
        || tokens.get(i..i + 2) == Some(&["switch", "to"][..])
    {
        i += 2;
    }
    if tokens.get(i) == Some(&"the") {
        i += 1;
    }
    let rem = &tokens[i..];
    if rem.len() == 2 && rem[1] == "tab" {
        match rem[0] {
            "next" => Some("next"),
            "previous" | "prev" => Some("previous"),
            _ => None,
        }
    } else {
        None
    }
}

fn parse_click(low: &str) -> Option<(&'static str, u32)> {
    let tokens: Vec<&str> = low.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    let (btn, cnt, used) = match tokens[0] {
        "click" => ("left", 1, 1),
        "doubleclick" | "double-click" => ("left", 2, 1),
        "rightclick" | "right-click" => ("right", 1, 1),
        "double" if tokens.get(1) == Some(&"click") => ("left", 2, 2),
        "right" if tokens.get(1) == Some(&"click") => ("right", 1, 2),
        _ => return None,
    };
    let tail = &tokens[used..];
    if tail.is_empty()
        || (tail.len() == 1 && matches!(tail[0], "here" | "there" | "it" | "that"))
    {
        Some((btn, cnt))
    } else {
        None
    }
}

fn parse_repeat(low: &str) -> Option<f64> {
    let tokens: Vec<&str> = low.split_whitespace().collect();
    if matches!(
        tokens.as_slice(),
        ["again"]
            | ["once", "more"]
            | ["one", "more", "time"]
            | ["keep", "going"]
            | ["keep", "scrolling"]
            | ["scroll", "more"]
            | ["more"]
    ) {
        return Some(1.0);
    }
    let mut rem = tokens.as_slice();
    if rem.first() == Some(&"a") {
        rem = &rem[1..];
    }
    if rem.len() >= 2 && matches!(rem[0], "little" | "tiny" | "bit" | "wee") {
        let tail = &rem[1..];
        if tail == ["more"] || tail == ["bit", "more"] {
            return Some(0.5);
        }
    }
    None
}

fn normalize_key(name: &str) -> Option<&'static str> {
    let k = name.trim().to_ascii_lowercase();
    if k.is_empty() {
        return None;
    }
    let mapped = match k.as_str() {
        "a" => "a",
        "b" => "b",
        "c" => "c",
        "d" => "d",
        "e" => "e",
        "f" => "f",
        "g" => "g",
        "h" => "h",
        "i" => "i",
        "j" => "j",
        "k" => "k",
        "l" => "l",
        "m" => "m",
        "n" => "n",
        "o" => "o",
        "p" => "p",
        "q" => "q",
        "r" => "r",
        "s" => "s",
        "t" => "t",
        "u" => "u",
        "v" => "v",
        "w" => "w",
        "x" => "x",
        "y" => "y",
        "z" => "z",
        "0" => "0",
        "1" => "1",
        "2" => "2",
        "3" => "3",
        "4" => "4",
        "5" => "5",
        "6" => "6",
        "7" => "7",
        "8" => "8",
        "9" => "9",
        "=" | "equal" | "equals" => "=",
        "+" | "plus" => "+",
        "-" | "minus" => "-",
        "]" => "]",
        "[" => "[",
        "'" | "quote" => "'",
        ";" | "semicolon" => ";",
        "\\" | "backslash" => "\\",
        "," | "comma" => ",",
        "/" | "slash" => "/",
        "." | "period" => ".",
        "`" | "backtick" | "grave" => "`",
        "return" | "enter" | "ret" | "↩" => "return",
        "tab" => "tab",
        "space" | "spacebar" => "space",
        "delete" | "backspace" | "bksp" => "delete",
        "escape" | "esc" => "escape",
        "forwarddelete" | "del" => "forwarddelete",
        "home" => "home",
        "end" => "end",
        "pageup" | "pgup" | "page_up" => "pageup",
        "pagedown" | "pgdn" | "page_down" => "pagedown",
        "left" | "arrowleft" => "left",
        "right" | "arrowright" => "right",
        "up" | "arrowup" => "up",
        "down" | "arrowdown" => "down",
        "help" => "help",
        "capslock" => "capslock",
        "f1" => "f1",
        "f2" => "f2",
        "f3" => "f3",
        "f4" => "f4",
        "f5" => "f5",
        "f6" => "f6",
        "f7" => "f7",
        "f8" => "f8",
        "f9" => "f9",
        "f10" => "f10",
        "f11" => "f11",
        "f12" => "f12",
        "volumeup" => "volumeup",
        "volumedown" => "volumedown",
        "mute" => "mute",
        "cmd" | "command" | "meta" | "super" | "win" | "⌘" => "cmd",
        "shift" | "⇧" => "shift",
        "option" | "alt" | "opt" | "⌥" => "option",
        "control" | "ctrl" | "ctl" | "⌃" => "control",
        "fn" => "fn",
        "rightcmd" | "rightwin" => "rightcmd",
        "rightshift" => "rightshift",
        "rightoption" | "rightalt" => "rightoption",
        "rightcontrol" | "rightctrl" => "rightcontrol",
        _ => return None,
    };
    Some(mapped)
}

fn parse_combo_str(combo: &str) -> Option<Vec<String>> {
    let text = combo.trim();
    if text == "+" || text.is_empty() {
        return None;
    }
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let mut parts: Vec<&str> = compact.split('+').collect();
    if parts.last() == Some(&"") && compact.ends_with("++") && parts.len() >= 2 {
        parts.pop();
        *parts.last_mut()? = "+";
    }
    let mut keys = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        keys.push(normalize_key(part)?.to_string());
    }
    if keys.is_empty() {
        None
    } else {
        Some(keys)
    }
}

fn parse_press_rest(rest: &str) -> Option<Vec<String>> {
    let mut chord = rest.trim();
    if let Some(after) = strip_ci_prefix(chord, "the ") {
        chord = after.trim_start();
    }
    for suffix in &[" keys", " key"] {
        if let Some(before) = strip_ci_suffix(chord, suffix) {
            chord = before.trim_end();
            break;
        }
    }
    let words: Vec<String> = if let Some(stem) = chord.strip_suffix('+').map(|s| s.trim_end()) {
        if let Some(stem_before_plus) = stem.strip_suffix('+') {
            let mut w: Vec<String> = stem_before_plus
                .replace('+', " ")
                .split_whitespace()
                .map(str::to_string)
                .collect();
            if !w.is_empty() {
                w.push("+".to_string());
            }
            w
        } else {
            Vec::new()
        }
    } else {
        chord
            .replace('+', " ")
            .split_whitespace()
            .map(str::to_string)
            .collect()
    };

    if words.is_empty() || words.len() > 5 {
        return None;
    }
    parse_combo_str(&words.join("+"))
}

/// Match a voice transcript against the zero-latency instant grammar.
/// Returns `None` if the phrase is task-like or unrecognized and should go to the LLM.
pub fn match_instant(
    text: &str,
    last_scroll: Option<(f64, i32, i32)>,
    now_secs: Option<f64>,
    platform: &str,
) -> Option<InstantIntent> {
    if text.trim().contains('\n') || text.len() > MAX_TYPE_CHARS + 16 {
        return None;
    }
    let s = clean_utterance(text);
    if s.is_empty() {
        return None;
    }
    let low = s.to_ascii_lowercase();
    let (verb_raw, rest_raw) = match s.split_once(' ') {
        Some((v, r)) => (v, r.trim()),
        None => (s.as_str(), ""),
    };
    let verb = verb_raw.to_ascii_lowercase();

    if verb == "type" && !rest_raw.is_empty() {
        let body = if let Some(q) = unquote_instant(rest_raw) {
            q
        } else {
            if starts_with_article(rest_raw) || has_tasky_content(rest_raw) {
                return None;
            }
            rest_raw
        };
        if body.is_empty()
            || body.len() > MAX_TYPE_CHARS
            || body.contains('\n')
            || body.chars().any(|c| c.is_control())
        {
            return None;
        }
        return Some(InstantIntent::Type {
            text: body.to_string(),
        });
    }

    if verb == "open" && !rest_raw.is_empty() {
        let mut name = rest_raw;
        for prefix in &["the ", "my "] {
            if let Some(after) = strip_ci_prefix(name, prefix) {
                name = after.trim_start();
                break;
            }
        }
        for suffix in &[" application", " app"] {
            if let Some(before) = strip_ci_suffix(name, suffix) {
                name = before.trim_end();
                break;
            }
        }
        if let Some(before) = strip_ci_suffix(name, " folder") {
            name = before.trim_end();
        }

        if name.is_empty()
            || name.len() > MAX_OPEN_CHARS
            || name.split_whitespace().count() > 4
            || !is_valid_open_name(name)
            || starts_with_article(name)
            || has_tasky_content(name)
            || OPEN_BLOCKED_NAMES.contains(&name.to_ascii_lowercase().as_str())
        {
            return None;
        }
        return Some(InstantIntent::Open {
            name: name.to_string(),
        });
    }

    if let Some(intent) = parse_notch_scroll(&low) {
        return Some(intent);
    }
    if let Some(intent) = parse_page_scroll(&low) {
        return Some(intent);
    }
    if low == "page up" {
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: 0,
            pages: -1.0,
        });
    }
    if low == "page down" {
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: 0,
            pages: 1.0,
        });
    }

    if let Some(has_page_word) = parse_another_page(&low) {
        if let (Some((t, dx, dy)), Some(now)) = (last_scroll, now_secs) {
            let dt = now - t;
            if (0.0..=REPEAT_WINDOW_S).contains(&dt) && (dx != 0 || dy != 0) {
                return Some(InstantIntent::Repeat { dx, dy, scale: 1.0 });
            }
        }
        if !has_page_word {
            return None;
        }
        return Some(InstantIntent::Scroll {
            dx: 0,
            dy: 0,
            pages: 1.0,
        });
    }

    if let Some(dir) = parse_tab(&low) {
        let keys = if dir == "next" {
            vec!["control".to_string(), "tab".to_string()]
        } else {
            vec![
                "control".to_string(),
                "shift".to_string(),
                "tab".to_string(),
            ]
        };
        return Some(InstantIntent::Press { keys });
    }

    if low == "zoom in" || low == "zoom out" {
        let is_macos = if platform.is_empty() {
            cfg!(target_os = "macos")
        } else {
            platform.eq_ignore_ascii_case("macos") || platform.eq_ignore_ascii_case("darwin")
        };
        let modifier = if is_macos { "cmd" } else { "control" };
        let key = if low == "zoom in" { "=" } else { "-" };
        return Some(InstantIntent::Press {
            keys: vec![modifier.to_string(), key.to_string()],
        });
    }

    if verb == "press" && !rest_raw.is_empty() {
        if let Some(keys) = parse_press_rest(rest_raw) {
            return Some(InstantIntent::Press { keys });
        }
    }

    if let Some((button, count)) = parse_click(&low) {
        return Some(InstantIntent::Click {
            button: button.to_string(),
            count,
        });
    }

    if let Some(scale) = parse_repeat(&low) {
        if let (Some((t, dx, dy)), Some(now)) = (last_scroll, now_secs) {
            let dt = now - t;
            if (0.0..=REPEAT_WINDOW_S).contains(&dt) && (dx != 0 || dy != 0) {
                return Some(InstantIntent::Repeat { dx, dy, scale });
            }
        }
    }

    None
}

fn quote_dsl_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn scaled_delta(v: i32, k: f64) -> i32 {
    if v == 0 {
        return 0;
    }
    let mag = ((v.unsigned_abs() as f64) * k).round() as i32;
    mag.max(40) * v.signum()
}

/// Format an [`InstantIntent`] into an executable Skydive DSL command line.
pub fn intent_to_command_line(
    intent: &InstantIntent,
    cursor_x: i32,
    cursor_y: i32,
    frame_h: i32,
) -> String {
    match intent {
        InstantIntent::Open { name } => format!("open {}", quote_dsl_string(name)),
        InstantIntent::Scroll { dx, dy, pages } => {
            let resolved_dy = if *pages != 0.0 {
                let h = frame_h.max(1) as f64;
                let mag = (pages.abs() * h * PAGE_FRACTION).round() as i32;
                let sign = if *pages < 0.0 { -1 } else { 1 };
                mag.max(NOTCH_PX) * sign
            } else {
                *dy
            };
            format!("scroll {} {} {} {}", cursor_x, cursor_y, dx, resolved_dy)
        }
        InstantIntent::Repeat { dx, dy, scale } => {
            format!(
                "scroll {} {} {} {}",
                cursor_x,
                cursor_y,
                scaled_delta(*dx, *scale),
                scaled_delta(*dy, *scale)
            )
        }
        InstantIntent::Press { keys } => format!("press {}", keys.join("+")),
        InstantIntent::Type { text } => format!("type {}", quote_dsl_string(text)),
        InstantIntent::Click { button, count } => {
            if *count == 2 {
                format!("double {} {}", cursor_x, cursor_y)
            } else if button == "right" {
                format!("click {} {} right", cursor_x, cursor_y)
            } else if *count > 1 {
                format!("click {} {} {} x{}", cursor_x, cursor_y, button, count)
            } else if button != "left" {
                format!("click {} {} {}", cursor_x, cursor_y, button)
            } else {
                format!("click {} {}", cursor_x, cursor_y)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Pinned SHA-256 LocalSttCatalog
// ---------------------------------------------------------------------------

/// A single pinned model artifact file with expected byte size and SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalSttFile {
    pub local_name: String,
    pub remote_path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

/// Pinned local ONNX speech-to-text model manifest entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalSttModel {
    pub spec: String,
    pub folder: String,
    pub repo: String,
    pub revision: String,
    pub kind: String,
    pub variant: String,
    pub languages: Vec<String>,
    pub files: Vec<LocalSttFile>,
}

impl LocalSttModel {
    /// Resolve the HuggingFace download URL for a pinned file in this model.
    pub fn download_url(&self, file: &LocalSttFile) -> String {
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, file.remote_path
        )
    }

    /// Total expected download size in bytes across all pinned files.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size_bytes).sum()
    }
}

/// Catalog of pinned local STT models (`parakeet:v3`, `canary:180m-flash`,
/// `whisper:small`, `whisper:turbo`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalSttCatalog {
    models: Vec<LocalSttModel>,
}

impl Default for LocalSttCatalog {
    fn default() -> Self {
        Self::pinned()
    }
}

impl LocalSttCatalog {
    pub const DEFAULT_SPEC: &'static str = "parakeet:v3";

    /// Construct the pinned manifest matching `openskydive/audio/local_speech.py`.
    pub fn pinned() -> Self {
        let file = |local_name: &str, remote_path: &str, size_bytes: u64, sha256: &str| {
            LocalSttFile {
                local_name: local_name.to_string(),
                remote_path: remote_path.to_string(),
                size_bytes,
                sha256: sha256.to_string(),
            }
        };

        Self {
            models: vec![
                LocalSttModel {
                    spec: "parakeet:v3".to_string(),
                    folder: "parakeet-tdt-0.6b-v3-int8".to_string(),
                    repo: "istupakov/parakeet-tdt-0.6b-v3-onnx".to_string(),
                    revision: "676e7dfc730a954fba4463b3c03611ab513fa273".to_string(),
                    kind: "nemo-conformer-tdt".to_string(),
                    variant: "int8".to_string(),
                    languages: Vec::new(),
                    files: vec![
                        file(
                            "config.json",
                            "config.json",
                            131,
                            "7bca5613d27a6afbd685bc7fed04a216e75370c5e62db1d14dbd97bbdc8b29cd",
                        ),
                        file(
                            "vocab.txt",
                            "vocab.txt",
                            93_939,
                            "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
                        ),
                        file(
                            "decoder_joint-model.int8.onnx",
                            "decoder_joint-model.int8.onnx",
                            18_202_004,
                            "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
                        ),
                        file(
                            "encoder-model.int8.onnx",
                            "encoder-model.int8.onnx",
                            652_183_999,
                            "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
                        ),
                    ],
                },
                LocalSttModel {
                    spec: "canary:180m-flash".to_string(),
                    folder: "canary-180m-flash-mix".to_string(),
                    repo: "istupakov/canary-180m-flash-onnx".to_string(),
                    revision: "a5a8427ca53ed2a2f3e7ef61b7bb5fe9c77b50cb".to_string(),
                    kind: "nemo-conformer-aed".to_string(),
                    variant: "mix".to_string(),
                    languages: vec![
                        "en".to_string(),
                        "de".to_string(),
                        "es".to_string(),
                        "fr".to_string(),
                    ],
                    files: vec![
                        file(
                            "config.json",
                            "config.json",
                            193,
                            "9aaa81c1b2c812b338e9ad4fbe008ce5e8f0dea54adcf7730b5409af0e494734",
                        ),
                        file(
                            "vocab.txt",
                            "vocab.txt",
                            53_555,
                            "2dae6fc7815f9640645e0c765522b278ee0cef49b482d91f6913e334628d3e77",
                        ),
                        file(
                            "decoder-model.mix.onnx",
                            "decoder-model.int8.onnx",
                            85_230_868,
                            "ee46ef52e0c998483814808e6fac5e7bb004e1356aadd478b237fb15798fc5bd",
                        ),
                        file(
                            "encoder-model.mix.onnx",
                            "encoder-model.onnx",
                            497_185_209,
                            "26bb3b5d51019dc52ab2896204e39544b1df38612c36a9f653db44380fa37bff",
                        ),
                    ],
                },
                LocalSttModel {
                    spec: "whisper:small".to_string(),
                    folder: "whisper-small-quantized".to_string(),
                    repo: "onnx-community/whisper-small".to_string(),
                    revision: "36050c46d777d46dc4b5f43f6d90574fc38f8732".to_string(),
                    kind: "whisper".to_string(),
                    variant: "quantized".to_string(),
                    languages: Vec::new(),
                    files: vec![
                        file(
                            "config.json",
                            "config.json",
                            2_227,
                            "457854d452f17661e197d74aee12b8e74fb75ba30ebfaa7426d0d61ea1e08a18",
                        ),
                        file(
                            "vocab.json",
                            "vocab.json",
                            1_036_584,
                            "50d6a919f0a0601d56a04eb583c780d18553aa388254ba3158eb6a00f13e2c1a",
                        ),
                        file(
                            "added_tokens.json",
                            "added_tokens.json",
                            34_604,
                            "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1",
                        ),
                        file(
                            "encoder_model_quantized.onnx",
                            "onnx/encoder_model_quantized.onnx",
                            92_326_160,
                            "a43a83f3c5361cd591cfa7c36f14b43cf7cb22f47a415cc14a8d557be800fa92",
                        ),
                        file(
                            "decoder_model_merged_quantized.onnx",
                            "onnx/decoder_model_merged_quantized.onnx",
                            156_750_845,
                            "ec07c3cbb64172c39791e26ee870a65ac22b458c36722bfe2776b3dbf741e0c9",
                        ),
                    ],
                },
                LocalSttModel {
                    spec: "whisper:turbo".to_string(),
                    folder: "whisper-large-v3-turbo-quantized".to_string(),
                    repo: "onnx-community/whisper-large-v3-turbo".to_string(),
                    revision: "360ebcde2559d60bb474678be3c1de9ef347d01a".to_string(),
                    kind: "whisper".to_string(),
                    variant: "quantized".to_string(),
                    languages: Vec::new(),
                    files: vec![
                        file(
                            "config.json",
                            "config.json",
                            1_332,
                            "35cd83669f75bc2867f3b3a4461850392d5e308cd6ea951c3700539883c28df1",
                        ),
                        file(
                            "vocab.json",
                            "vocab.json",
                            1_036_558,
                            "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387",
                        ),
                        file(
                            "added_tokens.json",
                            "added_tokens.json",
                            34_648,
                            "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0",
                        ),
                        file(
                            "encoder_model_quantized.onnx",
                            "onnx/encoder_model_quantized.onnx",
                            644_822_195,
                            "d2f853dc3254fdc0079f55dd4433ea716ac98ec5574d3b475f288f2a77cebba9",
                        ),
                        file(
                            "decoder_model_merged_quantized.onnx",
                            "onnx/decoder_model_merged_quantized.onnx",
                            439_936_716,
                            "61481bd3be3a445d5a4b9070e8f8b2c6cc4fbbbbdc9f0e7ed048a132b8b84e0d",
                        ),
                    ],
                },
            ],
        }
    }

    /// Look up a pinned model by spec (e.g. `"parakeet:v3"`).
    pub fn get(&self, spec: &str) -> Option<&LocalSttModel> {
        self.models.iter().find(|m| m.spec == spec)
    }

    /// Return true if `spec` is a pinned local STT model.
    pub fn is_local(&self, spec: &str) -> bool {
        self.get(spec).is_some()
    }

    /// All pinned model specs in catalog order.
    pub fn specs(&self) -> Vec<&str> {
        self.models.iter().map(|m| m.spec.as_str()).collect()
    }

    /// Slice of all pinned models.
    pub fn models(&self) -> &[LocalSttModel] {
        &self.models
    }
}

/// Verify that `bytes` matches `expected_hex` under SHA-256.
pub fn verify_sha256(bytes: &[u8], expected_hex: &str) -> bool {
    let expected = expected_hex.trim();
    if expected.len() != 64 {
        return false;
    }
    let digest = Sha256::digest(bytes);
    let actual_hex = hex::encode(digest);
    actual_hex.eq_ignore_ascii_case(expected)
}

// ---------------------------------------------------------------------------
// 4. PartialIntentTracker
// ---------------------------------------------------------------------------

/// Decision emitted while streaming partial transcripts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartialDecision {
    Wait,
    FireEarly(String),
}

/// Decision emitted once the final utterance transcript arrives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinalDecision {
    StartTask(String),
    UpgradeTask(String),
    NoChange,
}

/// Tracks partial-transcript early-intent firing and final-transcript course
/// correction for a single active utterance.
#[derive(Debug, Clone)]
pub struct PartialIntentTracker {
    pub act_threshold: f32,
    pub min_words: usize,
    fired: bool,
    fired_text: Option<String>,
}

impl Default for PartialIntentTracker {
    fn default() -> Self {
        Self {
            act_threshold: 0.7,
            min_words: 4,
            fired: false,
            fired_text: None,
        }
    }
}

impl PartialIntentTracker {
    /// Create a tracker with default thresholds (`act_threshold = 0.7`, `min_words = 4`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a tracker with custom `act_threshold` and `min_words`.
    pub fn with_thresholds(act_threshold: f32, min_words: usize) -> Self {
        Self {
            act_threshold,
            min_words,
            fired: false,
            fired_text: None,
        }
    }

    /// Whether an early intent has already fired for the current utterance.
    pub fn is_fired(&self) -> bool {
        self.fired
    }

    /// The partial transcript text that triggered early execution, if any.
    pub fn fired_text(&self) -> Option<&str> {
        self.fired_text.as_deref()
    }

    /// Reset utterance state.
    pub fn reset(&mut self) {
        self.fired = false;
        self.fired_text = None;
    }

    /// Evaluate a partial transcript with `addressed_prob` and `complete_prob`.
    /// Fires `PartialDecision::FireEarly(text)` once when word count >= `min_words`
    /// and `addressed_prob.min(complete_prob) >= act_threshold`.
    pub fn on_partial(
        &mut self,
        partial_text: &str,
        addressed_prob: f32,
        complete_prob: f32,
    ) -> PartialDecision {
        if self.fired {
            return PartialDecision::Wait;
        }
        let trimmed = partial_text.trim();
        if trimmed.split_whitespace().count() < self.min_words {
            return PartialDecision::Wait;
        }
        let combined = addressed_prob.min(complete_prob);
        if combined.is_nan() || combined < self.act_threshold {
            return PartialDecision::Wait;
        }
        self.fired = true;
        self.fired_text = Some(trimmed.to_string());
        PartialDecision::FireEarly(trimmed.to_string())
    }

    /// Handle the final transcript for the utterance and reset tracker state for the next one.
    pub fn on_final(&mut self, final_text: &str) -> FinalDecision {
        let trimmed = final_text.trim();
        let decision = if self.fired {
            if trimmed.is_empty() || self.fired_text.as_deref() == Some(trimmed) {
                FinalDecision::NoChange
            } else {
                FinalDecision::UpgradeTask(trimmed.to_string())
            }
        } else if trimmed.is_empty() {
            FinalDecision::NoChange
        } else {
            FinalDecision::StartTask(trimmed.to_string())
        };
        self.reset();
        decision
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_dbfs_handles_empty_silence_and_full_scale() {
        assert_eq!(rms_dbfs(&[]), -120.0);
        assert_eq!(rms_dbfs(&[0; 160]), -120.0);
        let full_scale = vec![i16::MAX; 160];
        let db = rms_dbfs(&full_scale);
        assert!((db - 0.0).abs() < 0.01, "expected ~0 dBFS, got {db}");
    }

    #[test]
    fn energy_vad_silence_speech_hangover_end() {
        let mut vad = EnergyVad::new();
        let initial_noise = vad.noise_db;

        // 1. Feed initial silence chunks (20 ms each = 320 samples at 16 kHz).
        let silence = vec![0_i16; 320];
        for _ in 0..5 {
            let evs = vad.feed(&silence);
            assert!(evs.is_empty());
            assert!(!vad.is_active());
        }
        // Adaptive noise floor should have drifted slightly downward from -60.0 toward -120.0.
        assert!(vad.noise_db < initial_noise);

        // 2. Feed loud speech chunks (20 ms each). start_ms = 90 ms -> 1440 samples -> 5 chunks = 1600 samples.
        let speech = vec![10_000_i16; 320];
        let mut saw_start = false;
        let mut speech_events = 0;
        for _ in 0..6 {
            for ev in vad.feed(&speech) {
                match ev {
                    VadEvent::Start { .. } => saw_start = true,
                    VadEvent::Speech { pcm, .. } => {
                        speech_events += 1;
                        // Pre-roll + speech samples must be present.
                        assert!(pcm.len() >= 1600);
                    }
                    VadEvent::End { .. } => panic!("unexpected early End"),
                }
            }
        }
        assert!(saw_start, "expected VadEvent::Start");
        assert!(speech_events > 0, "expected VadEvent::Speech");
        assert!(vad.is_active());
        assert_eq!(vad.silence_ms(), 0.0);

        // 3. Feed trailing silence for hangover (500 ms = 25 chunks of 20 ms).
        let mut ended_pcm = None;
        for i in 0..25 {
            let evs = vad.feed(&silence);
            if i < 24 {
                assert!(
                    evs.iter().all(|e| matches!(e, VadEvent::Speech { .. })),
                    "should stay active before 500 ms hangover at step {i}"
                );
                assert!((vad.silence_ms() - ((i + 1) * 20) as f64).abs() < 1e-6);
            } else {
                assert!(evs.iter().any(|e| matches!(e, VadEvent::End { .. })));
                for e in evs {
                    if let VadEvent::End { pcm, .. } = e {
                        ended_pcm = Some(pcm);
                    }
                }
            }
        }
        assert!(!vad.is_active());
        assert!(ended_pcm.is_some());
        assert!(vad.flush().is_none());
    }

    #[test]
    fn energy_vad_flush_ends_active_utterance() {
        let mut vad = EnergyVad::new();
        let speech = vec![12_000_i16; 1600]; // 100 ms -> triggers Start immediately
        let evs = vad.feed(&speech);
        assert!(matches!(evs.as_slice(), [VadEvent::Start { .. }]));
        assert!(vad.is_active());

        let flushed = vad.flush().expect("expected End on flush");
        assert!(matches!(flushed, VadEvent::End { pcm, .. } if pcm.len() == 1600));
        assert!(!vad.is_active());
    }

    #[test]
    fn match_instant_hits_and_command_lines() {
        // open Safari (with polite prefix and trailing punctuation)
        let intent = match_instant("Hey FieldLog, please open Safari!", None, None, "macos")
            .expect("open Safari should match");
        assert_eq!(
            intent,
            InstantIntent::Open {
                name: "Safari".to_string()
            }
        );
        assert_eq!(
            intent_to_command_line(&intent, 500, 400, 1000),
            "open \"Safari\""
        );

        // scroll down 2 pages
        let intent = match_instant("Can you scroll down 2 pages please?", None, None, "macos")
            .expect("scroll down 2 pages should match");
        assert_eq!(
            intent,
            InstantIntent::Scroll {
                dx: 0,
                dy: 0,
                pages: 2.0
            }
        );
        assert_eq!(
            intent_to_command_line(&intent, 640, 360, 1000),
            "scroll 640 360 0 1700"
        );

        // scroll up half a page
        let intent = match_instant("scroll up half a page", None, None, "macos").unwrap();
        assert_eq!(
            intent,
            InstantIntent::Scroll {
                dx: 0,
                dy: 0,
                pages: -0.5
            }
        );
        assert_eq!(
            intent_to_command_line(&intent, 100, 200, 1000),
            "scroll 100 200 0 -425"
        );

        // next tab / previous tab
        let next_tab = match_instant("next tab", None, None, "macos").unwrap();
        assert_eq!(
            next_tab,
            InstantIntent::Press {
                keys: vec!["control".into(), "tab".into()]
            }
        );
        assert_eq!(
            intent_to_command_line(&next_tab, 0, 0, 1000),
            "press control+tab"
        );
        let prev_tab = match_instant("previous tab", None, None, "macos").unwrap();
        assert_eq!(
            prev_tab,
            InstantIntent::Press {
                keys: vec!["control".into(), "shift".into(), "tab".into()]
            }
        );

        // zoom in (macOS vs Linux)
        let zoom_mac = match_instant("zoom in", None, None, "macos").unwrap();
        assert_eq!(
            zoom_mac,
            InstantIntent::Press {
                keys: vec!["cmd".into(), "=".into()]
            }
        );
        let zoom_linux = match_instant("zoom out", None, None, "linux").unwrap();
        assert_eq!(
            zoom_linux,
            InstantIntent::Press {
                keys: vec!["control".into(), "-".into()]
            }
        );

        // clicks
        let dbl = match_instant("double click here", None, None, "macos").unwrap();
        assert_eq!(
            dbl,
            InstantIntent::Click {
                button: "left".into(),
                count: 2
            }
        );
        assert_eq!(intent_to_command_line(&dbl, 42, 84, 1000), "double 42 84");

        let rclick = match_instant("right-click", None, None, "macos").unwrap();
        assert_eq!(
            intent_to_command_line(&rclick, 42, 84, 1000),
            "click 42 84 right"
        );

        // type quoted vs unquoted non-tasky
        let t_quoted = match_instant("type \"hello, world!\"", None, None, "macos").unwrap();
        assert_eq!(
            t_quoted,
            InstantIntent::Type {
                text: "hello, world!".into()
            }
        );
        assert_eq!(
            intent_to_command_line(&t_quoted, 0, 0, 1000),
            "type \"hello, world!\""
        );
        let t_plain = match_instant("type hello world", None, None, "macos").unwrap();
        assert_eq!(
            t_plain,
            InstantIntent::Type {
                text: "hello world".into()
            }
        );
    }

    #[test]
    fn match_instant_again_within_and_outside_15s_window() {
        let last = Some((100.0, 0, 360));
        // Within 15.0s -> Repeat
        let inside = match_instant("again", last, Some(115.0), "macos").unwrap();
        assert_eq!(
            inside,
            InstantIntent::Repeat {
                dx: 0,
                dy: 360,
                scale: 1.0
            }
        );
        assert_eq!(
            intent_to_command_line(&inside, 10, 20, 1000),
            "scroll 10 20 0 360"
        );

        let half = match_instant("a little more", last, Some(110.0), "macos").unwrap();
        assert_eq!(
            half,
            InstantIntent::Repeat {
                dx: 0,
                dy: 360,
                scale: 0.5
            }
        );
        assert_eq!(
            intent_to_command_line(&half, 10, 20, 1000),
            "scroll 10 20 0 180"
        );

        // Outside 15.0s -> None
        assert!(match_instant("again", last, Some(115.1), "macos").is_none());
        assert!(match_instant("a little more", last, Some(120.0), "macos").is_none());
    }

    #[test]
    fn match_instant_rejects_tasky_phrases() {
        assert!(match_instant("open settings and turn on dark mode", None, None, "macos").is_none());
        assert!(match_instant("open the settings and turn on dark mode", None, None, "macos").is_none());
        assert!(match_instant("type a reply to Anna", None, None, "macos").is_none());
        assert!(match_instant("open a new tab", None, None, "macos").is_none());
        assert!(match_instant("open one two three four five", None, None, "macos").is_none());
    }

    #[test]
    fn energy_vad_max_utterance_and_preroll_cap() {
        let mut vad = EnergyVad {
            max_utterance_s: 0.5,
            ..EnergyVad::new()
        };
        // Feed 15 silent chunks (20 ms each = 320 samples); pre-roll keeps last 10 chunks.
        let silence = vec![0_i16; 320];
        for _ in 0..15 {
            assert!(vad.feed(&silence).is_empty());
        }
        // Feed 5 speech chunks (100 ms total -> triggers Start on chunk 5, buffer has 10 pre-roll chunks = 3200 samples).
        let speech = vec![10_000_i16; 320];
        let mut started = false;
        for _ in 0..5 {
            for ev in vad.feed(&speech) {
                if let VadEvent::Start { .. } = ev {
                    started = true;
                }
            }
        }
        assert!(started);

        // Feed more speech until max_utterance_s (0.5 s = 8000 samples) triggers End.
        let mut ended = None;
        for _ in 0..20 {
            for ev in vad.feed(&speech) {
                if let VadEvent::End { pcm, .. } = ev {
                    ended = Some(pcm);
                }
            }
            if ended.is_some() {
                break;
            }
        }
        let pcm = ended.expect("expected End due to max_utterance_s");
        assert!(pcm.len() >= 8000);
        assert!(!vad.is_active());
    }

    #[test]
    fn match_instant_additional_variants_and_serde() {
        assert_eq!(
            match_instant("hey openskydive, scroll down a lot", None, None, "macos"),
            Some(InstantIntent::Scroll {
                dx: 0,
                dy: 8 * NOTCH_PX,
                pages: 0.0
            })
        );
        assert_eq!(
            match_instant("scroll up a little", None, None, "macos"),
            Some(InstantIntent::Scroll {
                dx: 0,
                dy: -NOTCH_PX,
                pages: 0.0
            })
        );
        assert_eq!(
            match_instant("page down", None, None, "macos"),
            Some(InstantIntent::Scroll {
                dx: 0,
                dy: 0,
                pages: 1.0
            })
        );
        assert_eq!(
            match_instant("press cmd+shift+t", None, None, "macos"),
            Some(InstantIntent::Press {
                keys: vec!["cmd".into(), "shift".into(), "t".into()]
            })
        );
        assert_eq!(
            match_instant("press cmd + +", None, None, "macos"),
            Some(InstantIntent::Press {
                keys: vec!["cmd".into(), "+".into()]
            })
        );

        let intent = InstantIntent::Click {
            button: "left".into(),
            count: 1,
        };
        let json = serde_json::to_string(&intent).unwrap();
        let back: InstantIntent = serde_json::from_str(&json).unwrap();
        assert_eq!(intent, back);
    }

    #[test]
    fn local_stt_catalog_and_verify_sha256() {
        let catalog = LocalSttCatalog::pinned();
        assert_eq!(
            catalog.specs(),
            vec![
                "parakeet:v3",
                "canary:180m-flash",
                "whisper:small",
                "whisper:turbo"
            ]
        );
        for model in catalog.models() {
            assert!(!model.repo.is_empty());
            assert_eq!(model.revision.len(), 40);
            assert!(model.total_bytes() > 0);
            for f in &model.files {
                assert_eq!(f.sha256.len(), 64);
                assert!(f.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
        let parakeet = catalog.get("parakeet:v3").unwrap();
        assert_eq!(parakeet.repo, "istupakov/parakeet-tdt-0.6b-v3-onnx");
        assert_eq!(
            parakeet.revision,
            "676e7dfc730a954fba4463b3c03611ab513fa273"
        );
        assert_eq!(parakeet.files.len(), 4);
        assert_eq!(
            parakeet.download_url(&parakeet.files[0]),
            "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/676e7dfc730a954fba4463b3c03611ab513fa273/config.json"
        );
        assert!(catalog.is_local("whisper:turbo"));
        assert!(!catalog.is_local("nonexistent:model"));

        // SHA-256 of b"abc" is ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(verify_sha256(b"abc", expected));
        assert!(verify_sha256(b"abc", &expected.to_ascii_uppercase()));
        assert!(!verify_sha256(b"abcd", expected));
        assert!(!verify_sha256(b"abc", "too_short"));
    }

    #[test]
    fn partial_intent_tracker_early_fire_and_course_correction() {
        let mut tracker = PartialIntentTracker::new();

        // Too few words (< 4) even with high probs -> Wait
        assert_eq!(
            tracker.on_partial("open safari now", 0.95, 0.95),
            PartialDecision::Wait
        );
        assert!(!tracker.is_fired());

        // Enough words, but low complete_prob -> Wait
        assert_eq!(
            tracker.on_partial("open safari and check", 0.95, 0.50),
            PartialDecision::Wait
        );
        assert!(!tracker.is_fired());

        // Both probs >= 0.7 and >= 4 words -> FireEarly
        assert_eq!(
            tracker.on_partial("  open safari and check mail  ", 0.85, 0.72),
            PartialDecision::FireEarly("open safari and check mail".to_string())
        );
        assert!(tracker.is_fired());

        // Subsequent partial does not double-fire
        assert_eq!(
            tracker.on_partial("open safari and check mail please", 0.99, 0.99),
            PartialDecision::Wait
        );

        // Final transcript differs -> UpgradeTask
        assert_eq!(
            tracker.on_final("open safari and check gmail"),
            FinalDecision::UpgradeTask("open safari and check gmail".to_string())
        );
        assert!(!tracker.is_fired());

        // Next utterance: never fired early -> StartTask on final
        assert_eq!(
            tracker.on_partial("scroll down", 0.9, 0.9),
            PartialDecision::Wait
        );
        assert_eq!(
            tracker.on_final("scroll down"),
            FinalDecision::StartTask("scroll down".to_string())
        );

        // Next utterance: fired early and final matches -> NoChange
        assert_eq!(
            tracker.on_partial("close the current browser tab", 0.8, 0.8),
            PartialDecision::FireEarly("close the current browser tab".to_string())
        );
        assert_eq!(
            tracker.on_final("close the current browser tab"),
            FinalDecision::NoChange
        );
    }
}
