//! Lenient streaming LineParser DSL, ChangeGate frame differ, ProviderRegistry, and LockedDownCliSpec.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

/// Maximum wait duration in milliseconds allowed by the `wait` command.
pub const MAX_WAIT_MS: i64 = 10_000;
/// Maximum text length in characters allowed by the `type` command.
pub const MAX_TYPE_CHARS: usize = 2_000;
/// Maximum instruction length in characters for `point "instruction"`.
pub const MAX_POINT_CHARS: usize = 200;
/// Maximum app/target name length for `open` / `close`.
pub const MAX_OPEN_CHARS: usize = 200;
/// Maximum label length for `point X Y "label"` / `point #N "label"`.
pub const MAX_LABEL_CHARS: usize = 120;
/// Minimum crop width/height in pixels for `copy X Y W H`.
pub const MIN_COPY_PX: i64 = 8;
/// Maximum AX element id accepted by `#N` syntax.
pub const MAX_ELEMENT_ID: u32 = 100_000;
/// Standard 0-1000 normalized coordinate grid size.
pub const NORM1000_GRID: u32 = 1_000;

/// Verbs allowed when `guide_mode = true`.
pub const GUIDE_VERBS: &[&str] = &[
    "say",
    "done",
    "wait",
    "inspect",
    "point",
    "point_at",
    "el_point",
    "circle",
    "arrow",
    "highlight",
    "clear",
];

/// Verbs that mutate external state on the desktop.
const MUTATING_VERBS: &[&str] = &[
    "click",
    "double",
    "drag",
    "type",
    "press",
    "hold",
    "scroll",
    "open",
    "close",
    "copy",
    "el_press",
    "el_type",
    "el_focus",
];

const CORE_VERBS: &[&str] = &[
    "move",
    "click",
    "double",
    "drag",
    "scroll",
    "type",
    "press",
    "hold",
    "release",
    "wait",
    "inspect",
    "open",
    "close",
    "copy",
    "say",
    "done",
    "point",
    "focus",
    "circle",
    "arrow",
    "highlight",
    "clear",
];

const STRING_VERBS: &[&str] = &["type", "say", "done", "point", "open", "close"];

/// Errors returned by `ProviderRegistry`, `ProviderSpec`, or `LineParser` configuration.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BrainError {
    #[error("empty provider spec")]
    EmptyProviderSpec,
    #[error("unknown provider vendor '{0}'")]
    UnknownVendor(String),
    #[error("provider spec '{spec}' requires a model, e.g. {vendor}:<model>")]
    MissingModel { spec: String, vendor: String },
}

/// A validated, normalized line command produced by the DSL parser.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedCommand {
    pub verb: String,
    pub args: serde_json::Value,
    pub raw: String,
    pub is_mutating: bool,
    pub is_guide_allowed: bool,
}

/// Result of parsing one candidate line from a model stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParseOutcome {
    Command(ParsedCommand),
    Rejected { raw: String, reason: String },
    Prose(String),
}

fn is_mutating_verb(verb: &str) -> bool {
    MUTATING_VERBS.contains(&verb)
}

fn is_guide_verb(verb: &str) -> bool {
    GUIDE_VERBS.contains(&verb)
}

fn normalize_verb_alias(raw_verb: &str) -> &str {
    match raw_verb {
        "hover" | "mouse_move" => "move",
        "rightclick" | "right_click" => "click",
        "doubleclick" | "double_click" | "dblclick" => "double",
        "write" => "type",
        "hotkey" | "key" | "keypress" => "press",
        "sleep" => "wait",
        "finish" => "done",
        other => other,
    }
}

fn normalize_smart_quotes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\u{201C}' | '\u{201D}' | '\u{201E}' => out.push('"'),
            '\u{2018}' | '\u{2019}' => out.push('\''),
            _ => out.push(ch),
        }
    }
    out
}

fn strip_markdown_prefix(input: &str) -> String {
    let mut s = input.trim();

    // Strip leading markdown bullet runs: `- `, `* `, `• `, `> `
    loop {
        let trimmed = s.trim_start();
        let mut chars = trimmed.chars();
        let mut bullet_bytes = 0usize;
        while let Some(c) = chars.next() {
            if matches!(c, '-' | '*' | '•' | '>') {
                bullet_bytes += c.len_utf8();
            } else {
                break;
            }
        }
        if bullet_bytes > 0 {
            let after = &trimmed[bullet_bytes..];
            if let Some(first_after) = after.chars().next() {
                if first_after.is_whitespace() {
                    s = after.trim_start();
                    continue;
                }
            }
        }
        s = trimmed;
        break;
    }

    // Strip numbered list prefix like `1. ` or `12) `
    let bytes = s.as_bytes();
    let mut d = 0usize;
    while d < bytes.len() && bytes[d].is_ascii_digit() {
        d += 1;
    }
    if d > 0 && d + 1 < bytes.len() && (bytes[d] == b'.' || bytes[d] == b')') {
        let after = &s[d + 1..];
        if after.starts_with(char::is_whitespace) {
            s = after.trim_start();
        }
    }

    // Strip enclosing backticks
    let s = s.trim_matches('`').trim();
    s.to_string()
}

fn rewrite_function_call(s: &str) -> String {
    let trimmed = s.trim();
    let no_semi = trimmed.strip_suffix(';').unwrap_or(trimmed).trim_end();
    let Some(open_idx) = no_semi.find('(') else {
        return trimmed.to_string();
    };
    let head = &no_semi[..open_idx];
    if head.is_empty() || !head.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return trimmed.to_string();
    }
    if !head.bytes().next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') {
        return trimmed.to_string();
    }
    if !no_semi.ends_with(')') {
        return trimmed.to_string();
    }
    let inner = no_semi[open_idx + 1..no_semi.len() - 1].trim();
    if inner.is_empty() {
        head.to_string()
    } else {
        format!("{head} {inner}")
    }
}

fn clean_line(line: &str) -> String {
    let smart = normalize_smart_quotes(line);
    let no_prefix = strip_markdown_prefix(&smart);
    rewrite_function_call(&no_prefix)
}

fn split_first_word(s: &str) -> Option<(&str, &str)> {
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    let word = &s[..end];
    if !word.bytes().next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') {
        return None;
    }
    // Ensure word boundary: next char (if any) must not be alphanumeric/_
    let rest = s[end..].trim();
    Some((word, rest))
}

fn has_unterminated_quote(text: &str) -> bool {
    let s = text.trim();
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes[0] != b'"' && bytes[0] != b'\'') {
        return false;
    }
    let quote = bytes[0];
    let mut i = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return false;
        }
        i += 1;
    }
    true
}

fn is_properly_quoted(text: &str) -> bool {
    let s = text.trim();
    let bytes = s.as_bytes();
    if bytes.len() < 2 || (bytes[0] != b'"' && bytes[0] != b'\'') {
        return false;
    }
    let quote = bytes[0];
    let mut i = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 >= bytes.len() {
                return false;
            }
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return i == bytes.len() - 1;
        }
        i += 1;
    }
    false
}

fn unquote(text: &str) -> String {
    let s = text.trim();
    if is_properly_quoted(s) {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                if let Some(nxt) = chars.next() {
                    match nxt {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        '"' => out.push('"'),
                        '\'' => out.push('\''),
                        '\\' => out.push('\\'),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                    continue;
                }
            }
            out.push(ch);
        }
        out
    } else {
        s.to_string()
    }
}

fn quote_str(text: &str) -> String {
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

fn split_numeric_tokens(rest: &str) -> Vec<&str> {
    rest.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect()
}

fn parse_number_token(tok: &str) -> Option<i64> {
    let val: f64 = tok.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let rounded = val.round();
    if rounded < i32::MIN as f64 || rounded > i32::MAX as f64 {
        return None;
    }
    Some(rounded as i64)
}

fn parse_nums(tokens: &[&str], count: usize) -> Option<Vec<i64>> {
    if tokens.len() < count {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for &t in &tokens[..count] {
        out.push(parse_number_token(t)?);
    }
    Some(out)
}

fn looks_like_number(tok: &str) -> bool {
    parse_number_token(tok).is_some()
}

fn parse_label(tail: &str) -> Option<String> {
    let mut t = tail.trim();
    if let Some(after_colon) = t.strip_prefix(':') {
        t = after_colon.trim();
    }
    if t.is_empty() {
        return Some(String::new());
    }
    if !is_properly_quoted(t) {
        return None;
    }
    let collapsed = unquote(t).split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() > MAX_LABEL_CHARS || collapsed.chars().any(|c| c.is_control()) {
        return None;
    }
    Some(collapsed)
}

fn parse_element_ref(rest: &str) -> Option<(u32, &str)> {
    let after_hash = rest.strip_prefix('#')?;
    let mut digits_end = 0usize;
    for (idx, ch) in after_hash.char_indices() {
        if ch.is_ascii_digit() {
            digits_end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if digits_end == 0 || digits_end > 6 {
        return None;
    }
    let id: u32 = after_hash[..digits_end].parse().ok()?;
    let tail = after_hash[digits_end..].trim();
    Some((id, tail))
}

fn normalize_key(token: &str) -> Option<String> {
    let lower = token.trim().to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "cmd" | "command" | "super" | "meta" | "win" | "windows" => "cmd",
        "ctrl" | "control" => "ctrl",
        "alt" | "option" | "opt" => "alt",
        "shift" => "shift",
        "fn" => "fn",
        "enter" | "return" => "return",
        "tab" => "tab",
        "space" | "spacebar" => "space",
        "esc" | "escape" => "escape",
        "backspace" | "bksp" => "backspace",
        "delete" | "del" => "delete",
        "up" => "up",
        "down" => "down",
        "left" => "left",
        "right" => "right",
        "home" => "home",
        "end" => "end",
        "pageup" | "pgup" => "pageup",
        "pagedown" | "pgdn" => "pagedown",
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
        _ => {
            if lower.len() == 1 {
                let b = lower.as_bytes()[0];
                if b.is_ascii_alphanumeric()
                    || matches!(
                        b,
                        b'-' | b'=' | b'[' | b']' | b'\\' | b';' | b'\'' | b',' | b'.' | b'/' | b'`'
                    )
                {
                    return Some(lower);
                }
            }
            return None;
        }
    };
    Some(mapped.to_string())
}

fn is_modifier_key(key: &str) -> bool {
    matches!(key, "cmd" | "ctrl" | "alt" | "shift" | "fn")
}

fn parse_key_combo(raw: &str) -> Option<Vec<String>> {
    let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return None;
    }
    let parts: Vec<&str> = compact.split('+').collect();
    let mut keys = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        let norm = normalize_key(part)?;
        keys.push(norm);
    }
    Some(keys)
}

fn grid_to_px(value: i64, size: u32) -> i64 {
    let v = value.clamp(0, (NORM1000_GRID - 1) as i64) as f64;
    let s = size as f64;
    (((v / NORM1000_GRID as f64) * s) as i64).clamp(0, (size as i64) - 1)
}

fn grid_len_to_px(value: i64, size: u32) -> i64 {
    let v = value.clamp(0, NORM1000_GRID as i64) as f64;
    let s = size as f64;
    ((v / NORM1000_GRID as f64) * s).round().max(1.0) as i64
}

fn make_command(verb: &str, args: serde_json::Value, raw: String) -> ParsedCommand {
    ParsedCommand {
        is_mutating: is_mutating_verb(verb),
        is_guide_allowed: is_guide_verb(verb),
        verb: verb.to_string(),
        args,
        raw,
    }
}

fn reject(raw: &str, reason: impl Into<String>) -> ParseOutcome {
    ParseOutcome::Rejected {
        raw: raw.to_string(),
        reason: reason.into(),
    }
}

fn enforce_guide_and_convert(
    mut cmd: ParsedCommand,
    guide_mode: bool,
    norm1000_frame: Option<(u32, u32)>,
) -> ParseOutcome {
    if let Some((w, h)) = norm1000_frame {
        if w == 0 || h == 0 {
            return reject(&cmd.raw, "norm1000_frame dimensions must be > 0");
        }
        cmd = convert_norm1000(cmd, w, h);
    }

    if guide_mode && !cmd.is_guide_allowed {
        return reject(
            &cmd.raw,
            format!("verb '{}' is not allowed in guide mode", cmd.verb),
        );
    }

    ParseOutcome::Command(cmd)
}

fn convert_norm1000(mut cmd: ParsedCommand, w: u32, h: u32) -> ParsedCommand {
    let Some(obj) = cmd.args.as_object_mut() else {
        return cmd;
    };

    let convert_xy = |map: &mut serde_json::Map<String, serde_json::Value>, kx: &str, ky: &str| {
        if let (Some(vx), Some(vy)) = (
            map.get(kx).and_then(|v| v.as_i64()),
            map.get(ky).and_then(|v| v.as_i64()),
        ) {
            map.insert(kx.to_string(), serde_json::json!(grid_to_px(vx, w)));
            map.insert(ky.to_string(), serde_json::json!(grid_to_px(vy, h)));
        }
    };

    match cmd.verb.as_str() {
        "move" | "double" | "click" | "scroll" | "point_at" => {
            convert_xy(obj, "x", "y");
        }
        "drag" | "arrow" => {
            convert_xy(obj, "x1", "y1");
            convert_xy(obj, "x2", "y2");
        }
        "inspect" | "highlight" | "copy" => {
            convert_xy(obj, "x", "y");
            if let (Some(vw), Some(vh)) = (
                obj.get("w").and_then(|v| v.as_i64()),
                obj.get("h").and_then(|v| v.as_i64()),
            ) {
                obj.insert("w".to_string(), serde_json::json!(grid_len_to_px(vw, w)));
                obj.insert("h".to_string(), serde_json::json!(grid_len_to_px(vh, h)));
            }
        }
        "circle" => {
            convert_xy(obj, "x", "y");
            if let Some(vr) = obj.get("r").and_then(|v| v.as_i64()) {
                let mean_dim = (((w as f64) + (h as f64)) / 2.0).round().max(1.0) as u32;
                obj.insert("r".to_string(), serde_json::json!(grid_len_to_px(vr, mean_dim)));
            }
        }
        _ => return cmd,
    }

    cmd.raw = format_canonical(&cmd);
    cmd
}

fn format_canonical(cmd: &ParsedCommand) -> String {
    let a = &cmd.args;
    match cmd.verb.as_str() {
        "move" | "double" => format!("{} {} {}", cmd.verb, a["x"], a["y"]),
        "click" => {
            let btn = a["button"].as_str().unwrap_or("left");
            let cnt = a["count"].as_i64().unwrap_or(1);
            if cnt > 1 {
                format!("click {} {} {} x{}", a["x"], a["y"], btn, cnt)
            } else {
                format!("click {} {} {}", a["x"], a["y"], btn)
            }
        }
        "drag" => format!("drag {} {} {} {}", a["x1"], a["y1"], a["x2"], a["y2"]),
        "scroll" => format!("scroll {} {} {} {}", a["x"], a["y"], a["dx"], a["dy"]),
        "inspect" | "highlight" | "copy" => {
            format!("{} {} {} {} {}", cmd.verb, a["x"], a["y"], a["w"], a["h"])
        }
        "point_at" => {
            let lbl = a["label"].as_str().unwrap_or("");
            if lbl.is_empty() {
                format!("point {} {}", a["x"], a["y"])
            } else {
                format!("point {} {} {}", a["x"], a["y"], quote_str(lbl))
            }
        }
        "circle" => format!("circle {} {} {}", a["x"], a["y"], a["r"]),
        "arrow" => format!("arrow {} {} {} {}", a["x1"], a["y1"], a["x2"], a["y2"]),
        _ => cmd.raw.clone(),
    }
}

fn parse_element_command(
    verb: &str,
    verb_raw: &str,
    first_word_upper: bool,
    rest: &str,
    raw: &str,
    elements: Option<&HashMap<u32, String>>,
    guide_mode: bool,
    norm1000_frame: Option<(u32, u32)>,
) -> ParseOutcome {
    let Some((id, tail)) = parse_element_ref(rest) else {
        if first_word_upper {
            return ParseOutcome::Prose(raw.to_string());
        }
        return reject(raw, format!("{verb} needs #N (an element id from the table)"));
    };

    if !(1..=MAX_ELEMENT_ID).contains(&id) {
        return reject(raw, format!("no element #{id} in the table"));
    }

    enum ElKind {
        Press,
        Focus,
        Type(String),
        Point(String),
    }

    let kind = match verb {
        "point" => {
            if has_unterminated_quote(tail) {
                return reject(raw, "unterminated quoted string");
            }
            let Some(label) = parse_label(tail) else {
                return reject(raw, "point #N takes an optional quoted label: point #N \"label\"");
            };
            ElKind::Point(label)
        }
        "press" | "click" => {
            if matches!(verb_raw, "rightclick" | "right_click") || !tail.is_empty() {
                return reject(
                    raw,
                    "press #N takes no options; use coordinates for right or multiple clicks",
                );
            }
            ElKind::Press
        }
        "focus" => {
            if !tail.is_empty() {
                return reject(raw, "focus #N takes no options");
            }
            ElKind::Focus
        }
        "type" => {
            let t = tail.strip_prefix(':').map(str::trim).unwrap_or(tail);
            if has_unterminated_quote(t) {
                return reject(raw, "unterminated quoted string");
            }
            if !is_properly_quoted(t) {
                return reject(raw, "type #N needs quoted text: type #N \"text\"");
            }
            let text = unquote(t);
            if text.is_empty() {
                return reject(raw, "type needs text");
            }
            if text.chars().count() > MAX_TYPE_CHARS {
                return reject(raw, format!("type text longer than {MAX_TYPE_CHARS} chars"));
            }
            ElKind::Type(text)
        }
        _ => return reject(raw, format!("unsupported element command {verb}")),
    };

    let Some(table) = elements else {
        return reject(raw, "no element table this turn; use coordinates");
    };
    let Some(el_label) = table.get(&id) else {
        return reject(raw, format!("no element #{id} in the table"));
    };

    let (out_verb, args, canon_line) = match kind {
        ElKind::Press => (
            "el_press",
            serde_json::json!({ "el": id, "element": el_label }),
            format!("press #{id}"),
        ),
        ElKind::Focus => (
            "el_focus",
            serde_json::json!({ "el": id, "element": el_label }),
            format!("focus #{id}"),
        ),
        ElKind::Type(text) => (
            "el_type",
            serde_json::json!({ "el": id, "element": el_label, "text": text }),
            format!("type #{id} {}", quote_str(&text)),
        ),
        ElKind::Point(label) => {
            let final_label = if label.is_empty() {
                el_label.chars().take(MAX_LABEL_CHARS).collect::<String>()
            } else {
                label.clone()
            };
            let line = if label.is_empty() {
                format!("point #{id}")
            } else {
                format!("point #{id} {}", quote_str(&label))
            };
            (
                "el_point",
                serde_json::json!({ "el": id, "element": el_label, "label": final_label }),
                line,
            )
        }
    };

    let cmd = make_command(out_verb, args, canon_line);
    enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
}

/// Parse one line of Skydive DSL.
///
/// Supports lenient formatting (markdown bullets, numbered lists, backticks,
/// smart quotes, `click(10, 20)` function-call syntax), AX element IDs (`#N`),
/// `norm1000` coordinate conversion, and `guide_mode` verb filtering.
pub fn parse_command_line(
    line: &str,
    elements: Option<&HashMap<u32, String>>,
    guide_mode: bool,
    norm1000_frame: Option<(u32, u32)>,
) -> ParseOutcome {
    let cleaned = clean_line(line);
    if cleaned.is_empty() || cleaned.starts_with('#') || cleaned.starts_with("//") {
        return ParseOutcome::Prose(cleaned);
    }

    let Some((first_word, rest)) = split_first_word(&cleaned) else {
        return ParseOutcome::Prose(cleaned);
    };

    let first_word_upper = first_word
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_uppercase());
    let verb_raw = first_word.to_ascii_lowercase();
    let verb = normalize_verb_alias(&verb_raw);

    if !CORE_VERBS.contains(&verb) {
        return ParseOutcome::Prose(cleaned);
    }

    let raw = cleaned.clone();

    if verb == "focus"
        || (matches!(verb, "press" | "click" | "type" | "point") && rest.starts_with('#'))
    {
        return parse_element_command(
            verb,
            &verb_raw,
            first_word_upper,
            rest,
            &raw,
            elements,
            guide_mode,
            norm1000_frame,
        );
    }

    let in_coord_bounds = |x: i64, y: i64| -> bool {
        if norm1000_frame.is_some() {
            (0..=NORM1000_GRID as i64).contains(&x) && (0..=NORM1000_GRID as i64).contains(&y)
        } else {
            x >= 0 && y >= 0
        }
    };

    // `point X Y ["label"]`
    if verb == "point" {
        let tokens = split_numeric_tokens(rest);
        if let Some(first_tok) = tokens.first() {
            if looks_like_number(first_tok) {
                let Some(xy) = parse_nums(&tokens, 2) else {
                    return reject(&raw, "point needs X Y: point X Y \"label\"");
                };
                if !in_coord_bounds(xy[0], xy[1]) {
                    return reject(&raw, format!("point {},{} outside screenshot", xy[0], xy[1]));
                }
                // Find the label tail after the 2nd numeric token in `rest`.
                let mut tail = rest;
                for _ in 0..2 {
                    tail = tail.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
                    let len = tail
                        .find(|c: char| c.is_whitespace() || c == ',')
                        .unwrap_or(tail.len());
                    tail = &tail[len..];
                }
                let tail = tail.trim();
                if has_unterminated_quote(tail) {
                    return reject(&raw, "unterminated quoted string");
                }
                let Some(label) = parse_label(tail) else {
                    return reject(
                        &raw,
                        "point X Y takes an optional quoted label: point X Y \"label\"",
                    );
                };
                let cmd = make_command(
                    "point_at",
                    serde_json::json!({ "x": xy[0], "y": xy[1], "label": label }),
                    raw,
                );
                return enforce_guide_and_convert(cmd, guide_mode, norm1000_frame);
            }
        }
    }

    if STRING_VERBS.contains(&verb) {
        let quoted = is_properly_quoted(rest);
        if !quoted && !has_unterminated_quote(rest) && first_word_upper {
            return ParseOutcome::Prose(raw);
        }
        let body = rest.strip_prefix(':').map(str::trim).unwrap_or(rest);
        if has_unterminated_quote(body) {
            return reject(&raw, "unterminated quoted string");
        }
        let text = unquote(body);
        if verb == "type" && text.is_empty() {
            return reject(&raw, "type needs text");
        }
        if verb == "type" && text.chars().count() > MAX_TYPE_CHARS {
            return reject(&raw, format!("type text longer than {MAX_TYPE_CHARS} chars"));
        }
        if verb == "point"
            && (text.trim().is_empty()
                || text.chars().count() > MAX_POINT_CHARS
                || text.chars().any(|c| c.is_control()))
        {
            return reject(
                &raw,
                format!("point needs one short instruction (1-{MAX_POINT_CHARS} printable chars)"),
            );
        }
        if matches!(verb, "open" | "close")
            && (text.trim().is_empty()
                || text.chars().count() > MAX_OPEN_CHARS
                || text.chars().any(|c| c.is_control()))
        {
            return reject(
                &raw,
                format!("{verb} needs an app name (1-{MAX_OPEN_CHARS} printable chars)"),
            );
        }
        let cmd = make_command(verb, serde_json::json!({ "text": text }), raw);
        return enforce_guide_and_convert(cmd, guide_mode, norm1000_frame);
    }

    let tokens = split_numeric_tokens(rest);

    match verb {
        "move" | "double" => {
            let Some(xy) = parse_nums(&tokens, 2) else {
                if tokens.first().is_some_and(|t| looks_like_number(t)) {
                    return reject(&raw, format!("{verb} needs X Y"));
                }
                // Verb was recognized but args are not coordinates — reject cleanly
                // instead of silently falling through to prose.
                return reject(
                    &raw,
                    format!(
                        "{verb} needs X Y coordinates (labels not supported; use inspect to resolve element IDs)"
                    ),
                );
            };
            if !in_coord_bounds(xy[0], xy[1]) {
                return reject(&raw, format!("point {},{} outside screenshot", xy[0], xy[1]));
            }
            let cmd = make_command(verb, serde_json::json!({ "x": xy[0], "y": xy[1] }), raw);
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "click" => {
            let Some(xy) = parse_nums(&tokens, 2) else {
                if tokens.first().is_some_and(|t| looks_like_number(t)) {
                    return reject(&raw, "click needs X Y");
                }
                // Verb recognized but no coordinates — reject instead of prose fall-through.
                // Element-ID clicks are handled earlier via parse_element_command.
                return reject(
                    &raw,
                    "click needs X Y coordinates or #N element id".to_string(),
                );
            };
            if !in_coord_bounds(xy[0], xy[1]) {
                return reject(&raw, format!("point {},{} outside screenshot", xy[0], xy[1]));
            }
            let mut button = if matches!(verb_raw.as_str(), "rightclick" | "right_click") {
                "right"
            } else {
                "left"
            };
            let mut count: i64 = 1;
            for &t in &tokens[2..] {
                let tl = t.to_ascii_lowercase();
                if matches!(tl.as_str(), "left" | "right" | "middle") {
                    button = match tl.as_str() {
                        "right" => "right",
                        "middle" => "middle",
                        _ => "left",
                    };
                } else if let Some(n_str) = tl.strip_prefix('x') {
                    if let Ok(n) = n_str.parse::<i64>() {
                        if (1..=3).contains(&n) {
                            count = n;
                            continue;
                        }
                    }
                    return reject(&raw, "click count must be 1-3");
                } else {
                    return reject(&raw, format!("unknown click option '{t}'"));
                }
            }
            let cmd = make_command(
                "click",
                serde_json::json!({ "x": xy[0], "y": xy[1], "button": button, "count": count }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "drag" => {
            let Some(v) = parse_nums(&tokens, 4) else {
                return reject(&raw, "drag needs X1 Y1 X2 Y2");
            };
            if !in_coord_bounds(v[0], v[1]) || !in_coord_bounds(v[2], v[3]) {
                return reject(&raw, "drag point outside screenshot");
            }
            let cmd = make_command(
                "drag",
                serde_json::json!({ "x1": v[0], "y1": v[1], "x2": v[2], "y2": v[3] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "scroll" => {
            let Some(v) = parse_nums(&tokens, 4) else {
                return reject(&raw, "scroll needs X Y DX DY");
            };
            if !in_coord_bounds(v[0], v[1]) {
                return reject(&raw, "scroll point outside screenshot");
            }
            let cmd = make_command(
                "scroll",
                serde_json::json!({ "x": v[0], "y": v[1], "dx": v[2], "dy": v[3] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "inspect" => {
            let Some(v) = parse_nums(&tokens, 4) else {
                return reject(&raw, "inspect needs X Y W H");
            };
            if v[2] <= 0 || v[3] <= 0 {
                return reject(&raw, "inspect needs positive W H");
            }
            if !in_coord_bounds(v[0], v[1]) {
                return reject(&raw, "inspect region starts outside screenshot");
            }
            let cmd = make_command(
                "inspect",
                serde_json::json!({ "x": v[0], "y": v[1], "w": v[2], "h": v[3] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "highlight" => {
            let Some(v) = parse_nums(&tokens, 4) else {
                return reject(&raw, "highlight needs X Y W H");
            };
            if v[2] <= 0 || v[3] <= 0 {
                return reject(&raw, "highlight needs positive W H");
            }
            if !in_coord_bounds(v[0], v[1]) {
                return reject(&raw, "highlight region starts outside screenshot");
            }
            let cmd = make_command(
                "highlight",
                serde_json::json!({ "x": v[0], "y": v[1], "w": v[2], "h": v[3] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "copy" => {
            let Some(v) = parse_nums(&tokens, 4) else {
                return reject(&raw, "copy needs X Y W H");
            };
            if v[2] < MIN_COPY_PX || v[3] < MIN_COPY_PX {
                return reject(
                    &raw,
                    format!("copy needs W and H of at least {MIN_COPY_PX}"),
                );
            }
            if !in_coord_bounds(v[0], v[1]) {
                return reject(&raw, "copy region starts outside screenshot");
            }
            let cmd = make_command(
                "copy",
                serde_json::json!({ "x": v[0], "y": v[1], "w": v[2], "h": v[3] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "circle" => {
            let Some(v) = parse_nums(&tokens, 3) else {
                return reject(&raw, "circle needs X Y R");
            };
            if v[2] <= 0 {
                return reject(&raw, "circle needs positive R");
            }
            if !in_coord_bounds(v[0], v[1]) {
                return reject(&raw, "circle center outside screenshot");
            }
            let cmd = make_command(
                "circle",
                serde_json::json!({ "x": v[0], "y": v[1], "r": v[2] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "arrow" => {
            let Some(v) = parse_nums(&tokens, 4) else {
                return reject(&raw, "arrow needs X1 Y1 X2 Y2");
            };
            if !in_coord_bounds(v[0], v[1]) || !in_coord_bounds(v[2], v[3]) {
                return reject(&raw, "arrow point outside screenshot");
            }
            let cmd = make_command(
                "arrow",
                serde_json::json!({ "x1": v[0], "y1": v[1], "x2": v[2], "y2": v[3] }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "clear" => {
            let cmd = make_command("clear", serde_json::json!({}), raw);
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "press" => {
            if tokens.is_empty() {
                return reject(&raw, "press needs KEY[+KEY]");
            }
            let combo_src = if rest.contains('+') { rest } else { tokens[0] };
            let Some(combo) = parse_key_combo(combo_src) else {
                return reject(&raw, format!("unknown key in '{rest}'"));
            };
            let cmd = make_command("press", serde_json::json!({ "keys": combo }), raw);
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "hold" | "release" => {
            let Some(&first) = tokens.first() else {
                return reject(&raw, format!("{verb} needs KEY"));
            };
            if first.eq_ignore_ascii_case("mouse") {
                let btn = tokens
                    .get(1)
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_else(|| "left".to_string());
                if !matches!(btn.as_str(), "left" | "right" | "middle") {
                    return reject(&raw, format!("unknown mouse button '{btn}'"));
                }
                let cmd = make_command(
                    verb,
                    serde_json::json!({ "key": "mouse", "button": btn, "modifier": false }),
                    raw,
                );
                return enforce_guide_and_convert(cmd, guide_mode, norm1000_frame);
            }
            if verb == "release" && first.eq_ignore_ascii_case("all") {
                let cmd = make_command("release", serde_json::json!({ "key": "all" }), raw);
                return enforce_guide_and_convert(cmd, guide_mode, norm1000_frame);
            }
            let Some(key) = normalize_key(first) else {
                return reject(&raw, format!("unknown key '{first}'"));
            };
            let modifier = is_modifier_key(&key);
            let cmd = make_command(
                verb,
                serde_json::json!({ "key": key, "modifier": modifier }),
                raw,
            );
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        "wait" => {
            let Some(v) = parse_nums(&tokens, 1) else {
                return reject(&raw, "wait needs MS");
            };
            if !(0..=MAX_WAIT_MS).contains(&v[0]) {
                return reject(&raw, format!("wait must be 0-{MAX_WAIT_MS} ms"));
            }
            let cmd = make_command("wait", serde_json::json!({ "ms": v[0] }), raw);
            enforce_guide_and_convert(cmd, guide_mode, norm1000_frame)
        }
        _ => ParseOutcome::Prose(raw),
    }
}

/// Incremental streaming line parser; executes lines as soon as `\n` arrives.
#[derive(Debug, Clone, Default)]
pub struct LineParser {
    buffer: String,
    elements: Option<HashMap<u32, String>>,
    guide_mode: bool,
    norm1000_frame: Option<(u32, u32)>,
    in_fence: bool,
    pub prose: Vec<String>,
    pub count: usize,
}

impl LineParser {
    pub fn new(
        elements: Option<HashMap<u32, String>>,
        guide_mode: bool,
        norm1000_frame: Option<(u32, u32)>,
    ) -> Self {
        Self {
            buffer: String::new(),
            elements,
            guide_mode,
            norm1000_frame,
            in_fence: false,
            prose: Vec::new(),
            count: 0,
        }
    }

    pub fn set_elements(&mut self, elements: Option<HashMap<u32, String>>) {
        self.elements = elements;
    }

    pub fn set_guide_mode(&mut self, guide_mode: bool) {
        self.guide_mode = guide_mode;
    }

    pub fn set_norm1000_frame(&mut self, norm1000_frame: Option<(u32, u32)>) {
        self.norm1000_frame = norm1000_frame;
    }

    /// Feed a streamed text chunk; returns outcomes for all newline-terminated lines.
    pub fn feed_chunk(&mut self, chunk: &str) -> Vec<ParseOutcome> {
        self.buffer.push_str(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buffer.find('\n') {
            let line: String = self.buffer.drain(..=pos).collect();
            let line = line.trim_end_matches(&['\r', '\n'][..]);
            if let Some(outcome) = self.process_line(line) {
                out.push(outcome);
            }
        }
        out
    }

    /// Flush any remaining buffered text when the stream ends.
    pub fn flush(&mut self) -> Vec<ParseOutcome> {
        let line = std::mem::take(&mut self.buffer);
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.trim().is_empty() {
            return Vec::new();
        }
        self.process_line(trimmed).into_iter().collect()
    }

    fn process_line(&mut self, mut line: &str) -> Option<ParseOutcome> {
        let stripped = line.trim();
        if stripped.is_empty() {
            return None;
        }
        if stripped.starts_with("```") {
            self.in_fence = !self.in_fence;
            let rest = stripped.trim_matches('`').trim();
            let is_lang_tag = !rest.is_empty()
                && rest
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                && !CORE_VERBS.contains(&normalize_verb_alias(&rest.to_ascii_lowercase()));
            if rest.is_empty() || is_lang_tag {
                return None;
            }
            line = rest;
        }

        let outcome = parse_command_line(
            line,
            self.elements.as_ref(),
            self.guide_mode,
            self.norm1000_frame,
        );
        match &outcome {
            ParseOutcome::Prose(p) => {
                if p.is_empty() {
                    return None;
                }
                self.prose.push(p.clone());
            }
            ParseOutcome::Command(_) | ParseOutcome::Rejected { .. } => {
                self.count += 1;
            }
        }
        Some(outcome)
    }
}

/// Keeps a frame when its mean absolute difference exceeds `threshold` or `heartbeat_s` elapsed.
#[derive(Debug, Clone)]
pub struct ChangeGate {
    pub threshold: f64,
    pub heartbeat_s: f64,
    last_thumb: Option<Vec<u8>>,
    last_kept_t: Option<f64>,
}

impl Default for ChangeGate {
    fn default() -> Self {
        Self::new(1.5, 2.0)
    }
}

impl ChangeGate {
    pub fn new(threshold: f64, heartbeat_s: f64) -> Self {
        Self {
            threshold,
            heartbeat_s,
            last_thumb: None,
            last_kept_t: None,
        }
    }

    /// Evaluate a grayscale thumbnail against the previous kept frame.
    /// Returns `(keep, changed, mad_score)`.
    pub fn check(&mut self, gray_thumb: &[u8], now_secs: f64) -> (bool, bool, f64) {
        let mad_score = match &self.last_thumb {
            None => 255.0,
            Some(prev) if prev.len() != gray_thumb.len() => 255.0,
            Some(prev) if prev.is_empty() => 0.0,
            Some(prev) => {
                let sum: u64 = prev
                    .iter()
                    .zip(gray_thumb.iter())
                    .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() as u64)
                    .sum();
                sum as f64 / gray_thumb.len() as f64
            }
        };

        let changed = mad_score >= self.threshold;
        let heartbeat = self
            .last_kept_t
            .map(|t| (now_secs - t) >= self.heartbeat_s)
            .unwrap_or(true);
        let keep = changed || heartbeat;
        if keep {
            self.last_thumb = Some(gray_thumb.to_vec());
            self.last_kept_t = Some(now_secs);
        }
        (keep, changed, mad_score)
    }
}

/// Parsed `vendor:model` provider specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub vendor: String,
    pub module: String,
    pub model: Option<String>,
    pub raw: String,
}

impl ProviderSpec {
    pub fn parse(spec: &str) -> Result<Self, BrainError> {
        ProviderRegistry::new().parse(spec)
    }
}

#[derive(Debug, Clone)]
struct VendorEntry {
    module: String,
    model_optional: bool,
}

/// Registry mapping vendor aliases (`openai`, `claudecode`, `ollama`, ...) to backend modules.
#[derive(Debug, Clone)]
pub struct ProviderRegistry {
    vendors: HashMap<String, VendorEntry>,
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ProviderRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            vendors: HashMap::new(),
        };
        let builtins: &[(&str, &str, bool)] = &[
            ("openai", "openai_responses", false),
            ("openai-responses", "openai_responses", false),
            ("openai-realtime", "openai_realtime", false),
            ("realtime", "openai_realtime", false),
            ("anthropic", "anthropic", false),
            ("claude", "anthropic", false),
            ("gemini", "gemini", false),
            ("google", "gemini", false),
            ("gemini-live", "gemini_live", false),
            ("gemini-computer-use", "gemini_computer_use", false),
            ("openrouter", "openrouter", false),
            ("deepseek", "deepseek", false),
            ("vercel", "vercel", false),
            ("openai-compatible", "openai_compatible", false),
            ("ollama", "openai_compatible", false),
            ("lmstudio", "openai_compatible", false),
            ("vllm", "openai_compatible", false),
            ("chatgpt", "chatgpt", true),
            ("codex", "chatgpt", true),
            ("claudecode", "claude_code", true),
            ("claude-code", "claude_code", true),
            ("claude-plan", "claude_code", true),
            ("fake", "fake", true),
        ];
        for &(vendor, module, optional) in builtins {
            reg.register(vendor, module, optional);
        }
        reg
    }

    pub fn register(
        &mut self,
        vendor: impl Into<String>,
        module: impl Into<String>,
        model_optional: bool,
    ) {
        self.vendors.insert(
            vendor.into().trim().to_ascii_lowercase(),
            VendorEntry {
                module: module.into(),
                model_optional,
            },
        );
    }

    pub fn is_known_vendor(&self, vendor: &str) -> bool {
        self.vendors
            .contains_key(&vendor.trim().to_ascii_lowercase())
    }

    pub fn parse(&self, spec: &str) -> Result<ProviderSpec, BrainError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(BrainError::EmptyProviderSpec);
        }
        let (vendor_part, model_part) = match trimmed.split_once(':') {
            Some((v, m)) => (v.trim(), m.trim()),
            None => (trimmed, ""),
        };
        if vendor_part.is_empty() {
            return Err(BrainError::EmptyProviderSpec);
        }
        let vendor = vendor_part.to_ascii_lowercase();
        let entry = self
            .vendors
            .get(&vendor)
            .ok_or_else(|| BrainError::UnknownVendor(vendor.clone()))?;

        if model_part.is_empty() && !entry.model_optional {
            return Err(BrainError::MissingModel {
                spec: trimmed.to_string(),
                vendor,
            });
        }

        let model = if model_part.is_empty() {
            None
        } else {
            Some(model_part.to_string())
        };

        Ok(ProviderSpec {
            vendor,
            module: entry.module.clone(),
            model,
            raw: trimmed.to_string(),
        })
    }
}

const SAFE_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "CLAUDE_CONFIG_DIR",
    "__CF_USER_TEXT_ENCODING",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
];

const API_KEY_PREFIXES: &[&str] = &["ANTHROPIC_", "OPENAI_", "GEMINI_"];

/// Locked-down `claude -p` CLI invocation specification with stripped API-key env.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedDownCliSpec {
    pub binary: String,
    pub model: Option<String>,
    pub system_prompt: Option<String>,
}

impl Default for LockedDownCliSpec {
    fn default() -> Self {
        Self {
            binary: "claude".to_string(),
            model: None,
            system_prompt: None,
        }
    }
}

impl LockedDownCliSpec {
    pub fn new(
        binary: impl Into<String>,
        model: Option<String>,
        system_prompt: Option<String>,
    ) -> Self {
        Self {
            binary: binary.into(),
            model,
            system_prompt,
        }
    }

    /// Build the locked-down `claude -p` argv with all tools, MCP servers, slash commands,
    /// and session persistence disabled.
    pub fn build_argv(&self) -> Vec<String> {
        let mut argv = vec![
            self.binary.clone(),
            "-p".to_string(),
            "--verbose".to_string(),
            "--include-partial-messages".to_string(),
            "--input-format".to_string(),
            "stream-json".to_string(),
            "--output-format".to_string(),
            "stream-json".to_string(),
            "--tools".to_string(),
            String::new(),
            "--strict-mcp-config".to_string(),
            "--disable-slash-commands".to_string(),
            "--no-session-persistence".to_string(),
        ];

        if let Some(model) = &self.model {
            let m = model.trim();
            if !m.is_empty() && m != "default" {
                argv.push("--model".to_string());
                argv.push(m.to_string());
            }
        }

        if let Some(system) = &self.system_prompt {
            if !system.is_empty() {
                argv.push("--system-prompt".to_string());
                argv.push(system.clone());
            }
        }

        argv
    }

    /// Strip all `ANTHROPIC_*`, `OPENAI_*`, `GEMINI_*` keys and non-allowlisted vars.
    pub fn sanitized_env(src_env: &HashMap<String, String>) -> HashMap<String, String> {
        let allow: HashSet<&str> = SAFE_ENV_ALLOWLIST.iter().copied().collect();
        let mut out = HashMap::new();
        for (k, v) in src_env {
            let upper = k.to_ascii_uppercase();
            if API_KEY_PREFIXES.iter().any(|p| upper.starts_with(p)) {
                continue;
            }
            if allow.contains(k.as_str()) {
                out.insert(k.clone(), v.clone());
            }
        }
        out.insert(
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_string(),
            "1".to_string(),
        );
        out
    }
}

/// Model capability record from a provider catalog (OpenRouter, Vercel AI Gateway).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub vision: bool,
    pub tools: bool,
    pub context: u32,
    pub tested: bool,
}

impl CatalogModel {
    pub fn drives_openskydive(&self) -> bool {
        self.vision && self.tools
    }
}

/// Filter a catalog model list strictly to models supporting both `vision` and `tools`.
pub fn filter_capable_models(models: &[CatalogModel]) -> Vec<CatalogModel> {
    models
        .iter()
        .filter(|m| m.drives_openskydive())
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_elements() -> HashMap<u32, String> {
        let mut map = HashMap::new();
        map.insert(1, "Save".to_string());
        map.insert(12, "Search".to_string());
        map
    }

    #[test]
    fn lenient_markdown_and_function_call_parsing() {
        let out = parse_command_line("- click(100, 200)", None, false, None);
        assert_eq!(
            out,
            ParseOutcome::Command(ParsedCommand {
                verb: "click".to_string(),
                args: serde_json::json!({ "x": 100, "y": 200, "button": "left", "count": 1 }),
                raw: "click 100, 200".to_string(),
                is_mutating: true,
                is_guide_allowed: false,
            })
        );

        let numbered = parse_command_line("1. `hover(320, 480)`", None, false, None);
        match numbered {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.verb, "move");
                assert_eq!(cmd.args, serde_json::json!({ "x": 320, "y": 480 }));
                assert!(!cmd.is_mutating);
            }
            other => panic!("expected Command, got {other:?}"),
        }

        let right = parse_command_line("* rightclick 50, 60 x2", None, false, None);
        match right {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.verb, "click");
                assert_eq!(
                    cmd.args,
                    serde_json::json!({ "x": 50, "y": 60, "button": "right", "count": 2 })
                );
            }
            other => panic!("expected Command, got {other:?}"),
        }
    }

    #[test]
    fn smart_quotes_and_unterminated_quote_rejection() {
        let smart = parse_command_line("type \u{201C}hello, world\u{201D}", None, false, None);
        match smart {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.verb, "type");
                assert_eq!(cmd.args["text"], "hello, world");
                assert!(cmd.is_mutating);
            }
            other => panic!("expected Command, got {other:?}"),
        }

        let single_smart = parse_command_line("say \u{2018}All done!\u{2019}", None, true, None);
        match single_smart {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.verb, "say");
                assert_eq!(cmd.args["text"], "All done!");
                assert!(!cmd.is_mutating);
                assert!(cmd.is_guide_allowed);
            }
            other => panic!("expected Command, got {other:?}"),
        }

        let bad = parse_command_line("type \"cut off mid sentence", None, false, None);
        assert!(matches!(bad, ParseOutcome::Rejected { .. }));

        let escaped_bad = parse_command_line("type \"escaped trailing \\\"", None, false, None);
        assert!(matches!(escaped_bad, ParseOutcome::Rejected { .. }));
    }

    #[test]
    fn bounds_enforcement_wait_and_type() {
        assert!(matches!(
            parse_command_line("wait 10000", None, false, None),
            ParseOutcome::Command(_)
        ));
        assert!(matches!(
            parse_command_line("wait 10001", None, false, None),
            ParseOutcome::Rejected { .. }
        ));
        assert!(matches!(
            parse_command_line("sleep 250", None, true, None),
            ParseOutcome::Command(ref c) if c.verb == "wait" && c.args["ms"] == 250
        ));

        let ok_type = format!("type \"{}\"", "a".repeat(MAX_TYPE_CHARS));
        assert!(matches!(
            parse_command_line(&ok_type, None, false, None),
            ParseOutcome::Command(_)
        ));
        let too_long = format!("type \"{}\"", "a".repeat(MAX_TYPE_CHARS + 1));
        assert!(matches!(
            parse_command_line(&too_long, None, false, None),
            ParseOutcome::Rejected { .. }
        ));
    }

    #[test]
    fn element_id_lookup_and_missing_rejection() {
        let els = sample_elements();

        let press_ok = parse_command_line("press #1", Some(&els), false, None);
        match press_ok {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.verb, "el_press");
                assert_eq!(cmd.args, serde_json::json!({ "el": 1, "element": "Save" }));
                assert!(cmd.is_mutating);
            }
            other => panic!("expected Command, got {other:?}"),
        }

        let click_ok = parse_command_line("click #12", Some(&els), false, None);
        assert!(matches!(
            click_ok,
            ParseOutcome::Command(ref c) if c.verb == "el_press" && c.args["el"] == 12
        ));

        let focus_ok = parse_command_line("focus #1", Some(&els), false, None);
        assert!(matches!(
            focus_ok,
            ParseOutcome::Command(ref c) if c.verb == "el_focus" && c.args["el"] == 1
        ));

        let type_ok = parse_command_line("type #12 \"rust\"", Some(&els), false, None);
        assert!(matches!(
            type_ok,
            ParseOutcome::Command(ref c)
                if c.verb == "el_type" && c.args["el"] == 12 && c.args["text"] == "rust"
        ));

        // Missing ID
        assert!(matches!(
            parse_command_line("press #999", Some(&els), false, None),
            ParseOutcome::Rejected { .. }
        ));
        // Missing element table
        assert!(matches!(
            parse_command_line("press #1", None, false, None),
            ParseOutcome::Rejected { .. }
        ));
    }

    #[test]
    fn norm1000_coordinate_conversion() {
        let frame = Some((1920, 1080));
        let out = parse_command_line("click 500 500", None, false, frame);
        match out {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.args["x"], 960);
                assert_eq!(cmd.args["y"], 540);
                assert_eq!(cmd.raw, "click 960 540 left");
            }
            other => panic!("expected Command, got {other:?}"),
        }

        let rect = parse_command_line("inspect 100 250 500 500", None, true, frame);
        match rect {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.args["x"], 192);
                assert_eq!(cmd.args["y"], 270);
                assert_eq!(cmd.args["w"], 960);
                assert_eq!(cmd.args["h"], 540);
            }
            other => panic!("expected Command, got {other:?}"),
        }

        // Scroll deltas stay unscaled while coordinates scale
        let scr = parse_command_line("scroll 500 500 0 -120", None, false, frame);
        match scr {
            ParseOutcome::Command(cmd) => {
                assert_eq!(cmd.args["x"], 960);
                assert_eq!(cmd.args["y"], 540);
                assert_eq!(cmd.args["dx"], 0);
                assert_eq!(cmd.args["dy"], -120);
            }
            other => panic!("expected Command, got {other:?}"),
        }

        // Out of 0..=1000 grid
        assert!(matches!(
            parse_command_line("move 1001 500", None, false, frame),
            ParseOutcome::Rejected { .. }
        ));
    }

    #[test]
    fn guide_mode_refuses_mutating_and_non_guide_verbs() {
        let els = sample_elements();
        for allowed in [
            "say \"Click Save\"",
            "done \"Finished\"",
            "wait 500",
            "inspect 10 20 100 100",
            "point 100 200 \"Here\"",
            "point #1 \"Save\"",
            "circle 100 100 25",
            "arrow 10 10 100 100",
            "highlight 10 10 80 40",
            "clear",
        ] {
            let res = parse_command_line(allowed, Some(&els), true, None);
            assert!(
                matches!(res, ParseOutcome::Command(ref c) if c.is_guide_allowed),
                "expected allowed in guide mode for '{allowed}', got {res:?}"
            );
        }

        for refused in [
            "click 100 200",
            "move 100 200",
            "double 100 200",
            "drag 0 0 10 10",
            "scroll 10 10 0 -5",
            "type \"hello\"",
            "press cmd+c",
            "open \"Safari\"",
            "close \"Safari\"",
            "copy 0 0 50 50",
            "press #1",
            "focus #1",
            "type #1 \"hi\"",
        ] {
            let res = parse_command_line(refused, Some(&els), true, None);
            assert!(
                matches!(res, ParseOutcome::Rejected { .. }),
                "expected Rejected in guide mode for '{refused}', got {res:?}"
            );
        }
    }

    #[test]
    fn streaming_line_parser_executes_on_newline_and_flush() {
        let mut parser = LineParser::new(None, false, None);

        // Prose line emits immediately on newline; partial command stays buffered
        let first = parser.feed_chunk("Looking at screen.\ncli");
        assert_eq!(first, vec![ParseOutcome::Prose("Looking at screen.".to_string())]);
        assert_eq!(parser.prose, vec!["Looking at screen.".to_string()]);

        let second = parser.feed_chunk("ck 10 20\n```text\nwait 100\n");
        assert_eq!(second.len(), 2);
        assert!(matches!(&second[0], ParseOutcome::Command(c) if c.verb == "click"));
        assert!(matches!(&second[1], ParseOutcome::Command(c) if c.verb == "wait"));

        // Unterminated line buffered until flush()
        assert!(parser.feed_chunk("done \"all ").is_empty());
        let flushed = parser.flush();
        assert_eq!(flushed.len(), 1);
        assert!(matches!(&flushed[0], ParseOutcome::Rejected { .. }));
        assert!(parser.flush().is_empty());
    }

    #[test]
    fn keyboard_drag_copy_and_app_verbs() {
        match parse_command_line("hotkey cmd+shift+p", None, false, None) {
            ParseOutcome::Command(c) => {
                assert_eq!(c.verb, "press");
                assert_eq!(c.args["keys"], serde_json::json!(["cmd", "shift", "p"]));
            }
            other => panic!("unexpected: {other:?}"),
        }

        match parse_command_line("hold shift", None, false, None) {
            ParseOutcome::Command(c) => {
                assert_eq!(c.verb, "hold");
                assert_eq!(c.args, serde_json::json!({ "key": "shift", "modifier": true }));
            }
            other => panic!("unexpected: {other:?}"),
        }

        match parse_command_line("release all", None, false, None) {
            ParseOutcome::Command(c) => {
                assert_eq!(c.verb, "release");
                assert_eq!(c.args, serde_json::json!({ "key": "all" }));
                assert!(!c.is_mutating);
            }
            other => panic!("unexpected: {other:?}"),
        }

        assert!(matches!(
            parse_command_line("copy 10 20 4 4", None, false, None),
            ParseOutcome::Rejected { .. }
        ));
        assert!(matches!(
            parse_command_line("copy 10 20 64 64", None, false, None),
            ParseOutcome::Command(ref c) if c.verb == "copy"
        ));
        assert!(matches!(
            parse_command_line("open \"Safari\"", None, false, None),
            ParseOutcome::Command(ref c) if c.verb == "open" && c.args["text"] == "Safari"
        ));
        assert!(matches!(
            parse_command_line("Open the Safari browser", None, false, None),
            ParseOutcome::Prose(_)
        ));
    }

    #[test]
    fn change_gate_threshold_and_heartbeat() {
        let mut gate = ChangeGate::default();
        let frame_a = vec![100u8; 64];

        // First frame is always kept with mad_score 255
        let (keep, changed, score) = gate.check(&frame_a, 0.0);
        assert!(keep && changed && (score - 255.0).abs() < 1e-9);

        // Identical frame before heartbeat (t=0.5 < 2.0) is dropped
        let (keep, changed, score) = gate.check(&frame_a, 0.5);
        assert!(!keep && !changed && score.abs() < 1e-9);

        // Small diff below threshold (1.0 < 1.5) before heartbeat is dropped
        let mut frame_minor = frame_a.clone();
        frame_minor[0] = 164; // diff 64 across 64 pixels -> MAD = 1.0
        let (keep, changed, score) = gate.check(&frame_minor, 1.0);
        assert!(!keep && !changed && (score - 1.0).abs() < 1e-9);

        // Diff >= threshold (2.0 >= 1.5) is kept
        let mut frame_major = frame_a.clone();
        frame_major[0] = 228; // diff 128 across 64 pixels -> MAD = 2.0
        let (keep, changed, score) = gate.check(&frame_major, 1.1);
        assert!(keep && changed && (score - 2.0).abs() < 1e-9);

        // Identical to last kept frame, but heartbeat_s (2.0) elapsed -> kept via heartbeat
        let (keep, changed, score) = gate.check(&frame_major, 3.1);
        assert!(keep && !changed && score.abs() < 1e-9);
    }

    #[test]
    fn provider_spec_and_registry_validation() {
        let reg = ProviderRegistry::new();

        for required_vendor in [
            "openai:gpt-4o",
            "anthropic:claude-sonnet-4-5",
            "gemini:gemini-2.5-flash",
            "openrouter:anthropic/claude-3.5-sonnet",
            "deepseek:deepseek-chat",
            "ollama:llama3.2-vision",
            "lmstudio:qwen2.5-vl",
            "vllm:llava",
        ] {
            let parsed = reg.parse(required_vendor).unwrap();
            assert!(parsed.model.is_some());
        }

        // Missing model rejected for non-optional vendors
        assert!(matches!(
            reg.parse("openai"),
            Err(BrainError::MissingModel { .. })
        ));
        assert!(matches!(
            reg.parse("ollama:"),
            Err(BrainError::MissingModel { .. })
        ));

        // Optional model allowed for claudecode, chatgpt, fake
        for opt in ["claudecode", "chatgpt", "fake", "claudecode:sonnet"] {
            assert!(reg.parse(opt).is_ok(), "expected ok for {opt}");
        }

        // Unknown vendor rejected
        assert!(matches!(
            reg.parse("mystery:model"),
            Err(BrainError::UnknownVendor(_))
        ));
    }

    #[test]
    fn locked_down_cli_spec_argv_and_env_stripping() {
        let cli = LockedDownCliSpec::new(
            "/usr/local/bin/claude",
            Some("sonnet".to_string()),
            Some("Be concise".to_string()),
        );
        let argv = cli.build_argv();
        assert_eq!(argv[0], "/usr/local/bin/claude");
        assert!(argv.windows(2).any(|w| w == ["--tools", ""]));
        assert!(argv.contains(&"--strict-mcp-config".to_string()));
        assert!(argv.contains(&"--disable-slash-commands".to_string()));
        assert!(argv.contains(&"--no-session-persistence".to_string()));
        assert!(argv.windows(2).any(|w| w == ["--input-format", "stream-json"]));
        assert!(argv.windows(2).any(|w| w == ["--output-format", "stream-json"]));
        assert!(argv.windows(2).any(|w| w == ["--model", "sonnet"]));
        assert!(argv.windows(2).any(|w| w == ["--system-prompt", "Be concise"]));

        let mut src_env = HashMap::new();
        src_env.insert("PATH".to_string(), "/usr/bin".to_string());
        src_env.insert("HOME".to_string(), "/Users/alice".to_string());
        src_env.insert("ANTHROPIC_API_KEY".to_string(), "sk-ant-secret".to_string());
        src_env.insert("OPENAI_API_KEY".to_string(), "sk-openai-secret".to_string());
        src_env.insert("GEMINI_API_KEY".to_string(), "gem-secret".to_string());
        src_env.insert("AWS_SECRET_ACCESS_KEY".to_string(), "aws-secret".to_string());

        let clean = LockedDownCliSpec::sanitized_env(&src_env);
        assert_eq!(clean.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(clean.get("HOME").map(String::as_str), Some("/Users/alice"));
        assert_eq!(
            clean
                .get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")
                .map(String::as_str),
            Some("1")
        );
        assert!(!clean.contains_key("ANTHROPIC_API_KEY"));
        assert!(!clean.contains_key("OPENAI_API_KEY"));
        assert!(!clean.contains_key("GEMINI_API_KEY"));
        assert!(!clean.contains_key("AWS_SECRET_ACCESS_KEY"));
    }

    #[test]
    fn filter_capable_models_requires_both_vision_and_tools() {
        let models = vec![
            CatalogModel {
                id: "m1".into(),
                name: "Both".into(),
                vision: true,
                tools: true,
                context: 128_000,
                tested: true,
            },
            CatalogModel {
                id: "m2".into(),
                name: "VisionOnly".into(),
                vision: true,
                tools: false,
                context: 128_000,
                tested: false,
            },
            CatalogModel {
                id: "m3".into(),
                name: "ToolsOnly".into(),
                vision: false,
                tools: true,
                context: 128_000,
                tested: false,
            },
            CatalogModel {
                id: "m4".into(),
                name: "Neither".into(),
                vision: false,
                tools: false,
                context: 32_000,
                tested: false,
            },
        ];

        let filtered = filter_capable_models(&models);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].id, "m1");
    }
}
