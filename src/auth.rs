use axum::http::{header, HeaderMap, StatusCode};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const COOKIE_NAME: &str = "fieldlog_session";
const SESSION_TTL_SECS: u64 = 60 * 60 * 24 * 30; // 30 days

#[derive(Clone)]
pub struct AuthGate {
    allowlist: Arc<RwLock<HashSet<String>>>,
    allowlist_file: PathBuf,
    invite_code: Option<String>,
    secret: Vec<u8>,
}

impl AuthGate {
    pub fn from_env(data_dir: &Path, fallback_seed: &[u8]) -> Self {
        let mut allowlist: HashSet<String> = env::var("FIELDLOG_ALLOWLIST")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        let allowlist_file = data_dir.join("allowlist.txt");
        if let Ok(contents) = fs::read_to_string(&allowlist_file) {
            for line in contents.lines() {
                let norm = line.trim().to_ascii_lowercase();
                if !norm.is_empty() {
                    allowlist.insert(norm);
                }
            }
        }

        let invite_code = env::var("FIELDLOG_INVITE_CODE")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let secret = env::var("FIELDLOG_AUTH_SECRET")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.into_bytes())
            .unwrap_or_else(|| {
                let mut h = Sha256::new();
                h.update(b"fieldlog-auth-v1:");
                h.update(fallback_seed);
                h.finalize().to_vec()
            });

        Self {
            allowlist: Arc::new(RwLock::new(allowlist)),
            allowlist_file,
            invite_code,
            secret,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.allowlist.read().unwrap().is_empty()
    }

    pub fn is_email_allowed(&self, email: &str) -> bool {
        let norm = email.trim().to_ascii_lowercase();
        self.allowlist.read().unwrap().contains(&norm)
    }

    pub fn verify_invite_code(&self, code: &str) -> bool {
        match &self.invite_code {
            Some(expected) if !code.trim().is_empty() => {
                constant_time_eq(code.trim().as_bytes(), expected.as_bytes())
            }
            _ => false,
        }
    }

    pub fn add_to_allowlist(&self, email: &str) {
        let norm = email.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return;
        }
        let mut guard = self.allowlist.write().unwrap();
        if guard.insert(norm.clone()) {
            if let Some(parent) = self.allowlist_file.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(mut f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.allowlist_file)
            {
                let _ = writeln!(f, "{}", norm);
            }
        }
    }

    pub fn verify_credentials(&self, email: &str, passcode: &str) -> bool {
        if !self.is_enabled() {
            return true;
        }
        let norm = email.trim().to_ascii_lowercase();
        if norm.is_empty() || !norm.contains('@') {
            return false;
        }
        // Pre-approved allowlisted emails sign in with email only (zero passcode friction)
        if self.allowlist.read().unwrap().contains(&norm) {
            return true;
        }
        // New emails can still unlock instantly if they provide a valid invite passcode
        if self.verify_invite_code(passcode) {
            self.add_to_allowlist(&norm);
            return true;
        }
        false
    }

    pub fn issue_session_cookie(&self, email: &str, secure: bool) -> String {
        let norm = email.trim().to_ascii_lowercase();
        let exp = now_secs() + SESSION_TTL_SECS;
        let payload = format!("{}|{}", norm, exp);
        let sig = self.sign(&payload);
        let token = format!("{}|{}|{}", norm, exp, sig);
        let secure_flag = if secure { "; Secure" } else { "" };
        format!(
            "{}={}; Path=/; HttpOnly; SameSite=Lax; Max-Age={}{}",
            COOKIE_NAME, token, SESSION_TTL_SECS, secure_flag
        )
    }

    pub fn clear_session_cookie(&self) -> String {
        format!(
            "{}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0",
            COOKIE_NAME
        )
    }

    pub fn authenticated_email(&self, headers: &HeaderMap) -> Option<String> {
        if !self.is_enabled() {
            return Some("local".to_string());
        }
        let cookie_hdr = headers.get(header::COOKIE)?.to_str().ok()?;
        for part in cookie_hdr.split(';') {
            let trimmed = part.trim();
            if let Some(val) = trimmed.strip_prefix(&format!("{}=", COOKIE_NAME)) {
                let parts: Vec<&str> = val.split('|').collect();
                if parts.len() != 3 {
                    continue;
                }
                let email = parts[0].trim().to_ascii_lowercase();
                let exp: u64 = parts[1].parse().ok()?;
                let sig = parts[2];
                if exp < now_secs() || !self.allowlist.read().unwrap().contains(&email) {
                    continue;
                }
                let expected = self.sign(&format!("{}|{}", email, exp));
                if constant_time_eq(sig.as_bytes(), expected.as_bytes()) {
                    return Some(email);
                }
            }
        }
        None
    }

    pub fn require_auth(&self, headers: &HeaderMap) -> Result<String, (StatusCode, String)> {
        self.authenticated_email(headers)
            .ok_or_else(|| (StatusCode::UNAUTHORIZED, "allowlist login required".to_string()))
    }

    fn sign(&self, payload: &str) -> String {
        let mut h = Sha256::new();
        h.update(&self.secret);
        h.update(b":");
        h.update(payload.as_bytes());
        hex::encode(h.finalize())
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
