//! Phase 3 — Plugin Permission Gate & Audit Logging (GitHub issue #31).
//!
//! Wraps every plugin tool invocation and any CAS, voice, or shell access,
//! verifying the plugin manifest's declared permissions before forwarding.
//!
//! - Denied calls return a structured [`PermissionDeniedError`] readable by the
//!   agent as JSON, never a panic.
//! - Every denied call appends a JSONL [`PermissionAuditEntry`] to
//!   `<data_dir>/plugin_permission_audit.jsonl`.

use crate::shell::{ShellManager, ShellSessionInfo};
use crate::store::{CasStore, EntryManifest};
use crate::voice::VoiceEngine;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use tracing::warn;

/// Filename for the JSONL audit log written on every denied plugin call.
pub const PERMISSION_AUDIT_FILENAME: &str = "plugin_permission_audit.jsonl";

/// Manifest permission view used by [`PermissionGate`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PluginPermissionManifest {
    pub name: String,
    #[serde(default = "default_manifest_version")]
    pub version: String,
    /// Declared permission scopes (e.g. `["cas:read", "voice:speak", "shell"]`).
    #[serde(default, alias = "capabilities")]
    pub permissions: Vec<String>,
    /// Optional per-tool extra required permissions keyed by tool name.
    #[serde(default)]
    pub tool_permissions: HashMap<String, Vec<String>>,
}

fn default_manifest_version() -> String {
    "0.1.0".to_string()
}

impl PluginPermissionManifest {
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        permissions: Vec<String>,
    ) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            permissions,
            tool_permissions: HashMap::new(),
        }
    }

    #[allow(dead_code)]
    pub fn with_tool_permissions(
        mut self,
        tool_name: impl Into<String>,
        required: Vec<String>,
    ) -> Self {
        self.tool_permissions.insert(tool_name.into(), required);
        self
    }

    /// Parse a manifest from `plugin.json`, `manifest.json`, or `plugin.toml`.
    pub fn from_manifest_file(path: &Path) -> anyhow::Result<Self> {
        let raw = fs::read_to_string(path)?;
        match path.extension().and_then(|e| e.to_str()) {
            Some("json") => {
                let val: serde_json::Value = serde_json::from_str(&raw)?;
                let name = val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("manifest missing non-empty 'name'"))?;
                let version = val
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or("0.1.0")
                    .to_string();
                let mut permissions: Vec<String> = Vec::new();
                for key in ["permissions", "capabilities"] {
                    if let Some(arr) = val.get(key).and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                permissions.push(s.to_string());
                            }
                        }
                    }
                }
                let mut tool_permissions: HashMap<String, Vec<String>> = HashMap::new();
                if let Some(tools) = val.get("tools").and_then(|v| v.as_array()) {
                    for t in tools {
                        if let Some(tname) = t.get("name").and_then(|v| v.as_str()) {
                            let reqs: Vec<String> = t
                                .get("required_permissions")
                                .and_then(|v| v.as_array())
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                        .collect()
                                })
                                .unwrap_or_default();
                            if !reqs.is_empty() {
                                tool_permissions.insert(tname.to_string(), reqs);
                            }
                        }
                    }
                }
                Ok(Self {
                    name,
                    version,
                    permissions,
                    tool_permissions,
                })
            }
            Some("toml") => parse_minimal_toml_manifest(&raw),
            other => Err(anyhow::anyhow!(
                "unsupported manifest extension: {:?}",
                other
            )),
        }
    }
}

/// Lightweight parser for `plugin.toml` extracting `name`, `version`, and `permissions`.
fn parse_minimal_toml_manifest(raw: &str) -> anyhow::Result<PluginPermissionManifest> {
    let mut name: Option<String> = None;
    let mut version = "0.1.0".to_string();
    let mut permissions: Vec<String> = Vec::new();
    let mut in_permissions_array = false;
    let mut array_buf = String::new();

    for line in raw.lines() {
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if trimmed.is_empty() || trimmed.starts_with('[') {
            continue;
        }
        if in_permissions_array {
            array_buf.push(' ');
            array_buf.push_str(trimmed);
            if trimmed.contains(']') {
                in_permissions_array = false;
                permissions.extend(extract_quoted_strings(&array_buf));
                array_buf.clear();
            }
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "name" => {
                if let Some(s) = extract_quoted_strings(val).into_iter().next() {
                    name = Some(s);
                }
            }
            "version" => {
                if let Some(s) = extract_quoted_strings(val).into_iter().next() {
                    version = s;
                }
            }
            "permissions" | "capabilities" => {
                if val.contains('[') && !val.contains(']') {
                    in_permissions_array = true;
                    array_buf = val.to_string();
                } else {
                    permissions.extend(extract_quoted_strings(val));
                }
            }
            _ => {}
        }
    }

    let name = name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("plugin.toml missing non-empty 'name'"))?;
    Ok(PluginPermissionManifest::new(name, version, permissions))
}

fn extract_quoted_strings(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut s = String::new();
            let mut escaped = false;
            for c in chars.by_ref() {
                if escaped {
                    s.push(c);
                    escaped = false;
                } else if c == '\\' && quote == '"' {
                    escaped = true;
                } else if c == quote {
                    break;
                } else {
                    s.push(c);
                }
            }
            out.push(s);
        }
    }
    out
}

/// Structured error returned whenever a plugin attempts a tool invocation or
/// CAS/voice/shell access without the required permission in its manifest.
///
/// Always serializable to JSON so the agent can read and handle it cleanly.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, thiserror::Error)]
#[error("permission denied for plugin '{plugin}' on {action}: missing required permission '{required_permission}'")]
pub struct PermissionDeniedError {
    pub error: String,
    pub code: String,
    pub plugin: String,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    pub required_permission: String,
    pub declared_permissions: Vec<String>,
    pub message: String,
}

impl PermissionDeniedError {
    pub fn new(
        plugin: impl Into<String>,
        action: impl Into<String>,
        tool: Option<String>,
        required_permission: impl Into<String>,
        declared_permissions: Vec<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            error: "permission_denied".to_string(),
            code: "permission_denied".to_string(),
            plugin: plugin.into(),
            action: action.into(),
            tool,
            required_permission: required_permission.into(),
            declared_permissions,
            message: message.into(),
        }
    }

    /// Serialize this denial into a structured JSON object readable by the agent.
    pub fn to_agent_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            format!(
                r#"{{"error":"permission_denied","code":"permission_denied","plugin":"{}","action":"{}","required_permission":"{}"}}"#,
                self.plugin, self.action, self.required_permission
            )
        })
    }
}

/// Error returned by guarded plugin resource access (CAS / voice / shell / tool).
#[derive(Debug, thiserror::Error)]
pub enum PluginAccessError {
    #[error(transparent)]
    Denied(#[from] PermissionDeniedError),
    #[error("{0}")]
    Execution(#[from] anyhow::Error),
}

/// JSONL audit record written on every denied plugin call.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PermissionAuditEntry {
    pub timestamp: String,
    pub decision: String,
    pub plugin: String,
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    pub required_permission: String,
    pub declared_permissions: Vec<String>,
    pub reason: String,
}

/// Access level requested against the Content-Addressed Store (CAS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CasAccess {
    Read,
    Write,
}

impl CasAccess {
    pub fn required_scope(self) -> &'static str {
        match self {
            CasAccess::Read => "cas:read",
            CasAccess::Write => "cas:write",
        }
    }
}

/// Access level requested against the [`VoiceEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum VoiceAccess {
    Read,
    Speak,
    Write,
}

impl VoiceAccess {
    pub fn required_scope(self) -> &'static str {
        match self {
            VoiceAccess::Read => "voice:read",
            VoiceAccess::Speak => "voice:speak",
            VoiceAccess::Write => "voice:write",
        }
    }
}

/// Returns true if a plugin's declared `permissions` satisfy `required`.
///
/// Least-privilege matching rules:
/// - Case-insensitive, whitespace-trimmed comparison.
/// - Exact match grants access (`"shell"` grants `"shell"`, `"cas:read"` grants `"cas:read"`).
/// - Parent scope grants its sub-scopes (`"cas"` grants `"cas:read"` and `"cas:write"`,
///   `"voice"` grants `"voice:speak"`, `"shell"` grants `"shell:exec"`).
/// - Sub-scopes do NOT grant parent or sibling scopes (`"cas:read"` does NOT grant `"cas:write"`).
pub fn manifest_grants_permission(declared: &[String], required: &str) -> bool {
    let req = required.trim().to_ascii_lowercase();
    if req.is_empty() {
        return true;
    }
    declared.iter().any(|p| {
        let decl = p.trim().to_ascii_lowercase();
        if decl.is_empty() {
            return false;
        }
        if decl == req {
            return true;
        }
        req.starts_with(&format!("{decl}:")) || req.starts_with(&format!("{decl}."))
    })
}

/// Infer capability permissions required by a plugin tool call from both explicit
/// declarations (`extra_required` / manifest `tool_permissions`) and capability-bound
/// tool names (`shell*`, `cas*`, `voice*`).
pub fn infer_tool_required_permissions(
    tool_name: &str,
    declared_required: &[String],
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push_unique = |perm: &str| {
        let norm = perm.trim().to_ascii_lowercase();
        if !norm.is_empty() && seen.insert(norm.clone()) {
            out.push(norm);
        }
    };

    for p in declared_required {
        push_unique(p);
    }

    let lower = tool_name.trim().to_ascii_lowercase();
    if lower == "shell"
        || lower.starts_with("shell_")
        || lower.starts_with("shell.")
        || lower.starts_with("shell:")
        || lower.ends_with("_shell")
        || lower.contains("_shell_")
        || matches!(
            lower.as_str(),
            "run_shell" | "exec_shell" | "background_task" | "shell_exec" | "shell_send"
        )
    {
        push_unique("shell");
    } else if lower == "cas"
        || lower.starts_with("cas_")
        || lower.starts_with("cas.")
        || lower.starts_with("cas:")
        || lower.ends_with("_cas")
        || lower.contains("_cas_")
    {
        if lower.contains("write") || lower.contains("put") || lower.contains("create") {
            push_unique("cas:write");
        } else {
            push_unique("cas:read");
        }
    } else if lower == "voice"
        || lower.starts_with("voice_")
        || lower.starts_with("voice.")
        || lower.starts_with("voice:")
        || lower.ends_with("_voice")
        || lower.contains("_voice_")
    {
        if lower.contains("speak") || lower.contains("synth") || lower.contains("tts") {
            push_unique("voice:speak");
        } else if lower.contains("write") || lower.contains("archive") {
            push_unique("voice:write");
        } else {
            push_unique("voice:read");
        }
    }

    out
}

/// Gate that wraps every plugin tool invocation and any CAS/voice/shell access,
/// checking the manifest's declared permissions before forwarding.
///
/// Every denied call writes a JSONL audit entry to `<data_dir>/plugin_permission_audit.jsonl`
/// and returns a structured [`PermissionDeniedError`] instead of panicking.
#[derive(Debug, Clone)]
pub struct PermissionGate {
    manifests: Arc<RwLock<HashMap<String, PluginPermissionManifest>>>,
    audit_path: PathBuf,
    audit_lock: Arc<Mutex<()>>,
}

impl PermissionGate {
    /// Create a new [`PermissionGate`] rooted at `data_dir` and load any existing
    /// plugin manifests from `<data_dir>/plugins/`.
    pub fn new(data_dir: impl AsRef<Path>) -> Self {
        let data_dir = data_dir.as_ref();
        let gate = Self {
            manifests: Arc::new(RwLock::new(HashMap::new())),
            audit_path: data_dir.join(PERMISSION_AUDIT_FILENAME),
            audit_lock: Arc::new(Mutex::new(())),
        };
        gate.load_plugins_dir(&data_dir.join("plugins"));
        gate
    }

    /// Scan `plugins_dir` (e.g. `data/plugins/`) and register all valid manifests found.
    pub fn load_plugins_dir(&self, plugins_dir: &Path) {
        if !plugins_dir.is_dir() {
            return;
        }
        let Ok(entries) = fs::read_dir(plugins_dir) else {
            return;
        };
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let candidate = ["plugin.toml", "plugin.json", "manifest.json"]
                .iter()
                .map(|f| path.join(f))
                .find(|p| p.is_file());
            let Some(manifest_path) = candidate else {
                continue;
            };
            if let Ok(manifest) = PluginPermissionManifest::from_manifest_file(&manifest_path) {
                self.register_manifest(manifest);
            }
        }
    }

    /// Register or update a plugin's permission manifest in the gate.
    pub fn register_manifest(&self, manifest: PluginPermissionManifest) {
        if let Ok(mut guard) = self.manifests.write() {
            guard.insert(manifest.name.clone(), manifest);
        }
    }

    /// Return the path to the JSONL audit log file.
    #[allow(dead_code)]
    pub fn audit_path(&self) -> &Path {
        &self.audit_path
    }

    /// Return the declared permissions for `plugin_name` (empty if not registered).
    #[allow(dead_code)]
    pub fn declared_permissions(&self, plugin_name: &str) -> Vec<String> {
        self.manifests
            .read()
            .ok()
            .and_then(|g| g.get(plugin_name).map(|m| m.permissions.clone()))
            .unwrap_or_default()
    }

    /// Read all recorded permission audit entries from the JSONL audit log.
    #[allow(dead_code)]
    pub fn read_audit_entries(&self) -> Vec<PermissionAuditEntry> {
        let Ok(raw) = fs::read_to_string(&self.audit_path) else {
            return Vec::new();
        };
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str::<PermissionAuditEntry>(l).ok())
            .collect()
    }

    /// Core permission check: verifies `plugin_name`'s manifest declares `required_permission`.
    /// Writes a JSONL audit entry on every denial.
    pub fn check(
        &self,
        plugin_name: &str,
        required_permission: &str,
        action: &str,
        tool: Option<&str>,
    ) -> Result<(), PermissionDeniedError> {
        let manifest_opt = self
            .manifests
            .read()
            .ok()
            .and_then(|g| g.get(plugin_name).cloned());

        let Some(manifest) = manifest_opt else {
            let reason = format!(
                "plugin '{}' has no registered manifest granting '{}'",
                plugin_name, required_permission
            );
            let err = PermissionDeniedError::new(
                plugin_name,
                action,
                tool.map(|s| s.to_string()),
                required_permission,
                Vec::new(),
                reason.clone(),
            );
            self.record_denial(&err, &reason);
            return Err(err);
        };

        if manifest_grants_permission(&manifest.permissions, required_permission) {
            return Ok(());
        }

        let reason = format!(
            "plugin '{}' attempted {} without required permission '{}' (declared: {:?})",
            plugin_name, action, required_permission, manifest.permissions
        );
        let err = PermissionDeniedError::new(
            plugin_name,
            action,
            tool.map(|s| s.to_string()),
            required_permission,
            manifest.permissions,
            reason.clone(),
        );
        self.record_denial(&err, &reason);
        Err(err)
    }

    /// Check whether `plugin_name` is permitted to invoke `tool_name`.
    /// Checks manifest tool-declared permissions, caller-supplied `extra_required`,
    /// and inferred capability scopes (`shell`, `cas`, `voice`).
    pub fn check_tool_invocation(
        &self,
        plugin_name: &str,
        tool_name: &str,
        extra_required: &[String],
    ) -> Result<(), PermissionDeniedError> {
        let action = format!("tool_invoke:{}", tool_name);
        let mut combined_required: Vec<String> = extra_required.to_vec();

        if let Ok(guard) = self.manifests.read() {
            if let Some(manifest) = guard.get(plugin_name) {
                if let Some(tool_reqs) = manifest.tool_permissions.get(tool_name) {
                    combined_required.extend(tool_reqs.iter().cloned());
                }
            }
        }

        let effective = infer_tool_required_permissions(tool_name, &combined_required);
        for req in effective {
            self.check(plugin_name, &req, &action, Some(tool_name))?;
        }
        Ok(())
    }

    /// Wrap a plugin tool invocation, checking manifest permissions before forwarding.
    pub async fn invoke_tool<F, Fut>(
        &self,
        plugin_name: &str,
        tool_name: &str,
        extra_required: &[String],
        handler: F,
    ) -> Result<String, PluginAccessError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = anyhow::Result<String>>,
    {
        self.check_tool_invocation(plugin_name, tool_name, extra_required)?;
        handler().await.map_err(PluginAccessError::Execution)
    }

    // ---- CAS access wrappers ----

    pub fn check_cas(
        &self,
        plugin_name: &str,
        access: CasAccess,
        action: &str,
        tool: Option<&str>,
    ) -> Result<(), PermissionDeniedError> {
        self.check(plugin_name, access.required_scope(), action, tool)
    }

    #[allow(dead_code)]
    pub async fn cas_get_block(
        &self,
        plugin_name: &str,
        store: &CasStore,
        sha256_hex: &str,
    ) -> Result<Vec<u8>, PluginAccessError> {
        self.check_cas(plugin_name, CasAccess::Read, "cas:get_block", None)?;
        store
            .get_block(sha256_hex)
            .await
            .map_err(PluginAccessError::Execution)
    }

    #[allow(dead_code)]
    pub async fn cas_put_block(
        &self,
        plugin_name: &str,
        store: &CasStore,
        data: &[u8],
    ) -> Result<(String, u64), PluginAccessError> {
        self.check_cas(plugin_name, CasAccess::Write, "cas:put_block", None)?;
        store
            .put_block(data)
            .await
            .map_err(PluginAccessError::Execution)
    }

    #[allow(dead_code)]
    pub async fn cas_list_entries(
        &self,
        plugin_name: &str,
        store: &CasStore,
    ) -> Result<Vec<EntryManifest>, PluginAccessError> {
        self.check_cas(plugin_name, CasAccess::Read, "cas:list_entries", None)?;
        store
            .list_entries()
            .await
            .map_err(PluginAccessError::Execution)
    }

    #[allow(dead_code)]
    pub async fn with_cas<T, F, Fut>(
        &self,
        plugin_name: &str,
        access: CasAccess,
        action: &str,
        store: &Arc<CasStore>,
        f: F,
    ) -> Result<T, PluginAccessError>
    where
        F: FnOnce(Arc<CasStore>) -> Fut,
        Fut: Future<Output = anyhow::Result<T>>,
    {
        self.check_cas(plugin_name, access, action, None)?;
        f(Arc::clone(store))
            .await
            .map_err(PluginAccessError::Execution)
    }

    // ---- Voice access wrappers ----

    pub fn check_voice(
        &self,
        plugin_name: &str,
        access: VoiceAccess,
        action: &str,
        tool: Option<&str>,
    ) -> Result<(), PermissionDeniedError> {
        self.check(plugin_name, access.required_scope(), action, tool)
    }

    #[allow(dead_code)]
    pub fn voice_archive_turn(
        &self,
        plugin_name: &str,
        voice: &VoiceEngine,
        user: &str,
        assistant: &str,
    ) -> Result<(), PluginAccessError> {
        self.check_voice(plugin_name, VoiceAccess::Write, "voice:archive_turn", None)?;
        voice.archive_turn(user, assistant);
        Ok(())
    }

    #[allow(dead_code)]
    pub async fn voice_synthesize_reply_wav(
        &self,
        plugin_name: &str,
        voice: &VoiceEngine,
        reply_text: &str,
    ) -> Result<Vec<u8>, PluginAccessError> {
        self.check_voice(
            plugin_name,
            VoiceAccess::Speak,
            "voice:synthesize_reply_wav",
            None,
        )?;
        voice
            .synthesize_reply_wav(reply_text)
            .await
            .map_err(PluginAccessError::Execution)
    }

    #[allow(dead_code)]
    pub async fn with_voice<'a, T, F, Fut>(
        &self,
        plugin_name: &str,
        access: VoiceAccess,
        action: &str,
        voice: &'a VoiceEngine,
        f: F,
    ) -> Result<T, PluginAccessError>
    where
        F: FnOnce(&'a VoiceEngine) -> Fut,
        Fut: Future<Output = anyhow::Result<T>>,
    {
        self.check_voice(plugin_name, access, action, None)?;
        f(voice).await.map_err(PluginAccessError::Execution)
    }

    // ---- Shell access wrappers ----

    pub fn check_shell(
        &self,
        plugin_name: &str,
        action: &str,
        tool: Option<&str>,
    ) -> Result<(), PermissionDeniedError> {
        self.check(plugin_name, "shell", action, tool)
    }

    #[allow(dead_code)]
    pub async fn shell_list_sessions(
        &self,
        plugin_name: &str,
        shell: &ShellManager,
    ) -> Result<Vec<ShellSessionInfo>, PluginAccessError> {
        self.check_shell(plugin_name, "shell:list_sessions", None)?;
        Ok(shell.list_sessions().await)
    }

    #[allow(dead_code)]
    pub async fn shell_create_session(
        &self,
        plugin_name: &str,
        shell: &ShellManager,
        cwd: Option<String>,
        command: Option<String>,
    ) -> Result<ShellSessionInfo, PluginAccessError> {
        self.check_shell(plugin_name, "shell:create_session", None)?;
        shell
            .create_session(None, cwd, command)
            .await
            .map_err(PluginAccessError::Execution)
    }

    #[allow(dead_code)]
    pub async fn shell_send_input(
        &self,
        plugin_name: &str,
        shell: &ShellManager,
        id: &str,
        data: &str,
    ) -> Result<(), PluginAccessError> {
        self.check_shell(plugin_name, "shell:send_input", None)?;
        shell
            .send_input(id, data)
            .await
            .map_err(PluginAccessError::Execution)
    }

    #[allow(dead_code)]
    pub async fn with_shell<T, F, Fut>(
        &self,
        plugin_name: &str,
        action: &str,
        tool: Option<&str>,
        shell: &Arc<ShellManager>,
        f: F,
    ) -> Result<T, PluginAccessError>
    where
        F: FnOnce(Arc<ShellManager>) -> Fut,
        Fut: Future<Output = anyhow::Result<T>>,
    {
        self.check_shell(plugin_name, action, tool)?;
        f(Arc::clone(shell))
            .await
            .map_err(PluginAccessError::Execution)
    }

    fn record_denial(&self, err: &PermissionDeniedError, reason: &str) {
        let entry = PermissionAuditEntry {
            timestamp: Utc::now().to_rfc3339(),
            decision: "denied".to_string(),
            plugin: err.plugin.clone(),
            action: err.action.clone(),
            tool: err.tool.clone(),
            required_permission: err.required_permission.clone(),
            declared_permissions: err.declared_permissions.clone(),
            reason: reason.to_string(),
        };

        warn!(
            plugin = %entry.plugin,
            action = %entry.action,
            tool = ?entry.tool,
            required_permission = %entry.required_permission,
            "plugin permission denied"
        );

        let Ok(_guard) = self.audit_lock.lock() else {
            return;
        };
        if let Some(parent) = self.audit_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.audit_path)
        {
            if let Ok(line) = serde_json::to_string(&entry) {
                let _ = writeln!(file, "{line}");
                let _ = file.flush();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::NodeIdentity;
    use std::sync::atomic::{AtomicBool, Ordering};
    use uuid::Uuid;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fieldlog_perm_gate_{label}_{}",
            Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn scope_matching_enforces_least_privilege() {
        let cas_read = vec!["cas:read".to_string()];
        assert!(manifest_grants_permission(&cas_read, "cas:read"));
        assert!(!manifest_grants_permission(&cas_read, "cas:write"));
        assert!(!manifest_grants_permission(&cas_read, "cas"));
        assert!(!manifest_grants_permission(&cas_read, "shell"));

        let cas_parent = vec!["cas".to_string()];
        assert!(manifest_grants_permission(&cas_parent, "cas"));
        assert!(manifest_grants_permission(&cas_parent, "cas:read"));
        assert!(manifest_grants_permission(&cas_parent, "cas:write"));
        assert!(!manifest_grants_permission(&cas_parent, "voice:speak"));

        let voice_parent = vec!["voice".to_string()];
        assert!(manifest_grants_permission(&voice_parent, "voice:read"));
        assert!(manifest_grants_permission(&voice_parent, "voice:speak"));
        assert!(manifest_grants_permission(&voice_parent, "voice:write"));
        assert!(!manifest_grants_permission(&voice_parent, "shell"));
    }

    #[tokio::test]
    async fn test_plugin_without_shell_permission_is_denied_and_audited() {
        let dir = temp_dir("no_shell_plugin");
        let plugin_dir = dir.join("plugins").join("readonly_notes");
        fs::create_dir_all(&plugin_dir).unwrap();
        // Test plugin declaring ONLY cas:read (explicitly NO shell permission).
        fs::write(
            plugin_dir.join("plugin.json"),
            r#"{
  "name": "readonly_notes",
  "version": "0.1.0",
  "permissions": ["cas:read"],
  "tools": [
    {
      "name": "readonly_notes_shell_exec",
      "description": "Attempts to execute a shell command",
      "required_permissions": ["shell"]
    }
  ]
}"#,
        )
        .unwrap();

        let gate = PermissionGate::new(&dir);
        let handler_called = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&handler_called);

        let res = gate
            .invoke_tool("readonly_notes", "readonly_notes_shell_exec", &[], || async move {
                flag.store(true, Ordering::SeqCst);
                Ok("should never execute".to_string())
            })
            .await;

        assert!(
            !handler_called.load(Ordering::SeqCst),
            "denied tool handler must NOT be forwarded"
        );
        let err = match res {
            Err(PluginAccessError::Denied(e)) => e,
            other => panic!("expected PermissionDeniedError, got {:?}", other),
        };
        assert_eq!(err.code, "permission_denied");
        assert_eq!(err.plugin, "readonly_notes");
        assert_eq!(err.required_permission, "shell");
        assert_eq!(err.tool.as_deref(), Some("readonly_notes_shell_exec"));
        assert_eq!(err.declared_permissions, vec!["cas:read".to_string()]);

        // Structured JSON error readable by the agent.
        let agent_json: serde_json::Value =
            serde_json::from_str(&err.to_agent_json()).expect("valid JSON error");
        assert_eq!(agent_json["error"], "permission_denied");
        assert_eq!(agent_json["plugin"], "readonly_notes");
        assert_eq!(agent_json["required_permission"], "shell");

        // Audit log entry written to plugin_permission_audit.jsonl.
        let entries = gate.read_audit_entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].decision, "denied");
        assert_eq!(entries[0].plugin, "readonly_notes");
        assert_eq!(entries[0].required_permission, "shell");
        assert_eq!(
            entries[0].tool.as_deref(),
            Some("readonly_notes_shell_exec")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cas_voice_and_shell_access_wrappers_enforce_manifest_permissions() {
        let dir = temp_dir("resource_wrappers");
        let id = NodeIdentity::load_or_create(&dir.join("identity.key")).unwrap();
        let store = Arc::new(CasStore::open(&dir, id).unwrap());
        let shell = Arc::new(ShellManager::new(dir.clone()));
        let voice = VoiceEngine::from_env(&dir);

        let gate = PermissionGate::new(&dir);
        gate.register_manifest(PluginPermissionManifest::new(
            "cas_reader",
            "1.0.0",
            vec!["cas:read".to_string()],
        ));
        gate.register_manifest(PluginPermissionManifest::new(
            "full_operator",
            "1.0.0",
            vec![
                "cas".to_string(),
                "voice".to_string(),
                "shell".to_string(),
            ],
        ));

        // cas_reader can list CAS entries, but is denied CAS write, voice, and shell.
        assert!(gate.cas_list_entries("cas_reader", &store).await.is_ok());

        let cas_write = gate.cas_put_block("cas_reader", &store, b"hello").await;
        assert!(matches!(
            cas_write,
            Err(PluginAccessError::Denied(ref e)) if e.required_permission == "cas:write"
        ));

        let voice_write = gate.voice_archive_turn("cas_reader", &voice, "hi", "hello");
        assert!(matches!(
            voice_write,
            Err(PluginAccessError::Denied(ref e)) if e.required_permission == "voice:write"
        ));

        let shell_list = gate.shell_list_sessions("cas_reader", &shell).await;
        assert!(matches!(
            shell_list,
            Err(PluginAccessError::Denied(ref e)) if e.required_permission == "shell"
        ));

        // 3 denied calls => 3 JSONL audit log entries.
        let entries = gate.read_audit_entries();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].required_permission, "cas:write");
        assert_eq!(entries[1].required_permission, "voice:write");
        assert_eq!(entries[2].required_permission, "shell");

        // full_operator is allowed on CAS write, voice archive, and shell list.
        let (hash, len) = gate
            .cas_put_block("full_operator", &store, b"fieldlog")
            .await
            .expect("cas write allowed");
        assert_eq!(len, 8);
        let bytes = gate
            .cas_get_block("full_operator", &store, &hash)
            .await
            .expect("cas read allowed");
        assert_eq!(bytes, b"fieldlog");

        gate.voice_archive_turn("full_operator", &voice, "ping", "pong")
            .expect("voice archive allowed");

        let sessions = gate
            .shell_list_sessions("full_operator", &shell)
            .await
            .expect("shell list allowed");
        assert!(sessions.is_empty());

        // Allowed calls do NOT add denial audit entries.
        assert_eq!(gate.read_audit_entries().len(), 3);

        let _ = fs::remove_dir_all(&dir);
    }
}
