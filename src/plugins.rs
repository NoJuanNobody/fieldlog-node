//! FieldLog Plugin Manager & Local-First Marketplace (Phases 0–6, GitHub issue #31).
//!
//! ## Phase 6 Open Decisions — Local-First v1 Defaults & TODOs
//!
//! 1. **Hot-reload**:
//!    - *v1 default*: Explicit reload on lifecycle mutations (install / enable / disable / delete)
//!      and on-demand catalog scan (`GET /api/plugins/marketplace` + UI refresh button). No
//!      background filesystem watcher is spawned in v1 to avoid FSEvents churn and partial-write
//!      races while editing plugins locally.
//!    - `TODO(phase-6/hot-reload)`: Add an optional debounced filesystem watcher (e.g. `notify`)
//!      on `data/plugins/` and configured marketplace directories for live hot-reload.
//!
//! 2. **Centralized vs P2P backend**:
//!    - *v1 default*: Pure local-first directory + persisted pinned list of local plugin source
//!      directories (`data/plugins/marketplace.json`), with zero network calls or central registry
//!      dependency. Supports `FIELDLOG_MARKETPLACE_DIR`, `<data_dir>/marketplace`, bundled
//!      `./marketplace`, and any user-pinned local/shared folders.
//!    - `TODO(phase-6/p2p-backend)`: Extend `MarketplaceConfig::pinned_sources` to support TinCan
//!      mesh paths (`tincan://peer/plugins`) and peer-replicated catalog manifests once P2P blob
//!      sync lands, keeping local directories as the offline-first fallback.
//!
//! 3. **Compatibility versioning**:
//!    - *v1 default*: Optional `min_fieldlog_version` / `max_fieldlog_version` fields in
//!      `plugin.toml` / `plugin.json`, compared against `FIELDLOG_VERSION` (`CARGO_PKG_VERSION`)
//!      using lightweight `major.minor.patch` comparison. Missing bounds default to compatible;
//!      incompatible listings remain visible with `compatible: false` and a non-blocking warning
//!      note.
//!    - `TODO(phase-6/compat-versioning)`: Enforce strict semver range constraints (e.g.
//!      `semver::VersionReq`) and a dedicated `plugin_api_version` ABI gate once the plugin SDK
//!      stabilizes.

use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use tokio::sync::RwLock;
use tracing::{info, warn};

/// Current FieldLog node version used for lightweight plugin compatibility checks.
pub const FIELDLOG_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Persisted enable/disable state stored at `data/plugins/state.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PluginStateFile {
    #[serde(default)]
    pub enabled: BTreeMap<String, bool>,
}

/// Persisted local-first marketplace configuration stored at `data/plugins/marketplace.json`.
///
/// TODO(phase-6/p2p-backend): Support TinCan mesh / shared-folder URIs in `pinned_sources`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct MarketplaceConfig {
    /// Optional primary local marketplace directory override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marketplace_dir: Option<String>,
    /// Pinned list of additional local plugin source directories (shared folder / TinCan mesh mount later).
    #[serde(default)]
    pub pinned_sources: Vec<String>,
}

/// Plugin manifest stored at `data/plugins/<name>/plugin.json` (or `plugin.toml` / `manifest.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginManifest {
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui_entry: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Optional minimum compatible FieldLog version (e.g. `"0.2.0"`).
    /// TODO(phase-6/compat-versioning): Upgrade to full semver::VersionReq + plugin_api_version.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_fieldlog_version: Option<String>,
    /// Optional maximum compatible FieldLog version (e.g. `"0.9.9"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fieldlog_version: Option<String>,
}

fn default_version() -> String {
    "0.1.0".to_string()
}

/// Public summary of an installed plugin returned by `/api/plugins`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginInfo {
    pub name: String,
    pub version: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    pub enabled: bool,
    pub loaded: bool,
    pub has_ui: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ui_url: Option<String>,
    pub installed_at: String,
}

/// Public listing of a plugin discovered in the local marketplace directory or pinned sources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketplacePlugin {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description_md: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icon: Option<String>,
    #[serde(default)]
    pub permissions: Vec<String>,
    pub permissions_summary: String,
    pub has_ui: bool,
    pub installed: bool,
    pub enabled: bool,
    pub source_dir: String,
    pub source_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_fieldlog_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_fieldlog_version: Option<String>,
    pub compatible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compatibility_note: Option<String>,
}

/// Request payload for `POST /api/plugins/install`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginInstallReq {
    /// Plugin slug name (optional when `source_path` or `marketplace_id` has a manifest with `name`).
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub author: Option<String>,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub permissions: Option<Vec<String>>,
    #[serde(default)]
    pub capabilities: Option<Vec<String>>,
    /// Relative path inside the plugin directory to its HTML UI file (e.g. `ui.html` or `ui/index.html`).
    #[serde(default)]
    pub ui_entry: Option<String>,
    /// Inline HTML content to write as the plugin's UI page (`ui.html` or `ui_entry`).
    #[serde(default)]
    pub ui_html: Option<String>,
    /// Optional local directory path to copy the plugin from.
    #[serde(default)]
    pub source_path: Option<String>,
    /// Optional marketplace folder slug to install from `FIELDLOG_MARKETPLACE_DIR` (defaults `enabled` to `false`).
    #[serde(default)]
    pub marketplace_id: Option<String>,
    /// Whether the plugin should be enabled immediately after install (defaults to `false` for marketplace installs, `true` otherwise).
    #[serde(default)]
    pub enabled: Option<bool>,
}

#[derive(Debug, Clone)]
struct PluginRecord {
    info: PluginInfo,
    dir: PathBuf,
    ui_entry_rel: Option<String>,
    /// Cached HTML UI content; ONLY populated when `info.loaded == true` (i.e. enabled).
    ui_html: Option<String>,
}

/// Manages installed FieldLog plugins, persisted enable/disable state in `data/plugins/state.json`,
/// local marketplace discovery (`FIELDLOG_MARKETPLACE_DIR`, `data/plugins/marketplace.json`,
/// `<data_dir>/marketplace`, or bundled `./marketplace`), and embedded HTML UI pages served at
/// `/plugins/{name}/ui`.
pub struct PluginManager {
    data_dir: PathBuf,
    plugins_dir: PathBuf,
    marketplace_dir: PathBuf,
    explicit_marketplace_dir: bool,
    state_path: PathBuf,
    marketplace_config_path: PathBuf,
    records: RwLock<HashMap<String, PluginRecord>>,
    state_file: RwLock<PluginStateFile>,
    marketplace_config: RwLock<MarketplaceConfig>,
}

/// Parse a lightweight `major.minor.patch` semver triple (ignoring any `-pre` or `+build` suffix).
pub fn parse_semver_triple(raw: &str) -> Option<(u64, u64, u64)> {
    let clean = raw
        .trim()
        .trim_start_matches('v')
        .split(['-', '+'])
        .next()?;
    let mut parts = clean.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

/// Evaluate plugin compatibility against the running FieldLog version.
/// Missing bounds default to compatible (local-first v1 policy).
///
/// TODO(phase-6/compat-versioning): Replace with full semver range + `plugin_api_version` check.
pub fn check_compatibility(
    min_version: Option<&str>,
    max_version: Option<&str>,
    current_version: &str,
) -> (bool, Option<String>) {
    let Some(cur) = parse_semver_triple(current_version) else {
        return (true, None);
    };
    if let Some(min_raw) = min_version.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(min_v) = parse_semver_triple(min_raw) {
            if cur < min_v {
                return (
                    false,
                    Some(format!(
                        "Requires FieldLog >= {} (running {})",
                        min_raw, current_version
                    )),
                );
            }
        }
    }
    if let Some(max_raw) = max_version.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(max_v) = parse_semver_triple(max_raw) {
            if cur > max_v {
                return (
                    false,
                    Some(format!(
                        "Tested up to FieldLog <= {} (running {})",
                        max_raw, current_version
                    )),
                );
            }
        }
    }
    (true, None)
}

/// Resolve the local marketplace directory from `FIELDLOG_MARKETPLACE_DIR` or `<data_dir>/marketplace`.
pub fn resolve_marketplace_dir(data_dir: &Path) -> PathBuf {
    let env_val = std::env::var("FIELDLOG_MARKETPLACE_DIR").ok();
    resolve_marketplace_dir_with_override(data_dir, env_val.as_deref())
}

fn resolve_marketplace_dir_with_override(data_dir: &Path, env_override: Option<&str>) -> PathBuf {
    if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        PathBuf::from(raw)
    } else {
        data_dir.join("marketplace")
    }
}

impl PluginManager {
    /// Initialize the plugin manager rooted at `<data_dir>/plugins` and load enabled plugins.
    /// Disabled plugins (recorded as `false` in `data/plugins/state.json`) are discovered for
    /// listing in `/api/plugins`, but are NOT loaded.
    pub fn load(data_dir: &Path) -> Self {
        let marketplace_dir = resolve_marketplace_dir(data_dir);
        Self::load_internal(data_dir, marketplace_dir, false)
    }

    /// Initialize the plugin manager with an explicit marketplace directory.
    pub fn load_with_marketplace(data_dir: &Path, marketplace_dir: PathBuf) -> Self {
        Self::load_internal(data_dir, marketplace_dir, true)
    }

    fn load_internal(
        data_dir: &Path,
        marketplace_dir: PathBuf,
        explicit_marketplace_dir: bool,
    ) -> Self {
        let plugins_dir = data_dir.join("plugins");
        let state_path = plugins_dir.join("state.json");
        let marketplace_config_path = plugins_dir.join("marketplace.json");
        let initial_mp_cfg = Self::read_marketplace_config_file_sync(&marketplace_config_path);
        let manager = Self {
            data_dir: data_dir.to_path_buf(),
            plugins_dir,
            marketplace_dir,
            explicit_marketplace_dir,
            state_path,
            marketplace_config_path,
            records: RwLock::new(HashMap::new()),
            state_file: RwLock::new(PluginStateFile::default()),
            marketplace_config: RwLock::new(initial_mp_cfg),
        };
        if let Err(err) = manager.reload_sync() {
            warn!(error = %err, "failed to load plugins at startup");
        }
        manager
    }

    #[allow(dead_code)]
    pub fn plugins_dir(&self) -> &Path {
        &self.plugins_dir
    }

    pub fn marketplace_dir(&self) -> &Path {
        &self.marketplace_dir
    }

    #[allow(dead_code)]
    pub fn state_path(&self) -> &Path {
        &self.state_path
    }

    fn read_marketplace_config_file_sync(path: &Path) -> MarketplaceConfig {
        match std::fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str::<MarketplaceConfig>(&raw).unwrap_or_default(),
            Err(_) => MarketplaceConfig::default(),
        }
    }

    fn write_marketplace_config_sync(&self, cfg: &MarketplaceConfig) -> Result<()> {
        std::fs::create_dir_all(&self.plugins_dir)
            .with_context(|| format!("create {}", self.plugins_dir.display()))?;
        let json = serde_json::to_string_pretty(cfg)?;
        let tmp = self.plugins_dir.join(".marketplace.json.tmp");
        std::fs::write(&tmp, &json)
            .with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.marketplace_config_path)
            .with_context(|| format!("persist {}", self.marketplace_config_path.display()))?;
        Ok(())
    }

    /// Return the persisted local-first marketplace configuration.
    pub async fn marketplace_config(&self) -> MarketplaceConfig {
        self.marketplace_config.read().await.clone()
    }

    /// Update and persist the configurable local marketplace directory and pinned sources list.
    pub async fn update_marketplace_config(
        &self,
        mut cfg: MarketplaceConfig,
    ) -> Result<MarketplaceConfig> {
        cfg.marketplace_dir = cfg
            .marketplace_dir
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut deduped = Vec::new();
        for raw in cfg.pinned_sources {
            let trimmed = raw.trim().to_string();
            if !trimmed.is_empty() && !deduped.iter().any(|s| s == &trimmed) {
                deduped.push(trimmed);
            }
        }
        cfg.pinned_sources = deduped;

        {
            let mut guard = self.marketplace_config.write().await;
            self.write_marketplace_config_sync(&cfg)?;
            *guard = cfg.clone();
        }
        info!(
            marketplace_dir = ?cfg.marketplace_dir,
            pinned_count = cfg.pinned_sources.len(),
            "updated marketplace config"
        );
        Ok(cfg)
    }

    /// Resolve the ordered, deduplicated list of local marketplace directories to scan.
    ///
    /// Order:
    /// 1. Primary directory: explicit test override > `FIELDLOG_MARKETPLACE_DIR` > persisted
    ///    `marketplace.json` `marketplace_dir` > `<data_dir>/marketplace` (if present) >
    ///    bundled `./marketplace` (if present) > `<data_dir>/marketplace`.
    /// 2. Any pinned local source directories from `data/plugins/marketplace.json`.
    pub async fn effective_marketplace_sources(&self) -> Vec<PathBuf> {
        let cfg = self.marketplace_config.read().await.clone();
        let mut sources = Vec::new();

        let primary = if self.explicit_marketplace_dir {
            self.marketplace_dir.clone()
        } else if let Some(env_dir) = std::env::var("FIELDLOG_MARKETPLACE_DIR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            PathBuf::from(env_dir)
        } else if let Some(ref configured_dir) = cfg.marketplace_dir {
            PathBuf::from(configured_dir)
        } else {
            let data_mp = self.data_dir.join("marketplace");
            let bundled_mp = PathBuf::from("marketplace");
            if data_mp.is_dir() {
                data_mp
            } else if bundled_mp.is_dir() {
                bundled_mp
            } else {
                data_mp
            }
        };

        sources.push(primary);
        for pinned in &cfg.pinned_sources {
            let p = PathBuf::from(pinned);
            if !sources.iter().any(|existing| existing == &p) {
                sources.push(p);
            }
        }
        sources
    }

    /// Validate a plugin name slug: `[a-zA-Z0-9_-]{1,64}`, no path separators or traversal.
    pub fn validate_name(name: &str) -> Result<String> {
        let trimmed = name.trim();
        if trimmed.is_empty() || trimmed.len() > 64 {
            return Err(anyhow!(
                "invalid plugin name: must be 1..=64 characters"
            ));
        }
        if !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(anyhow!(
                "invalid plugin name '{}': only ASCII letters, digits, '-' and '_' are allowed",
                trimmed
            ));
        }
        Ok(trimmed.to_string())
    }

    /// Validate a relative path within a plugin directory (no `..`, no absolute paths).
    fn validate_rel_path(rel: &str) -> Result<PathBuf> {
        let p = Path::new(rel);
        if p.is_absolute() {
            return Err(anyhow!("ui_entry must be a relative path"));
        }
        let mut clean = PathBuf::new();
        for comp in p.components() {
            match comp {
                Component::Normal(seg) => clean.push(seg),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(anyhow!("invalid relative path: '{}'", rel));
                }
            }
        }
        if clean.as_os_str().is_empty() {
            return Err(anyhow!("empty relative path"));
        }
        Ok(clean)
    }

    fn read_state_file_sync(&self) -> PluginStateFile {
        match std::fs::read_to_string(&self.state_path) {
            Ok(raw) => serde_json::from_str::<PluginStateFile>(&raw).unwrap_or_default(),
            Err(_) => PluginStateFile::default(),
        }
    }

    fn write_state_file_sync(&self, state: &PluginStateFile) -> Result<()> {
        std::fs::create_dir_all(&self.plugins_dir)
            .with_context(|| format!("create {}", self.plugins_dir.display()))?;
        let json = serde_json::to_string_pretty(state)?;
        let tmp = self.plugins_dir.join(".state.json.tmp");
        std::fs::write(&tmp, &json)
            .with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.state_path)
            .with_context(|| format!("persist {}", self.state_path.display()))?;
        Ok(())
    }

    fn try_read_manifest_from_dir(dir: &Path, fallback_name: &str) -> Option<PluginManifest> {
        // Prefer plugin.json / manifest.json, then plugin.toml.
        for candidate in ["plugin.json", "manifest.json"] {
            let p = dir.join(candidate);
            if let Ok(raw) = std::fs::read_to_string(&p) {
                if let Ok(mut m) = serde_json::from_str::<PluginManifest>(&raw) {
                    if m.name.trim().is_empty() {
                        m.name = fallback_name.to_string();
                    }
                    return Some(m);
                }
            }
        }
        let toml_path = dir.join("plugin.toml");
        if let Ok(raw) = std::fs::read_to_string(&toml_path) {
            if let Ok(m) = parse_plugin_toml(&raw, fallback_name) {
                return Some(m);
            }
        }
        None
    }

    fn read_manifest_from_dir(dir: &Path, fallback_name: &str) -> PluginManifest {
        Self::try_read_manifest_from_dir(dir, fallback_name).unwrap_or_else(|| PluginManifest {
            name: fallback_name.to_string(),
            version: default_version(),
            description: String::new(),
            author: None,
            ui_entry: None,
            icon: None,
            permissions: Vec::new(),
            capabilities: Vec::new(),
            min_fieldlog_version: None,
            max_fieldlog_version: None,
        })
    }

    fn collect_permissions(manifest: &PluginManifest) -> Vec<String> {
        let mut out = Vec::new();
        for p in manifest.permissions.iter().chain(manifest.capabilities.iter()) {
            let trimmed = p.trim();
            if !trimmed.is_empty() && !out.iter().any(|existing: &String| existing == trimmed) {
                out.push(trimmed.to_string());
            }
        }
        out
    }

    fn format_permissions_summary(perms: &[String]) -> String {
        if perms.is_empty() {
            "No special permissions".to_string()
        } else {
            perms.join(", ")
        }
    }

    fn resolve_ui_entry_rel(dir: &Path, manifest: &PluginManifest) -> Option<String> {
        if let Some(ref custom) = manifest.ui_entry {
            if let Ok(clean) = Self::validate_rel_path(custom) {
                if dir.join(&clean).is_file() {
                    return Some(clean.to_string_lossy().to_string());
                }
            }
        }
        for candidate in ["ui/index.html", "ui.html", "index.html"] {
            if dir.join(candidate).is_file() {
                return Some(candidate.to_string());
            }
        }
        None
    }

    fn build_record_from_dir(dir: &Path, dir_name: &str, enabled: bool) -> PluginRecord {
        let manifest = Self::read_manifest_from_dir(dir, dir_name);
        let ui_entry_rel = Self::resolve_ui_entry_rel(dir, &manifest);
        let has_ui = ui_entry_rel.is_some();

        // Only load the plugin (including its UI HTML payload) when enabled.
        let (loaded, ui_html) = if enabled {
            let html = ui_entry_rel.as_deref().and_then(|rel| {
                std::fs::read_to_string(dir.join(rel)).ok()
            });
            (true, html)
        } else {
            (false, None)
        };

        let installed_at = std::fs::metadata(dir)
            .and_then(|m| m.modified())
            .ok()
            .map(|t| chrono::DateTime::<Utc>::from(t).to_rfc3339())
            .unwrap_or_else(|| Utc::now().to_rfc3339());

        let ui_url = if has_ui {
            Some(format!("/plugins/{}/ui", dir_name))
        } else {
            None
        };

        let info = PluginInfo {
            name: dir_name.to_string(),
            version: manifest.version,
            description: manifest.description,
            author: manifest.author,
            icon: manifest.icon,
            permissions: manifest.permissions,
            capabilities: manifest.capabilities,
            enabled,
            loaded,
            has_ui,
            ui_url,
            installed_at,
        };

        PluginRecord {
            info,
            dir: dir.to_path_buf(),
            ui_entry_rel,
            ui_html,
        }
    }

    fn reload_sync(&self) -> Result<()> {
        let state = self.read_state_file_sync();
        let mut loaded_records = HashMap::new();

        if self.plugins_dir.is_dir() {
            let entries = std::fs::read_dir(&self.plugins_dir)
                .with_context(|| format!("read {}", self.plugins_dir.display()))?;
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(raw_name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if raw_name.starts_with('.') {
                    continue;
                }
                let Ok(name) = Self::validate_name(raw_name) else {
                    continue;
                };
                let enabled = state.enabled.get(&name).copied().unwrap_or(true);
                let rec = Self::build_record_from_dir(&path, &name, enabled);
                if rec.info.loaded {
                    info!(plugin = %name, has_ui = rec.info.has_ui, "loaded plugin");
                } else {
                    info!(plugin = %name, "skipped disabled plugin (not loaded)");
                }
                loaded_records.insert(name, rec);
            }
        }

        if let Ok(mut guard) = self.records.try_write() {
            *guard = loaded_records;
        }
        if let Ok(mut sguard) = self.state_file.try_write() {
            *sguard = state;
        }
        Ok(())
    }

    /// List all installed plugins sorted alphabetically by name.
    pub async fn list(&self) -> Vec<PluginInfo> {
        let guard = self.records.read().await;
        let mut out: Vec<PluginInfo> = guard.values().map(|r| r.info.clone()).collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Discover available plugins across the configured local marketplace directory and any pinned
    /// local plugin source directories.
    ///
    /// Each immediate subdirectory containing a `plugin.toml`, `plugin.json`, or `manifest.json`
    /// manifest is returned, enriched with optional `description.md`, compatibility status, and
    /// current install status. First source wins if two sources contain the same folder slug.
    pub async fn list_marketplace(&self) -> Vec<MarketplacePlugin> {
        let sources = self.effective_marketplace_sources().await;
        let installed_guard = self.records.read().await;
        let mut out = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();

        for source_dir in sources {
            if !source_dir.is_dir() {
                continue;
            }
            let Ok(entries) = std::fs::read_dir(&source_dir) else {
                continue;
            };

            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(raw_folder) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if raw_folder.starts_with('.') {
                    continue;
                }
                let Ok(folder_id) = Self::validate_name(raw_folder) else {
                    continue;
                };
                if !seen_ids.insert(folder_id.clone()) {
                    continue;
                }
                let Some(manifest) = Self::try_read_manifest_from_dir(&path, &folder_id) else {
                    seen_ids.remove(&folder_id);
                    continue;
                };

                let description_md = std::fs::read_to_string(path.join("description.md"))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());

                let description = description_md
                    .clone()
                    .or_else(|| {
                        let trimmed = manifest.description.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_string())
                        }
                    })
                    .unwrap_or_default();

                let permissions = Self::collect_permissions(&manifest);
                let permissions_summary = Self::format_permissions_summary(&permissions);
                let has_ui = Self::resolve_ui_entry_rel(&path, &manifest).is_some();

                let (compatible, compatibility_note) = check_compatibility(
                    manifest.min_fieldlog_version.as_deref(),
                    manifest.max_fieldlog_version.as_deref(),
                    FIELDLOG_VERSION,
                );

                let install_slug =
                    Self::validate_name(&manifest.name).unwrap_or_else(|_| folder_id.clone());
                let installed_rec = installed_guard
                    .get(&install_slug)
                    .or_else(|| installed_guard.get(&folder_id));
                let installed = installed_rec.is_some();
                let enabled = installed_rec.map(|r| r.info.enabled).unwrap_or(false);

                out.push(MarketplacePlugin {
                    id: folder_id,
                    name: manifest.name,
                    version: manifest.version,
                    description,
                    description_md,
                    author: manifest.author,
                    icon: manifest.icon,
                    permissions,
                    permissions_summary,
                    has_ui,
                    installed,
                    enabled,
                    source_dir: source_dir.display().to_string(),
                    source_path: path.display().to_string(),
                    min_fieldlog_version: manifest.min_fieldlog_version,
                    max_fieldlog_version: manifest.max_fieldlog_version,
                    compatible,
                    compatibility_note,
                });
            }
        }

        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    /// Get info for a single installed plugin.
    #[allow(dead_code)]
    pub async fn get(&self, name: &str) -> Option<PluginInfo> {
        let guard = self.records.read().await;
        guard.get(name).map(|r| r.info.clone())
    }

    /// Retrieve the loaded HTML UI for an enabled plugin.
    /// Returns `Err` with a distinct status hint if missing, disabled, or lacking a UI page.
    pub async fn get_ui_html(&self, name: &str) -> Result<String, PluginUiError> {
        let clean = Self::validate_name(name).map_err(|e| PluginUiError::InvalidName(e.to_string()))?;
        let guard = self.records.read().await;
        let rec = guard
            .get(&clean)
            .ok_or_else(|| PluginUiError::NotFound(clean.clone()))?;
        if !rec.info.enabled || !rec.info.loaded {
            return Err(PluginUiError::Disabled(clean));
        }
        if let Some(ref html) = rec.ui_html {
            return Ok(html.clone());
        }
        if let Some(ref rel) = rec.ui_entry_rel {
            let full = rec.dir.join(rel);
            if let Ok(html) = tokio::fs::read_to_string(&full).await {
                return Ok(html);
            }
        }
        Err(PluginUiError::NoUi(clean))
    }

    /// Install a plugin from JSON manifest/ui_html, from a local `source_path` directory,
    /// or from the local marketplace via `marketplace_id` (disabled by default).
    pub async fn install(&self, req: PluginInstallReq) -> Result<PluginInfo> {
        tokio::fs::create_dir_all(&self.plugins_dir)
            .await
            .with_context(|| format!("create {}", self.plugins_dir.display()))?;

        let marketplace_id = req
            .marketplace_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let effective_sources = self.effective_marketplace_sources().await;
        let (resolved_source_path, from_marketplace): (Option<PathBuf>, bool) =
            if let Some(mp_id) = marketplace_id {
                let clean_id = Self::validate_name(mp_id)?;
                let found = effective_sources
                    .iter()
                    .map(|dir| dir.join(&clean_id))
                    .find(|cand| cand.is_dir());
                let Some(mp_path) = found else {
                    let searched: Vec<String> = effective_sources
                        .iter()
                        .map(|d| d.display().to_string())
                        .collect();
                    return Err(anyhow!(
                        "marketplace plugin '{}' not found in [{}]",
                        clean_id,
                        searched.join(", ")
                    ));
                };
                if Self::try_read_manifest_from_dir(&mp_path, &clean_id).is_none() {
                    return Err(anyhow!(
                        "marketplace plugin '{}' is missing plugin.toml or plugin.json",
                        clean_id
                    ));
                }
                (Some(mp_path), true)
            } else if let Some(src) = req
                .source_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let p = PathBuf::from(src);
                let in_mp = effective_sources.iter().any(|dir| p.starts_with(dir));
                (Some(p), in_mp)
            } else {
                (None, false)
            };

        let name = if let Some(ref explicit) = req.name {
            Self::validate_name(explicit)?
        } else if let Some(ref src_path) = resolved_source_path {
            if !src_path.is_dir() {
                return Err(anyhow!("source_path '{}' is not a directory", src_path.display()));
            }
            let fallback = src_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            let manifest = Self::read_manifest_from_dir(src_path, fallback);
            Self::validate_name(&manifest.name)
                .or_else(|_| Self::validate_name(fallback))?
        } else {
            return Err(anyhow!("missing plugin name"));
        };

        let dest_dir = self.plugins_dir.join(&name);
        tokio::fs::create_dir_all(&dest_dir)
            .await
            .with_context(|| format!("create {}", dest_dir.display()))?;

        if let Some(ref src_path) = resolved_source_path {
            if !src_path.is_dir() {
                return Err(anyhow!("source_path '{}' is not a directory", src_path.display()));
            }
            copy_dir_recursive(src_path, &dest_dir)?;
        }

        // Merge manifest fields with any copied manifest (or create a fresh one).
        let mut manifest = Self::read_manifest_from_dir(&dest_dir, &name);
        manifest.name = name.clone();
        if let Some(v) = req.version.filter(|s| !s.trim().is_empty()) {
            manifest.version = v;
        }
        if let Some(d) = req.description {
            manifest.description = d;
        } else if manifest.description.trim().is_empty() {
            if let Ok(md) = std::fs::read_to_string(dest_dir.join("description.md")) {
                let trimmed = md.trim();
                if !trimmed.is_empty() {
                    manifest.description = trimmed.to_string();
                }
            }
        }
        if let Some(a) = req.author {
            manifest.author = Some(a);
        }
        if let Some(i) = req.icon {
            manifest.icon = Some(i);
        }
        if let Some(perms) = req.permissions {
            manifest.permissions = perms;
        }
        if let Some(caps) = req.capabilities {
            manifest.capabilities = caps;
        }
        if let Some(ref ui_entry) = req.ui_entry {
            let clean = Self::validate_rel_path(ui_entry)?;
            manifest.ui_entry = Some(clean.to_string_lossy().to_string());
        }

        if let Some(ref html) = req.ui_html {
            let target_rel = manifest
                .ui_entry
                .as_deref()
                .map(Self::validate_rel_path)
                .transpose()?
                .unwrap_or_else(|| PathBuf::from("ui.html"));
            let target_path = dest_dir.join(&target_rel);
            if let Some(parent) = target_path.parent() {
                tokio::fs::create_dir_all(parent).await?;
            }
            tokio::fs::write(&target_path, html)
                .await
                .with_context(|| format!("write {}", target_path.display()))?;
            if manifest.ui_entry.is_none() {
                manifest.ui_entry = Some(target_rel.to_string_lossy().to_string());
            }
        }

        let manifest_json = serde_json::to_string_pretty(&manifest)?;
        tokio::fs::write(dest_dir.join("plugin.json"), manifest_json)
            .await
            .with_context(|| format!("write plugin.json for {}", name))?;

        let enabled = req.enabled.unwrap_or(!from_marketplace);
        {
            let mut sguard = self.state_file.write().await;
            sguard.enabled.insert(name.clone(), enabled);
            self.write_state_file_sync(&sguard)?;
        }

        let rec = Self::build_record_from_dir(&dest_dir, &name, enabled);
        let info = rec.info.clone();
        {
            let mut rguard = self.records.write().await;
            rguard.insert(name.clone(), rec);
        }

        info!(plugin = %name, enabled = enabled, loaded = info.loaded, from_marketplace = from_marketplace, "installed plugin");
        Ok(info)
    }

    /// Enable an installed plugin, persist to `data/plugins/state.json`, and load it into memory.
    pub async fn enable(&self, name: &str) -> Result<PluginInfo, PluginOpError> {
        let clean = Self::validate_name(name).map_err(|e| PluginOpError::BadRequest(e.to_string()))?;
        let dir = {
            let rguard = self.records.read().await;
            rguard
                .get(&clean)
                .map(|r| r.dir.clone())
                .ok_or_else(|| PluginOpError::NotFound(clean.clone()))?
        };

        {
            let mut sguard = self.state_file.write().await;
            sguard.enabled.insert(clean.clone(), true);
            self.write_state_file_sync(&sguard)
                .map_err(|e| PluginOpError::Internal(e.to_string()))?;
        }

        let rec = Self::build_record_from_dir(&dir, &clean, true);
        let info = rec.info.clone();
        {
            let mut rguard = self.records.write().await;
            rguard.insert(clean.clone(), rec);
        }
        info!(plugin = %clean, "enabled and loaded plugin");
        Ok(info)
    }

    /// Disable an installed plugin, persist to `data/plugins/state.json`, and unload it from memory.
    pub async fn disable(&self, name: &str) -> Result<PluginInfo, PluginOpError> {
        let clean = Self::validate_name(name).map_err(|e| PluginOpError::BadRequest(e.to_string()))?;
        let dir = {
            let rguard = self.records.read().await;
            rguard
                .get(&clean)
                .map(|r| r.dir.clone())
                .ok_or_else(|| PluginOpError::NotFound(clean.clone()))?
        };

        {
            let mut sguard = self.state_file.write().await;
            sguard.enabled.insert(clean.clone(), false);
            self.write_state_file_sync(&sguard)
                .map_err(|e| PluginOpError::Internal(e.to_string()))?;
        }

        let rec = Self::build_record_from_dir(&dir, &clean, false);
        let info = rec.info.clone();
        {
            let mut rguard = self.records.write().await;
            rguard.insert(clean.clone(), rec);
        }
        info!(plugin = %clean, "disabled and unloaded plugin");
        Ok(info)
    }

    /// Delete an installed plugin from disk and remove it from `data/plugins/state.json`.
    pub async fn delete(&self, name: &str) -> Result<(), PluginOpError> {
        let clean = Self::validate_name(name).map_err(|e| PluginOpError::BadRequest(e.to_string()))?;
        let dir = {
            let mut rguard = self.records.write().await;
            rguard
                .remove(&clean)
                .map(|r| r.dir)
                .ok_or_else(|| PluginOpError::NotFound(clean.clone()))?
        };

        if dir.exists() {
            tokio::fs::remove_dir_all(&dir)
                .await
                .map_err(|e| PluginOpError::Internal(format!("remove {}: {}", dir.display(), e)))?;
        }

        {
            let mut sguard = self.state_file.write().await;
            sguard.enabled.remove(&clean);
            self.write_state_file_sync(&sguard)
                .map_err(|e| PluginOpError::Internal(e.to_string()))?;
        }

        info!(plugin = %clean, "deleted plugin");
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginUiError {
    InvalidName(String),
    NotFound(String),
    Disabled(String),
    NoUi(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginOpError {
    BadRequest(String),
    NotFound(String),
    Internal(String),
}

fn parse_plugin_toml(raw: &str, fallback_name: &str) -> Result<PluginManifest> {
    let mut name: Option<String> = None;
    let mut version = default_version();
    let mut description = String::new();
    let mut author: Option<String> = None;
    let mut ui_entry: Option<String> = None;
    let mut icon: Option<String> = None;
    let mut permissions: Vec<String> = Vec::new();
    let mut capabilities: Vec<String> = Vec::new();
    let mut min_fieldlog_version: Option<String> = None;
    let mut max_fieldlog_version: Option<String> = None;

    let mut current_section: Option<String> = None;
    let mut pending_array_key: Option<String> = None;
    let mut array_buf = String::new();

    for line in raw.lines() {
        let trimmed = strip_toml_comment(line).trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(ref key) = pending_array_key {
            array_buf.push(' ');
            array_buf.push_str(trimmed);
            if trimmed.contains(']') {
                let items = extract_toml_quoted_strings(&array_buf);
                if key == "permissions" {
                    permissions.extend(items);
                } else if key == "capabilities" {
                    capabilities.extend(items);
                }
                pending_array_key = None;
                array_buf.clear();
            }
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let sec = trimmed.trim_matches(|c| c == '[' || c == ']').trim();
            current_section = Some(sec.to_string());
            continue;
        }
        let in_root_or_plugin = matches!(current_section.as_deref(), None | Some("plugin"));
        if !in_root_or_plugin {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "name" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        name = Some(s);
                    }
                }
            }
            "version" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        version = s;
                    }
                }
            }
            "description" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    description = s;
                }
            }
            "author" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        author = Some(s);
                    }
                }
            }
            "ui_entry" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        ui_entry = Some(s);
                    }
                }
            }
            "icon" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        icon = Some(s);
                    }
                }
            }
            "min_fieldlog_version" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        min_fieldlog_version = Some(s);
                    }
                }
            }
            "max_fieldlog_version" => {
                if let Some(s) = extract_toml_quoted_strings(val).into_iter().next() {
                    if !s.trim().is_empty() {
                        max_fieldlog_version = Some(s);
                    }
                }
            }
            "permissions" | "capabilities" => {
                if val.contains('[') && !val.contains(']') {
                    pending_array_key = Some(key.to_string());
                    array_buf = val.to_string();
                } else {
                    let items = extract_toml_quoted_strings(val);
                    if key == "permissions" {
                        permissions.extend(items);
                    } else {
                        capabilities.extend(items);
                    }
                }
            }
            _ => {}
        }
    }

    Ok(PluginManifest {
        name: name.unwrap_or_else(|| fallback_name.to_string()),
        version,
        description,
        author,
        ui_entry,
        icon,
        permissions,
        capabilities,
        min_fieldlog_version,
        max_fieldlog_version,
    })
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if let Some(q) = in_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' && q == '"' {
                escaped = true;
            } else if ch == q {
                in_quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
        } else if ch == '#' {
            return &line[..idx];
        }
    }
    line
}

fn extract_toml_quoted_strings(input: &str) -> Vec<String> {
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

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn temp_data_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fieldlog-plugins-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn install_enable_disable_persist_and_skip_disabled_on_reload() {
        let data_dir = temp_data_dir();
        let pm = PluginManager::load(&data_dir);
        assert!(pm.list().await.is_empty());

        let installed = pm
            .install(PluginInstallReq {
                name: Some("hello-widget".to_string()),
                version: Some("1.0.0".to_string()),
                description: Some("Hello plugin".to_string()),
                author: Some("Tester".to_string()),
                icon: None,
                capabilities: Some(vec!["ui".to_string()]),
                ui_entry: None,
                ui_html: Some("<!doctype html><html><body><h1>Hello Widget</h1></body></html>".to_string()),
                source_path: None,
                enabled: Some(true),
                ..Default::default()
            })
            .await
            .unwrap();

        assert_eq!(installed.name, "hello-widget");
        assert!(installed.enabled);
        assert!(installed.loaded);
        assert!(installed.has_ui);
        assert_eq!(installed.ui_url.as_deref(), Some("/plugins/hello-widget/ui"));

        // UI HTML should be served while enabled.
        let html = pm.get_ui_html("hello-widget").await.unwrap();
        assert!(html.contains("Hello Widget"));

        // Disable plugin -> persists to data/plugins/state.json and unloads.
        let disabled = pm.disable("hello-widget").await.unwrap();
        assert!(!disabled.enabled);
        assert!(!disabled.loaded);
        assert_eq!(
            pm.get_ui_html("hello-widget").await,
            Err(PluginUiError::Disabled("hello-widget".to_string()))
        );

        let state_raw = std::fs::read_to_string(data_dir.join("plugins/state.json")).unwrap();
        let state: PluginStateFile = serde_json::from_str(&state_raw).unwrap();
        assert_eq!(state.enabled.get("hello-widget"), Some(&false));

        // Reloading from disk MUST NOT load the disabled plugin.
        let reloaded = PluginManager::load(&data_dir);
        let listed = reloaded.list().await;
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].enabled);
        assert!(!listed[0].loaded);
        assert_eq!(
            reloaded.get_ui_html("hello-widget").await,
            Err(PluginUiError::Disabled("hello-widget".to_string()))
        );

        // Re-enable -> loads again and persists true.
        let enabled = reloaded.enable("hello-widget").await.unwrap();
        assert!(enabled.enabled);
        assert!(enabled.loaded);
        assert!(reloaded.get_ui_html("hello-widget").await.unwrap().contains("Hello Widget"));

        // Delete -> removes directory and state entry.
        reloaded.delete("hello-widget").await.unwrap();
        assert!(reloaded.list().await.is_empty());
        assert!(!data_dir.join("plugins/hello-widget").exists());

        let _ = std::fs::remove_dir_all(&data_dir);
    }

    #[tokio::test]
    async fn rejects_path_traversal_plugin_names() {
        let data_dir = temp_data_dir();
        let pm = PluginManager::load(&data_dir);
        let err = pm
            .install(PluginInstallReq {
                name: Some("../evil".to_string()),
                version: None,
                description: None,
                author: None,
                icon: None,
                capabilities: None,
                ui_entry: None,
                ui_html: Some("<h1>bad</h1>".to_string()),
                source_path: None,
                enabled: Some(true),
                ..Default::default()
            })
            .await;
        assert!(err.is_err());
        let _ = std::fs::remove_dir_all(&data_dir);
    }

    #[test]
    fn marketplace_dir_resolves_env_override_or_default() {
        let data_dir = PathBuf::from("/tmp/fieldlog-data");
        assert_eq!(
            resolve_marketplace_dir_with_override(&data_dir, None),
            PathBuf::from("/tmp/fieldlog-data/marketplace")
        );
        assert_eq!(
            resolve_marketplace_dir_with_override(&data_dir, Some("   ")),
            PathBuf::from("/tmp/fieldlog-data/marketplace")
        );
        assert_eq!(
            resolve_marketplace_dir_with_override(&data_dir, Some("/opt/custom-marketplace")),
            PathBuf::from("/opt/custom-marketplace")
        );
    }

    #[tokio::test]
    async fn marketplace_discovers_toml_and_json_with_description_md() {
        let data_dir = temp_data_dir();
        let mp_dir = data_dir.join("marketplace");
        std::fs::create_dir_all(&mp_dir).unwrap();

        // 1. plugin.toml + description.md + ui.html
        let alpha_dir = mp_dir.join("alpha-tool");
        std::fs::create_dir_all(&alpha_dir).unwrap();
        std::fs::write(
            alpha_dir.join("plugin.toml"),
            r#"
name = "alpha-tool"
version = "1.4.2"
author = "FieldLog Team"
description = "Fallback short desc"
permissions = [
  "cas:read",
  "voice:speak",
]
"#,
        )
        .unwrap();
        std::fs::write(
            alpha_dir.join("description.md"),
            "Rich markdown description for Alpha Tool.\n",
        )
        .unwrap();
        std::fs::write(
            alpha_dir.join("ui.html"),
            "<!doctype html><html><body><h1>Alpha</h1></body></html>",
        )
        .unwrap();

        // 2. plugin.json without description.md and no permissions
        let beta_dir = mp_dir.join("beta-hud");
        std::fs::create_dir_all(&beta_dir).unwrap();
        std::fs::write(
            beta_dir.join("plugin.json"),
            r#"{
  "name": "beta-hud",
  "version": "0.3.0",
  "description": "Minimal HUD from JSON manifest"
}"#,
        )
        .unwrap();

        // 3. Ignored directories (missing manifest & hidden dir)
        std::fs::create_dir_all(mp_dir.join("empty-folder")).unwrap();
        std::fs::create_dir_all(mp_dir.join(".hidden-plugin")).unwrap();
        std::fs::write(
            mp_dir.join(".hidden-plugin/plugin.json"),
            r#"{"name":"hidden","version":"1.0.0"}"#,
        )
        .unwrap();

        let pm = PluginManager::load_with_marketplace(&data_dir, mp_dir);
        let listing = pm.list_marketplace().await;
        assert_eq!(listing.len(), 2);

        let alpha = &listing[0];
        assert_eq!(alpha.id, "alpha-tool");
        assert_eq!(alpha.name, "alpha-tool");
        assert_eq!(alpha.version, "1.4.2");
        assert_eq!(alpha.author.as_deref(), Some("FieldLog Team"));
        assert_eq!(alpha.description, "Rich markdown description for Alpha Tool.");
        assert_eq!(
            alpha.description_md.as_deref(),
            Some("Rich markdown description for Alpha Tool.")
        );
        assert_eq!(alpha.permissions, vec!["cas:read", "voice:speak"]);
        assert_eq!(alpha.permissions_summary, "cas:read, voice:speak");
        assert!(alpha.has_ui);
        assert!(!alpha.installed);
        assert!(!alpha.enabled);

        let beta = &listing[1];
        assert_eq!(beta.id, "beta-hud");
        assert_eq!(beta.version, "0.3.0");
        assert_eq!(beta.description, "Minimal HUD from JSON manifest");
        assert!(beta.description_md.is_none());
        assert!(beta.permissions.is_empty());
        assert_eq!(beta.permissions_summary, "No special permissions");
        assert!(!beta.has_ui);
        assert!(!beta.installed);

        let _ = std::fs::remove_dir_all(&data_dir);
    }

    #[tokio::test]
    async fn install_from_marketplace_lands_disabled_by_default() {
        let data_dir = temp_data_dir();
        let mp_dir = data_dir.join("custom_marketplace");
        let sample_dir = mp_dir.join("field-notes");
        std::fs::create_dir_all(&sample_dir).unwrap();
        std::fs::write(
            sample_dir.join("plugin.toml"),
            r#"
name = "field-notes"
version = "2.1.0"
permissions = ["cas:read", "cas:write"]
"#,
        )
        .unwrap();
        std::fs::write(
            sample_dir.join("description.md"),
            "Structured field notes plugin.",
        )
        .unwrap();
        std::fs::write(
            sample_dir.join("ui.html"),
            "<!doctype html><html><body><h1>Field Notes</h1></body></html>",
        )
        .unwrap();

        let pm = PluginManager::load_with_marketplace(&data_dir, mp_dir);

        // Path traversal marketplace_id must be rejected.
        let bad = pm
            .install(PluginInstallReq {
                marketplace_id: Some("../escape".to_string()),
                ..Default::default()
            })
            .await;
        assert!(bad.is_err());

        // Install from marketplace without specifying `enabled` -> MUST land disabled.
        let installed = pm
            .install(PluginInstallReq {
                marketplace_id: Some("field-notes".to_string()),
                ..Default::default()
            })
            .await
            .unwrap();

        assert_eq!(installed.name, "field-notes");
        assert_eq!(installed.version, "2.1.0");
        assert_eq!(installed.description, "Structured field notes plugin.");
        assert_eq!(installed.permissions, vec!["cas:read", "cas:write"]);
        assert!(!installed.enabled, "marketplace install must be disabled by default");
        assert!(!installed.loaded, "disabled marketplace install must not be loaded");
        assert!(installed.has_ui);
        assert!(data_dir.join("plugins/field-notes/plugin.json").is_file());
        assert!(data_dir.join("plugins/field-notes/ui.html").is_file());

        // State file persists enabled=false.
        let state_raw = std::fs::read_to_string(data_dir.join("plugins/state.json")).unwrap();
        let state: PluginStateFile = serde_json::from_str(&state_raw).unwrap();
        assert_eq!(state.enabled.get("field-notes"), Some(&false));

        // UI is blocked until explicitly enabled.
        assert_eq!(
            pm.get_ui_html("field-notes").await,
            Err(PluginUiError::Disabled("field-notes".to_string()))
        );

        // Marketplace listing now reflects installed=true, enabled=false.
        let listing = pm.list_marketplace().await;
        assert_eq!(listing.len(), 1);
        assert!(listing[0].installed);
        assert!(!listing[0].enabled);

        // Enabling loads the plugin and serves UI.
        let enabled = pm.enable("field-notes").await.unwrap();
        assert!(enabled.enabled);
        assert!(enabled.loaded);
        assert!(pm.get_ui_html("field-notes").await.unwrap().contains("Field Notes"));

        let _ = std::fs::remove_dir_all(&data_dir);
    }
}
