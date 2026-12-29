//! Self-contained FieldLog auto-updater & on-device build installer.
//!
//! Checks GitHub Releases, GitHub `main` HEAD commits (against embedded
//! `FIELDLOG_GIT_SHA`), and optional local manifests. Launches a detached
//! worker script (`scripts/update_fieldlog.sh`, embedded into the binary)
//! that clones/pulls source, builds Rust + Swift on-device (or falls back to
//! prebuilt tarballs when build tools are absent), signs, replaces
//! `FieldLog.app`, and relaunches.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const EMBEDDED_UPDATER_SCRIPT: &str = include_str!("../scripts/update_fieldlog.sh");
const DEFAULT_REPO: &str = "NoJuanNobody/fieldlog-node";
const DEFAULT_BRANCH: &str = "main";

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const CURRENT_GIT_SHA: &str = env!("FIELDLOG_GIT_SHA");

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ApplyUpdateReq {
    /// `"auto"` (default: build on-device if toolchain exists, else prebuilt),
    /// `"build"` (force on-device source build), or `"prebuilt"` (release tarball).
    pub mode: Option<String>,
    /// Optional local repo path to build from instead of fetching GitHub `main`.
    pub local_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateStatusSnapshot {
    pub state: String,
    pub percent: u32,
    pub step: String,
    pub message: String,
    pub mode: String,
    pub in_progress: bool,
    pub updated_at: Option<String>,
    pub log_tail: Vec<String>,
}

pub fn parse_semver(v: &str) -> (u64, u64, u64) {
    let trimmed = v.trim().trim_start_matches(['v', 'V']);
    let mut parts = trimmed
        .split('.')
        .map(|p| p.split('-').next().unwrap_or("0").parse::<u64>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn cache_dir() -> PathBuf {
    home_dir().join(".cache").join("fieldlog")
}

fn status_file_path() -> PathBuf {
    cache_dir().join("update-status.json")
}

fn worker_script_path() -> PathBuf {
    cache_dir().join("update-worker.sh")
}

fn dirs_home_manifest() -> PathBuf {
    home_dir().join(".fieldlog-update.json")
}

fn repo_slug() -> String {
    std::env::var("FIELDLOG_REPO")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_REPO.to_string())
}

fn branch_name() -> String {
    std::env::var("FIELDLOG_BRANCH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_BRANCH.to_string())
}

fn find_executable(name: &str) -> bool {
    let home = home_dir();
    let mut dirs: Vec<PathBuf> = vec![
        home.join(".cargo/bin"),
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
        home.join(".local/bin"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ];
    if let Ok(path_var) = std::env::var("PATH") {
        for entry in std::env::split_paths(&path_var) {
            if !dirs.contains(&entry) {
                dirs.push(entry);
            }
        }
    }
    dirs.into_iter().any(|d| is_exec_file(&d.join(name)))
}

fn is_exec_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(path) {
            return (meta.permissions().mode() & 0o111) != 0;
        }
    }
    true
}

pub fn toolchain_capabilities() -> (bool, bool, bool, bool) {
    let has_git = find_executable("git");
    let has_cargo = find_executable("cargo");
    let has_swiftc = find_executable("swiftc");
    let can_build = has_git && has_cargo && has_swiftc;
    (can_build, has_git, has_cargo, has_swiftc)
}

fn short_sha(s: &str) -> String {
    s.trim().chars().take(12).collect()
}

fn shas_match(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    if a.is_empty() || b.is_empty() || a == "unknown" || b == "unknown" {
        return false;
    }
    a.starts_with(&b) || b.starts_with(&a)
}

pub async fn check_fieldlog_update(current_version: &str) -> Value {
    let (can_build, has_git, has_cargo, has_swiftc) = toolchain_capabilities();
    let recommended_mode = if can_build { "build" } else { "prebuilt" };
    let current_sha = short_sha(CURRENT_GIT_SHA);
    let checked_at = Utc::now().to_rfc3339();
    let repo = repo_slug();
    let branch = branch_name();

    // 1. Optional local manifest override (~/.fieldlog-update.json or ./release_manifest.json)
    for path in [PathBuf::from("release_manifest.json"), dirs_home_manifest()] {
        if path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                    if let Some(latest) = v.get("version").and_then(|x| x.as_str()) {
                        let available = parse_semver(latest) > parse_semver(current_version);
                        return json!({
                            "current_version": current_version,
                            "current_sha": current_sha,
                            "latest_version": latest,
                            "latest_sha": v.get("sha").and_then(|x| x.as_str()).unwrap_or(""),
                            "update_available": available,
                            "release_notes": v.get("release_notes").cloned().unwrap_or_else(|| json!([])),
                            "source": "manifest",
                            "can_build_locally": can_build,
                            "recommended_mode": recommended_mode,
                            "tools": { "git": has_git, "cargo": has_cargo, "swiftc": has_swiftc },
                            "checked_at": checked_at,
                        });
                    }
                }
            }
        }
    }

    // 2. Check GitHub Releases + GitHub main branch HEAD
    if let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(4))
        .user_agent("FieldLog-Updater")
        .build()
    {
        let rel_url = format!("https://api.github.com/repos/{repo}/releases/latest");
        if let Ok(resp) = client.get(&rel_url).send().await {
            if resp.status().is_success() {
                if let Ok(body) = resp.json::<Value>().await {
                    if let Some(tag) = body.get("tag_name").and_then(|x| x.as_str()) {
                        let latest = tag.trim_start_matches(['v', 'V']);
                        if parse_semver(latest) > parse_semver(current_version) {
                            let notes_str =
                                body.get("body").and_then(|x| x.as_str()).unwrap_or("");
                            let notes: Vec<String> = notes_str
                                .lines()
                                .map(|l| l.trim().trim_start_matches(['-', '*', ' ']).to_string())
                                .filter(|l| !l.is_empty())
                                .take(6)
                                .collect();
                            return json!({
                                "current_version": current_version,
                                "current_sha": current_sha,
                                "latest_version": latest,
                                "latest_sha": "",
                                "update_available": true,
                                "release_notes": notes,
                                "html_url": body.get("html_url").and_then(|x| x.as_str()).unwrap_or(""),
                                "source": "github_release",
                                "can_build_locally": can_build,
                                "recommended_mode": recommended_mode,
                                "tools": { "git": has_git, "cargo": has_cargo, "swiftc": has_swiftc },
                                "checked_at": checked_at,
                            });
                        }
                    }
                }
            }
        }

        // Check GitHub branch HEAD commit when on-device build is available
        if can_build && !current_sha.is_empty() && current_sha != "unknown" {
            let commit_url =
                format!("https://api.github.com/repos/{repo}/commits/{branch}");
            if let Ok(resp) = client.get(&commit_url).send().await {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<Value>().await {
                        if let Some(full_sha) = body.get("sha").and_then(|x| x.as_str()) {
                            let remote_sha = short_sha(full_sha);
                            if !remote_sha.is_empty() && !shas_match(&current_sha, &remote_sha) {
                                let commit_msg = body
                                    .get("commit")
                                    .and_then(|c| c.get("message"))
                                    .and_then(|m| m.as_str())
                                    .unwrap_or("New commits on main")
                                    .lines()
                                    .next()
                                    .unwrap_or("New commits on main")
                                    .trim()
                                    .to_string();
                                return json!({
                                    "current_version": current_version,
                                    "current_sha": current_sha,
                                    "latest_version": format!("{current_version} ({})", &remote_sha[..remote_sha.len().min(7)]),
                                    "latest_sha": remote_sha,
                                    "update_available": true,
                                    "release_notes": [
                                        format!("Latest commit on {branch}: {commit_msg}"),
                                        "Will build and install fresh FieldLog.app on this Mac."
                                    ],
                                    "html_url": body.get("html_url").and_then(|x| x.as_str()).unwrap_or(""),
                                    "source": "github_main",
                                    "can_build_locally": can_build,
                                    "recommended_mode": "build",
                                    "tools": { "git": has_git, "cargo": has_cargo, "swiftc": has_swiftc },
                                    "checked_at": checked_at,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback: local git upstream commit count if running inside a dev checkout
    if let Ok(out) = crate::proc_supervisor::ProcessSupervisor::global()
        .command(
            crate::proc_supervisor::ProcessCategory::Git,
            "git-upstream-commit-count",
            "git",
        )
        .args(["rev-list", "--count", "HEAD..@{u}"])
        .output()
        .await
    {
        if out.status.success() {
            if let Ok(count) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                if count > 0 {
                    let (maj, min, patch) = parse_semver(current_version);
                    let latest = format!("{maj}.{min}.{}", patch + count);
                    return json!({
                        "current_version": current_version,
                        "current_sha": current_sha,
                        "latest_version": latest,
                        "latest_sha": "",
                        "update_available": true,
                        "release_notes": [format!("{count} new commit(s) available on upstream branch")],
                        "source": "git",
                        "can_build_locally": can_build,
                        "recommended_mode": recommended_mode,
                        "tools": { "git": has_git, "cargo": has_cargo, "swiftc": has_swiftc },
                        "checked_at": checked_at,
                    });
                }
            }
        }
    }

    json!({
        "current_version": current_version,
        "current_sha": current_sha,
        "latest_version": current_version,
        "latest_sha": current_sha,
        "update_available": false,
        "release_notes": [],
        "source": "local",
        "can_build_locally": can_build,
        "recommended_mode": recommended_mode,
        "tools": { "git": has_git, "cargo": has_cargo, "swiftc": has_swiftc },
        "checked_at": checked_at,
    })
}

pub fn read_update_status() -> UpdateStatusSnapshot {
    let log_tail = read_log_tail(Path::new("/tmp/fieldlog-update.log"), 14);
    let path = status_file_path();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            let state = v
                .get("state")
                .and_then(|x| x.as_str())
                .unwrap_or("idle")
                .to_string();
            let in_progress = matches!(
                state.as_str(),
                "starting"
                    | "checking"
                    | "cloning"
                    | "building_rust"
                    | "building_app"
                    | "installing"
                    | "restarting"
            );
            return UpdateStatusSnapshot {
                state,
                percent: v.get("percent").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                step: v
                    .get("step")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                message: v
                    .get("message")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                mode: v
                    .get("mode")
                    .and_then(|x| x.as_str())
                    .unwrap_or("auto")
                    .to_string(),
                in_progress,
                updated_at: v
                    .get("updated_at")
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string()),
                log_tail,
            };
        }
    }
    UpdateStatusSnapshot {
        state: "idle".to_string(),
        percent: 0,
        step: "Idle".to_string(),
        message: "No update in progress.".to_string(),
        mode: "auto".to_string(),
        in_progress: false,
        updated_at: None,
        log_tail,
    }
}

fn read_log_tail(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let lines: Vec<String> = raw
        .lines()
        .map(|l| l.trim_end().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].to_vec()
}

fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

pub fn trigger_update(req: ApplyUpdateReq) -> Value {
    let (can_build, _, _, _) = toolchain_capabilities();
    let requested = req
        .mode
        .as_deref()
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    let mode = match requested.as_str() {
        "build" => {
            if !can_build {
                return json!({
                    "started": false,
                    "mode": "build",
                    "message": "On-device build requires git, cargo (Rust), and swiftc (Xcode Command Line Tools). Choose Prebuilt mode or install those tools first."
                });
            }
            "build"
        }
        "prebuilt" => "prebuilt",
        _ => {
            if can_build {
                "build"
            } else {
                "prebuilt"
            }
        }
    };

    let dir = cache_dir();
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return json!({
            "started": false,
            "mode": mode,
            "message": format!("Failed to prepare updater cache directory: {e}")
        });
    }

    let worker = worker_script_path();
    if let Err(e) = std::fs::write(&worker, EMBEDDED_UPDATER_SCRIPT) {
        return json!({
            "started": false,
            "mode": mode,
            "message": format!("Failed to stage updater script: {e}")
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755));
    }

    let initial_status = json!({
        "state": "starting",
        "percent": 2,
        "step": "Starting updater",
        "message": if mode == "build" {
            "Launching on-device source build & installer..."
        } else {
            "Launching prebuilt release updater..."
        },
        "mode": mode,
        "updated_at": Utc::now().to_rfc3339(),
    });
    let _ = std::fs::write(status_file_path(), initial_status.to_string());

    let mut worker_args = format!(
        "--mode={} --repo={} --branch={}",
        mode,
        shell_single_quote(&repo_slug()),
        shell_single_quote(&branch_name())
    );
    if let Some(local_dir) = req
        .local_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        worker_args.push_str(&format!(" --local-dir={}", shell_single_quote(local_dir)));
    }

    let worker_q = shell_single_quote(&worker.to_string_lossy());
    let launch_cmd = format!(
        "nohup bash {worker_q} {worker_args} >/tmp/fieldlog-update.log 2>&1 </dev/null &"
    );

    let launched = match crate::proc_supervisor::ProcessSupervisor::global()
        .command(
            crate::proc_supervisor::ProcessCategory::System,
            "fieldlog-app-update",
            "bash",
        )
        .args(["-c", &launch_cmd])
        .spawn()
    {
        Ok((id, mut child)) => {
            tokio::spawn(async move {
                let code = child.wait().await.ok().and_then(|s| s.code());
                crate::proc_supervisor::ProcessSupervisor::global()
                    .mark_exited(&id, code)
                    .await;
            });
            true
        }
        Err(_) => false,
    };

    json!({
        "started": launched,
        "mode": mode,
        "status_url": "/api/app/update/status",
        "message": if launched {
            if mode == "build" {
                "Building and installing the latest FieldLog on your Mac. The app will restart automatically when ready."
            } else {
                "Downloading and installing the latest FieldLog release. The app will restart automatically when ready."
            }
        } else {
            "Could not launch background updater script."
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_ordering() {
        assert!(parse_semver("0.3.0") > parse_semver("0.2.0"));
        assert!(parse_semver("v1.0.0") > parse_semver("0.9.9"));
        assert_eq!(parse_semver("0.2.0"), parse_semver("v0.2.0"));
    }

    #[test]
    fn test_sha_matching() {
        assert!(shas_match("e63f423", "e63f423abcde"));
        assert!(shas_match("e63f423abcde", "e63f423"));
        assert!(!shas_match("e63f423", "c17ec5f"));
        assert!(!shas_match("unknown", "e63f423"));
    }

    #[test]
    fn test_shell_single_quote() {
        assert_eq!(shell_single_quote("foo"), "'foo'");
        assert_eq!(shell_single_quote("a'b"), "'a'\\''b'");
    }
}
