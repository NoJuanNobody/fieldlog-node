#!/usr/bin/env bash
# FieldLog on-device updater. Staged by src/updater.rs and launched detached.
# Writes progress to ~/.cache/fieldlog/update-status.json and logs to stdout
# (the launcher redirects that stream to /tmp/fieldlog-update.log).
set -euo pipefail

MODE="build"
REPO="${FIELDLOG_REPO:-NoJuanNobody/fieldlog-node}"
BRANCH="${FIELDLOG_BRANCH:-main}"
LOCAL_DIR=""

for arg in "$@"; do
  case "$arg" in
    --mode=*) MODE="${arg#--mode=}" ;;
    --repo=*) REPO="${arg#--repo=}" ;;
    --branch=*) BRANCH="${arg#--branch=}" ;;
    --local-dir=*) LOCAL_DIR="${arg#--local-dir=}" ;;
    -h|--help)
      echo "Usage: update_fieldlog.sh --mode=build|prebuilt --repo=owner/name --branch=main [--local-dir=/path]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH"

CACHE_DIR="$HOME/.cache/fieldlog"
STATUS_FILE="$CACHE_DIR/update-status.json"
WORK_DIR="$CACHE_DIR/update-src"
INSTALL_BIN_DIR="$HOME/.local/bin"
APP_DST="/Applications/FieldLog.app"

mkdir -p "$CACHE_DIR" "$INSTALL_BIN_DIR"

json_escape() {
  python3 -c 'import json,sys; print(json.dumps(sys.stdin.read())[1:-1])' <<<"$1"
}

write_status() {
  local state="$1" percent="$2" step="$3" message="$4"
  local now
  now="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  cat >"$STATUS_FILE" <<EOF
{"state":"$(json_escape "$state")","percent":$percent,"step":"$(json_escape "$step")","message":"$(json_escape "$message")","mode":"$(json_escape "$MODE")","updated_at":"$now"}
EOF
  echo "[$percent%] $step — $message"
}

fail() {
  write_status "failed" 100 "Update failed" "$1"
  echo "ERROR: $1" >&2
  exit 1
}

stop_fieldlog() {
  osascript -e 'tell application "FieldLog" to quit' >/dev/null 2>&1 || true
  pkill -x FieldLog 2>/dev/null || true
  pkill -x fieldlog-node 2>/dev/null || true
  sleep 1
  pkill -9 -x FieldLog 2>/dev/null || true
  pkill -9 -x fieldlog-node 2>/dev/null || true
}

install_app_bundle() {
  local src_app="$1"
  [[ -d "$src_app" ]] || fail "Built FieldLog.app is missing at $src_app"
  stop_fieldlog
  rm -rf "$HOME/Applications/FieldLog.app" 2>/dev/null || true
  if [[ -w "/Applications" ]]; then
    APP_DST="/Applications/FieldLog.app"
  else
    mkdir -p "$HOME/Applications"
    APP_DST="$HOME/Applications/FieldLog.app"
  fi
  rm -rf "$APP_DST"
  cp -R "$src_app" "$APP_DST"
  xattr -dr com.apple.quarantine "$APP_DST" 2>/dev/null || true
  codesign --force --deep --sign - "$APP_DST" >/dev/null 2>&1 || true
  if [[ -x "$APP_DST/Contents/MacOS/fieldlog-node" ]]; then
    install -m 755 "$APP_DST/Contents/MacOS/fieldlog-node" "$INSTALL_BIN_DIR/fieldlog-node"
    codesign --force --sign - "$INSTALL_BIN_DIR/fieldlog-node" >/dev/null 2>&1 || true
  fi
}

relaunch_app() {
  write_status "restarting" 96 "Restarting FieldLog" "Launching the updated FieldLog app"
  if [[ -d "$APP_DST" ]]; then
    open -na "$APP_DST" || open "$APP_DST" || true
  elif [[ -x "$INSTALL_BIN_DIR/fieldlog-node" ]]; then
    nohup "$INSTALL_BIN_DIR/fieldlog-node" >/tmp/fieldlog-node.log 2>&1 &
  fi
}

detect_target() {
  case "$(uname -m)" in
    arm64) echo "aarch64-apple-darwin" ;;
    x86_64) echo "x86_64-apple-darwin" ;;
    *) fail "Unsupported architecture: $(uname -m)" ;;
  esac
}

build_from_source() {
  local src="$1"
  local target swift_arch
  target="$(detect_target)"
  swift_arch="${target%%-*}"
  [[ "$swift_arch" == "aarch64" ]] && swift_arch="arm64"

  write_status "building_rust" 35 "Building fieldlog-node" "Compiling the Rust node for $target"
  (
    cd "$src"
    cargo build --release --target "$target"
  ) || fail "cargo build failed"

  local node_bin="$src/target/$target/release/fieldlog-node"
  [[ -x "$node_bin" ]] || fail "fieldlog-node binary was not produced"

  write_status "building_app" 70 "Building FieldLog.app" "Compiling the macOS app shell"
  local stage="$CACHE_DIR/update-stage"
  local app_dir="$stage/FieldLog.app"
  rm -rf "$stage"
  mkdir -p "$app_dir/Contents/MacOS" "$app_dir/Contents/Resources"
  swiftc -O -target "${swift_arch}-apple-macos13.0" \
    -framework Cocoa -framework WebKit -framework AVFoundation \
    -framework CoreMedia -framework CoreImage -framework CoreAudio -framework AudioToolbox \
    -framework ScreenCaptureKit -framework Network -framework UserNotifications \
    "$src/macos/FieldLogApp.swift" \
    -o "$app_dir/Contents/MacOS/FieldLog" \
    || fail "swiftc failed to compile FieldLog.app"

  cp "$node_bin" "$app_dir/Contents/MacOS/fieldlog-node"
  chmod 755 "$app_dir/Contents/MacOS/FieldLog" "$app_dir/Contents/MacOS/fieldlog-node"
  cp "$src/macos/Info.plist" "$app_dir/Contents/Info.plist"
  if [[ -f "$src/brand/AppIcon.icns" ]]; then
    cp "$src/brand/AppIcon.icns" "$app_dir/Contents/Resources/AppIcon.icns"
  elif [[ -f "/Applications/FieldLog.app/Contents/Resources/AppIcon.icns" ]]; then
    cp "/Applications/FieldLog.app/Contents/Resources/AppIcon.icns" "$app_dir/Contents/Resources/AppIcon.icns"
  fi
  codesign --force --deep --sign - "$app_dir" >/dev/null 2>&1 || true

  write_status "installing" 88 "Installing FieldLog" "Replacing the installed FieldLog.app"
  install_app_bundle "$app_dir"
}

prepare_source() {
  if [[ -n "$LOCAL_DIR" ]]; then
    [[ -d "$LOCAL_DIR/macos" && -f "$LOCAL_DIR/Cargo.toml" ]] || fail "local-dir is not a FieldLog checkout: $LOCAL_DIR"
    echo "$LOCAL_DIR"
    return
  fi
  write_status "cloning" 12 "Fetching source" "Updating $REPO@$BRANCH"
  if [[ -d "$WORK_DIR/.git" ]]; then
    git -C "$WORK_DIR" remote set-url origin "https://github.com/${REPO}.git"
    git -C "$WORK_DIR" fetch --depth 1 origin "$BRANCH" || fail "git fetch failed"
    git -C "$WORK_DIR" checkout -f FETCH_HEAD || fail "git checkout failed"
  else
    rm -rf "$WORK_DIR"
    git clone --depth 1 --branch "$BRANCH" "https://github.com/${REPO}.git" "$WORK_DIR" || fail "git clone failed"
  fi
  echo "$WORK_DIR"
}

install_prebuilt() {
  local target version tag url tmp
  target="$(detect_target)"
  write_status "checking" 10 "Checking latest release" "Looking up the latest GitHub release for $REPO"
  tag="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
  [[ -n "$tag" ]] || fail "Could not resolve the latest GitHub release"
  version="$tag"
  tmp="$(mktemp -d)"
  url="https://github.com/${REPO}/releases/download/${version}/fieldlog-${version}-${target}.tar.gz"
  write_status "cloning" 25 "Downloading release" "Downloading $url"
  if ! curl -fsSL "$url" -o "$tmp/fieldlog.tar.gz"; then
    # Some releases publish the tag without a leading v in the asset name.
    local bare="${version#v}"
    url="https://github.com/${REPO}/releases/download/${version}/fieldlog-v${bare}-${target}.tar.gz"
    curl -fsSL "$url" -o "$tmp/fieldlog.tar.gz" || fail "Failed to download prebuilt FieldLog bundle"
  fi
  tar -xzf "$tmp/fieldlog.tar.gz" -C "$tmp" || fail "Failed to extract prebuilt bundle"
  write_status "installing" 80 "Installing FieldLog" "Installing the downloaded FieldLog release"
  if [[ -d "$tmp/FieldLog.app" ]]; then
    install_app_bundle "$tmp/FieldLog.app"
  elif [[ -x "$tmp/fieldlog-node" ]]; then
    stop_fieldlog
    install -m 755 "$tmp/fieldlog-node" "$INSTALL_BIN_DIR/fieldlog-node"
  else
    fail "Prebuilt archive did not contain FieldLog.app or fieldlog-node"
  fi
  rm -rf "$tmp"
}

[[ "$(uname -s)" == "Darwin" ]] || fail "FieldLog updates currently require macOS"

write_status "starting" 4 "Starting updater" "Preparing FieldLog update ($MODE)"

case "$MODE" in
  build)
    command -v git >/dev/null || fail "git is required for an on-device build"
    command -v cargo >/dev/null || fail "cargo is required for an on-device build"
    command -v swiftc >/dev/null || fail "swiftc is required for an on-device build"
    SRC="$(prepare_source)"
    build_from_source "$SRC"
    ;;
  prebuilt)
    install_prebuilt
    ;;
  *)
    fail "Unknown update mode: $MODE"
    ;;
esac

relaunch_app
write_status "done" 100 "Update complete" "FieldLog was updated and relaunched"
