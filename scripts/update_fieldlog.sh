#!/usr/bin/env bash
set -euo pipefail

# Self-contained on-device FieldLog auto-updater.
# Supports building from source on the user's Mac (Rust + Swift app bundle)
# with automatic fallback to prebuilt GitHub Release tarballs when build tools
# are not installed. Reports structured JSON progress for live UI polling.

export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

REPO="${FIELDLOG_REPO:-NoJuanNobody/fieldlog-node}"
BRANCH="${FIELDLOG_BRANCH:-main}"
MODE="auto"
USE_LOCAL_DIR=""
PORT="${FIELDLOG_PORT:-8787}"

for arg in "$@"; do
  case "$arg" in
    --mode=*) MODE="${arg#--mode=}" ;;
    --build) MODE="build" ;;
    --prebuilt) MODE="prebuilt" ;;
    --local-dir=*) USE_LOCAL_DIR="${arg#--local-dir=}" ;;
    --repo=*) REPO="${arg#--repo=}" ;;
    --branch=*) BRANCH="${arg#--branch=}" ;;
    -h|--help)
      echo "Usage: update_fieldlog.sh [--mode=auto|build|prebuilt] [--local-dir=PATH]"
      exit 0
      ;;
  esac
done

CACHE_DIR="$HOME/.cache/fieldlog"
STATUS_FILE="$CACHE_DIR/update-status.json"
LOCK_FILE="$CACHE_DIR/update.lock"
SRC_CACHE="$HOME/.local/share/fieldlog/src"
INSTALL_BIN_DIR="$HOME/.local/bin"
LOG_FILE="/tmp/fieldlog-update.log"

mkdir -p "$CACHE_DIR" "$INSTALL_BIN_DIR" "$HOME/.config/fieldlog" "$HOME/Library/Application Support/FieldLog/data"

write_status() {
  local state="$1"
  local percent="$2"
  local step="$3"
  local message="$4"
  local mode_used="${5:-$MODE}"
  local tmp="${STATUS_FILE}.tmp.$$"
  python3 - "$tmp" "$state" "$percent" "$step" "$message" "$mode_used" <<'PY' 2>/dev/null || \
    printf '{"state":"%s","percent":%s,"step":"%s","message":"%s","mode":"%s"}\n' \
      "$state" "$percent" "$step" "$message" "$mode_used" > "$tmp"
import json, sys, datetime
out, state, pct, step, msg, mode = sys.argv[1:7]
payload = {
    "state": state,
    "percent": int(pct),
    "step": step,
    "message": msg,
    "mode": mode,
    "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(payload, f)
PY
  mv -f "$tmp" "$STATUS_FILE"
}

cleanup() {
  rm -f "$LOCK_FILE"
  if [[ -n "${STAGE_DIR:-}" && -d "${STAGE_DIR:-}" ]]; then
    rm -rf "$STAGE_DIR"
  fi
}

on_error() {
  local line="$1"
  local tail_msg
  tail_msg="$(tail -n 6 "$LOG_FILE" 2>/dev/null | tr '\n' ' ' | cut -c1-280 || true)"
  write_status "error" 0 "Update failed" "Error at line ${line}: ${tail_msg:-check /tmp/fieldlog-update.log}" "$RESOLVED_MODE"
  cleanup
  exit 1
}

RESOLVED_MODE="$MODE"
trap 'on_error $LINENO' ERR
trap 'cleanup' EXIT

# Prevent overlapping update runs
if [[ -f "$LOCK_FILE" ]]; then
  OLD_PID="$(cat "$LOCK_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Another FieldLog update is already running (pid $OLD_PID)."
    exit 0
  fi
fi
echo "$$" > "$LOCK_FILE"

has_build_tools() {
  command -v git >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1 && command -v swiftc >/dev/null 2>&1
}

if [[ "$MODE" == "auto" ]]; then
  if has_build_tools; then
    RESOLVED_MODE="build"
  else
    RESOLVED_MODE="prebuilt"
  fi
fi

if [[ "$RESOLVED_MODE" == "build" ]] && ! has_build_tools; then
  write_status "error" 0 "Missing build tools" "On-device build requires git, cargo (Rust), and swiftc (Xcode Command Line Tools). Switch to prebuilt mode or install Rust + Xcode CLT." "$RESOLVED_MODE"
  exit 1
fi

write_status "checking" 5 "Preparing update" "Starting FieldLog update (${RESOLVED_MODE} mode)..." "$RESOLVED_MODE"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [[ "$OS" != "Darwin" ]]; then
  write_status "error" 0 "Unsupported OS" "Auto-updater currently supports macOS (detected: $OS)." "$RESOLVED_MODE"
  exit 1
fi

case "$ARCH" in
  x86_64) TARGET="x86_64-apple-darwin"; SWIFT_ARCH="x86_64" ;;
  arm64)  TARGET="aarch64-apple-darwin"; SWIFT_ARCH="arm64" ;;
  *)
    write_status "error" 0 "Unsupported arch" "Unsupported architecture: $ARCH" "$RESOLVED_MODE"
    exit 1
    ;;
esac

if [[ -w "/Applications" ]]; then
  APP_DST="/Applications/FieldLog.app"
else
  mkdir -p "$HOME/Applications"
  APP_DST="$HOME/Applications/FieldLog.app"
fi

STAGE_DIR="$(mktemp -d)"

stop_running_fieldlog() {
  osascript -e 'tell application "FieldLog" to quit' >/dev/null 2>&1 || true
  pkill -x FieldLog 2>/dev/null || true
  pkill -x fieldlog-node 2>/dev/null || true
  sleep 0.8
  pkill -9 -x FieldLog 2>/dev/null || true
  pkill -9 -x fieldlog-node 2>/dev/null || true
}

sign_app_bundle() {
  local bundle="$1"
  xattr -dr com.apple.quarantine "$bundle" 2>/dev/null || true
  local sign_id
  sign_id="$(security find-identity -v -p codesigning 2>/dev/null | awk -F'"' '/Apple Development:/ {print $2; exit}' || true)"
  if [[ -n "$sign_id" ]]; then
    codesign --force --deep --sign "$sign_id" "$bundle" >/dev/null 2>&1 || codesign --force --deep --sign - "$bundle" >/dev/null 2>&1
  else
    codesign --force --deep --sign - "$bundle" >/dev/null 2>&1
  fi
  codesign --verify --deep --strict "$bundle" >/dev/null 2>&1 || true
}

if [[ "$RESOLVED_MODE" == "build" ]]; then
  BUILD_DIR=""

  # If caller explicitly passed a local checkout, use it directly without clobbering edits.
  if [[ -n "$USE_LOCAL_DIR" && -f "$USE_LOCAL_DIR/Cargo.toml" ]]; then
    BUILD_DIR="$USE_LOCAL_DIR"
    write_status "cloning" 15 "Using local source" "Building from local checkout at $BUILD_DIR..." "$RESOLVED_MODE"
  else
    # Maintain a dedicated clean source clone so we never disturb a developer's dirty ~/dev checkout
    write_status "cloning" 15 "Fetching latest source" "Syncing ${REPO} (${BRANCH}) to local build cache..." "$RESOLVED_MODE"
    mkdir -p "$(dirname "$SRC_CACHE")"
    if [[ -d "$SRC_CACHE/.git" ]]; then
      git -C "$SRC_CACHE" remote set-url origin "https://github.com/${REPO}.git" >/dev/null 2>&1 || true
      git -C "$SRC_CACHE" fetch --depth 1 origin "$BRANCH"
      git -C "$SRC_CACHE" checkout -B "$BRANCH" "origin/$BRANCH"
      git -C "$SRC_CACHE" reset --hard "origin/$BRANCH"
    else
      rm -rf "$SRC_CACHE"
      git clone --depth 1 --branch "$BRANCH" "https://github.com/${REPO}.git" "$SRC_CACHE"
    fi
    BUILD_DIR="$SRC_CACHE"
  fi

  # Prefer Xcode's clang linker when installed to avoid CLT tapi SDK mismatches
  XCODE_CLANG="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"
  if [[ -x "$XCODE_CLANG" ]]; then
    export CC="$XCODE_CLANG"
    export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="$XCODE_CLANG"
    export CARGO_TARGET_X86_64_APPLE_DARWIN_LINKER="$XCODE_CLANG"
  fi

  write_status "building_rust" 35 "Building Rust node" "Compiling fieldlog-node in release mode on this Mac..." "$RESOLVED_MODE"
  (cd "$BUILD_DIR" && cargo build --release)
  NODE_BIN="$BUILD_DIR/target/release/fieldlog-node"
  if [[ ! -x "$NODE_BIN" ]]; then
    write_status "error" 0 "Build failed" "Release binary missing after cargo build." "$RESOLVED_MODE"
    exit 1
  fi

  write_status "building_app" 70 "Compiling macOS app" "Building native FieldLog.app Swift wrapper..." "$RESOLVED_MODE"
  STAGED_APP="$STAGE_DIR/FieldLog.app"
  mkdir -p "$STAGED_APP/Contents/MacOS" "$STAGED_APP/Contents/Resources"

  SWIFT_SRC="$BUILD_DIR/macos/FieldLogApp.swift"
  SWIFT_TARGET="${SWIFT_ARCH}-apple-macos13.0"
  swiftc -O -target "$SWIFT_TARGET" \
    -framework Cocoa -framework WebKit -framework AVFoundation \
    -framework CoreMedia -framework CoreImage -framework CoreAudio -framework AudioToolbox \
    -framework ScreenCaptureKit -framework Network -framework UserNotifications \
    "$SWIFT_SRC" \
    -o "$STAGED_APP/Contents/MacOS/FieldLog"

  install -m 755 "$NODE_BIN" "$STAGED_APP/Contents/MacOS/fieldlog-node"
  chmod 755 "$STAGED_APP/Contents/MacOS/FieldLog"
  if [[ -f "$BUILD_DIR/macos/Info.plist" ]]; then
    cp "$BUILD_DIR/macos/Info.plist" "$STAGED_APP/Contents/Info.plist"
  fi
  if [[ -f "$BUILD_DIR/brand/logos/AppIcon.icns" ]]; then
    cp "$BUILD_DIR/brand/logos/AppIcon.icns" "$STAGED_APP/Contents/Resources/AppIcon.icns"
  elif [[ -f "$BUILD_DIR/brand/AppIcon.icns" ]]; then
    cp "$BUILD_DIR/brand/AppIcon.icns" "$STAGED_APP/Contents/Resources/AppIcon.icns"
  elif [[ -f "$APP_DST/Contents/Resources/AppIcon.icns" ]]; then
    cp "$APP_DST/Contents/Resources/AppIcon.icns" "$STAGED_APP/Contents/Resources/AppIcon.icns"
  fi
  if [[ -f "$BUILD_DIR/web/signal-bloom.png" ]]; then
    cp "$BUILD_DIR/web/signal-bloom.png" "$STAGED_APP/Contents/Resources/SignalBloom.png"
  fi

  write_status "installing" 85 "Installing & signing" "Replacing $APP_DST and signing bundle..." "$RESOLVED_MODE"
  sign_app_bundle "$STAGED_APP"

  stop_running_fieldlog

  install -m 755 "$NODE_BIN" "$INSTALL_BIN_DIR/fieldlog-node"
  xattr -dr com.apple.quarantine "$INSTALL_BIN_DIR/fieldlog-node" 2>/dev/null || true
  codesign --force --sign - "$INSTALL_BIN_DIR/fieldlog-node" >/dev/null 2>&1 || true

  if [[ "$APP_DST" == "/Applications/FieldLog.app" ]]; then
    rm -rf "$HOME/Applications/FieldLog.app" 2>/dev/null || true
  fi
  rm -rf "$APP_DST"
  mv "$STAGED_APP" "$APP_DST"
  touch "$APP_DST"
else
  write_status "cloning" 20 "Checking latest release" "Finding latest prebuilt FieldLog release..." "$RESOLVED_MODE"
  LATEST_TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
  VERSION="${FIELDLOG_VERSION:-${LATEST_TAG:-v0.2.0}}"
  TARBALL="fieldlog-${VERSION}-${TARGET}.tar.gz"
  DOWNLOAD_URL="https://github.com/${REPO}/releases/download/${VERSION}/${TARBALL}"

  write_status "building_rust" 45 "Downloading release" "Downloading ${TARBALL}..." "$RESOLVED_MODE"
  curl -fsSL "$DOWNLOAD_URL" -o "$STAGE_DIR/$TARBALL"
  tar -xzf "$STAGE_DIR/$TARBALL" -C "$STAGE_DIR"

  write_status "installing" 80 "Installing & signing" "Replacing $APP_DST with ${VERSION}..." "$RESOLVED_MODE"
  stop_running_fieldlog

  install -m 755 "$STAGE_DIR/fieldlog-node" "$INSTALL_BIN_DIR/fieldlog-node"
  xattr -dr com.apple.quarantine "$INSTALL_BIN_DIR/fieldlog-node" 2>/dev/null || true
  codesign --force --sign - "$INSTALL_BIN_DIR/fieldlog-node" >/dev/null 2>&1 || true

  if [[ -d "$STAGE_DIR/FieldLog.app" ]]; then
    if [[ "$APP_DST" == "/Applications/FieldLog.app" ]]; then
      rm -rf "$HOME/Applications/FieldLog.app" 2>/dev/null || true
    fi
    rm -rf "$APP_DST"
    cp -R "$STAGE_DIR/FieldLog.app" "$APP_DST"
    sign_app_bundle "$APP_DST"
    touch "$APP_DST"
  fi
fi

write_status "restarting" 92 "Restarting FieldLog" "Launching updated FieldLog.app..." "$RESOLVED_MODE"
open -na "$APP_DST" || open "$APP_DST" || true

# Wait briefly for the new node to come up and report healthy
for _ in $(seq 1 25); do
  if curl --max-time 2 -fsS "http://127.0.0.1:${PORT}/api/node/info" >/dev/null 2>&1; then
    write_status "done" 100 "Updated" "FieldLog has been updated and restarted." "$RESOLVED_MODE"
    exit 0
  fi
  sleep 0.5
done

write_status "done" 100 "Restarted" "FieldLog update installed and app launched." "$RESOLVED_MODE"
exit 0
