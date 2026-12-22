#!/usr/bin/env bash
set -euo pipefail

REPO="${FIELDLOG_REPO:-NoJuanNobody/fieldlog-node}"
FALLBACK_VERSION="v0.2.0"
INSTALL_BIN_DIR="$HOME/.local/bin"
CONFIG_DIR="$HOME/.config/fieldlog"
ENV_FILE="$CONFIG_DIR/env"
WHISPER_DIR="$HOME/.cache/whisper"
WHISPER_MODEL_FILE="$WHISPER_DIR/ggml-base.en.bin"
APP_DST="/Applications/FieldLog.app"
WITH_WHISPER=0
WITH_CLOUD_AI=0

for arg in "$@"; do
  case "$arg" in
    --with-whisper) WITH_WHISPER=1 ;;
    --with-cloud-ai) WITH_CLOUD_AI=1 ;;
    -h|--help)
      echo "Usage: install.sh [--with-whisper] [--with-cloud-ai]"
      echo "  --with-whisper   Install optional local Whisper/FFmpeg transcription (~142 MB)"
      echo "  --with-cloud-ai  Prompt for optional OpenAI/OpenRouter API key"
      exit 0
      ;;
  esac
done

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH"

info()  { printf "\033[1;32m==>\033[0m %s\n" "$*"; }
warn()  { printf "\033[1;33m[!]\033[0m %s\n" "$*"; }
err()   { printf "\033[1;31m[x]\033[0m %s\n" "$*" >&2; }

if [[ -n "${FIELDLOG_VERSION:-}" ]]; then
  VERSION="$FIELDLOG_VERSION"
else
  LATEST_TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
  VERSION="${LATEST_TAG:-$FALLBACK_VERSION}"
fi

OS="$(uname -s)"
ARCH="$(uname -m)"

if [[ "$OS" != "Darwin" ]]; then
  err "This installer currently supports macOS (Intel & Apple Silicon). Detected: $OS"
  exit 1
fi

case "$ARCH" in
  x86_64) TARGET="x86_64-apple-darwin" ;;
  arm64)  TARGET="aarch64-apple-darwin" ;;
  *)
    err "Unsupported architecture: $ARCH"
    exit 1
    ;;
esac

info "Installing FieldLog ($VERSION) for macOS ($ARCH)..."

mkdir -p "$INSTALL_BIN_DIR" "$CONFIG_DIR" "$WHISPER_DIR" "$HOME/Library/Application Support/FieldLog/data"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

TARBALL="fieldlog-${VERSION}-${TARGET}.tar.gz"
DOWNLOAD_URL="https://github.com/${REPO}/releases/download/${VERSION}/${TARBALL}"

info "Downloading prebuilt FieldLog bundle (${TARGET})..."
if curl -fsSL "$DOWNLOAD_URL" -o "$TMP_DIR/$TARBALL"; then
  tar -xzf "$TMP_DIR/$TARBALL" -C "$TMP_DIR"

  # --- Stop any older running FieldLog app & node before replacing ---
  info "Stopping any running FieldLog processes and replacing older installs..."
  osascript -e 'tell application "FieldLog" to quit' >/dev/null 2>&1 || true
  pkill -x FieldLog 2>/dev/null || true
  pkill -x fieldlog-node 2>/dev/null || true
  sleep 1
  pkill -9 -x FieldLog 2>/dev/null || true
  pkill -9 -x fieldlog-node 2>/dev/null || true

  # Remove any stale binaries in alternate locations so PATH always resolves the latest install
  for old_bin in "/usr/local/bin/fieldlog-node" "/opt/homebrew/bin/fieldlog-node" "$HOME/bin/fieldlog-node" "$INSTALL_BIN_DIR/fieldlog-node"; do
    if [[ -e "$old_bin" || -L "$old_bin" ]]; then
      rm -f "$old_bin" 2>/dev/null || true
    fi
  done

  install -m 755 "$TMP_DIR/fieldlog-node" "$INSTALL_BIN_DIR/fieldlog-node"
  xattr -dr com.apple.quarantine "$INSTALL_BIN_DIR/fieldlog-node" 2>/dev/null || true
  codesign --force --sign - "$INSTALL_BIN_DIR/fieldlog-node" >/dev/null 2>&1 || true

  if [[ -d "$TMP_DIR/FieldLog.app" ]]; then
    # Remove older app bundles from both /Applications and ~/Applications to prevent duplicates
    rm -rf "$HOME/Applications/FieldLog.app" 2>/dev/null || true
    if [[ -w "/Applications" ]]; then
      rm -rf "$APP_DST"
      cp -R "$TMP_DIR/FieldLog.app" "$APP_DST"
    else
      APP_DST="$HOME/Applications/FieldLog.app"
      mkdir -p "$HOME/Applications"
      rm -rf "$APP_DST"
      cp -R "$TMP_DIR/FieldLog.app" "$APP_DST"
    fi
    xattr -dr com.apple.quarantine "$APP_DST" 2>/dev/null || true
    codesign --force --deep --sign - "$APP_DST" >/dev/null 2>&1 || true
    info "Installed desktop app to $APP_DST (replaced any older installs)"
  fi
else
  err "Failed to download $DOWNLOAD_URL"
  exit 1
fi

# --- Optional local transcription dependencies (--with-whisper) ---
if [[ "$WITH_WHISPER" -eq 1 ]]; then
  info "Checking local transcription dependencies (ffmpeg & whisper-cli)..."

  if ! command -v brew >/dev/null 2>&1; then
    warn "Homebrew not found. Some local transcription tools (ffmpeg, whisper-cli) may need Homebrew."
    warn "Install Homebrew from https://brew.sh if you want automatic local STT setup."
  else
    if ! command -v ffmpeg >/dev/null 2>&1; then
      info "Installing ffmpeg via Homebrew..."
      brew install ffmpeg || warn "ffmpeg install failed — you can install it manually later with: brew install ffmpeg"
    else
      info "ffmpeg already installed: $(command -v ffmpeg)"
    fi

    if ! command -v whisper-cli >/dev/null 2>&1; then
      info "Installing whisper-cpp via Homebrew..."
      brew install whisper-cpp || warn "whisper-cpp install failed — you can install it manually later with: brew install whisper-cpp"
    else
      info "whisper-cli already installed: $(command -v whisper-cli)"
    fi
  fi

  if [[ ! -f "$WHISPER_MODEL_FILE" ]]; then
    info "Downloading local Whisper English model (ggml-base.en.bin, ~142 MB)..."
    curl -fL --progress-bar \
      "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin" \
      -o "$WHISPER_MODEL_FILE" || warn "Could not download Whisper model; you can retry later."
  else
    info "Whisper model already present at $WHISPER_MODEL_FILE"
  fi
fi

# --- Preserve existing .env (never overwrite) ---
if [[ ! -f "$ENV_FILE" ]]; then
  touch "$ENV_FILE"
  chmod 600 "$ENV_FILE"
fi

# --- Optional Cloud AI setup (--with-cloud-ai) ---
if [[ "$WITH_CLOUD_AI" -eq 1 && -r /dev/tty ]]; then
  echo ""
  info "Optional Cloud AI Setup (Hybrid Mode)"
  echo "  For the AI voice companion, you can enter an OpenAI or OpenRouter API key"
  echo "  (stored locally in ~/.config/fieldlog/env with 0600 permissions),"
  echo "  or press Enter to skip."
  echo ""
  printf "  Paste OpenAI or OpenRouter API key (hidden, Enter to skip): " >/dev/tty
  API_KEY=""
  IFS= read -rs API_KEY </dev/tty || true
  echo "" >/dev/tty

  if [[ -n "$API_KEY" ]]; then
    # Append/update without destroying other existing keys in $ENV_FILE
    TMP_ENV="$(mktemp)"
    grep -vE '^(OPENROUTER_API_KEY|OPENAI_API_KEY|PREFER_CLOUD_LLM)=' "$ENV_FILE" > "$TMP_ENV" || true
    if [[ "$API_KEY" == sk-or-* ]]; then
      {
        echo "OPENROUTER_API_KEY=${API_KEY}"
        echo "PREFER_CLOUD_LLM=1"
      } >> "$TMP_ENV"
      info "Saved OpenRouter API key to $ENV_FILE (cloud LLM enabled)."
    else
      {
        echo "OPENAI_API_KEY=${API_KEY}"
        echo "PREFER_CLOUD_LLM=1"
      } >> "$TMP_ENV"
      info "Saved OpenAI API key to $ENV_FILE (cloud LLM + TTS enabled)."
    fi
    mv "$TMP_ENV" "$ENV_FILE"
    chmod 600 "$ENV_FILE"
  else
    info "Skipped cloud key."
  fi
fi

# --- Stop any lingering instance & launch latest FieldLog ---
pkill -x FieldLog 2>/dev/null || true
pkill -x fieldlog-node 2>/dev/null || true

echo ""
info "FieldLog ($VERSION) is installed!"
echo "  App:     $APP_DST"
echo "  Binary:  $INSTALL_BIN_DIR/fieldlog-node"
echo "  Config:  $ENV_FILE"
echo "  Web UI:  http://localhost:8787"
echo ""
info "Launching FieldLog..."
if [[ -d "$APP_DST" ]]; then
  open -na "$APP_DST" || open "$APP_DST" || true
else
  nohup "$INSTALL_BIN_DIR/fieldlog-node" >/tmp/fieldlog-node.log 2>&1 &
fi
