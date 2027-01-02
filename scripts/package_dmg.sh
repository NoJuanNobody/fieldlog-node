#!/usr/bin/env bash
set -euo pipefail

# Build, bundle, sign, and package FieldLog v0.3.0 DMG(s) for macOS.
# Bundles `fieldlog-node` inside `FieldLog.app/Contents/MacOS/` so recipients need
# zero Homebrew, zero Whisper download, and zero Terminal commands.
#
# Optional signing & notarization env vars (for Gatekeeper-clean public distribution):
#   DEVELOPER_ID_APP="Developer ID Application: Your Name (TEAMID)"
#   NOTARY_KEYCHAIN_PROFILE="fieldlog-notary"

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${FIELDLOG_VERSION:-v0.3.0}"
ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
  arm64)  DEFAULT_TARGET="aarch64-apple-darwin" ;;
  x86_64) DEFAULT_TARGET="x86_64-apple-darwin" ;;
  *) echo "Unsupported arch: $ARCH_RAW" >&2; exit 1 ;;
esac
TARGET="${1:-$DEFAULT_TARGET}"

XCODE_CLANG="/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"
if [[ -x "$XCODE_CLANG" ]]; then
  export CC="$XCODE_CLANG"
  export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="$XCODE_CLANG"
  export CARGO_TARGET_X86_64_APPLE_DARWIN_LINKER="$XCODE_CLANG"
fi

echo "==> Building fieldlog-node ($VERSION, $TARGET)..."
cd "$ROOT_DIR"
cargo build --release --target "$TARGET"
NODE_BIN="$ROOT_DIR/target/$TARGET/release/fieldlog-node"

STAGE_DIR="$ROOT_DIR/dist/dmg-stage-${VERSION}-${TARGET}"
APP_DIR="$STAGE_DIR/FieldLog.app"
rm -rf "$STAGE_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

echo "==> Compiling FieldLog.app Swift shell ($TARGET)..."
SWIFT_ARCH="${TARGET%%-*}"
[[ "$SWIFT_ARCH" == "aarch64" ]] && SWIFT_ARCH="arm64"
SWIFT_TARGET="${SWIFT_ARCH}-apple-macos13.0"
swiftc -O -target "$SWIFT_TARGET" \
  -framework Cocoa -framework WebKit -framework AVFoundation \
  -framework CoreMedia -framework CoreImage -framework CoreAudio -framework AudioToolbox \
  -framework ScreenCaptureKit -framework Network -framework UserNotifications \
  "$ROOT_DIR/macos/FieldLogApp.swift" \
  -o "$APP_DIR/Contents/MacOS/FieldLog"

cp "$NODE_BIN" "$APP_DIR/Contents/MacOS/fieldlog-node"
chmod 755 "$APP_DIR/Contents/MacOS/FieldLog" "$APP_DIR/Contents/MacOS/fieldlog-node"
cp "$ROOT_DIR/macos/Info.plist" "$APP_DIR/Contents/Info.plist"

if [[ -f "$ROOT_DIR/brand/AppIcon.icns" ]]; then
  cp "$ROOT_DIR/brand/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"
elif [[ -f "/Applications/FieldLog.app/Contents/Resources/AppIcon.icns" ]]; then
  cp "/Applications/FieldLog.app/Contents/Resources/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"
fi

SIGN_IDENTITY="${DEVELOPER_ID_APP:--}"
if [[ "$SIGN_IDENTITY" != "-" ]]; then
  echo "==> Signing FieldLog.app with Developer ID ($SIGN_IDENTITY)..."
  codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP_DIR/Contents/MacOS/fieldlog-node"
  codesign --force --deep --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP_DIR"
else
  echo "==> Ad-hoc signing FieldLog.app (set DEVELOPER_ID_APP for Gatekeeper distribution)..."
  codesign --force --deep --sign - "$APP_DIR"
fi

codesign --verify --deep --strict "$APP_DIR"
echo "==> Signature verified!"

ln -sf /Applications "$STAGE_DIR/Applications"
DMG_OUT="$ROOT_DIR/dist/FieldLog-${VERSION}-${TARGET}.dmg"
rm -f "$DMG_OUT"
echo "==> Creating $DMG_OUT..."
hdiutil create -volname "FieldLog ${VERSION}" -srcfolder "$STAGE_DIR" -ov -format UDZO "$DMG_OUT" >/dev/null

if [[ "$SIGN_IDENTITY" != "-" ]]; then
  codesign --force --timestamp --sign "$SIGN_IDENTITY" "$DMG_OUT"
  if [[ -n "${NOTARY_KEYCHAIN_PROFILE:-}" ]]; then
    echo "==> Submitting DMG for Apple notarization..."
    xcrun notarytool submit "$DMG_OUT" --keychain-profile "$NOTARY_KEYCHAIN_PROFILE" --wait
    xcrun stapler staple "$DMG_OUT"
    echo "==> Notarized and stapled: $DMG_OUT"
  fi
fi

echo "==> Creating tarball for one-line installer..."
TAR_TMP="$(mktemp -d)"
cp "$APP_DIR/Contents/MacOS/fieldlog-node" "$TAR_TMP/fieldlog-node"
cp -R "$APP_DIR" "$TAR_TMP/FieldLog.app"
chmod 755 "$TAR_TMP/fieldlog-node"
TAR_OUT="$ROOT_DIR/dist/fieldlog-${VERSION}-${TARGET}.tar.gz"
rm -f "$TAR_OUT"
COPYFILE_DISABLE=1 tar -czf "$TAR_OUT" -C "$TAR_TMP" fieldlog-node FieldLog.app
rm -rf "$TAR_TMP"

echo "==> Done: $DMG_OUT & $TAR_OUT"
