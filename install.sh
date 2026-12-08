#!/usr/bin/env sh
set -eu

REPO="dek1billiontoken/thai-nlp"
INSTALL_DIR="${THAI_NLP_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

ASSET=""
case "$OS-$ARCH" in
  Linux-x86_64)  ASSET="thai-nlp-linux-x86_64.tar.gz" ;;
  Darwin-arm64)  ASSET="thai-nlp-macos-arm64.tar.gz" ;;
  *)             ASSET="" ;;
esac

mkdir -p "$INSTALL_DIR"

if [ -n "$ASSET" ]; then
  URL="https://github.com/$REPO/releases/latest/download/$ASSET"
  echo "Downloading $URL ..."
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  if curl -fsSL "$URL" -o "$TMP_DIR/$ASSET"; then
    tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
    mv "$TMP_DIR/thai-nlp" "$INSTALL_DIR/thai-nlp"
    chmod +x "$INSTALL_DIR/thai-nlp"
    echo "Installed thai-nlp to $INSTALL_DIR/thai-nlp"
    echo "Make sure $INSTALL_DIR is in your PATH."
    exit 0
  fi
fi

if command -v cargo >/dev/null 2>&1; then
  echo "Building from source via cargo install..."
  cargo install --git "https://github.com/$REPO" thai-nlp-cli
else
  echo "Prebuilt binary not available for $OS-$ARCH and cargo was not found." >&2
  echo "Install Rust from https://rustup.rs and run:" >&2
  echo "  cargo install --git https://github.com/$REPO thai-nlp-cli" >&2
  exit 1
fi
