#!/usr/bin/env bash
# Install a verified Blood compiler archive for the current Linux host.
# Usage: tools/bootstrap-blood.sh
# Environment:
#   BLOOD_VERSION=0.0.28
#   BLOOD_INSTALL_DIR=$HOME/.local/blood-0.0.28
set -euo pipefail

version="${BLOOD_VERSION:-0.0.28}"
install_dir="${BLOOD_INSTALL_DIR:-$HOME/.local/blood-$version}"

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    host="linux-x86_64"
    expected="6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b"
    ;;
  Linux-aarch64|Linux-arm64)
    host="linux-arm64"
    expected="657610f36a2c0b04148a651f2f1308f58ef304e11f2991a4b7e0ad2207db1bce"
    ;;
  *)
    echo "Unsupported host: $(uname -s)-$(uname -m). Linux x86-64 or arm64 is required." >&2
    exit 1
    ;;
esac

if [ "$version" != "0.0.28" ]; then
  echo "This bootstrap pins checksums for 0.0.28 only; update the script before changing BLOOD_VERSION." >&2
  exit 1
fi

archive="blood-$version-$host.tar.gz"
base="https://github.com/anomalyco/blood/releases/download/v$version"

if [ -x "$install_dir/blood" ] && [ -s "$install_dir/std-store/sysroot.k2" ]; then
  "$install_dir/blood" --version
  echo "Blood already installed at $install_dir"
  exit 0
fi

tmp="$(mktemp -d "${TMPDIR:-/tmp}/blood-install.XXXXXX")"
cleanup() {
  rm -rf "$tmp"
}
trap cleanup EXIT

curl -fsSL --retry 3 "$base/$archive" -o "$tmp/$archive"
actual="$(sha256sum "$tmp/$archive" | awk '{print $1}')"
if [ "$actual" != "$expected" ]; then
  echo "SHA-256 mismatch for $archive: expected $expected, got $actual" >&2
  exit 1
fi

mkdir -p "$tmp/unpack"
tar -xzf "$tmp/$archive" -C "$tmp/unpack"
if [ ! -x "$tmp/unpack/blood" ] || [ ! -s "$tmp/unpack/std-store/sysroot.k2" ]; then
  echo "Unexpected archive layout: blood and std-store/sysroot.k2 must be at archive root" >&2
  find "$tmp/unpack" -maxdepth 2 -type f -o -type d | head -40 >&2
  exit 1
fi

mkdir -p "$(dirname "$install_dir")"
if [ -e "$install_dir" ]; then
  echo "Install directory exists but is incomplete: $install_dir" >&2
  exit 1
fi
mv "$tmp/unpack" "$install_dir"
"$install_dir/blood" --version
echo "Installed Blood to $install_dir"
