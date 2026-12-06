#!/bin/sh
# tts-engine installer: downloads the prebuilt binary for this machine, checks its SHA-256 and puts it in
# ~/.local/bin. No root needed. Falls back to building from source with cargo when no binary fits or none downloads.
#
#   curl -fsSL https://huggingface.co/Dhruv2mars/tts-engine/resolve/main/install.sh | sh
#
# Environment:
#   TTS_ENGINE_VERSION      release tag, e.g. v0.1.0 (default: latest)
#   TTS_ENGINE_INSTALL_DIR  where the binary goes (default: ~/.local/bin)
#   TTS_ENGINE_BASE_URL     download only from these space-separated URLs (directories holding the release files;
#                           file:// works)
#   TTS_ENGINE_LIBC         gnu or musl on Linux (default: gnu when glibc >= 2.17 is present, else musl)
#   TTS_ENGINE_FROM_SOURCE  1 = skip prebuilt binaries and build with cargo
set -eu

hf_repo=Dhruv2mars/tts-engine
gh_repo=Dhruv2mars/tts-engine
version=${TTS_ENGINE_VERSION:-latest}
dir=${TTS_ENGINE_INSTALL_DIR:-$HOME/.local/bin}

say() { printf 'tts-engine install: %s\n' "$*" >&2; }
die() { say "error: $*"; exit 1; }

if command -v curl >/dev/null 2>&1; then
  fetch() { curl -fsSL --retry 3 --connect-timeout 20 -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
  fetch() { wget -q -O "$2" "$1"; }
else
  die "needs curl or wget"
fi

if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
else
  die "needs sha256sum or shasum"
fi

case "$(uname -m)" in
  x86_64 | amd64) arch=x86_64 ;;
  aarch64 | arm64) arch=aarch64 ;;
  *) arch=$(uname -m) ;;
esac
case "$(uname -s)" in
  Linux)
    libc=${TTS_ENGINE_LIBC:-}
    if [ -z "$libc" ]; then
      libc=musl
      # glibc 2.17 or newer runs the gnu build (faster allocator and libm than musl)
      v=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed -n 's/^glibc 2\.\([0-9][0-9]*\).*/\1/p')
      if [ -n "$v" ] && [ "$v" -ge 17 ]; then libc=gnu; fi
    fi
    target=$arch-unknown-linux-$libc ;;
  Darwin) target=$arch-apple-darwin ;;
  *) target= ;;
esac
case "$target" in
  x86_64-unknown-linux-gnu | x86_64-unknown-linux-musl | aarch64-unknown-linux-gnu | aarch64-unknown-linux-musl | \
    aarch64-apple-darwin | x86_64-apple-darwin) ;;
  *) target= ;;
esac

# Release file sources, tried in order. Hugging Face first: it is the host tts-engine fetch needs anyway.
if [ -n "${TTS_ENGINE_BASE_URL:-}" ]; then
  sources=${TTS_ENGINE_BASE_URL%/}
elif [ "$version" = latest ]; then
  sources="https://huggingface.co/$hf_repo/resolve/main https://github.com/$gh_repo/releases/latest/download"
else
  sources="https://huggingface.co/$hf_repo/resolve/$version https://github.com/$gh_repo/releases/download/$version"
fi

tmp=$(mktemp -d 2>/dev/null || mktemp -d -t tts-engine)
trap 'rm -rf "$tmp"' EXIT INT TERM

# get FILE [CHECK]: downloads FILE plus SHA256SUMS from the first source where FILE is listed, matches its checksum
# and, when given, passes CHECK (a function run on the downloaded file); returns non-zero when no source works
get() {
  for src in $sources; do
    rm -rf "$tmp/SHA256SUMS" "$tmp/${1:?}" "$tmp/x"
    if ! fetch "$src/SHA256SUMS" "$tmp/SHA256SUMS" 2>/dev/null; then say "no release at $src"; continue; fi
    want=$(awk -v f="$1" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS")
    [ -n "$want" ] || { say "$1 not listed in $src/SHA256SUMS"; continue; }
    if ! fetch "$src/$1" "$tmp/$1" 2>/dev/null; then say "download failed: $src/$1"; continue; fi
    got=$(sha256 "$tmp/$1")
    if [ "$got" != "$want" ]; then say "checksum mismatch for $src/$1"; continue; fi
    if [ -n "${2:-}" ] && ! "$2" "$tmp/$1"; then say "$src/$1 does not run here"; continue; fi
    say "downloaded $1 from $src"
    return 0
  done
  return 1
}

# Unpacks a binary archive into $tmp/x and checks that the binary runs on this machine
runs() { mkdir "$tmp/x" && tar -xzf "$1" -C "$tmp/x" && "$tmp/x/tts-engine" --version >/dev/null 2>&1; }

mkdir -p "$dir"
installed=
if [ -n "$target" ] && [ "${TTS_ENGINE_FROM_SOURCE:-0}" != 1 ]; then
  if get "tts-engine-$target.tar.gz" runs; then
    chmod 755 "$tmp/x/tts-engine"
    mv -f "$tmp/x/tts-engine" "$dir/tts-engine"
    installed=1
  fi
elif [ -z "$target" ]; then
  say "no prebuilt binary for $(uname -s) $(uname -m)"
fi

if [ -z "$installed" ]; then
  command -v cargo >/dev/null 2>&1 ||
    die "no binary installed and cargo is missing; install Rust (https://rustup.rs, no root needed) and run this again"
  get tts-engine-src.tar.gz || die "could not download the source either"
  say "building from source with cargo (a few minutes)"
  mkdir "$tmp/src"
  tar -xzf "$tmp/tts-engine-src.tar.gz" -C "$tmp/src"
  cargo install --locked --force --path "$tmp/src" --root "$tmp/root" >&2
  mv -f "$tmp/root/bin/tts-engine" "$dir/tts-engine"
fi

say "installed $("$dir/tts-engine" --version) to $dir/tts-engine"
case ":$PATH:" in
  *":$dir:"*) ;;
  *) say "$dir is not on your PATH; add it with:"
     say "  echo 'export PATH=\"$dir:\$PATH\"' >> ~/.profile && export PATH=\"$dir:\$PATH\"" ;;
esac
say "next: tts-engine fetch    (downloads and converts the model, 2.6 GB)"
