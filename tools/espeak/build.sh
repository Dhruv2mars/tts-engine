#!/usr/bin/env bash
# Reproducible build of eSpeak NG (GPL-3.0-or-later) to WebAssembly for tts-engine's Kokoro phonemizer.
#
#   tools/espeak/build.sh            -> tools/espeak/dist/{espeakng.worker.js,.wasm,.data}, COPYING, BUILDINFO.json
#
# What it builds: the upstream eSpeak NG release (ESPEAK_VERSION below) as published (source tarball pinned by sha256)
# with upstream's own Emscripten port (emscripten/espeakng_glue.cpp, espeakng_glue.idl, pre.js, post.js). One patch, in
# tools/espeak/patches/ and served next to the source: the glue's IPA trace uses '_' between phonemes instead of ' '
# (one line; the eSpeak NG library itself is unchanged). The result is upstream's "espeakng.worker.js": a self-contained
# program that runs in its own Web Worker and is driven only by postMessage({ method, args, callback })
# (emscripten/post.js). tts-engine never links or imports it; it only sends text and reads back phonemes.
#
# This script replaces upstream's emscripten/Makefile, whose flags (-s WASM=0, --memory-init-file,
# RESERVED_FUNCTION_POINTERS) current Emscripten no longer accepts. Differences from that Makefile, all link options:
#   WASM output instead of asm.js; fixed 8 MiB heap; worker-only environment; the data package holds only what Kokoro
#   uses (phoneme tables, intonations, the en and hi dictionaries, the language definitions). The library is compiled
#   with -D_POSIX_C_SOURCE=200809L so Emscripten's <wchar.h> does not redeclare the isw*() functions eSpeak's compat
#   <wctype.h> maps to its own ucd_*() (with musl's default _BSD_SOURCE they clash), and with M_PI defined to musl's
#   value because that mode hides it.
#
# Needs: bash, curl, tar, cmake >= 3.8, a host C/C++ compiler, python3, git. Emscripten is installed by this script
# (emsdk ${EMSDK_VERSION}) under .tmp/emsdk unless EMSDK points at an existing install of that version.
# Everything else happens under .tmp/espeak-build/ (git-ignored). No sudo.
set -euo pipefail

ESPEAK_VERSION=1.52.0
ESPEAK_URL="https://github.com/espeak-ng/espeak-ng/archive/refs/tags/${ESPEAK_VERSION}.tar.gz"
ESPEAK_SHA256=bb4338102ff3b49a81423da8a1a158b420124b055b60fa76cfb4b18677130a23
EMSDK_VERSION=7.0.2
# Data files Kokoro needs: it phonemises Latin runs with the gmw/en-US voice and Devanagari runs with inc/hi (which
# switches to en for Latin words). Every language definition (lang/, 0.6 MB) is kept so voice lookup behaves as
# upstream; only the en and hi dictionaries are packaged.
DATA_FILES="phontab phonindex phondata intonations en_dict hi_dict lang"
INITIAL_MEMORY=$((8 * 1024 * 1024))

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TMP="$ROOT/.tmp"
WORK="$TMP/espeak-build"
SRC_DIR="$TMP/espeak-src"          # downloaded tarball (untrusted until its sha256 matches), nothing else
TARBALL="$SRC_DIR/espeak-ng-${ESPEAK_VERSION}.tar.gz"
OUT="$HERE/dist"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

log() { printf '\n== %s\n' "$*"; }
sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

# ---- 1. source
mkdir -p "$SRC_DIR"
if [ ! -f "$TARBALL" ] || [ "$(sha256 "$TARBALL")" != "$ESPEAK_SHA256" ]; then
  log "download eSpeak NG ${ESPEAK_VERSION}"
  rm -f "$TARBALL.part"
  curl -sSLf --retry 3 -o "$TARBALL.part" "$ESPEAK_URL"
  mv "$TARBALL.part" "$TARBALL"
fi
got="$(sha256 "$TARBALL")"
[ "$got" = "$ESPEAK_SHA256" ] || { echo "sha256 mismatch for $TARBALL: $got (want $ESPEAK_SHA256)" >&2; exit 1; }
rm -rf "$WORK"
mkdir -p "$WORK"
tar -xzf "$TARBALL" -C "$WORK"
S="$WORK/espeak-ng-${ESPEAK_VERSION}"
for p in "$HERE"/patches/*.patch; do log "apply $(basename "$p")"; (cd "$S" && patch -p1 --quiet < "$p"); done

# ---- 2. toolchain
if [ -z "${EMSDK:-}" ]; then
  EMSDK="$TMP/emsdk"
  if [ ! -d "$EMSDK/.git" ]; then
    log "clone emsdk ${EMSDK_VERSION}"
    git clone --quiet --depth 1 --branch "${EMSDK_VERSION}" https://github.com/emscripten-core/emsdk.git "$EMSDK"
  fi
  (cd "$EMSDK" && python3 -I emsdk.py install "${EMSDK_VERSION}" >/dev/null 2>&1 && python3 -I emsdk.py activate "${EMSDK_VERSION}" >/dev/null)
fi
# shellcheck disable=SC1091
EMSDK_QUIET=1 source "$EMSDK/emsdk_env.sh"
EMCC_VERSION="$(emcc --version | head -1)"
case "$EMCC_VERSION" in *" ${EMSDK_VERSION} "*|*" ${EMSDK_VERSION}"|*"${EMSDK_VERSION} ("*) ;; *) echo "expected Emscripten ${EMSDK_VERSION}, got: $EMCC_VERSION" >&2; exit 1;; esac

EM_DIR="$(dirname "$(command -v emcc)")"
COMMON=(-D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX=/usr -D USE_ASYNC=OFF -D USE_MBROLA=OFF -D USE_LIBPCAUDIO=OFF -D USE_LIBSONIC=OFF -D BUILD_TESTING=OFF)

# ---- 3. native build: only to run "espeak-ng --compile..." for the data files (platform-independent, little-endian)
log "native build + data"
cmake -S "$S" -B "$WORK/native" "${COMMON[@]}" >/dev/null
cmake --build "$WORK/native" --target data -j "$JOBS" >/dev/null
DATA="$WORK/native/espeak-ng-data"

# ---- 4. WebAssembly build of the library (Klatt and speech-player are synthesis back ends the worker never needs for
#         phonemes; leaving them out only shrinks the binary)
log "emscripten build of libespeak-ng"
emcmake cmake -S "$S" -B "$WORK/wasm" "${COMMON[@]}" -D BUILD_SHARED_LIBS=OFF -D USE_KLATT=OFF -D USE_SPEECHPLAYER=OFF \
  -D CMAKE_C_FLAGS="-D_POSIX_C_SOURCE=200809L -DM_PI=3.14159265358979323846" \
  -D CMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" -D CMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" >/dev/null
cmake --build "$WORK/wasm" --target espeak-ng -j "$JOBS" >/dev/null
LIBS=()
while IFS= read -r f; do LIBS+=("$f"); done < <(find "$WORK/wasm/src" -name '*.a' | sort)

# ---- 5. upstream's worker (emscripten/), linked the way its Makefile does, with current Emscripten options
log "link espeakng.worker.js"
G="$WORK/glue"; mkdir -p "$G/data/espeak-ng-data"
for f in $DATA_FILES; do cp -R "$DATA/$f" "$G/data/espeak-ng-data/"; done
(cd "$G" && python3 -I "$EM_DIR/tools/webidl_binder.py" "$S/emscripten/espeakng_glue.idl" glue >/dev/null)
(cd "$G" && python3 -I "$EM_DIR/tools/file_packager.py" espeakng.worker.data \
  --preload "data/espeak-ng-data@/usr/share/espeak-ng-data" --js-output=espeakng_data_package.js >/dev/null 2>&1)
(cd "$G" && em++ -O3 -DNDEBUG -DESPEAK_DATA_PATH=\"/usr/share/espeak-ng-data\" \
  -I "$G" -I "$S/emscripten" -I "$S" -I "$S/src/include/espeak-ng" \
  "$S/emscripten/espeakng_glue.cpp" "${LIBS[@]}" \
  -s ENVIRONMENT=worker -s FORCE_FILESYSTEM=1 -s ALLOW_TABLE_GROWTH=1 \
  -s INITIAL_MEMORY=$INITIAL_MEMORY -s ALLOW_MEMORY_GROWTH=0 -s STACK_SIZE=262144 \
  -s DEFAULT_LIBRARY_FUNCS_TO_INCLUDE='["$addFunction","$removeFunction","$getValue","$UTF8ToString","$stringToUTF8","$lengthBytesUTF8"]' \
  --pre-js "$S/emscripten/pre.js" --pre-js espeakng_data_package.js \
  --post-js glue.js --post-js "$S/emscripten/post.js" \
  -o espeakng.worker.js)

# ---- 6. outputs
rm -rf "$OUT"; mkdir -p "$OUT"
cp "$G/espeakng.worker.js" "$G/espeakng.worker.wasm" "$G/espeakng.worker.data" "$OUT/"
cp "$S/COPYING" "$OUT/COPYING"
cp "$HERE"/patches/*.patch "$OUT/"
{
  printf '{\n "espeakNg": "%s",\n "source": "%s",\n "sourceSha256": "%s",\n' "$ESPEAK_VERSION" "$ESPEAK_URL" "$ESPEAK_SHA256"
  printf ' "patches": "%s",\n' "$(cd "$HERE/patches" && ls *.patch | tr '\n' ' ' | sed 's/ $//')"
  printf ' "emsdk": "%s",\n "emcc": "%s",\n "initialMemory": %s,\n "data": "%s",\n "files": {\n' "$EMSDK_VERSION" "$EMCC_VERSION" "$INITIAL_MEMORY" "$DATA_FILES"
  n=0; for f in espeakng.worker.js espeakng.worker.wasm espeakng.worker.data COPYING; do
    [ $n -gt 0 ] && printf ',\n'; n=1
    printf '  "%s": { "bytes": %s, "sha256": "%s" }' "$f" "$(wc -c < "$OUT/$f" | tr -d ' ')" "$(sha256 "$OUT/$f")"
  done
  printf '\n }\n}\n'
} > "$OUT/BUILDINFO.json"
log "done"; cat "$OUT/BUILDINFO.json"
