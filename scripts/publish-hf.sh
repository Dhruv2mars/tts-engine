#!/bin/sh
# Copies a GitHub Release (made by CI for a v* tag) to the Hugging Face repo Dhruv2mars/tts-engine, so installs work
# where Hugging Face is reachable and GitHub is not. Needs gh and hf logged in.
#   scripts/publish-hf.sh v0.1.0
set -eu
tag=${1:?usage: publish-hf.sh <tag>}
gh_repo=Dhruv2mars/tts-engine
hf_repo=Dhruv2mars/tts-engine

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
gh release download "$tag" --repo "$gh_repo" --dir "$tmp"
(cd "$tmp" && if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi)

cat > "$tmp/README.md" <<EOF
---
license: apache-2.0
tags: [text-to-speech, cli]
---
# tts-engine $tag binaries

Prebuilt binaries of [tts-engine](https://entire.com/et/dhruv2mars/tts-engine), a CPU text-to-speech CLI for
[Edge0/Audio8-TTS-Realistic-Air](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air). Copied from the
[GitHub release](https://github.com/$gh_repo/releases/tag/$tag). The model itself is not here; \`tts-engine fetch\`
downloads it from its own repo.

    curl -fsSL https://huggingface.co/$hf_repo/resolve/main/install.sh | sh
EOF

hf repos create "$hf_repo" --no-private --exist-ok >/dev/null
hf upload "$hf_repo" "$tmp" . --commit-message "tts-engine $tag"
refs=$(curl -fsS "https://huggingface.co/api/models/$hf_repo/refs")   # set -e: a failed request stops here
has=$(printf '%s' "$refs" | jq -er --arg t "$tag" 'any(.tags[]; .name == $t) | tostring')   # bad JSON stops here
if [ "$has" = true ]; then
  echo "tag $tag already on $hf_repo; left as is (delete it first to move it)"
else
  hf repos tag create "$hf_repo" "$tag" -m "tts-engine $tag"
fi
echo "published https://huggingface.co/$hf_repo/tree/$tag"
