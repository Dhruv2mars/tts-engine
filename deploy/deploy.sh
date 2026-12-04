#!/usr/bin/env bash
# Build, check and deploy tts-engine to its Cloudflare Worker (workers.dev), then smoke-test the live URL.
#   deploy/deploy.sh             the app: vendor (if needed) -> bun run build -> deploy/build.mjs -> wrangler deploy -> smoke -> agent e2e
#   deploy/deploy.sh --interim   the interim status page (no frontend build needed)
#   deploy/deploy.sh --dry-run   everything except the upload (wrangler deploy --dry-run), no smoke test
# Env: WEBMCP_OT_TOKEN overrides deploy/config.json webmcpOriginTrialToken.
# Only ever deploys the Worker named in wrangler.jsonc ("tts-engine").
set -euo pipefail
cd "$(dirname "$0")/.."

MODE=app; DRY=0
for a in "$@"; do
  case "$a" in
    --interim) MODE=interim ;;
    --dry-run) DRY=1 ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done
URL=$(bun -e 'console.log((await Bun.file("deploy/config.json").json()).url)')
NAME=$(bun -e 'const t=await Bun.file("wrangler.jsonc").text();console.log(/"name"\s*:\s*"([^"]+)"/.exec(t)[1])')
[ "$NAME" = "tts-engine" ] || { echo "wrangler.jsonc names Worker '$NAME', refusing (only tts-engine)" >&2; exit 1; }
has_script() { bun -e "process.exit((await Bun.file('package.json').json()).scripts?.['$1'] ? 0 : 1)"; }

if [ "$MODE" = app ]; then
  # Vendored runtimes go into public/vendor/ (P3-A), which the frontend build copies into dist/.
  if has_script vendor && [ -z "$(ls -A public/vendor 2>/dev/null)" ]; then echo "== bun run vendor"; bun run vendor; fi
  has_script build || { echo "package.json has no build script yet (P3-B); use --interim" >&2; exit 1; }
  echo "== bun run build"; bun run build
  echo "== deploy/build.mjs"; bun deploy/build.mjs
else
  echo "== deploy/build.mjs --interim"; bun deploy/build.mjs --interim
fi

if [ "$DRY" = 1 ]; then echo "== wrangler deploy --dry-run"; bunx wrangler deploy --dry-run; exit 0; fi
echo "== wrangler deploy"; bunx wrangler deploy
echo "== smoke test $URL"
# The asset layer can take a few seconds to serve a new version everywhere.
for i in 1 2 3 4 5 6; do
  live=$(curl -fsS "$URL/deploy.json?v=$RANDOM" | bun -e 'console.log((await Bun.stdin.json()).builtAt)' || true)
  built=$(bun -e 'console.log((await Bun.file(".deploy/deploy.json").json()).builtAt)')
  [ "$live" = "$built" ] && break; sleep 5
done
bun deploy/smoke.mjs "$URL"
if [ "$MODE" = app ] && [ -f bench/agent-e2e/run.mjs ]; then echo "== agent e2e"; bun bench/agent-e2e/run.mjs "$URL"; fi
echo "== deployed $URL"
