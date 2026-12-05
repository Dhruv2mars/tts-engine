# Deploying tts-engine

Live: **https://tts-engine.d2m.workers.dev** (Cloudflare Worker `tts-engine`, workers.dev only, Free plan).
Owner of this directory: the deploy agent (P3-D). Facts below were checked on 2026-12-04/05; links are the sources.

## How to deploy

| command | what it does |
| --- | --- |
| `deploy/deploy.sh` | `bun run vendor` (only if `public/vendor/` is empty and the script exists) -> `bun run build` (Vite, into `dist/`) -> `bun deploy/build.mjs` (assembles `.deploy/`) -> `bunx wrangler deploy` -> `bun deploy/smoke.mjs <url>` -> `bun bench/agent-e2e/run.mjs <url>` (if present) |
| `deploy/deploy.sh --interim` | deploys the status page in `deploy/interim/` instead of `dist/` |
| `deploy/deploy.sh --dry-run` | everything except the upload |
| `bun deploy/test.mjs` | local end-to-end test on fixtures: fake `dist/` + packs -> build -> `wrangler dev` -> smoke (with headless Helium). `--current` tests whatever `.deploy/` holds; `--no-browser` skips Helium |
| `bun deploy/smoke.mjs [url]` | smoke test of a live deploy (default: `url` in `deploy/config.json`) |

Set the WebMCP origin-trial token in `deploy/config.json` (`webmcpOriginTrialToken`) or `WEBMCP_OT_TOKEN`.

## What `deploy/build.mjs` assembles

`.deploy/` (git-ignored) = `dist/` (P3-B's Vite build, which copies `public/`) + `artifacts/packs/<pack-id>/**` at `/packs/<pack-id>/**` + licence notices at `/licenses/<id>/` + `public/licenses.json` + generated `_headers`, `deploy.json` (public build info the smoke test reads) and `.assetsignore`. `.deploy/.worker/packs.json` (pack path -> sha256, bytes, immutable; plus the header set) is bundled into the Worker and kept out of the asset upload.

It fails when: `dist/index.html` is missing (or `dist/` is the old validation build); a file is over 25 MiB or the build has over 20,000 files; a pack file is over 24 MiB, missing, listed in no recipe, or its size or sha256 differs from its recipe; recipes disagree about a file; a pack or `vendor/<dir>` has no licence decision in `public/licenses.json`, or a served one lacks its licence text; a pack the audit withholds is still referenced by a recipe; `/assets/*` holds a file without a content hash in its name; `deploy/config.json` COEP disagrees with `docs/isolation-notes.md`; the eSpeak NG files under `/vendor/espeak/` differ from `tools/espeak/dist/BUILDINFO.json` or their GPL source (tarball, patch, build script) is missing. Paths in `config.withhold` (now: none) are removed from the build.

Recipe format it reads (`deploy/lib/recipes.mjs`, shared with the smoke test): P3-A's `recipe.packs.<key> = { id, files: [{ path, bytes, sha256, shards: [{ sha256, bytes }] }] }`, each shard at `/packs/<id>/<sha256>`; also any object with `sha256` + `bytes` + a location (`url|href|path|file|name`) that resolves under `/packs/`.

## Headers in production

| class | Cache-Control | Content-Type | CORS |
| --- | --- | --- | --- |
| every response (incl. 404s, Worker responses) | | | `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, `Cross-Origin-Resource-Policy: same-origin`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()` |
| HTML, recipes, `llms.txt`, `agents.md`, `licenses.json`, vendored runtimes, engine JS | `no-cache` (revalidated by ETag) | from extension | |
| `/assets/*` (Vite, hashed names) | `public, max-age=31536000, immutable` | | |
| `/packs/*` (Worker) | `public, max-age=31536000, immutable` when the file name carries its sha256 prefix (all current packs: files are named by their sha256) or the URL has a matching `?sha256=`; else `no-cache` | `application/octet-stream` (`.json` -> JSON, `.wasm` -> wasm) | same-origin |
| `.wasm` / `.mjs`,`.js` / `.json` / `.onnx`,`.bin`,`.data`,`.safetensors` / `.txt` / `.md` | | `application/wasm` / `text/javascript` / `application/json` / `application/octet-stream` / `text/plain` / `text/markdown` | |
| `/recipes/*`, `/licenses/*`, `/licenses.json`, `/llms.txt`, `/agents.md`, `/deploy.json` | | | `Access-Control-Allow-Origin: *`, `Cross-Origin-Resource-Policy: cross-origin` (agents can read them from anywhere) |

`/packs/*` (Worker, `worker/index.js`): `Accept-Ranges: bytes`; single ranges `bytes=a-b`, `a-`, `-n` -> 206 with `Content-Range`; unsatisfiable -> 416; multi-range -> 200 whole file; `If-Range` honoured; HEAD -> `Content-Length` of the file (or range); `X-Content-SHA256`; `?sha256=` that differs from the deployed file -> 409; unknown pack path -> 404. Verified live by `deploy/smoke.mjs` on every shard.

### Hugging Face blocks Referers from workers.dev (important)

Hugging Face's CDN answers **404 without CORS headers** to any request whose `Referer` is on `*.workers.dev` (tested 2026-12-04 with curl: `Referer: https://tts-engine.d2m.workers.dev/` or `https://foo.bar.workers.dev/` -> 404 from CloudFront; `https://example.pages.dev/`, `https://example.com/`, or no Referer -> the normal 307). With the browser default (`strict-origin-when-cross-origin`) every model download from the live site failed with a CORS error, while localhost worked. The site therefore sends `Referrer-Policy: same-origin` on every response (documents and worker scripts), so cross-origin requests carry no Referer. Fetches to Hugging Face must not send a Referer: `referrerPolicy: 'no-referrer'` (what `public/host/` uses) is fine; an explicit `referrer` or a looser `referrerPolicy` is not. A custom domain would also avoid it (not allowed here).

### Cross-origin isolation and Hugging Face

COEP is `require-corp` (`deploy/config.json` `coep`; matches P3-A's `docs/isolation-notes.md`, and `build.mjs` fails if they ever disagree). Model files are fetched with `fetch()` in CORS mode, and Hugging Face answers with `Access-Control-Allow-Origin: <origin>` and exposes `Content-Range`, `ETag`, `X-Linked-Size`, `X-Repo-Commit`, so `require-corp` does not block them (it only blocks no-cors subresources without CORP). Verified on the live page: `crossOriginIsolated === true`, `SharedArrayBuffer` available, a whole-file fetch (200) and a byte-range fetch of an xet-backed ONNX file (206, redirected to `us.aws.cdn.hf.co`) both succeed. `credentialless` is not needed and Safari does not support it.

## Cloudflare platform facts that matter

- **Static asset limits (Free):** 25 MiB per file, 20,000 files per Worker version (100,000 on Paid; needs wrangler >= 4.34). No total-size limit is listed. https://developers.cloudflare.com/workers/platform/limits/#static-assets
- **Requests:** requests served from static assets are free and unlimited; requests that run the Worker count toward the Free plan's **100,000 requests/day** (reset 00:00 UTC). Paths in `run_worker_first` always run the Worker and get **429** once the daily limit is hit (they do not fall back to assets). https://developers.cloudflare.com/workers/static-assets/billing-and-limitations/ , https://developers.cloudflare.com/workers/platform/limits/#daily-requests
- **Ranges:** the asset layer answers a `Range` request with 200 and the whole file, no `Content-Range`/`Accept-Ranges`; byte ranges need the Worker (`run_worker_first` + `env.ASSETS.fetch()` + a 206 built in code). Same page as above. The asset binding's response has no `Content-Length`, so the Worker takes sizes from the build manifest.
- **`_headers`:** up to 100 rules, 2,000 characters per line; `! Header` detaches a value set by a broader rule (the specific rule must come after the broad one); not applied to responses generated by Worker code. https://developers.cloudflare.com/workers/static-assets/headers/
- **Caching:** assets are cached across Cloudflare's network with tiered cache; default `Cache-Control: public, max-age=0, must-revalidate` plus ETag. Each version has its own asset manifest; a page from an older version can ask for a file the new version lacks (version skew). https://developers.cloudflare.com/workers/static-assets/ , https://developers.cloudflare.com/workers/versions-and-deployments/version-skew/
- **Worker-first routing:** https://developers.cloudflare.com/workers/static-assets/binding/#run_worker_first ; subrequests: 50 per invocation on Free (the Worker makes one `ASSETS.fetch` per pack request). https://developers.cloudflare.com/workers/platform/limits/#subrequests

**Do the packs fit?** Yes. Current deploy: 100 files, 356 MiB total; 19 pack files, 326.6 MiB, largest 24.0 MiB (limits: 25 MiB/file, 20,000 files). Pack shards are capped at 24 MiB by `tools/pack.mjs`, so any number of models fits until ~20,000 files.

**Request budget:** only `/packs/*` runs the Worker. One Indus Pocket install is 10 pack requests (gpu tier) or 9 (wasm tier), so 100,000/day is about 10,000 installs/day; past that, pack downloads get 429 until 00:00 UTC while the rest of the site keeps working. If that ever matters: serve non-range pack requests as plain assets (drop `run_worker_first`; loses 206 and immutable caching) or move to Workers Paid.

**R2:** not needed. The account already has R2 enabled (`bunx wrangler r2 bucket list`, read-only, shows one unrelated bucket); nothing was created.

**Version skew:** pack ids carry a content hash; a redeploy with new packs removes the old ids, so a page opened before the deploy and installing during it can get 404 on an old pack file. A reload fixes it. If this becomes a problem, have `build.mjs` keep the previous deploy's packs for one version.

## WebMCP origin trial (owner action; needs Google sign-in)

The build injects `<meta http-equiv="origin-trial" content="TOKEN">` into every HTML file when a token is set; the smoke test then checks the tag. Steps for the owner:

1. Open the WebMCP trial registration page: https://developer.chrome.com/origintrials/#/register_trial/4163014905550602241 (linked as "Origin trial" from https://developer.chrome.com/docs/ai/webmcp-updates ; all trials: https://developer.chrome.com/origintrials/#/trials/active). Sign in with your Google account.
2. Web origin: `https://tts-engine.d2m.workers.dev`. Leave "match all subdomains" and "third-party matching" off. Expected usage: the default. Accept the terms, submit.
3. Copy the token. Put it in `deploy/config.json` -> `"webmcpOriginTrialToken": "<token>"` (or run `WEBMCP_OT_TOKEN=<token> deploy/deploy.sh`). The token is public by design (it ships in the page); it only works on that origin.
4. Run `deploy/deploy.sh`. Check: in stable Chrome, DevTools -> Application -> Frames -> top -> Origin Trials lists WebMCP as Valid, and `'modelContext' in document` is `true`.
5. Tokens expire; Chrome emails a renewal link. Renew, replace the token, redeploy.

(Helium, used by the tests, had no `document.modelContext` on the live page; P3-B's e2e drives WebMCP through its own path.)

## Cloudflare account footprint

Only the Worker `tts-engine` (workers.dev route `tts-engine.d2m.workers.dev`, preview URLs off, static assets binding `ASSETS`) exists under this name. No custom domain, DNS, R2 bucket, KV, D1 or other resource was created; no other Worker, Pages project or account setting was touched. Other Workers in the account (listed read-only, not touched): htmlartifact-ops, javelin-node, offdex-control-plane, phone-use, tokscale-sync-api.
