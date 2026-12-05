# UI SDK (Vercel): what was confirmed, and how tts-engine uses it

Checked 2026-12-05 against the primary sources below. "Confirmed" means read in the source or run in this repo.

## Sources read

- Repository: https://github.com/vercel-labs/ui (README, `apps/docs/content/docs/**`, `packages/core/src/page/agent/agent.ts`, `size-budget.json`), cloned at commit `ca6308f` (2026-12-04). Every commit in the shallow clone is authored by shadcn.
- npm: `@ui-sdk/core`, `@ui-sdk/react`, `@ui-sdk/vue`, `@ui-sdk/svelte`, `@ui-sdk/solid`, `@ui-sdk/angular` at `0.1.0-beta.24` (2026-12-03); `@ui-sdk/web` at `0.1.0-beta.23` (2026-11-30). First beta `0.1.0-beta.1` on 2026-11-12. Licence Apache-2.0, maintainer `shadcn`, published from GitHub Actions with provenance.
- Docs site: https://ui-sdk.dev/docs (and https://ui-sdk.dev/llms.txt); the same Markdown ships in each package under `docs/` (`node_modules/@ui-sdk/react/docs/llms.txt`, `agents.md`, `core.md`, `components/*.md`).
- Agent skill: `npx skills@latest add vercel-labs/ui --skill ui-sdk`; the same skill ships in `node_modules/@ui-sdk/core/skills/ui-sdk/SKILL.md` with `references/` (agent-ready, build-interface, styles, testing…). Read from the installed package; not installed into the repo because the package copy is version-matched.
- Launch posts, read through X's public embed endpoint without signing in: @shadcn https://x.com/shadcn/status/2120951116682682646 (2026-11-12, quoting @vercel's "Introducing the UI SDK" video post 2120950020249895314) and @cramforce https://x.com/cramforce/status/2120954507580543127 ("Vercel presents a @shadcn and @shuding production … The first UI library designed for agentic composition of its primitives and with agentic use as first-class feature"). Only the first 280 characters of each post were readable; the rest of the long posts needs an account.

## What it is

A headless library of interface behaviours (focus, keyboard navigation, selection, dismissal, popups, drag and drop, and their ARIA) written once in a framework-free TypeScript core, `@ui-sdk/core`, and rendered through adapters for React, Vue, Svelte, Solid, Web Components and Angular. Components (Select, Dialog, Field, Input, Button, Progress, …, about 55) are composed from these behaviours; you build missing ones with `definePrimitive` and render them with `createParts`. Components are unstyled; `@ui-sdk/core/web.css` is the optional default look, themed through `--ui-*` tokens and following the system light/dark scheme. "Agents build it and agents use it" is the stated design goal.

## The agent bridge

- `createAgent(options?)` from `@ui-sdk/<framework>/agent`. Create it before rendering; it registers every UI SDK component as it mounts.
- `snapshot()`: the components on the page with `ref`, `component`, `label` (the accessible name), state (`value`, `checked`, `open`, …) and the `actions` they accept now. Plain DOM elements are invisible to it.
- `act({ steps: [{ ref, action, args }] })`: runs steps in order through each component's API (`setValue`, `setChecked`, `press`, `expect`, …). `ref` is a snapshot ref or a label (whole-word, case-insensitive match; ambiguous labels are an error). Returns `{ ok, steps, values, error? }`. Changes reach the app's `on<Key>Change` callbacks with `details.source === "agent"`, which can `cancel()`.
- `query({ text, within, kind, closed, from })`: find components and list items without a full snapshot.
- Permissions: `allow(step, { signal })` on `createAgent` (true / false / Promise); `data-agent-confirm="<sentence>"` marks controls that need a person; `data-agent-hidden` and `data-agent-secret` hide regions and values.
- Undo: `createHistory(agent)` records value changes, `history.undoSource("agent")` reverts what the agent did; `stageChanges` applies a set of values reversibly (experimental).
- Custom primitives join the bridge with an `agent: { actions, closed, items, reveals, shown, secret }` key.
- `agentTools`: the three tools (`snapshot`, `act`, `query`) as names, descriptions and JSON Schemas. On a server you pass them to the AI SDK's `streamText` as tools without `execute`, so the browser runs them (`run-on-your-server` docs page).
- In the browser: `registerTools(agent, { allow })` registers the same three tools with `document.modelContext.registerTool` (WebMCP), with annotations `readOnlyHint` (snapshot), `consequentialHint` (act) and `untrustedContentHint` (all). It does nothing when `document.modelContext` is absent, and it does not look at the older `navigator.modelContext`. `allow` is required because the browser's agent is not yours.

## How tts-engine uses it

- Adapter: **React** (`@ui-sdk/react` 0.1.0-beta.24 with React 19.3). Reason: it is the adapter every doc page and the Vite guide lead with, and it is current; `@ui-sdk/web` is one release behind. Web Components would drop React's ~60 KB gzip, but the page's weight is dominated by UI SDK itself (Select's popup and positioning code, the 50 KB-raw agent bridge), and the agent paths never load the UI at all (see below), so the gain would only reach the 1% human case.
- Styling: `@ui-sdk/core/layer.css` + `@ui-sdk/core/web.css` with a few layout rules, as the installation page prescribes. No Tailwind, no shadcn/ui components (shadcn/ui is a layer above; UI SDK's docs don't require it).
- `src/ui/agent.ts`: `createAgent()` exposed as `window.uiAgent`, and `registerTools(agent, { allow: (step) => !step.confirm })`, so a browser agent can do everything except "Delete <model>" (marked `data-agent-confirm`).
- `src/ui/readout.ts`: a custom primitive (`definePrimitive` + `createParts`) whose controlled `value` shows in the snapshot. "Repo details", "Speech result" and "Resources" use it, so an agent reads lookup, speech and memory results semantically instead of scraping text.
- Labels (`src/ui/labels.ts`) are chosen so no label's words are contained in another's, because a ref matches every label holding its words.
- Measured (`bun bench/agent-e2e/heap.mjs`, real host, headless Helium 158, after GC): the UI chunk is 468 KB raw / 155 KB gzip JS (React DOM about 200 KB raw of it, UI SDK about 260 KB) plus 92 KB / 12 KB CSS; the boot chunk every mode loads is 22 KB / 8 KB. Idle JS heap: 4.1 MB with the UI, 1.7 MB for `/?ui=0`, 1.9 MB for URL mode.

## Not confirmed

- Shu Ding's role: named in @cramforce's post and in replies, but no post of his own about UI SDK was readable without an account, and he has no commits in the public history (the repo appears squashed to shadcn's commits).
- The full text of the two launch posts beyond the first 280 characters, and the launch video.
- That `size-budget.json` numbers are gzip bytes (the size script imports `gzipSync`, but I didn't trace which number it records).
- Behaviour of `registerTools` in a browser with the stable (non-flag) WebMCP; tested only with Helium 158 and `--enable-features=WebMCP`.
