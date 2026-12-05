import { existsSync, readFileSync, statSync, createReadStream } from 'node:fs';
import { join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { renderDocs } from './src/agent/docs';
import { withCliDocs } from './cli/docs.mjs';

const root = fileURLToPath(new URL('.', import.meta.url));

// Cross-origin isolation, so the engine gets SharedArrayBuffer and WASM threads, with the same COEP value the deploy uses:
// the first "Cross-Origin-Embedder-Policy: <value>" in docs/isolation-notes.md (P3-A's decision), or COEP=..., else
// require-corp. NOISO=1 drops isolation to test the fallback.
const notes = join(root, 'docs/isolation-notes.md');
const coep = process.env.COEP
  ?? (existsSync(notes) ? /Cross-Origin-Embedder-Policy:\s*(require-corp|credentialless)/i.exec(readFileSync(notes, 'utf8'))?.[1] : undefined)
  ?? 'require-corp';
const isolation: Record<string, string> = process.env.NOISO ? {} : {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': coep,
  'Cross-Origin-Resource-Policy': 'same-origin',
};

// /llms.txt and /agents.md are generated from the tool definitions, so they cannot drift from the schemas. The shell/MCP
// bridge section (cli/docs.mjs) goes in front of "How to call it", with the deploy URL in its commands. The build emits
// them into dist/; the dev server renders them per request. They are never written into the source tree.
const siteUrl: string = JSON.parse(readFileSync(join(root, 'deploy/config.json'), 'utf8')).url;
export const siteDocs = (kind: 'llms' | 'agents') => withCliDocs(renderDocs(kind), siteUrl);
const DOCS = { 'llms.txt': 'llms', 'agents.md': 'agents' } as const;
function agentDocs(): Plugin {
  return {
    name: 'agent-docs',
    generateBundle() {
      for (const [fileName, kind] of Object.entries(DOCS)) this.emitFile({ type: 'asset', fileName, source: siteDocs(kind) });
    },
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const kind = DOCS[(req.url ?? '').split('?')[0].slice(1) as keyof typeof DOCS];
        if (!kind) return next();
        res.setHeader('Content-Type', kind === 'llms' ? 'text/plain; charset=utf-8' : 'text/markdown; charset=utf-8');
        res.end(siteDocs(kind));
      });
    },
  };
}

// Local only (dev and preview): serve /packs/* from artifacts/packs/. Production serves them from the Worker.
function packs(): Plugin {
  const dir = join(root, 'artifacts/packs');
  const mount = (server: { middlewares: { use: Function } }) => {
      server.middlewares.use('/packs', (req: any, res: any, next: () => void) => {
        const path = normalize(join(dir, decodeURIComponent((req.url ?? '/').split('?')[0])));
        if (!path.startsWith(dir) || !existsSync(path) || !statSync(path).isFile()) return next();
        res.setHeader('Content-Length', statSync(path).size);
        res.setHeader('Content-Type', path.endsWith('.json') ? 'application/json' : 'application/octet-stream');
        res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
        createReadStream(path).pipe(res);
      });
  };
  return { name: 'packs', configureServer: mount, configurePreviewServer: mount };
}

export default defineConfig({
  plugins: [react(), agentDocs(), packs()],
  server: { headers: isolation },
  preview: { headers: isolation },
  build: {
    outDir: 'dist',
    target: 'es2022',
    modulePreload: { polyfill: false },
    reportCompressedSize: true,
  },
});
