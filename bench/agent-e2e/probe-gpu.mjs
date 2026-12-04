// Which flags really turn WebGPU off in headless Helium? Usage: bun bench/agent-e2e/probe-gpu.mjs
import { launch } from './lib.mjs';
const server = Bun.serve({ port: 0, hostname: '127.0.0.1', fetch: () => new Response('<!doctype html><title>g</title>', { headers: { 'content-type': 'text/html' } }) });
const url = 'http://127.0.0.1:' + server.port + '/';
for (const [name, gpu, args] of [['on', true, []], ['off (lib default)', false, []], ['disable-features=WebGPU', true, ['--disable-features=WebGPU']]]) {
  const b = await launch({ gpu, args });
  const page = await b.context.newPage();
  await page.goto(url);
  const r = await page.evaluate(async () => { const g = navigator.gpu; const a = g ? await g.requestAdapter().catch((e) => String(e)) : null; return { gpu: !!g, adapter: a && typeof a === 'object' ? { vendor: a.info.vendor, arch: a.info.architecture, fallback: a.info.isFallbackAdapter } : a }; });
  console.log(name, JSON.stringify(r));
  await b.close();
}
server.stop(true);
