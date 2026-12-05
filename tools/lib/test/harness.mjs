#!/usr/bin/env bun
// A selftest-shaped harness for owned.test.mjs (the shape tools/selftest.mjs follows): lock the persistent profile before
// --fresh may delete it, start the server, launch Helium on the profile, print "ready", hold, check the page, close.
//   bun tools/lib/test/harness.mjs --profile=DIR --port=N [--fresh] [--hold=ms]
import { rm } from 'node:fs/promises';
import { startServer, launch } from '../browser.mjs';
import { lockProfile } from '../owned.mjs';

const args = Object.fromEntries(process.argv.slice(2).map((a) => { const [k, ...v] = a.replace(/^--/, '').split('='); return [k, v.length ? v.join('=') : true]; }));
const profile = String(args.profile);
const release = lockProfile(profile);
if (args.fresh) await rm(profile, { recursive: true, force: true });
const srv = await startServer(Number(args.port));
const { context, close } = await launch({ webgpu: false, profile });
const page = context.pages()[0] ?? await context.newPage();
await page.goto(srv.base + '/');
console.log('ready');
await new Promise((r) => setTimeout(r, Number(args.hold ?? 0)));
console.log('alive ' + await page.evaluate(() => 1 + 1));
await close();
await srv.stop();
release();
