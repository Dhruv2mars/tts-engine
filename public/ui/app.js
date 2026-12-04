// @ts-check
// Minimal human UI. Plain DOM; depends only on the TtsHost contract and the small bridge main.js passes in,
// so it can be replaced by a UI SDK without touching the agent layer. Element ids are a stable contract
// for click-driving agents: #model #voice #text #format #speak #status #result #download.

/** @typedef {import('../../src/contract').TtsHost} TtsHost */
/** @typedef {import('../../src/contract').ModelInfo} ModelInfo */
/** @typedef {import('../../src/contract').SpeakResult} SpeakResult */
/**
 * @typedef {object} Bridge
 * @property {() => Promise<TtsHost>} getHost
 * @property {(fn: (a: { result: SpeakResult, filename: string }) => void) => () => void} onAudio  agent-made audio shows here too
 * @property {(r: SpeakResult, format: string) => string} filenameFor
 * @property {Promise<string | null>} webmcp
 * @property {boolean} mock
 */

const $ = (/** @type {string} */ id) => /** @type {HTMLElement} */ (document.getElementById(id));
const mb = (/** @type {number | null | undefined} */ n) => n == null ? 'n/a' : n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : (n / 1e6).toFixed(1) + ' MB';
/** @param {string} tag @param {Record<string, string>} [attrs] @param {(Node | string)[]} [kids] */
function h(tag, attrs = {}, kids = []) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...kids);
  return el;
}

/** @param {Bridge} bridge */
export async function mountUi(bridge) {
  const status = /** @type {HTMLOutputElement} */ ($('status'));
  const modelSel = /** @type {HTMLSelectElement} */ ($('model'));
  const voiceSel = /** @type {HTMLSelectElement} */ ($('voice'));
  const formatSel = /** @type {HTMLSelectElement} */ ($('format'));
  const text = /** @type {HTMLTextAreaElement} */ ($('text'));
  const speakBtn = /** @type {HTMLButtonElement} */ ($('speak'));
  const progress = /** @type {HTMLProgressElement} */ ($('progress'));
  const result = $('result'), player = /** @type {HTMLAudioElement} */ ($('player')), download = /** @type {HTMLAnchorElement} */ ($('download'));

  /** @param {string} state @param {string} msg @param {string} [detail] */
  const setStatus = (state, msg, detail) => {
    status.dataset.state = state; status.textContent = msg;
    if (detail) status.dataset.detail = detail; else delete status.dataset.detail;
    speakBtn.disabled = ['booting', 'installing', 'loading', 'generating'].includes(state);
  };

  bridge.webmcp.then((api) => { $('webmcp-state').textContent = api ? 'tools registered (' + api + '.modelContext)' : 'not available in this browser; use window.ttsEngineTools or URL mode'; });

  let host;
  try { host = await bridge.getHost(); }
  catch (e) { setStatus('error', 'Engine failed to start', String(/** @type {Error} */ (e)?.message ?? e)); return; }

  /** @type {ModelInfo[]} */
  let models = [];
  let objectUrl = '';

  const renderVoices = () => {
    const m = models.find((x) => x.id === modelSel.value);
    const prev = voiceSel.value;
    voiceSel.replaceChildren(...(m?.voices ?? []).map((v) => h('option', { value: v.id }, [v.name + ' (' + v.languages.join(', ') + ')'])));
    if (m?.voices.some((v) => v.id === prev)) voiceSel.value = prev;
  };

  const renderModels = async () => {
    models = await host.listModels();
    const cur = modelSel.value;
    modelSel.replaceChildren(...models.map((m) => h('option', { value: m.id }, [m.name])));
    if (models.some((m) => m.id === cur)) modelSel.value = cur;
    renderVoices();
    $('models').replaceChildren(...models.map((m) => {
      const state = m.loaded ? 'loaded' : m.installed ? 'installed' : 'not installed';
      const btn = h('button', { type: 'button', 'data-model': m.id, 'data-action': m.installed ? 'uninstall' : 'install' }, [m.installed ? 'Uninstall' : 'Install']);
      if (!m.activeTier) btn.setAttribute('disabled', '');
      return h('li', { 'data-model': m.id, 'data-installed': String(m.installed), 'data-loaded': String(m.loaded) }, [
        h('div', { class: 'name' }, [h('strong', {}, [m.name]), ' ', h('code', {}, [m.id])]),
        h('div', { class: 'desc' }, [m.description]),
        h('div', { class: 'meta' }, [
          mb(m.downloadBytes) + ' · ' + m.languages.join(', ') + ' · ' + m.voices.length + ' voice' + (m.voices.length === 1 ? '' : 's') +
          ' · tier ' + (m.activeTier ?? 'unsupported here') + ' · ' + state + ' · ' + m.license.name,
        ]),
        btn,
      ]);
    }));
    $('licenses').replaceChildren(...models.map((m) => h('li', {}, [
      h('strong', {}, [m.name]), ': ', h('a', { href: m.license.url, rel: 'noopener', target: '_blank' }, [m.license.name]), '. ', m.license.attribution,
    ])));
  };

  const renderResources = async () => {
    const r = await host.resources();
    const rows = [
      ['Tier support', (r.backend.webgpu ? 'WebGPU' + (r.backend.adapter ? ' (' + r.backend.adapter + ')' : '') : 'no WebGPU') + ' · ' + r.backend.threads + ' threads' + (r.backend.crossOriginIsolated ? '' : ' · not isolated')],
      ['GPU memory', mb(r.memory.gpuBytes)],
      ['WASM heap', mb(r.memory.wasmHeapBytes)],
      ['JS heap', mb(r.memory.jsHeapBytes)],
      ['Storage', mb(r.storage.usedBytes) + ' of ' + mb(r.storage.quotaBytes)],
      ['Loaded', r.loaded.length ? r.loaded.map((l) => l.model + ' (' + l.tier + ', idle ' + Math.round(l.idleMs / 1000) + ' s)').join(', ') : 'none'],
      ['Busy', r.busy ? 'yes' : 'no'],
    ];
    $('resources').replaceChildren(...rows.flatMap(([k, v]) => [h('dt', {}, [k]), h('dd', {}, [v])]));
  };

  /** @param {{ result: SpeakResult, filename: string }} a */
  const showAudio = ({ result: r, filename }) => {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(r.blob);
    const playable = !r.mimeType.startsWith('audio/L16');
    player.hidden = !playable;
    if (playable) player.src = objectUrl; else player.removeAttribute('src');
    download.href = objectUrl; download.download = filename; download.hidden = false;
    download.textContent = 'Download ' + filename;
    Object.assign(result.dataset, { state: 'ok', sha256: r.sha256, bytes: String(r.bytes), durationMs: String(Math.round(r.durationMs)), filename, format: filename.split('.').pop() ?? '' });
    $('result-meta').textContent = (r.durationMs / 1000).toFixed(2) + ' s · ' + mb(r.bytes) + ' · ' + r.sampleRate + ' Hz · tier ' + r.tier +
      ' · generated in ' + Math.round(r.timings.totalMs) + ' ms (first audio ' + Math.round(r.timings.firstAudioMs) + ' ms) · sha256 ' + r.sha256.slice(0, 12) + '…';
    setStatus('done', 'Done');
    renderModels().catch(() => {});
  };
  bridge.onAudio(showAudio);

  host.on((e) => {
    if (e.type === 'install-progress') {
      progress.hidden = e.progress.phase === 'done';
      progress.max = e.progress.totalBytes || 1; progress.value = e.progress.loadedBytes;
      if (e.progress.phase !== 'done') setStatus('installing', 'Downloading ' + e.progress.modelId + ': ' + mb(e.progress.loadedBytes) + ' of ' + mb(e.progress.totalBytes));
    } else if (e.state === 'loading') setStatus('loading', 'Loading ' + e.model + '…');
    else if (e.state === 'speaking') setStatus('generating', 'Generating…');
    else if (e.state === 'error') setStatus('error', 'Error in ' + e.model, e.detail);
    else if (['installed', 'unloaded'].includes(e.state)) renderModels().catch(() => {});
  });

  modelSel.addEventListener('change', renderVoices);
  $('speak-form').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    if (speakBtn.disabled) return;
    const format = /** @type {'wav' | 'opus' | 'pcm'} */ (formatSel.value);
    result.dataset.state = 'pending';
    setStatus('generating', 'Generating…');
    try {
      const r = await host.speak({ model: modelSel.value, voice: voiceSel.value || undefined, text: text.value, format });
      showAudio({ result: r, filename: bridge.filenameFor(r, format) });
    } catch (e) {
      result.dataset.state = 'error';
      setStatus('error', 'Failed: ' + (/** @type {Error} */ (e)?.message ?? e), String(/** @type {Error} */ (e)?.message ?? e));
    }
  });
  text.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); /** @type {HTMLFormElement} */ ($('speak-form')).requestSubmit(); }
  });
  $('models').addEventListener('click', async (ev) => {
    const btn = /** @type {HTMLElement} */ (ev.target).closest('button[data-model]');
    if (!(btn instanceof HTMLButtonElement)) return;
    const id = btn.dataset.model ?? '';
    btn.disabled = true;
    try {
      if (btn.dataset.action === 'install') { await host.install(id); setStatus('ready', 'Installed ' + id); }
      else { await host.unload(id); await host.uninstall(id); setStatus('ready', 'Removed ' + id); }
    } catch (e) { setStatus('error', 'Failed: ' + (/** @type {Error} */ (e)?.message ?? e)); }
    progress.hidden = true;
    await renderModels();
  });

  await renderModels();
  setStatus('ready', bridge.mock ? 'Ready (mock engine)' : 'Ready');
  const tick = () => { if (document.visibilityState === 'visible') renderResources().catch(() => {}); };
  tick();
  setInterval(tick, 2000);
}
