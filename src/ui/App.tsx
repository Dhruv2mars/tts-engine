import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Button } from '@ui-sdk/react/button';
import { Field, FieldDescription, FieldLabel } from '@ui-sdk/react/field';
import { Input } from '@ui-sdk/react/input';
import { Progress, ProgressIndicator, ProgressLabel, ProgressTrack, ProgressValue } from '@ui-sdk/react/progress';
import { Select, SelectContent, SelectItem, SelectLabel, SelectTrigger, SelectValue } from '@ui-sdk/react/select';
import { Textarea } from '@ui-sdk/react/textarea';
import type { InstallProgress, ModelInfo, Resources, TtsHost } from '../contract';
import { callTool, normalizeRef, publicModel, triggerDownload, type ToolResult } from '../agent/tools';
import { duration, errText, languages, mb, secs, speedText, tierName, timingText, type Timings } from './format';
import { accept, gateFor, licName, splitRestrictions, useLicenceFile, type LicenseFile } from './licences';
import { L } from './labels';
import { Readout } from './readout';

type Props = { getHost: () => Promise<TtsHost>; webmcp: Promise<string | null> };
type Status = 'idle' | 'running' | 'done' | 'error';
type PublicModel = ReturnType<typeof publicModel>;
type Details = { status: Status; model?: PublicModel; error?: unknown };
type SpeechResult = { status: Status } & Partial<Omit<ToolResult, 'ok'>>;
type Where = 'add' | 'speak';
type Busy = { where: Where; model: string; ctrl: AbortController };
type Gate = { where: Where; model: PublicModel; restrictions: string | null; url: string; go: () => void };
type Download = InstallProgress & { name: string; t0: number; b0: number; at: number };

const FORMATS = [{ value: 'wav', label: 'WAV (best quality)' }, { value: 'opus', label: 'Opus (small file)' }, { value: 'pcm', label: 'PCM (raw samples)' }];
const CANCELLED = 'tts-engine:download-cancelled';

function useHostState(getHost: Props['getHost']) {
  const [host, setHost] = useState<TtsHost | null>(null);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [resources, setResources] = useState<Resources | null>(null);
  const [download, setDownload] = useState<Download | null>(null);
  const [states, setStates] = useState<Record<string, string>>({});
  const downloaded = useRef(new Set<string>());
  const first = useRef(true);
  const seq = useRef(0); // refreshes overlap (resources() can take seconds): only the latest one may publish
  const waiting = useRef<{ n: number; resolve: () => void }[]>([]);
  const refresh = useCallback(async (h: TtsHost) => {
    // The model list and the resources readout are published together, so what the page shows (and what an agent reads
    // through the bridge) is one consistent snapshot. resources() can take seconds, so on first load the list shows early.
    const lm = h.listModels();
    if (first.current) { first.current = false; lm.then((m) => setModels((x) => x ?? m), () => {}); }
    const n = ++seq.current;
    // Resolves once this refresh or a newer one has published, so a caller that awaits it sees current data.
    const landed = new Promise<void>((resolve) => waiting.current.push({ n, resolve }));
    // agentMemory off: the page shows no agentBytes, and measuring it can take 8 s, long enough for an idle release to
    // overtake the snapshot (the Unload control would come and go late).
    const [m, r] = await Promise.allSettled([lm, h.resources({ agentMemory: false })]);
    if (n !== seq.current) return landed;
    if (m.status === 'fulfilled') { setModels(m.value); setModelsError(null); } else setModelsError(String(m.reason?.message ?? m.reason));
    if (r.status === 'fulfilled') setResources(r.value);
    const due = waiting.current.filter((w) => w.n <= n);
    waiting.current = waiting.current.filter((w) => w.n > n);
    due.forEach((w) => w.resolve());
    return landed;
  }, []);
  useEffect(() => {
    let off = () => {};
    getHost().then((h) => {
      setHost(h);
      refresh(h).catch(() => {});
      let pending = 0;
      const last = new Map<string, string>();
      const names = new Map<string, string>();
      // Refresh on host events only (install, load, release, unload): no timer, so an idle page does no work. Progress
      // events update the download panel; a 'speaking' state only changes the status line.
      off = h.on((e) => {
        if (e.type === 'install-progress') {
          const p = e.progress;
          if (p.phase === 'done') setDownload(null);
          else {
            if (p.phase === 'download' && p.loadedBytes < p.totalBytes) downloaded.current.add(p.modelId);
            const now = performance.now();
            setDownload((d) => d && d.modelId === p.modelId ? { ...d, ...p, at: now }
              : { ...p, name: names.get(p.modelId) ?? p.modelId, t0: now, b0: p.loadedBytes, at: now });
            if (!names.has(p.modelId)) h.resolve(p.modelId).then((m) => { names.set(p.modelId, m.name); setDownload((d) => (d && d.modelId === p.modelId ? { ...d, name: m.name } : d)); }, () => {});
            return;
          }
        }
        if (e.type === 'state') {
          setStates((s) => (s[e.model] === e.state ? s : { ...s, [e.model]: e.state }));
          if (e.state === 'error' || e.state === 'installed') setDownload((d) => (d?.modelId === e.model ? null : d));
          const was = last.get(e.model); last.set(e.model, e.state);
          if (e.state === 'speaking' || (e.state === 'ready' && was === 'speaking')) return; // nothing shown changes
        }
        clearTimeout(pending);
        pending = window.setTimeout(() => refresh(h).catch(() => {}), 150);
      });
    }, (e) => setEngineError(String(e?.message ?? e)));
    return () => { off(); };
  }, [getHost, refresh]);
  return { host, engineError, models, modelsError, resources, download, states, downloaded, refresh };
}

function useOnline() {
  const [online, set] = useState(() => navigator.onLine);
  useEffect(() => {
    const on = () => set(navigator.onLine);
    addEventListener('online', on); addEventListener('offline', on);
    return () => { removeEventListener('online', on); removeEventListener('offline', on); };
  }, []);
  return online;
}

function Section({ id, title, intro, children }: { id: string; title: string; intro?: ReactNode; children: ReactNode }) {
  return (
    <section className="card" aria-labelledby={id + '-h'} id={id}>
      <h2 id={id + '-h'}>{title}</h2>
      {intro ? <p className="muted intro">{intro}</p> : null}
      {children}
    </section>
  );
}

const Ext = ({ href, children }: { href: string; children: ReactNode }) => <a href={href} target="_blank" rel="noreferrer">{children}<span className="sr-only"> (opens in a new tab)</span></a>;
const LicenceLink = ({ l }: { l: { name: string; url: string } }) => (l.url ? <Ext href={l.url}>{l.name}</Ext> : <>{l.name}</>);

function ErrorText({ error }: { error: unknown }) {
  const { message, hint } = errText(error);
  return <div role="alert"><p className="error">{message}</p>{hint ? <p className="muted">{hint}</p> : null}</div>;
}

function DownloadPanel({ d, onCancel }: { d: Download; onCancel: () => void }) {
  const pct = d.totalBytes ? (100 * d.loadedBytes) / d.totalBytes : 0;
  const elapsed = (d.at - d.t0) / 1000, rate = elapsed > 1 ? (d.loadedBytes - d.b0) / elapsed : 0;
  const left = rate > 0 ? (d.totalBytes - d.loadedBytes) / rate : 0;
  const text = d.phase === 'verify' ? 'Checking the downloaded files…'
    : mb(d.loadedBytes) + ' of ' + mb(d.totalBytes) + (rate > 0 ? ' · ' + mb(rate) + '/s · about ' + duration(left) + ' left' : '');
  return (
    <div className="panel">
      <Progress value={Math.round(pct * 10) / 10} className="progress" aria-valuetext={Math.round(pct) + '%, ' + mb(d.loadedBytes) + ' of ' + mb(d.totalBytes)}>
        <ProgressLabel>{L.download}: {d.name}</ProgressLabel>
        <ProgressValue />
        <ProgressTrack><ProgressIndicator /></ProgressTrack>
      </Progress>
      <p className="muted small">{text}. Downloaded once from Hugging Face, then kept in this browser.</p>
      <Button onClick={onCancel}>{L.cancel}</Button>
    </div>
  );
}

function LicenceGate({ gate, onAccept, onDecline }: { gate: Gate; onAccept: () => void; onDecline: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { ref.current?.focus(); }, []);
  const r = gate.restrictions ? splitRestrictions(gate.restrictions) : null;
  const lic = gate.model.license;
  return (
    <div className="panel gate" role="group" aria-labelledby="gate-h" tabIndex={-1} ref={ref}>
      <h3 id="gate-h">Accept the licence of {gate.model.name} first</h3>
      <p>{gate.model.name} is licensed under {gate.url ? <Ext href={gate.url}>{lic.name}</Ext> : lic.name}, which limits how you may use the model and the speech it makes.
        {' '}It downloads {mb(gate.model.downloadBytes)} only after you accept.</p>
      {r?.items.length ? (
        <>
          <p>{r.intro.replace(/^OpenRAIL-M Attachment A:\s*/i, 'In short, ').replace(/\s*$/, ':')}</p>
          <ul className="small">{r.items.map((x) => <li key={x}>{x}</li>)}</ul>
        </>
      ) : <p>{r?.intro ?? 'Read the licence for its use restrictions before you continue.'}</p>}
      <p className="muted small">{gate.url ? <><Ext href={gate.url}>Read the full licence</Ext>. </> : null}This browser remembers your answer.</p>
      <div className="row wrap">
        <Button onClick={onAccept}>{L.acceptLicence}</Button>
        <Button onClick={onDecline}>{L.declineLicence}</Button>
      </div>
    </div>
  );
}

export function App({ getHost, webmcp }: Props) {
  const { host, engineError, models, modelsError, resources, download, states, downloaded, refresh } = useHostState(getHost);
  const licFile = useLicenceFile();
  const online = useOnline();
  const [webmcpApi, setWebmcpApi] = useState<string | null | undefined>(undefined);
  useEffect(() => { webmcp.then(setWebmcpApi); }, [webmcp]);
  const [cancelled, setCancelled] = useState(() => { try { const s = sessionStorage.getItem(CANCELLED); sessionStorage.removeItem(CANCELLED); return s ? JSON.parse(s) as { name: string; loaded: number; total: number } : null; } catch { return null; } });

  const [busy, setBusy] = useState<Busy | null>(null);
  const [gate, setGate] = useState<Gate | null>(null);
  const call = useCallback(async (name: string, args: object, where?: Where, model?: string) => {
    if (!where || !model) return callTool(getHost, name, args);
    const ctrl = new AbortController();
    setBusy({ where, model, ctrl });
    setCancelled(null);
    try { return await callTool(getHost, name, args, { signal: ctrl.signal }); } finally { setBusy((b) => (b?.ctrl === ctrl ? null : b)); }
  }, [getHost]);
  /** Run go now, or after the person accepts the model's licence when it has use restrictions. */
  const guard = (where: Where, m: PublicModel, go: () => void) => {
    const g = gateFor(m, licFile);
    if (g) setGate({ where, model: m, ...g, go }); else { setGate(null); go(); }
  };
  // Cancel: a generation stops through its AbortSignal. A download runs in the host's worker, which has no cancel yet
  // (contract: install() takes no signal), so the page reloads, which stops it; finished and partial files are kept.
  const cancel = () => {
    if (download && download.phase !== 'done') {
      try { sessionStorage.setItem(CANCELLED, JSON.stringify({ name: download.name, loaded: download.loadedBytes, total: download.totalBytes })); } catch { /* ignore */ }
      location.reload();
      return;
    }
    busy?.ctrl.abort();
  };

  const [repo, setRepo] = useState('');
  const [details, setDetails] = useState<Details>({ status: 'idle' });
  const lookUp = async () => {
    if (!repo.trim()) { setDetails({ status: 'error', error: { message: 'Enter a Hugging Face repo id, such as onnx-community/Kokoro-82M-v1.0-ONNX, or paste its URL.' } }); return; }
    setDetails({ status: 'running' });
    const r = await call('resolve_model', { model: repo });
    setDetails(r.ok ? { status: 'done', model: r.model as PublicModel } : { status: 'error', error: r.error });
  };
  const install = async (m: PublicModel) => {
    const r = await call('install_model', { model: m.id }, 'add', m.id);
    if (!r.ok) { setDetails((d) => ({ ...d, status: 'error', error: (r.error as { code?: string })?.code === 'aborted' ? { message: 'Cancelled.' } : r.error })); if (host) refresh(host).catch(() => {}); return; }
    setSpeechModel(m.id);
    setDetails((d) => (d.model?.id === m.id ? { status: 'done', model: { ...d.model, installed: true } } : d));
    if (host) await refresh(host).catch(() => {});
  };

  const runnable = useMemo(() => {
    const list = (models ?? []).filter((m) => m.support !== 'unsupported' && m.activeTier).map(publicModel);
    if (details.model?.runnable && !list.some((m) => m.id === details.model!.id)) list.push(details.model);
    return list;
  }, [models, details.model]);
  const [speechModel, setSpeechModel] = useState<string | null>(null);
  const current = runnable.find((m) => m.id === speechModel) ?? runnable[0];
  useEffect(() => { if (!speechModel && runnable[0]) setSpeechModel(runnable[0].id); }, [runnable, speechModel]);
  const [voice, setVoice] = useState<string | null>(null);
  const voices = current?.voices ?? [];
  const voiceId = voices.some((v) => v.id === voice) ? voice! : voices[0]?.id ?? null;
  const [format, setFormat] = useState('wav');
  const [seed, setSeed] = useState('');
  const seedBad = seed.trim() !== '' && !/^\d{1,10}$/.test(seed.trim());
  const [text, setText] = useState('Hello! This voice was generated entirely inside your browser.');
  const [result, setResult] = useState<SpeechResult>({ status: 'idle' });
  const [heard, setHeard] = useState<{ downloaded: boolean; name: string } | null>(null);
  const [audio, setAudio] = useState<{ url: string; filename: string; play: boolean; meta: Omit<ToolResult, 'ok'> } | null>(null);
  const audioRef = useRef(audio);
  audioRef.current = audio;
  useEffect(() => () => { if (audioRef.current) URL.revokeObjectURL(audioRef.current.url); }, []);
  const player = useRef<HTMLAudioElement>(null);
  useEffect(() => { if (audio?.play) player.current?.play().catch(() => {}); }, [audio]);

  const doSpeak = async (m: PublicModel, person: boolean) => {
    setResult({ status: 'running' });
    setAudio(null);
    const args: Record<string, unknown> = { model: m.id, text, format, delivery: 'url' };
    if (voiceId) args.voice = voiceId;
    if (seed.trim() && !seedBad) args.seed = Number(seed);
    downloaded.current.delete(m.id);
    const r = await call('speak', args, 'speak', m.id);
    if (!r.ok) {
      const aborted = (r.error as { code?: string })?.code === 'aborted';
      setResult({ status: 'error', error: aborted ? { code: 'aborted', message: 'Cancelled. Nothing was generated.' } : r.error });
      if (host) refresh(host).catch(() => {});
      return;
    }
    const { ok: _ok, url, ...rest } = r;
    if (audioRef.current) URL.revokeObjectURL(audioRef.current.url);
    // People hear the audio at once. The readout an agent reads turns done after the refresh, so the Resources readout
    // it reads next already shows this request (resources() can take seconds).
    setHeard({ downloaded: downloaded.current.has(m.id), name: m.name });
    setAudio({ url: String(url), filename: String(r.filename), play: person, meta: rest });
    if (host) await refresh(host).catch(() => {});
    setResult({ status: 'done', ...rest });
  };
  const speak = (person = false) => {
    if (!current) { setResult({ status: 'error', error: { message: 'No model can run in this browser yet. Look one up under Models.' } }); return; }
    if (!text.trim()) { setResult({ status: 'error', error: { message: 'Type some text to speak first.' } }); return; }
    if (seedBad) { setResult({ status: 'error', error: { message: 'Seed must be a whole number, such as 42, or empty for random.' } }); return; }
    guard('speak', current, () => doSpeak(current, person));
  };
  const save = async () => {
    if (!audio) return;
    triggerDownload(await (await fetch(audio.url)).blob(), audio.filename);
  };

  const installed = (models ?? []).filter((m) => m.installed);
  const featured = (models ?? []).filter((m) => !m.installed && m.support !== 'unsupported');
  const unload = async (id?: string) => { await call('unload_model', id ? { model: id } : {}); if (host) refresh(host).catch(() => {}); };
  const remove = async (m: ModelInfo, size: number) => {
    if (!confirm('Delete the downloaded files of ' + m.name + ' (' + mb(size) + ')? You can download it again later.')) return;
    await call('uninstall_model', { model: m.id }); if (host) refresh(host).catch(() => {});
  };

  const speaking = busy?.where === 'speak' && result.status === 'running';
  const st = current ? states[current.id] : undefined;
  const panelFor = (where: Where) => (
    <>
      {gate?.where === where ? <LicenceGate gate={gate} onAccept={() => { accept(gate.model.id, gate.model.license.name, gate.url); setGate(null); gate.go(); }} onDecline={() => setGate(null)} /> : null}
      {download && (busy?.where ?? 'add') === where ? <DownloadPanel d={download} onCancel={cancel} /> : null}
    </>
  );
  const noGpu = resources && !resources.backend.webgpu;

  return (
    <>
      <a className="skip" href="#speak">Skip to Speak</a>
      <header className="top">
        <h1>tts-engine</h1>
        <p>Text to speech that runs entirely in this browser tab. Type something, pick a voice and press Speak. Each model downloads once (about 100 to 200 MB) and then works offline. Nothing you type leaves your device.</p>
        <div className="notices" aria-live="polite">
          {engineError ? <p role="alert" className="notice error">The speech engine failed to start: {engineError}. Reload the page to try again.</p>
            : !host ? <p className="notice muted" role="status">Starting the speech engine…</p> : null}
          {!online ? <p className="notice">You are offline. Models already on this device still work; looking up or downloading new ones needs a connection.</p> : null}
          {noGpu ? <p className="notice">This browser has no WebGPU, so speech is made on the CPU. It works, but is slower.</p> : null}
          {cancelled ? <p className="notice">Download of {cancelled.name} cancelled at {mb(cancelled.loaded)} of {mb(cancelled.total)}. What was downloaded is kept, so the next try continues from there.</p> : null}
        </div>
      </header>
      <main className="grid">
        <Section id="speak" title="Speak">
          <div className="stack">
            <div className="opts">
              <div className="col">
                <Select value={current?.id ?? null} onValueChange={(v) => { setSpeechModel(v as string); setGate(null); }} items={runnable.map((m) => ({ value: m.id, label: m.name }))}
                  placeholder={models ? 'No model available' : 'Loading models…'}>
                  <SelectLabel>{L.model}</SelectLabel>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>{runnable.map((m) => <SelectItem key={m.id} value={m.id}>{m.name}</SelectItem>)}</SelectContent>
                </Select>
              </div>
              <div className="col">
                <Select value={voiceId} onValueChange={(v) => setVoice(v as string)} items={voices.map((v) => ({ value: v.id, label: v.name }))} placeholder="Default">
                  <SelectLabel>{L.voice}</SelectLabel>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>{voices.map((v) => <SelectItem key={v.id} value={v.id}>{v.name}</SelectItem>)}</SelectContent>
                </Select>
              </div>
              <div className="col">
                <Select value={format} onValueChange={(v) => setFormat(v as string)} items={FORMATS}>
                  <SelectLabel>{L.format}</SelectLabel>
                  <SelectTrigger><SelectValue /></SelectTrigger>
                  <SelectContent>{FORMATS.map((f) => <SelectItem key={f.value} value={f.value}>{f.label}</SelectItem>)}</SelectContent>
                </Select>
              </div>
            </div>
            {current ? (
              <p className="muted small" id="model-note">
                {current.description ? current.description + ' ' : ''}{current.languages.length ? 'Languages: ' + languages(current.languages, 4) + '. ' : ''}
                {current.installed ? 'On this device; runs on ' + tierName(current.activeTier) + '.'
                  : 'Not downloaded yet: the first Speak downloads ' + mb(current.downloadBytes) + ' once' + (online ? '.' : ', which needs a connection.')}
                {gateFor(current, licFile) ? ' You will be asked to accept its licence first.' : ''}
              </p>
            ) : models && !models.length && !modelsError ? <p className="muted small">No models listed. Look one up under Models.</p>
              : modelsError ? <p className="error small">Could not list the models: {modelsError}</p> : null}
            <Field>
              <FieldLabel>{L.text}</FieldLabel>
              <Textarea value={text} onValueChange={setText} rows={5} maxLength={20000}
                onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (!speaking) speak(e.nativeEvent.isTrusted); } }} />
              <FieldDescription>{text.length.toLocaleString('en')} of 20,000 characters. Ctrl+Enter (⌘+Enter on a Mac) speaks.</FieldDescription>
            </Field>
            <Field className="seed" invalid={seedBad}>
              <FieldLabel>{L.seed}</FieldLabel>
              <Input value={seed} onValueChange={setSeed} inputMode="numeric" placeholder="random" />
              <FieldDescription>Optional. The same seed and text give the same audio.</FieldDescription>
            </Field>
            <div className="row wrap">
              <Button disabled={!current || !text.trim() || speaking} onClick={(e) => speak(e.nativeEvent.isTrusted)}>{L.speak}</Button>
              {speaking && !download ? <Button onClick={cancel}>{L.cancel}</Button> : null}
            </div>
          </div>
          {panelFor('speak')}
          <Readout value={result} aria-label={L.result} className="readout" aria-live="polite">
            {result.status === 'idle' ? <p className="muted">Your audio will appear here.</p> : null}
            {result.status === 'running' && !audio ? (
              <p className="muted" role="status">
                {st === 'installing' ? 'Downloading ' + current?.name + ' (first use only)…' : st === 'loading' ? 'Loading ' + current?.name + ' into memory…'
                  : st === 'speaking' ? 'Generating speech…' : 'Starting…'}
              </p>
            ) : null}
            {result.status === 'error' ? <ErrorText error={result.error} /> : null}
            {audio && result.status !== 'error' ? (
              <>
                <audio controls src={audio.url} ref={player} aria-label="Generated speech" />
                <dl className="kv">
                  <dt>Audio</dt><dd>{secs(audio.meta.durationMs as number)} of speech at {Math.round((audio.meta.sampleRate as number) / 100) / 10} kHz, made on {tierName(audio.meta.tier as string)} ({speedText(audio.meta.durationMs as number, audio.meta.timings as Timings)})</dd>
                  <dt>Time</dt><dd>{timingText(audio.meta.timings as Timings, !!heard?.downloaded)}</dd>
                  <dt>File</dt><dd>{String(audio.meta.filename)} ({mb(audio.meta.bytes as number)})</dd>
                  <dt>SHA-256</dt><dd className="mono">{String(audio.meta.sha256)}</dd>
                </dl>
              </>
            ) : null}
          </Readout>
          {audio && result.status !== 'error' ? <Button onClick={save}>{L.save}</Button> : null}
        </Section>

        <Section id="models" title="Models" intro="Speech models from Hugging Face. Add one to download it now, or just press Speak: the first use downloads it.">
          {featured.length ? (
            <div className="stack">
              <h3>Suggested</h3>
              <ul className="list">
                {featured.map((m) => {
                  const p = publicModel(m);
                  return (
                    <li key={m.id}>
                      <span><strong>{m.name}</strong> <span className="muted small">{mb(m.downloadBytes)} · {languages(m.languages, 3)} · <LicenceLink l={m.license} /></span>
                        {m.description ? <span className="muted small block">{m.description}</span> : null}</span>
                      <Button disabled={busy?.model === m.id || !online} onClick={() => guard('add', p, () => install(p))}>{'Add ' + m.name}</Button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : !models && host ? <p className="muted">Loading the suggested models…</p> : null}
          <div className="stack">
            <h3>On this device</h3>
            {installed.length ? (
              <ul className="list">
                {installed.map((m) => {
                  const size = resources?.storage.perModel[m.id] || m.downloadBytes;
                  return (
                    <li key={m.id}>
                      <span><strong>{m.name}</strong> <span className="muted small">{mb(size)} · runs on {tierName(m.activeTier)}{m.loaded ? ' · in memory' : ''}</span></span>
                      <span className="row wrap">
                        {m.loaded ? <Button onClick={() => unload(m.id)}>{'Unload ' + m.name}</Button> : null}
                        <Button className="danger" data-agent-confirm={'Deletes the downloaded files of ' + m.name} onClick={() => remove(m, size)}>{'Delete ' + m.name}</Button>
                      </span>
                    </li>
                  );
                })}
              </ul>
            ) : <p className="muted">Nothing downloaded yet.</p>}
          </div>
          <div className="stack">
            <h3>Add another from Hugging Face</h3>
            <Field>
              <FieldLabel>{L.repo}</FieldLabel>
              <div className="row">
                <Input value={repo} onValueChange={setRepo} placeholder="owner/name or https://huggingface.co/…" spellCheck={false} autoComplete="off"
                  onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); lookUp(); } }} />
                <Button onClick={lookUp} disabled={details.status === 'running' || !online}>{L.lookUp}</Button>
              </div>
              <FieldDescription>Any text-to-speech repo with ONNX weights. Looking it up reads its details only; nothing large downloads.</FieldDescription>
            </Field>
          </div>
          <Readout value={details} aria-label={L.details} className="readout" aria-live="polite">
            {details.status === 'idle' ? null : null}
            {details.status === 'running' ? <p className="muted" role="status">Looking up {normalizeRef(repo)} on Hugging Face…</p> : null}
            {details.status === 'error' ? <ErrorText error={details.error} /> : null}
            {details.model ? <ModelDetails m={details.model} /> : null}
          </Readout>
          {details.model?.runnable ? (
            <div className="row wrap">
              <Button disabled={details.model.installed || busy?.model === details.model.id} onClick={() => guard('add', details.model!, () => install(details.model!))}>{details.model.installed ? 'Installed' : L.install}</Button>
              {!details.model.installed ? <span className="muted small">Downloads {mb(details.model.downloadBytes)} once.</span> : null}
            </div>
          ) : null}
          {panelFor('add')}
        </Section>

        <Section id="res" title="Resources" intro="What this page is using on your device right now. Models are freed from memory a few seconds after use.">
          <Readout value={resources} aria-label={L.resources} className="readout">
            {resources ? (
              <dl className="kv">
                <dt>Runs on</dt><dd>{resources.backend.webgpu ? 'GPU via WebGPU' + (resources.backend.adapter ? ' (' + resources.backend.adapter + ')' : '') : 'CPU only (no WebGPU in this browser)'}, {resources.backend.threads} CPU threads{resources.backend.crossOriginIsolated ? '' : ' (single-threaded: the page is not cross-origin isolated)'}</dd>
                <dt>GPU memory</dt><dd>{mb(resources.memory.gpuBytes)}</dd>
                <dt>CPU memory</dt><dd>{mb(resources.memory.wasmHeapBytes)} for models{resources.memory.jsHeapBytes != null ? ', ' + mb(resources.memory.jsHeapBytes) + ' for the page' : ''}</dd>
                <dt>Storage</dt><dd>{mb(resources.storage.usedBytes)} used of {mb(resources.storage.quotaBytes)} available</dd>
                <dt>In memory</dt><dd>{resources.loaded.length ? resources.loaded.map((l) => (models?.find((m) => m.id === l.model)?.name ?? l.model) + (l.state === 'released' ? ' (freed after idle; reloads in about ' + secs(l.loadMs) + ')' : ' (idle ' + Math.round(l.idleMs / 1000) + ' s)')).join(', ') : 'nothing'}</dd>
                <dt>Busy</dt><dd>{resources.busy ? 'yes' : 'no'}</dd>
              </dl>
            ) : <p className="muted">{engineError ? 'Not available: the engine did not start.' : 'Checking this device…'}</p>}
          </Readout>
          <Button disabled={!resources?.loaded.length} onClick={() => unload()}>{L.unloadAll}</Button>
        </Section>

        <Licences models={models ?? []} extra={details.model} file={licFile} />
      </main>
      <footer className="foot muted small">
        For AI agents: <a href="/llms.txt">/llms.txt</a> · <a href="/agents.md">/agents.md</a> · WebMCP:{' '}
        <span data-testid="webmcp">{webmcpApi === undefined ? 'checking' : webmcpApi ? 'tools registered' : 'not in this browser (JS API and URL mode work)'}</span>
      </footer>
    </>
  );
}

function ModelDetails({ m }: { m: PublicModel }) {
  return (
    <dl className="kv">
      <dt>Name</dt><dd>{m.name} <span className="muted">({m.id})</span>{m.resolvedFrom ? <span className="muted block small">{m.aliasNote}</span> : null}</dd>
      {m.description ? <><dt>About</dt><dd>{m.description}</dd></> : null}
      <dt>Runs here</dt>
      <dd className={m.runnable ? '' : 'error'}>
        {m.runnable ? 'Yes, on ' + tierName(m.activeTier) + (m.support === 'generic' ? '. No recipe for this model yet, so it uses the generic ONNX loader; it may not work with every model.' : '.')
          : 'No: ' + (m.unsupportedReason ?? 'no part of it runs in this browser') + '. Try one of the suggested models.'}
        {m.tierNote ? <span className="muted block small">{m.tierNote}</span> : null}
      </dd>
      {m.languages.length ? <><dt>Languages</dt><dd>{languages(m.languages)}</dd></> : null}
      {m.voices.length ? <><dt>Voices</dt><dd>{m.voices.length}</dd></> : null}
      {m.runnable ? <><dt>Download</dt><dd>{mb(m.downloadBytes)}, once{m.installed ? ' (already on this device)' : ''}</dd></> : null}
      {m.runnable || (m.license.name && m.license.name !== 'unknown') ? <><dt>Licence</dt><dd><LicenceLink l={m.license} /></dd></> : null}
    </dl>
  );
}

function Licences({ models, extra, file }: { models: ModelInfo[]; extra?: PublicModel; file: LicenseFile | null | undefined }) {
  const shown = [...models.map(publicModel), ...(extra?.runnable && !models.some((m) => m.id === extra.id) ? [extra] : [])];
  return (
    <Section id="lic" title="Licences and attribution">
      {shown.length ? (
        <ul className="lic">
          {shown.map((m) => <li key={m.id}><strong>{m.name}</strong>: <LicenceLink l={m.license} />. {m.license.attribution}</li>)}
        </ul>
      ) : null}
      <details>
        <summary>Files this site serves</summary>
        {file === undefined ? <p className="muted">Loading…</p> : file === null ? (
          <p className="error">Could not load the list. It is also at <a href="/licenses.json">/licenses.json</a>.</p>
        ) : (
          <div className="stack small">
            {file.summary ? <p>{file.summary}</p> : null}
            {file.featured?.length ? (
              <><h3>Models</h3><ul className="lic">{file.featured.map((f) => (
                <li key={f.repo}><strong>{f.name}</strong>: {f.license.url ? <Ext href={f.license.url}>{licName(f.license)}</Ext> : licName(f.license)}. Served here: {f.hostedHere ?? 'nothing'}. {f.attribution}{' '}
                  {f.notices?.map((n) => <a key={n} href={n}>{n.split('/').pop()}</a>).reduce<ReactNode[]>((a, x, i) => (i ? [...a, ' · ', x] : [x]), [])}</li>
              ))}</ul></>
            ) : null}
            {file.packs?.length ? (
              <><h3>Accelerated packs</h3><ul className="lic">{file.packs.map((p) => (
                <li key={p.prefix}><strong>{p.prefix}</strong> (from {p.derivedFrom}): {p.served ? 'served here' : 'not served'}, {p.license.url ? <Ext href={p.license.url}>{licName(p.license)}</Ext> : licName(p.license)}. {p.served ? p.attribution : p.reason}</li>
              ))}</ul></>
            ) : null}
            {file.thirdParty?.length ? (
              <><h3>Libraries</h3><ul className="lic">{file.thirdParty.map((t) => (
                <li key={t.id ?? t.name}><strong>{t.name}</strong>: {typeof t.license === 'string' || !t.license.url ? licName(t.license) : <Ext href={t.license.url}>{licName(t.license)}</Ext>}{t.attribution ? '. ' + t.attribution : ''}{' '}
                  {t.notices?.map((n) => <a key={n} href={n}>{n.split('/').pop()}</a>).reduce<ReactNode[]>((a, x, i) => (i ? [...a, ' · ', x] : [x]), [])}</li>
              ))}</ul></>
            ) : null}
            <p><a href="/licenses.json">licenses.json</a> has the full list.</p>
          </div>
        )}
      </details>
    </Section>
  );
}
