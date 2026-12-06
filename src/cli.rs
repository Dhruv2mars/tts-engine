//! Command line: speak, voice, fetch, info, bench.

use crate::codec::Codec;
use crate::fetch;
use crate::generate::{self, Frame, Rng, Sampling, Text};
use crate::model::{Model, MAX_SEQ};
use crate::pool::Pool;
use crate::store::{Res, Store};
use crate::wav::{self, WavWriter};
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const USAGE: &str = "tts-engine — Audio8-TTS-Realistic-Air text-to-speech on the CPU (44.1 kHz)

USAGE
  tts-engine speak [TEXT...] [-o out.wav] [options]   text from args, --file, or stdin
  tts-engine voice add NAME AUDIO --text TRANSCRIPT    save a cloned voice (any WAV; other formats via ffmpeg)
  tts-engine voice list | voice rm NAME
  tts-engine fetch [--keep-source]                     download (2.6 GB, sha256-checked) and convert the model
  tts-engine info                                      paths, CPU features, threads
  tts-engine bench                                     speed + memory on a fixed text
  tts-engine stop                                      unload the model now (see BACKGROUND ENGINE)
  tts-engine update                                    install the newest release now

SPEAK OPTIONS
  -o, --out PATH          output WAV (default speech.wav; '-' streams WAV to stdout)
  -f, --file PATH         read the text from a file
  --voice NAME|AUDIO      a saved voice, or a reference recording (needs --voice-text)
  --voice-text TEXT       exact transcript of the reference recording
  --seed N                sampling seed (default: random; printed in the result)
  --temperature T         default 0.7   --top-p P  default 0.9   --top-k K  default 50
  --greedy                deterministic argmax decoding
  --precision exact|fast  exact: release bf16 weights, f32 math (default); fast: int8 weights, ~2x faster
  --bits 16|24|32         WAV sample format (32 = float), default 16
  --max-chars N           longest text chunk per generation, default 300
  --threads N             default: all CPUs (or TTE_THREADS)
  --codec-threads N       of those, how many decode audio alongside generation (default half; 0 = in turn)
  --batch N               long text: chunks generated together in one pass over the weights (default 4)
  --quiet                 no progress on stderr

Long text is split at sentence boundaries; every chunk after the first reuses the first chunk's
voice (or your --voice), so one run keeps one voice. The result is a JSON line on stdout
(on stderr when the audio goes to stdout).

BACKGROUND ENGINE
  speak runs in a background process that keeps the model loaded, so later requests start faster.
  It exits, freeing the memory, after TTE_IDLE_MINUTES (default 15) without a request.
  TTE_SERVE=0 runs each request in its own process instead.

UPDATES
  Before each command (at most once a minute) the CLI installs a newer release if one is published,
  then runs the command with it. TTE_NO_UPDATE=1 turns this off.";

pub struct Opts {
    text: Vec<String>,
    file: Option<PathBuf>,
    out: String,
    voice: Option<String>,
    voice_text: Option<String>,
    seed: Option<u64>,
    sampling: Sampling,
    fast: bool,
    bits: u16,
    max_chars: usize,
    threads: Option<usize>,
    codec_threads: Option<usize>,
    batch: usize,
    quiet: bool,
    keep_source: bool,
    text_flag: Option<String>,
}

fn parse(args: &[String]) -> Res<Opts> {
    use lexopt::prelude::*;
    let mut o = Opts {
        text: vec![], file: None, out: "speech.wav".into(), voice: None, voice_text: None, seed: None,
        sampling: Sampling::default(), fast: false, bits: 16, max_chars: 300, threads: None, codec_threads: None, batch: 4, quiet: false, keep_source: false, text_flag: None,
    };
    let mut p = lexopt::Parser::from_args(args.iter().cloned());
    let e = |e: lexopt::Error| e.to_string();
    while let Some(a) = p.next().map_err(e)? {
        match a {
            Short('o') | Long("out") => o.out = p.value().map_err(e)?.string().map_err(e)?,
            Short('f') | Long("file") => o.file = Some(p.value().map_err(e)?.into()),
            Long("voice") => o.voice = Some(p.value().map_err(e)?.string().map_err(e)?),
            Long("voice-text") => o.voice_text = Some(p.value().map_err(e)?.string().map_err(e)?),
            Long("text") => o.text_flag = Some(p.value().map_err(e)?.string().map_err(e)?),
            Long("seed") => o.seed = Some(p.value().map_err(e)?.parse().map_err(e)?),
            Long("temperature") => o.sampling.temperature = p.value().map_err(e)?.parse().map_err(e)?,
            Long("top-p") => o.sampling.top_p = p.value().map_err(e)?.parse().map_err(e)?,
            Long("top-k") => o.sampling.top_k = p.value().map_err(e)?.parse().map_err(e)?,
            Long("greedy") => o.sampling.greedy = true,
            Long("precision") => {
                o.fast = match p.value().map_err(e)?.string().map_err(e)?.as_str() {
                    "exact" => false,
                    "fast" => true,
                    v => return Err(format!("--precision: expected exact or fast, got {v}")),
                }
            }
            Long("fast") => o.fast = true,
            Long("bits") => {
                o.bits = p.value().map_err(e)?.parse().map_err(e)?;
                if ![16, 24, 32].contains(&o.bits) { return Err("--bits must be 16, 24 or 32".into()); }
            }
            Long("max-chars") => o.max_chars = p.value().map_err(e)?.parse::<usize>().map_err(e)?.max(20),
            Long("threads") => o.threads = Some(p.value().map_err(e)?.parse().map_err(e)?),
            Long("codec-threads") => o.codec_threads = Some(p.value().map_err(e)?.parse().map_err(e)?),
            Long("batch") => o.batch = p.value().map_err(e)?.parse::<usize>().map_err(e)?.clamp(1, 16),
            Long("quiet") | Short('q') => o.quiet = true,
            Long("keep-source") => o.keep_source = true,
            Value(v) => o.text.push(v.string().map_err(e)?),
            _ => return Err(a.unexpected().to_string()),
        }
    }
    if !(o.sampling.temperature > 0.0) { return Err("--temperature must be > 0".into()); }
    if !(o.sampling.top_p > 0.0 && o.sampling.top_p <= 1.0) { return Err("--top-p must be in (0, 1]".into()); }
    if o.sampling.top_k == 0 { return Err("--top-k must be >= 1".into()); }
    Ok(o)
}

pub fn threads(opt: Option<usize>) -> usize {
    opt.or_else(|| std::env::var("TTE_THREADS").ok().and_then(|v| v.parse().ok()))
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
        .max(1)
}

pub fn peak_rss_mb() -> f64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let v = ru.ru_maxrss as f64;
    if cfg!(target_os = "macos") { v / 1048576.0 } else { v / 1024.0 }
}

fn model_dir() -> Res<PathBuf> {
    let d = fetch::model_dir();
    if !d.join("model.tte").exists() {
        return Err(format!("model not installed in {}; run: tts-engine fetch", d.display()));
    }
    Ok(d)
}

fn voices_dir() -> PathBuf {
    fetch::home().join("voices")
}

fn json_escape(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

struct Voice {
    text: String,
    frames: Vec<Frame>,
}

/// The file of the saved voice `name`; None when `name` is not a plain voice name (e.g. an audio path).
fn voice_file(name: &str) -> Option<PathBuf> {
    (!name.is_empty() && !name.contains(['/', '\\', '.'])).then(|| voices_dir().join(format!("{name}.json")))
}

fn load_saved_voice(name: &str) -> Res<Option<Voice>> {
    let Some(p) = voice_file(name).filter(|p| p.exists()) else {
        return Ok(None);
    };
    let bad = || format!("{}: corrupt voice file", p.display());
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).map_err(|e| e.to_string())?).map_err(|_| bad())?;
    let text = v["text"].as_str().filter(|t| !t.trim().is_empty()).ok_or_else(bad)?.to_string();
    // 10 codes per frame: semantic < 4096, residual < 1024
    let frames = v["frames"].as_array().ok_or_else(bad)?.iter().map(|f| {
        let a = f.as_array().filter(|a| a.len() == 10)?;
        let mut fr = [0u16; 10];
        for i in 0..10 {
            let c = a[i].as_u64().filter(|&c| c < if i == 0 { 4096 } else { 1024 })?;
            fr[i] = c as u16;
        }
        Some(fr)
    }).collect::<Option<Vec<Frame>>>().ok_or_else(bad)?;
    Ok(Some(Voice { text, frames }))
}

fn encode_voice(codec: &Codec, pool: &Pool, audio: &Path, text: &str) -> Res<Voice> {
    let pcm = wav::load_audio(audio)?;
    let secs = pcm.len() as f64 / 44100.0;
    if secs > 30.0 {
        return Err(format!("reference audio is {secs:.1}s; use 3-20 s of clean speech"));
    }
    let frames = codec.encode(pool, &pcm)?;
    Ok(Voice { text: text.to_string(), frames })
}

pub fn voice_cmd(args: &[String]) -> Res<()> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("list");
    match sub {
        "list" => {
            let mut names: Vec<String> = std::fs::read_dir(voices_dir()).map(|d| d.filter_map(|e| e.ok()).filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".json")).map(String::from)).collect()).unwrap_or_default();
            names.sort();
            println!("{}", serde_json::json!({"voices": names}));
            Ok(())
        }
        "rm" => {
            let n = args.get(1).ok_or("voice rm NAME")?;
            let p = voice_file(n).ok_or_else(|| format!("{n}: not a voice name"))?;
            std::fs::remove_file(p).map_err(|e| format!("{n}: {e}"))?;
            println!("{}", serde_json::json!({"ok": true, "removed": n}));
            Ok(())
        }
        "add" => {
            let o = parse(&args[1..])?;
            let (name, audio) = match o.text.as_slice() { [n, a] => (n.clone(), PathBuf::from(a)), _ => return Err("voice add NAME AUDIO --text TRANSCRIPT".into()) };
            let path = voice_file(&name).ok_or("voice names may not contain / \\ or .")?;
            let text = o.voice_text.clone().or(o.text_flag.clone()).filter(|t| !t.trim().is_empty()).ok_or("voice add needs --text with the exact transcript of the recording")?;
            let dir = model_dir()?;
            let store = Store::open(&dir.join("model.tte"))?;
            let pool = Pool::new(threads(o.threads));
            let codec = Codec::load(&store)?;
            let v = encode_voice(&codec, &pool, &audio, &text)?;
            std::fs::create_dir_all(voices_dir()).map_err(|e| e.to_string())?;
            let frames: Vec<Vec<u16>> = v.frames.iter().map(|f| f.to_vec()).collect();
            std::fs::write(&path, serde_json::json!({"text": v.text, "frames": frames}).to_string()).map_err(|e| e.to_string())?;
            println!("{}", serde_json::json!({"ok": true, "voice": name, "seconds": v.frames.len() as f64 * 2048.0 / 44100.0, "path": path}));
            Ok(())
        }
        _ => Err("voice add|list|rm".into()),
    }
}

pub fn fetch_cmd(args: &[String]) -> Res<()> {
    let o = parse(args)?;
    let t = Instant::now();
    let d = fetch::fetch(o.keep_source, o.quiet)?;
    println!("{}", serde_json::json!({"ok": true, "model_dir": d, "seconds": t.elapsed().as_secs_f64()}));
    Ok(())
}

pub fn info_cmd() -> Res<()> {
    let d = fetch::model_dir();
    println!("{}", serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "model": fetch::REPO, "revision": fetch::REVISION,
        "model_dir": d, "installed": d.join("model.tte").exists(),
        "cpu_kernels": format!("{:?}", crate::kernels::isa()),
        "threads": threads(None),
        "sample_rate": 44100,
    }));
    Ok(())
}

pub fn speak_cmd(args: &[String]) -> Res<()> {
    speak_with(args, None)
}

/// What the background engine keeps loaded between requests (the model file itself stays mapped).
pub struct Warm<'a> {
    pub codec: Codec<'a>,
    pub tok: Text,
}

impl<'a> Warm<'a> {
    pub fn load(store: &'a Store) -> Res<Warm<'a>> {
        let codec = Codec::load(store)?;
        codec.warm();
        Ok(Warm { codec, tok: Text::load(&model_dir()?.join("tokenizer.json"))? })
    }
}

/// `speak`, in this process or (with `engine`) in the background engine with its loaded model.
pub fn speak_with(args: &[String], engine: Option<(&Store, &Warm)>) -> Res<()> {
    let o = parse(args)?;
    let mut text = o.text.join(" ");
    if let Some(t) = &o.text_flag {
        text = t.clone();
    } else if let Some(f) = &o.file {
        text = std::fs::read_to_string(f).map_err(|e| format!("{}: {e}", f.display()))?;
    } else if text.trim().is_empty() || text == "-" {
        if std::io::stdin().is_terminal() { return Err(format!("no text given\n\n{USAGE}")); }
        text.clear();
        std::io::stdin().read_to_string(&mut text).map_err(|e| e.to_string())?;
    }
    if text.trim().is_empty() { return Err("the text is empty".into()); }
    run_speak(&o, &text, None, engine).map(|_| ())
}

pub struct SpeakResult {
    pub audio_s: f64,
    pub wall_s: f64,
}

/// Tensors the language model reads (by precision); the text-embedding table and the codebook
/// embedding table are read row by row and left to demand paging.
pub(crate) fn ar_tensor(n: &str, fast: bool) -> bool {
    if n.starts_with("codec.") || n == "embeddings.weight" || n == "codebook_embeddings.weight" {
        return false;
    }
    let big = n.contains("wqkv.weight") || n.contains("wo.weight") || n.contains("feed_forward.w") || n.starts_with("fast_output.weight");
    if !big {
        return true;
    }
    if fast { n.ends_with(".q8") || n.ends_with(".q8s") } else { n.ends_with(".weight") }
}

fn codec_decode_tensor(n: &str) -> bool {
    n.starts_with("codec.") && !n.starts_with("codec.encoder.") && !n.starts_with("codec.quantizer.downsample")
        && !n.starts_with("codec.quantizer.pre_module") && !n.contains("in_proj")
}

enum Sink {
    File(WavWriter<std::io::BufWriter<std::fs::File>>),
    Stdout(WavWriter<std::io::BufWriter<std::io::Stdout>>),
}
impl Sink {
    fn write(&mut self, s: &[f32]) -> Res<()> {
        match self {
            Sink::File(w) => w.write(s),
            Sink::Stdout(w) => { w.write(s)?; w.flush() }
        }
    }
}

struct CodecOut {
    sink: Sink,
    codec_ms: f64,
    first_audio_ms: Option<f64>,
}

pub fn run_speak(o: &Opts, text: &str, out_override: Option<&Path>, engine: Option<(&Store, &Warm)>) -> Res<SpeakResult> {
    let t_start = Instant::now();
    let trace = std::env::var_os("TTE_TRACE").is_some();
    let lap = |what: &str| if trace { eprintln!("[{:7.1} ms] {what}", t_start.elapsed().as_secs_f64() * 1e3) };
    let dir = model_dir()?;
    let total = threads(o.threads);
    let mut own_store = None;
    let store: &Store = match engine {
        Some((s, _)) => s,
        None => {
            let mut store = Store::open(&dir.join("model.tte"))?;
            if std::env::var_os("TTE_HUGEPAGES").is_some() {
                let n = store.make_resident(&Pool::new(total), |n| ar_tensor(n, o.fast))?;
                lap(&format!("resident {} MB", n >> 20));
            }
            own_store.insert(store)
        }
    };
    let pin = std::env::var_os("TTE_PIN").is_some();
    let codec_threads = o.codec_threads.unwrap_or(if total >= 4 { total / 2 } else { 0 }).min(total.saturating_sub(1));
    let seed = o.seed.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7) % 1_000_000_000);
    let quiet = o.quiet;
    let model = Model::load(store, o.fast)?;
    let own_codec;
    let codec: &Codec = match engine {
        Some((_, w)) => &w.codec,
        None => { own_codec = Codec::load(store)?; &own_codec }
    };

    // setup on all threads: tokenizer parse || weight prefault, then voice encoding
    let (own_tok, mut voice) = {
        let pool = Pool::new(total);
        let (tok, voice) = std::thread::scope(|s| -> Res<_> {
            let th = s.spawn(|| -> Res<Option<Text>> {
                if engine.is_some() { return Ok(None); } // loaded already
                codec.warm();
                Text::load(&dir.join("tokenizer.json")).map(Some)
            });
            // (7-tap codec convs run from their Winograd transform; their own weights stay unread)
            store.prefault(&pool, |n| ar_tensor(n, o.fast) || (codec_decode_tensor(n) && !store.meta_of(n).is_ok_and(|m| crate::codec::wino_shape(&m.shape, 1))));
            lap("prefault");
            let mut voice: Option<Voice> = None;
            if let Some(v) = &o.voice {
                voice = match load_saved_voice(v)? {
                    Some(sv) => Some(sv),
                    None => {
                        let p = PathBuf::from(v);
                        if !p.exists() { return Err(format!("--voice {v}: no saved voice or file with that name")); }
                        let t = o.voice_text.as_deref().ok_or("--voice with an audio file needs --voice-text (the exact transcript)")?;
                        Some(encode_voice(codec, &pool, &p, t)?)
                    }
                };
                lap("voice");
            }
            let tok = th.join().map_err(|_| "tokenizer thread panicked".to_string())??;
            lap("tokenizer");
            Ok((tok, voice))
        })?;
        (tok, voice)
    };
    let Some(tok) = own_tok.as_ref().or(engine.map(|e| &e.1.tok)) else { unreachable!() };
    let user_voice = voice.is_some();

    let to_stdout = out_override.is_none() && o.out == "-";
    let out_path = out_override.map(PathBuf::from).unwrap_or_else(|| PathBuf::from(&o.out));
    let sink = if to_stdout {
        Sink::Stdout(WavWriter::new(std::io::BufWriter::new(std::io::stdout()), 44100, o.bits, false)?)
    } else {
        if let Some(p) = out_path.parent() { if !p.as_os_str().is_empty() { std::fs::create_dir_all(p).map_err(|e| e.to_string())?; } }
        let f = std::fs::File::create(&out_path).map_err(|e| format!("{}: {e}", out_path.display()))?;
        Sink::File(WavWriter::new(std::io::BufWriter::new(f), 44100, o.bits, true)?)
    };

    let pieces = crate::text::chunks(text, o.max_chars);
    let ar_threads = total - codec_threads;
    let pool_ar = Pool::new_at(ar_threads, pin.then_some(0));
    let mut total_frames = 0usize;
    let mut gen_ms = 0f64;
    let mut unfinished = 0;
    const STREAM: usize = 8;
    const RELEASE: usize = 64;

    // the codec runs on its own thread group, overlapping generation (or inline when codec_threads == 0)
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Frame>>(16); // backpressure when the codec falls behind
    let codec_ref = codec;
    let out: CodecOut = std::thread::scope(|s| -> Res<CodecOut> {
        let mut sink_slot = Some(sink);
        let worker = if codec_threads > 0 {
            let sink = sink_slot.take().unwrap();
            Some(s.spawn(move || -> Res<CodecOut> {
            let pool_c = Pool::new_at(codec_threads, pin.then_some(ar_threads));
            let mut dec = codec_ref.decoder();
            let mut st = CodecOut { sink, codec_ms: 0.0, first_audio_ms: None };
            while let Ok(mut batch) = rx.recv() {
                // catch up on a backlog in one larger (more efficient) batch, bounded to ~3 s of audio
                while batch.len() < 64 { match rx.try_recv() { Ok(more) => batch.extend(more), Err(_) => break } }
                let tc = Instant::now();
                let pcm = dec.push(codec_ref, &pool_c, &batch);
                st.codec_ms += tc.elapsed().as_secs_f64() * 1e3;
                st.sink.write(&pcm)?;
                st.first_audio_ms.get_or_insert(t_start.elapsed().as_secs_f64() * 1e3);
            }
            Ok(st)
            }))
        } else {
            None
        };
        let mut inline = sink_slot.take().map(|sink| (codec.decoder(), CodecOut { sink, codec_ms: 0.0, first_audio_ms: None }));
        let send = |batch: Vec<Frame>, inline: &mut Option<(crate::codec::Decoder, CodecOut)>| -> Res<()> {
            if batch.is_empty() { return Ok(()); }
            if crate::serve::caller_gone() { return Err("stopped: the caller went away".into()); }
            match inline {
                None => tx.send(batch).map_err(|_| "codec thread stopped".to_string()),
                Some((dec, st)) => {
                    let tc = Instant::now();
                    let pcm = dec.push(codec, &pool_ar, &batch);
                    st.codec_ms += tc.elapsed().as_secs_f64() * 1e3;
                    st.sink.write(&pcm)?;
                    st.first_audio_ms.get_or_insert(t_start.elapsed().as_secs_f64() * 1e3);
                    Ok(())
                }
            }
        };
        // Chunks are generated `batch` at a time in lockstep (one weight pass serves all of them)
        // and their audio is emitted in order: the head chunk streams, later ones wait in `held`.
        let n = pieces.len();
        let mut held: Vec<Vec<Frame>> = vec![Vec::new(); n];
        let mut done = vec![false; n];
        let mut next = 0usize;
        let mut pending: Vec<Frame> = Vec::new();
        let chunk_seed = |ci: usize| seed.wrapping_add((ci as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut run = |ids: std::ops::Range<usize>, voice: Option<&Voice>, inline: &mut Option<(crate::codec::Decoder, CodecOut)>| -> Res<Vec<(Vec<Frame>, bool)>> {
            let mut jobs = Vec::new();
            for ci in ids.clone() {
                let reference = voice.map(|v| (v.text.as_str(), v.frames.as_slice()));
                let prompt = tok.prompt(&pieces[ci], reference)?;
                let budget = MAX_SEQ.saturating_sub(prompt.len());
                if budget < 16 {
                    return Err(format!("chunk {} is too long for the model context with this voice; lower --max-chars or use a shorter reference", ci + 1));
                }
                let max_frames = budget.min(64 + 25 * tok.count(&pieces[ci]));
                jobs.push(generate::Job { prompt, max_frames, rng: Rng::new(chunk_seed(ci)) });
            }
            let mut err: Option<String> = None;
            let t0 = Instant::now();
            let mut send_ms = 0f64; // frame delivery (inline decoding, or waiting on a full codec queue)
            let mut deliver = |frames: Vec<Frame>, inline: &mut Option<(crate::codec::Decoder, CodecOut)>| -> bool {
                let tc = Instant::now();
                let r = send(frames, inline);
                send_ms += tc.elapsed().as_secs_f64() * 1e3;
                if let Err(e) = r { err = Some(e); false } else { true }
            };
            let (res, _) = generate::generate_many(&model, &pool_ar, jobs, o.batch, &o.sampling, |j, ev| {
                let ci = ids.start + j;
                match ev {
                    generate::Event::Frame(f) if ci == next => {
                        pending.push(*f);
                        if pending.len() >= STREAM { return deliver(std::mem::take(&mut pending), inline); }
                    }
                    generate::Event::Frame(f) => held[ci].push(*f),
                    generate::Event::Done { finished } => {
                        done[ci] = true;
                        if !finished { unfinished += 1; }
                        // the head chunk ended: release the chunks after it that are ready
                        while next < n && done[next] {
                            next += 1;
                            if next < n { pending.append(&mut held[next]); }
                        }
                        // in bounded messages: the codec decodes a whole message before writing any of it
                        for part in std::mem::take(&mut pending).chunks(RELEASE) {
                            if !deliver(part.to_vec(), inline) { return false; }
                        }
                    }
                }
                true
            })?;
            if let Some(e) = err { return Err(e); }
            gen_ms += t0.elapsed().as_secs_f64() * 1e3 - send_ms;
            for (j, (frames, finished)) in res.iter().enumerate() {
                total_frames += frames.len();
                if !quiet {
                    eprintln!("  chunk {}/{}: {} frames ({:.1}s audio){}", ids.start + j + 1, n, frames.len(), frames.len() as f64 * 2048.0 / 44100.0, if *finished { "" } else { " [hit the length cap]" });
                }
            }
            Ok(res)
        };
        let mut first = 0;
        if !user_voice && n > 1 {
            // later chunks speak with the first chunk's voice, so it is generated on its own first
            let mut r = run(0..1, None, &mut inline)?;
            let (frames, finished) = r.pop().unwrap();
            if frames.len() <= 600 && finished {
                voice = Some(Voice { text: pieces[0].clone(), frames });
            }
            first = 1;
        }
        run(first..n, voice.as_ref(), &mut inline)?;
        drop(tx);
        match worker {
            Some(h) => h.join().map_err(|_| "codec thread panicked".to_string())?,
            None => Ok(inline.take().unwrap().1),
        }
    })?;
    let CodecOut { sink, codec_ms, first_audio_ms } = out;
    let samples = match sink { Sink::File(w) => w.finish_seek()?, Sink::Stdout(mut w) => { w.flush()?; total_frames as u64 * 2048 } };
    let audio_s = samples as f64 / 44100.0;
    let wall = t_start.elapsed().as_secs_f64();
    let summary = format!(
        "{{\"ok\":{},\"path\":{},\"audio_seconds\":{:.3},\"seconds\":{:.3},\"rtf\":{:.3},\"first_audio_ms\":{:.0},\"generate_ms\":{:.0},\"codec_ms\":{:.0},\"frames\":{},\"chunks\":{},\"unfinished_chunks\":{},\"seed\":{},\"precision\":\"{}\",\"threads\":{},\"codec_threads\":{},\"sample_rate\":44100,\"peak_rss_mb\":{:.0}}}",
        unfinished == 0, json_escape(&if to_stdout { "-".to_string() } else { out_path.display().to_string() }),
        audio_s, wall, wall / audio_s.max(1e-9), first_audio_ms.unwrap_or(wall * 1e3), gen_ms, codec_ms, total_frames, pieces.len(), unfinished, seed,
        if o.fast { "fast" } else { "exact" }, total, codec_threads, peak_rss_mb());
    if to_stdout { eprintln!("{summary}"); } else { println!("{summary}"); let _ = std::io::stdout().flush(); }
    if unfinished > 0 {
        return Err(format!("{unfinished} chunk(s) reached the length or context limit before the model finished; the audio was written but may be cut short (try a lower --max-chars)"));
    }
    Ok(SpeakResult { audio_s, wall_s: wall })
}

pub fn bench_cmd(args: &[String]) -> Res<()> {
    let mut o = parse(args)?;
    o.seed = Some(o.seed.unwrap_or(42));
    o.quiet = true;
    let text = "The quick brown fox jumps over the lazy dog. It was a bright, cold day in April, and the clocks were striking thirteen.";
    let out = crate::fetch::home().join(format!("bench-{}.wav", std::process::id()));
    let r = run_speak(&o, text, Some(&out), None);
    let _ = std::fs::remove_file(&out);
    let r = r?;
    eprintln!("bench: {:.2}s audio in {:.2}s (RTF {:.3})", r.audio_s, r.wall_s, r.wall_s / r.audio_s);
    Ok(())
}
