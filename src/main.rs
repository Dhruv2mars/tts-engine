mod cli;
mod codec;
mod fetch;
mod generate;
mod kernels;
mod model;
mod pool;
mod serve;
mod store;
mod text;
mod update;
mod wav;

use std::path::{Path, PathBuf};
use store::Res;

fn main() {
    if let Err(e) = run() {
        eprintln!("tts-engine: {e}");
        std::process::exit(1);
    }
}

fn threads_default() -> usize {
    if let Some(n) = std::env::var("TTE_THREADS").ok().and_then(|v| v.parse().ok()) {
        return n;
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

fn dev_bench(args: &[String]) -> Res<()> {
    let mut s = store::Store::open(Path::new(args.first().ok_or("dev-bench <model.tte> [--q8]")?))?;
    let q8 = args.iter().any(|a| a == "--q8");
    let pool = pool::Pool::new_at(threads_default(), std::env::var_os("TTE_PIN").map(|_| 0));
    if std::env::var_os("TTE_HUGEPAGES").is_some() {
        let n = s.make_resident(&pool, |n| cli::ar_tensor(n, q8))?;
        println!("resident {} MB", n >> 20);
    }
    let s = s;
    let mut m = model::Model::load(&s, q8)?;
    let mut logits = vec![0f32; model::SEM_N + 1];
    let mut fast_in = vec![0f32; model::DIM];
    let mut cbl = vec![0f32; model::CB];
    let prompt: Vec<model::Column> = (0..40).map(|i| { let mut c = [0u32; 11]; c[0] = 1000 + i; c }).collect();
    m.reset(400);
    m.prefill(&pool, &prompt, &mut logits, &mut fast_in);
    let col = { let mut c = [0u32; 11]; c[0] = model::SEM_BEGIN_TOKEN + 5; c };
    for _ in 0..5 { m.step(&pool, &col, &mut logits, &mut fast_in); }
    let n = 40;
    let t = std::time::Instant::now();
    for _ in 0..n { m.step(&pool, &col, &mut logits, &mut fast_in); }
    let slow = t.elapsed().as_secs_f64() * 1e3 / n as f64;
    let t = std::time::Instant::now();
    for _ in 0..n {
        for p in 0..10 { m.fast_step(&pool, &fast_in.clone(), p, if p > 0 { Some(&mut cbl) } else { None }); }
    }
    let fast = t.elapsed().as_secs_f64() * 1e3 / n as f64;
    // raw streaming bandwidth over the same weights (bf16 dot with a dummy vector)
    let w = s.bf16("layers.0.feed_forward.w1.weight")?;
    let all: Vec<&[u16]> = (0..24).map(|i| s.bf16(&format!("layers.{i}.feed_forward.w1.weight")).unwrap()).collect();
    let _ = w;
    let x = vec![1f32; model::DIM];
    let mut xp = Vec::new();
    kernels::prep(kernels::prep_kind(false), &x, model::DIM, &mut xp);
    let mut outv = vec![0f32; model::FFN];
    let t = std::time::Instant::now();
    let reps = 5;
    for _ in 0..reps {
        for wm in &all {
            let o = pool::SyncPtr::new(&mut outv);
            pool.run(|t, n| {
                let r = pool::split(model::FFN, t, n, 4);
                unsafe { kernels::matvec_bf16_n(wm, model::DIM, r.clone(), &xp, 1, o.ptr().add(r.start), 0) };
            });
        }
    }
    let bytes = (reps * 24 * model::FFN * model::DIM * 2) as f64;
    println!("bf16 matvec stream: {:.1} GB/s", bytes / t.elapsed().as_secs_f64() / 1e9);
    let t = std::time::Instant::now();
    let iters = 20000;
    for _ in 0..iters { pool.run(|_, _| {}); }
    let sync = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    println!("threads {} q8 {q8}: slow step {slow:.2} ms, fast frame (10 steps) {fast:.2} ms, total {:.2} ms/frame, empty pool.run {sync:.2} us", pool.threads(), slow + fast);
    Ok(())
}

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    if matches!(cmd, "speak" | "say" | "voice" | "fetch" | "info" | "bench") {
        update::before_command();
    }
    match cmd {
        "convert" => {
            let src = PathBuf::from(args.get(1).ok_or("convert <hf_snapshot_dir> <out.tte> [--q8] [--no-encoder]")?);
            let out = PathBuf::from(args.get(2).ok_or("missing output path")?);
            let q8 = args.iter().any(|a| a == "--q8");
            let enc = !args.iter().any(|a| a == "--no-encoder");
            let t = std::time::Instant::now();
            let n = store::convert(&src, &out, q8, enc)?;
            eprintln!("wrote {} ({:.1} MB) in {:.1}s", out.display(), n as f64 / 1e6, t.elapsed().as_secs_f64());
            Ok(())
        }
        "dev-parity-ar" => dev_parity_ar(&args[1..]),
        "dev-bench" => dev_bench(&args[1..]),
        "dev-prompt" => dev_prompt(&args[1..]),
        "dev-parity-codec" => codec::dev_parity(&args[1..]),
        "speak" | "say" => serve::speak(&args[1..]).unwrap_or_else(|| cli::speak_cmd(&args[1..])),
        "serve" => serve::serve(),
        "stop" => {
            println!("{}", serde_json::json!({"ok": true, "stopped": serve::stop()}));
            Ok(())
        }
        "update" => update::update_cmd(),
        "voice" => cli::voice_cmd(&args[1..]),
        "fetch" => cli::fetch_cmd(&args[1..]),
        "info" => cli::info_cmd(),
        "bench" => cli::bench_cmd(&args[1..]),
        "help" | "-h" | "--help" => {
            println!("{}", cli::USAGE);
            Ok(())
        }
        "--version" | "-V" | "version" => {
            println!("tts-engine {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{}", cli::USAGE)),
    }
}

/// Reads an int64 or f32 tensor from a reference .safetensors dump.
fn ref_tensor(st: &store::SafeTensors, name: &str) -> (Vec<usize>, Vec<f64>) {
    let (dt, shape, _, _) = st.tensors[name].clone();
    let raw = st.raw(name);
    let v = match dt.as_str() {
        "I64" => raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
        _ => panic!("dtype {dt}"),
    };
    (shape, v)
}

fn dev_parity_ar(args: &[String]) -> Res<()> {
    let model_path = Path::new(args.first().ok_or("dev-parity-ar <model.tte> <greedy.safetensors> [--q8]")?);
    let st = store::SafeTensors::open(Path::new(args.get(1).ok_or("missing ref")?))?;
    let q8 = args.iter().any(|a| a == "--q8");
    let s = store::Store::open(model_path)?;
    let pool = pool::Pool::new(threads_default());
    let mut m = model::Model::load(&s, q8)?;
    let (ps, pv) = ref_tensor(&st, "prompt");
    let t = ps[1];
    let prompt: Vec<model::Column> = (0..t).map(|j| {
        let mut c = [0u32; 11];
        for r in 0..11 { c[r] = pv[r * t + j] as u32; }
        c
    }).collect();
    let (cs, cv) = ref_tensor(&st, "codes");
    let nf = cs[1];
    let (_, sl) = ref_tensor(&st, "sem_logits");
    let fl = if st.tensors.contains_key("fast_logits") { ref_tensor(&st, "fast_logits").1 } else { Vec::new() };
    m.reset(t + nf + 1);
    let mut logits = vec![0f32; model::SEM_N + 1];
    let mut fast_in = vec![0f32; model::DIM];
    let mut cbl = vec![0f32; model::CB];
    let mut emb = vec![0f32; model::DIM];
    let t0 = std::time::Instant::now();
    m.prefill(&pool, &prompt, &mut logits, &mut fast_in);
    let pre = t0.elapsed();
    let (mut sem_max, mut fast_max, mut sem_agree, mut fast_agree, mut fast_n) = (0f64, 0f64, 0usize, 0usize, 0usize);
    let argmax = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let t1 = std::time::Instant::now();
    let n = model::SEM_N + 1;
    let mut dump_sem: Vec<f32> = Vec::new();
    let mut dump_fast: Vec<f32> = Vec::new();
    for step in 0..nf {
        dump_sem.extend_from_slice(&logits);
        let r = &sl[step * n..(step + 1) * n];
        let ours: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
        sem_max = sem_max.max(r.iter().zip(&ours).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
        sem_agree += (argmax(r) == argmax(&ours)) as usize;
        let code = |p: usize| cv[p * nf + step] as u32;
        m.fast_step(&pool, &fast_in, 0, None);
        for p in 1..10 {
            m.fast_embed(code(p - 1) as usize, &mut emb);
            m.fast_step(&pool, &emb, p, Some(&mut cbl));
            dump_fast.extend_from_slice(&cbl);
            if fl.is_empty() { continue; }
            let rf = &fl[(step * 9 + p - 1) * 4096..(step * 9 + p) * 4096];
            let ours: Vec<f64> = cbl.iter().map(|&v| v as f64).collect();
            fast_max = fast_max.max(rf.iter().zip(&ours).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
            fast_agree += (argmax(rf) == argmax(&ours)) as usize;
            fast_n += 1;
        }
        let mut col = [0u32; 11];
        col[0] = model::SEM_BEGIN_TOKEN + code(0);
        for p in 0..10 { col[p + 1] = code(p); }
        m.step(&pool, &col, &mut logits, &mut fast_in);
    }
    let dec = t1.elapsed();
    if let Some(i) = args.iter().position(|a| a == "--dump") {
        let p = &args[i + 1];
        let b: Vec<u8> = dump_sem.iter().chain(dump_fast.iter()).flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(p, b).map_err(|e| e.to_string())?;
    }
    println!("prompt {t} positions, {nf} frames teacher-forced");
    println!("semantic logits: max|diff| {sem_max:.5}, argmax agree {sem_agree}/{nf}");
    println!("codebook logits: max|diff| {fast_max:.5}, argmax agree {fast_agree}/{fast_n}");
    println!("prefill {:.0} ms; {:.1} ms/frame ({:.2}x realtime for AR alone)", pre.as_secs_f64() * 1e3, dec.as_secs_f64() * 1e3 / nf as f64, (dec.as_secs_f64() / nf as f64) / (2048.0 / 44100.0));
    // greedy generation from the same prompt must reproduce the reference codes
    let sm = generate::Sampling { greedy: true, ..Default::default() };
    let job = generate::Job { prompt: prompt.clone(), max_frames: nf + 5, rng: generate::Rng::new(0) };
    let (mut res, stats) = generate::generate_many(&m, &pool, vec![job], 1, &sm, |_, _| true)?;
    let (frames, finished) = res.pop().ok_or("no result")?;
    let same = frames.iter().take(nf).enumerate().take_while(|(j, f)| (0..10).all(|p| f[p] as f64 == cv[p * nf + j])).count();
    println!("greedy: {} frames (ref {nf}), identical prefix {same}, finished {}, {:.1} ms/frame", frames.len(), finished, stats.decode_ms / stats.frames.max(1) as f64);
    Ok(())
}

/// Checks that our prompt builder reproduces the release processor's prompts exactly.
fn dev_prompt(args: &[String]) -> Res<()> {
    let tok = generate::Text::load(Path::new(args.first().ok_or("dev-prompt <tokenizer.json> <ref_dir>")?))?;
    let dir = Path::new(args.get(1).ok_or("missing ref dir")?);
    let cols = |st: &store::SafeTensors| -> Vec<model::Column> {
        let (ps, pv) = ref_tensor(st, "prompt");
        let t = ps[1];
        (0..t).map(|j| { let mut c = [0u32; 11]; for r in 0..11 { c[r] = pv[r * t + j] as u32; } c }).collect()
    };
    let text = "The quick brown fox jumps over the lazy dog. It was a bright, cold day in April.";
    let g = store::SafeTensors::open(&dir.join("greedy.safetensors"))?;
    let ours = tok.prompt(text, None)?;
    println!("plain prompt: {} positions, identical {}", ours.len(), ours == cols(&g));
    let e = store::SafeTensors::open(&dir.join("encode.safetensors"))?;
    let (cs, cv) = ref_tensor(&e, "codes");
    let frames: Vec<generate::Frame> = (0..cs[1]).map(|j| { let mut f = [0u16; 10]; for p in 0..10 { f[p] = cv[p * cs[1] + j] as u16; } f }).collect();
    let c = store::SafeTensors::open(&dir.join("clone.safetensors"))?;
    let ours = tok.prompt("Hello there, this is a second sentence.", Some((text, &frames)))?;
    println!("voice prompt: {} positions, identical {}", ours.len(), ours == cols(&c));
    Ok(())
}
