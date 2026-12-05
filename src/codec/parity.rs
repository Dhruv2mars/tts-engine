//! dev-parity-codec: compares the codec against reference dumps from tools/ref/reference.py.

use super::*;


fn threads() -> usize {
    std::env::var("TTE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
}

fn st_f32(st: &SafeTensors, name: &str) -> Res<Vec<f32>> {
    let (dt, ..) = st.tensors.get(name).ok_or_else(|| format!("reference lacks {name}"))?;
    if dt != "F32" {
        return Err(format!("{name}: expected F32, got {dt}"));
    }
    Ok(st.raw(name).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn st_codes(st: &SafeTensors, name: &str) -> Res<Vec<[u16; 10]>> {
    let (dt, shape, ..) = st.tensors.get(name).ok_or_else(|| format!("reference lacks {name}"))?;
    if dt != "I64" || shape.len() != 2 || shape[0] != 10 {
        return Err(format!("{name}: expected I64 [10, T]"));
    }
    let t = shape[1];
    let v: Vec<i64> = st.raw(name).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    Ok((0..t).map(|j| std::array::from_fn(|p| v[p * t + j].max(0) as u16)).collect())
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max)
}

/// tts-engine dev-parity-codec <model.tte> <ref_dir>
pub fn dev_parity(args: &[String]) -> Res<()> {
    let model = args.first().ok_or("dev-parity-codec <model.tte> <ref_dir>")?;
    let dir = Path::new(args.get(1).ok_or("dev-parity-codec <model.tte> <ref_dir>")?);
    let store = Store::open(Path::new(model))?;
    let pool = Pool::new(threads());
    let t = std::time::Instant::now();
    let codec = Codec::load(&store)?;
    println!("threads {}, isa {:?}, codec load {:.0} ms, encoder {}", pool.threads(), kernels::isa(), t.elapsed().as_secs_f64() * 1e3, codec.has_encoder());

    let g = SafeTensors::open(&dir.join("greedy.safetensors"))?;
    let frames = st_codes(&g, "codes")?;
    let wref = st_f32(&g, "wav")?;
    let secs = frames.len() as f64 * FRAME as f64 / SAMPLE_RATE as f64;
    let mut times = Vec::new();
    let mut wav = Vec::new();
    let mut mem = 0;
    // TTE_QUICK=1: one pass of each check (for slow emulated runs)
    let quick = std::env::var_os("TTE_QUICK").is_some();
    for _ in 0..if quick { 1 } else { 3 } {
        let t = std::time::Instant::now();
        let mut d = codec.decoder();
        wav = d.push(&codec, &pool, &frames);
        times.push(t.elapsed().as_secs_f64() * 1e3 / secs);
        mem = d.memory_bytes();
    }
    println!("decoder state + scratch: {:.1} MB", mem as f64 / 1e6);
    println!("profile ms (3 decodes): {}", prof_take());
    if wav.len() != wref.len() {
        return Err(format!("decode length {} != reference {}", wav.len(), wref.len()));
    }
    let md = max_diff(&wav, &wref);
    let sig: f64 = wref.iter().map(|v| (*v as f64).powi(2)).sum();
    let err: f64 = wav.iter().zip(&wref).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
    println!("decode: {} frames ({:.2} s audio), max|diff| {md:.3e}, SNR {:.1} dB vs PyTorch", frames.len(), secs, 10.0 * (sig / err.max(1e-300)).log10());
    println!("decode one-shot ms/audio-s: {:?}", times.iter().map(|t| t.round()).collect::<Vec<_>>());
    for chunk in if quick { vec![7usize] } else { vec![1usize, 7, 16] } {
        let t = std::time::Instant::now();
        let mut d = codec.decoder();
        let mut s = Vec::with_capacity(wav.len());
        for c in frames.chunks(chunk) {
            s.extend(d.push(&codec, &pool, c));
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / secs;
        println!("stream chunk {chunk:>2}: max|diff| vs one-shot {:.3e}, {ms:.0} ms/audio-s", max_diff(&s, &wav));
        let _ = prof_take();
    }

    let e = SafeTensors::open(&dir.join("encode.safetensors"))?;
    let audio = st_f32(&e, "audio")?;
    let rcodes = st_codes(&e, "codes")?;
    let esecs = audio.len() as f64 / SAMPLE_RATE as f64;
    let mut etimes = Vec::new();
    let mut codes = Vec::new();
    for _ in 0..if quick { 1 } else { 2 } {
        let t = std::time::Instant::now();
        codes = codec.encode(&pool, &audio)?;
        etimes.push(t.elapsed().as_secs_f64() * 1e3 / esecs);
    }
    println!("profile ms (2 encodes): {}", prof_take());
    if codes.len() != rcodes.len() {
        return Err(format!("encode: {} frames, reference {}", codes.len(), rcodes.len()));
    }
    let mut per = [0usize; 10];
    for (a, b) in codes.iter().zip(&rcodes) {
        for p in 0..10 {
            per[p] += (a[p] == b[p]) as usize;
        }
    }
    let total: usize = per.iter().sum();
    let first_diff = codes.iter().zip(&rcodes).position(|(a, b)| a != b);
    println!(
        "encode: {} frames, codes agree {}/{} ({:.2}%), per codebook {:?}, first differing frame {:?}",
        codes.len(), total, codes.len() * 10, total as f64 * 100.0 / (codes.len() * 10) as f64, per, first_diff
    );
    println!("encode ms/audio-s: {:?}", etimes.iter().map(|t| t.round()).collect::<Vec<_>>());
    Ok(())
}
