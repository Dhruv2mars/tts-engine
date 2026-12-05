//! Downloads the pinned release files from Hugging Face (resumable, sha256-verified) and converts
//! them into one memory-mappable model file.

use crate::store::Res;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const REPO: &str = "Edge0/Audio8-TTS-Realistic-Air";
pub const REVISION: &str = "6bf7a980759d8022a66922ee975dab99229a2dd9";
const FILES: &[(&str, Option<&str>)] = &[
    ("config.json", None),
    ("LICENSE", None),
    ("NOTICE", None),
    ("tokenizer.json", Some("f24e08099d45a8adf3f52f5f0b03276e433bb9d689bb15fcbcc48ce58744588b")),
    ("model.safetensors", Some("f590053e980a45ebcbb2e787cff4f2dead932b2b61e5cf54d05664d9764e12d8")),
    ("codec.pth", Some("c310505aa11fe2f6cc63b8d3130dc7e77e73227774f5c62575769b1f47a8d048")),
];

pub fn home() -> PathBuf {
    if let Ok(h) = std::env::var("TTS_ENGINE_HOME") {
        return PathBuf::from(h);
    }
    let base = std::env::var("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".cache")
    });
    base.join("tts-engine")
}

pub fn model_dir() -> PathBuf {
    home().join("audio8-realistic-air")
}

fn sha256_file(p: &Path) -> Res<String> {
    let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

fn download(name: &str, sha: Option<&str>, dir: &Path, quiet: bool) -> Res<PathBuf> {
    let dst = dir.join(name);
    if dst.exists() {
        match sha {
            Some(s) if sha256_file(&dst)? != s => { let _ = std::fs::remove_file(&dst); }
            _ => return Ok(dst),
        }
    }
    let part = dir.join(format!("{name}.part"));
    let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let url = format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{name}");
    let mut req = ureq::get(&url).header("User-Agent", "tts-engine");
    if have > 0 {
        req = req.header("Range", &format!("bytes={have}-"));
    }
    let resp = req.call().map_err(|e| format!("download {name}: {e}"))?;
    let resumed = resp.status() == 206;
    let total = resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u64>().ok()).map(|n| n + if resumed { have } else { 0 });
    let mut f = std::fs::OpenOptions::new().create(true).append(resumed).write(true).truncate(!resumed).open(&part).map_err(|e| e.to_string())?;
    let mut done = if resumed { have } else { 0 };
    let mut body = resp.into_body();
    let mut rd = body.as_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut last = std::time::Instant::now();
    loop {
        let n = rd.read(&mut buf).map_err(|e| format!("download {name}: {e}"))?;
        if n == 0 { break; }
        f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n as u64;
        if !quiet && last.elapsed().as_millis() > 1000 {
            last = std::time::Instant::now();
            match total {
                Some(t) => eprintln!("  {name}: {:.0} / {:.0} MB", done as f64 / 1e6, t as f64 / 1e6),
                None => eprintln!("  {name}: {:.0} MB", done as f64 / 1e6),
            }
        }
    }
    f.flush().map_err(|e| e.to_string())?;
    drop(f);
    if let Some(s) = sha {
        let got = sha256_file(&part)?;
        if got != s {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{name}: sha256 mismatch (got {got}, expected {s}); deleted, run fetch again"));
        }
    }
    std::fs::rename(&part, &dst).map_err(|e| e.to_string())?;
    Ok(dst)
}

/// Ensures `model.tte` + tokenizer exist in the model dir. Returns the model dir.
pub fn fetch(keep_source: bool, quiet: bool) -> Res<PathBuf> {
    let dir = model_dir();
    let model = dir.join("model.tte");
    if model.exists() && dir.join("tokenizer.json").exists() {
        return Ok(dir);
    }
    let src = dir.join("source");
    std::fs::create_dir_all(&src).map_err(|e| e.to_string())?;
    if !quiet {
        eprintln!("downloading {REPO}@{} (2.6 GB) to {}", &REVISION[..8], src.display());
    }
    for (name, sha) in FILES {
        download(name, *sha, &src, quiet)?;
    }
    if !quiet {
        eprintln!("converting to {}", model.display());
    }
    // sidecars first: model.tte (renamed into place by convert) appearing marks a complete install
    for f in ["tokenizer.json", "LICENSE", "NOTICE"] {
        std::fs::copy(src.join(f), dir.join(f)).map_err(|e| e.to_string())?;
    }
    crate::store::convert(&src, &model, true, true)?;
    if !keep_source {
        let _ = std::fs::remove_dir_all(&src);
    }
    Ok(dir)
}
