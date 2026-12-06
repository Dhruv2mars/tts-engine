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

/// An HTTP agent set up like curl: the first usable proxy of https_proxy, then all_proxy (SOCKS skipped: not
/// built in), with NO_PROXY honoured, and the CA file in SSL_CERT_FILE trusted on top of the system bundle
/// (sandboxes whose proxy re-signs TLS put their CA there).
pub fn agent() -> ureq::Agent {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut cfg = ureq::Agent::config_builder().proxy(env_proxy());
    if let Some(f) = env_values("ssl_cert_file").next() {
        let mut pem = std::fs::read(&f).unwrap_or_default();
        for sys in ["/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/cert.pem"] {
            if let Ok(b) = std::fs::read(sys) { pem.push(b'\n'); pem.extend(b); break; }
        }
        let certs: Vec<_> = ureq::tls::parse_pem(&pem).filter_map(|i| match i { Ok(ureq::tls::PemItem::Certificate(c)) => Some(c), _ => None }).collect();
        if !certs.is_empty() {
            cfg = cfg.tls_config(ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::new_with_certs(&certs)).build());
        }
    }
    cfg.build().new_agent()
}

/// Non-empty values of an environment variable, lower-case name first.
fn env_values(name: &str) -> impl Iterator<Item = String> {
    values_in(&|k| std::env::var(k).ok(), name)
}

/// Non-empty values of a variable read through `var`, lower-case name first.
fn values_in(var: &dyn Fn(&str) -> Option<String>, name: &str) -> std::vec::IntoIter<String> {
    [name.to_string(), name.to_uppercase()].iter().filter_map(|k| var(k)).filter(|v| !v.trim().is_empty()).collect::<Vec<_>>().into_iter()
}

/// Whether a proxy URL's explicit port, if any, is a valid port number.
fn port_ok(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    let tail = host.rsplit_once(']').map_or(host, |(_, t)| t); // after an IPv6 literal
    tail.rsplit_once(':').is_none_or(|(_, p)| p.parse::<u16>().is_ok_and(|n| n > 0))
}

fn env_proxy() -> Option<ureq::Proxy> {
    proxy_from(&|k| std::env::var(k).ok())
}

/// The proxy, with its NO_PROXY list, that the variables read through `var` select.
fn proxy_from(var: &dyn Fn(&str) -> Option<String>) -> Option<ureq::Proxy> {
    use ureq::ProxyProtocol::{Http, Https};
    // like curl: the first non-empty list; "example.com" covers the domain and its subdomains
    let bypass: Vec<String> = values_in(var, "no_proxy").next().unwrap_or_default().split(',').map(str::trim).filter(|s| !s.is_empty())
        .flat_map(|e| match e.trim_start_matches('*').trim_start_matches('.') {
            "" => vec![e.to_string()], // "*"
            d => vec![d.to_string(), format!(".{d}")],
        })
        .collect();
    values_in(var, "https_proxy").chain(values_in(var, "all_proxy")).find_map(|p| {
        if !port_ok(&p) { return None; }
        let px = ureq::Proxy::new(&p).ok().filter(|px| matches!(px.protocol(), Http | Https))?;
        let mut b = ureq::Proxy::builder(px.protocol()).host(px.host()).port(px.port());
        if let Some(u) = px.username() { b = b.username(u); }
        if let Some(pw) = px.password() { b = b.password(pw); }
        for n in &bypass { b = b.no_proxy(n); }
        b.build().ok()
    })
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
    let url = format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{name}");
    let mut req = agent().get(&url).header("User-Agent", "tts-engine");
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

#[cfg(test)]
mod tests {
    #[test]
    fn proxy_ports() {
        assert!(super::port_ok("http://127.0.0.1:35205"));
        assert!(super::port_ok("http://user:pw@proxy.example"));
        assert!(super::port_ok("http://[::1]:8080/"));
        assert!(!super::port_ok("http://127.0.0.1:65536"));
        assert!(!super::port_ok("http://user:pw@[::1]:0"));
        assert!(!super::port_ok("http://proxy.example:65536?tag=@foo"));
    }

    /// Where a request to `url` goes under `env`: the proxy's "host:port", or None for a direct connection.
    fn route(env: &[(&str, &str)], url: &str) -> Option<String> {
        let px = super::proxy_from(&|k| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))?;
        let uri: ureq::http::Uri = url.parse().unwrap();
        (!px.is_no_proxy(&uri)).then(|| format!("{}:{}", px.host(), px.port()))
    }

    type Case = (&'static [(&'static str, &'static str)], &'static str, Option<&'static str>);

    /// Proxy selection and NO_PROXY bypass, matched against curl (cases from the Sol reviews of 0.3.1).
    #[test]
    fn proxy_routes() {
        const P: &str = "http://proxy.example:3128";
        const VIA_P: Option<&str> = Some("proxy.example:3128");
        const VIA_ALL: Option<&str> = Some("all.example:8080");
        let cases: &[Case] = &[
            (&[], "https://example.com/", None),
            (&[("https_proxy", P)], "https://example.com/", VIA_P),
            // per-host NO_PROXY entries
            (&[("https_proxy", P), ("NO_PROXY", "127.0.0.1")], "https://127.0.0.1:8000/", None),
            (&[("https_proxy", P), ("NO_PROXY", "127.0.0.1")], "https://example.com/", VIA_P),
            // "example.com" covers its subdomains; ".example.com" covers the apex too
            (&[("https_proxy", P), ("NO_PROXY", "example.com")], "https://cdn.example.com/", None),
            (&[("https_proxy", P), ("NO_PROXY", "example.com")], "https://notexample.com/", VIA_P),
            (&[("https_proxy", P), ("no_proxy", ".example.com")], "https://example.com/", None),
            (&[("https_proxy", P), ("no_proxy", ".example.com")], "https://cdn.example.com/", None),
            // the first non-empty list wins: no_proxy=localhost hides NO_PROXY=*
            (&[("https_proxy", P), ("no_proxy", "localhost"), ("NO_PROXY", "*")], "https://example.com/", VIA_P),
            (&[("https_proxy", P), ("NO_PROXY", "*")], "https://example.com/", None),
            // an empty or unusable proxy falls through to the next one
            (&[("https_proxy", ""), ("HTTPS_PROXY", P)], "https://example.com/", VIA_P),
            (&[("HTTPS_PROXY", "invalid://proxy.example"), ("ALL_PROXY", "http://all.example:8080")], "https://example.com/", VIA_ALL),
            (&[("HTTPS_PROXY", "http://proxy.example:65536"), ("ALL_PROXY", "http://all.example:8080")], "https://example.com/", VIA_ALL),
            (&[("HTTPS_PROXY", "http://proxy.example:65536?tag=@foo"), ("ALL_PROXY", "http://all.example:8080")], "https://example.com/", VIA_ALL),
        ];
        let bad: Vec<String> = cases.iter()
            .map(|(env, url, want)| (env, url, want, route(env, url)))
            .filter(|(_, _, want, got)| got.as_deref() != **want)
            .map(|(env, url, want, got)| format!("{env:?} {url}: want {want:?}, got {got:?}"))
            .collect();
        assert!(bad.is_empty(), "{} route(s) differ from curl:\n{}", bad.len(), bad.join("\n"));
    }
}
