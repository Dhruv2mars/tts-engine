//! Self-update. Release binaries (built with TTE_SELF_UPDATE set) check the published version before a command
//! runs, at most once every TTE_UPDATE_MINUTES (default 1440, once a day; 0 = every run). When a newer release exists they install its binary for this target over this
//! one (SHA-256 checked against the release's SHA256SUMS) and run the command again with it. Offline or failed
//! checks never stop the command. TTE_NO_UPDATE=1 turns it off; `tts-engine update` checks now.

use crate::store::Res;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;

const HF: &str = "https://huggingface.co/Dhruv2mars/tts-engine/resolve";
const HF_RAW: &str = "https://huggingface.co/Dhruv2mars/tts-engine/raw";
const GH: &str = "https://github.com/Dhruv2mars/tts-engine/releases";
/// How often to check: a check costs one HTTPS request, which can take seconds through a sandbox proxy.
fn interval() -> Duration {
    let m = std::env::var("TTE_UPDATE_MINUTES").ok().and_then(|v| v.parse::<f64>().ok()).filter(|m| *m >= 0.0).unwrap_or(1440.0);
    Duration::try_from_secs_f64(m * 60.0).unwrap_or(Duration::from_secs(24 * 3600))
}

/// Whether this binary updates itself (release build, not turned off, not just updated).
pub fn enabled() -> bool {
    option_env!("TTE_SELF_UPDATE").is_some() && std::env::var_os("TTE_NO_UPDATE").is_none() && std::env::var_os("TTE_UPDATED").is_none()
}

/// The release archive name for this build, as published (tts-engine-<target>.tar.gz).
fn archive() -> Option<String> {
    let os = match std::env::consts::OS {
        "linux" => if cfg!(target_env = "musl") { "unknown-linux-musl" } else { "unknown-linux-gnu" },
        "macos" => "apple-darwin",
        _ => return None,
    };
    let arch = std::env::consts::ARCH;
    matches!(arch, "x86_64" | "aarch64").then(|| format!("tts-engine-{arch}-{os}.tar.gz"))
}

fn parse_version(s: &str) -> Option<(u64, u64, u64)> {
    let mut it = s.trim().trim_start_matches('v').split('.').map(|p| p.parse::<u64>().ok());
    let v = (it.next()??, it.next()??, it.next()??);
    it.next().is_none().then_some(v)
}

fn get(url: &str, timeout: Duration) -> Res<Vec<u8>> {
    let resp = crate::fetch::agent().get(url).header("User-Agent", "tts-engine").config().timeout_global(Some(timeout)).build()
        .call().map_err(|e| format!("{url}: {e}"))?;
    resp.into_body().with_config().limit(256 << 20).read_to_vec().map_err(|e| format!("{url}: {e}"))
}

/// The newest published release: (tag, URLs of directories holding its files, to try in order).
fn latest() -> Res<(String, Vec<String>)> {
    // generous (a sandbox proxy was measured at 4-8 s per HTTPS connection), but 20 s in all
    let quick = Duration::from_secs(14);
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let tag = |b: Vec<u8>| String::from_utf8_lossy(&b).trim().to_string();
    if let Ok(base) = std::env::var("TTE_UPDATE_URL") {
        let base = base.trim_end_matches('/').to_string();
        return Ok((tag(get(&format!("{base}/VERSION"), quick)?), vec![base]));
    }
    // raw/ serves the small file directly (resolve/ redirects: a second round trip through the proxy)
    let t = match get(&format!("{HF_RAW}/main/VERSION"), quick) {
        Ok(b) => tag(b),
        Err(e) => tag(get(&format!("{GH}/latest/download/VERSION"), deadline.saturating_duration_since(std::time::Instant::now()).max(Duration::from_secs(1))).map_err(|g| format!("{e}; {g}"))?),
    };
    let bases = vec![format!("{HF}/{t}"), format!("{GH}/download/{t}")];
    Ok((t, bases))
}

fn stamp() -> PathBuf {
    crate::fetch::home().join("update-check")
}

/// Checks for a newer release (unless one was checked within the interval, or `force`) and installs it.
/// Returns the new version and the path of the replaced binary.
pub fn check(force: bool) -> Res<Option<(String, PathBuf)>> {
    let st = stamp();
    if !force && std::fs::metadata(&st).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < interval()) {
        return Ok(None);
    }
    if let Some(d) = st.parent() { let _ = std::fs::create_dir_all(d); }
    // one updater at a time: automatic checks skip while another runs (the next check catches up)
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(st.with_file_name("update.lock")).map_err(|e| e.to_string())?;
    if unsafe { libc::flock(std::os::fd::AsRawFd::as_raw_fd(&lock), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return if force { Err("another tts-engine is updating right now; run tts-engine update again in a moment".into()) } else { Ok(None) };
    }
    if !force && std::fs::metadata(&st).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < interval()) {
        return Ok(None); // checked by the updater that held the lock
    }
    let _ = std::fs::write(&st, b""); // records the attempt, so an offline machine is not slowed on every run
    let (tag, bases) = latest()?;
    let (new, cur) = (parse_version(&tag).ok_or_else(|| format!("bad published version {tag:?}"))?, parse_version(env!("CARGO_PKG_VERSION")).unwrap());
    if new <= cur {
        return Ok(None);
    }
    let name = archive().ok_or("no prebuilt binary for this platform")?;
    let mut errs = Vec::new();
    let tgz = bases.iter().find_map(|base| download(base, &name).map_err(|e| errs.push(e)).ok()).ok_or_else(|| errs.join("; "))?;
    let exe = std::env::current_exe().and_then(|p| p.canonicalize()).map_err(|e| e.to_string())?;
    install(&tgz, &exe, &tag)?;
    Ok(Some((tag, exe)))
}

/// Downloads `name` from `base` and checks it against the SHA256SUMS there.
fn download(base: &str, name: &str) -> Res<Vec<u8>> {
    let sums = String::from_utf8_lossy(&get(&format!("{base}/SHA256SUMS"), Duration::from_secs(20))?).into_owned();
    let want = sums.lines().find_map(|l| {
        let (h, f) = l.split_once(char::is_whitespace)?;
        (f.trim().trim_start_matches('*') == name).then(|| h.to_string())
    }).ok_or_else(|| format!("{name} is not in {base}/SHA256SUMS"))?;
    let tgz = get(&format!("{base}/{name}"), Duration::from_secs(300))?;
    if format!("{:x}", Sha256::digest(&tgz)) != want {
        return Err(format!("{base}/{name}: SHA-256 mismatch"));
    }
    Ok(tgz)
}

/// Puts the archive's tts-engine binary in place of `exe` after checking that it runs and reports `tag`.
fn install(tgz: &[u8], exe: &Path, tag: &str) -> Res<()> {
    use std::io::Read;
    use std::os::unix::fs::PermissionsExt;
    let mut bin = None;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(tgz));
    for e in ar.entries().map_err(|e| e.to_string())? {
        let mut e = e.map_err(|e| e.to_string())?;
        if e.path().map_err(|e| e.to_string())?.as_os_str() == "tts-engine" {
            let mut v = Vec::new();
            e.read_to_end(&mut v).map_err(|e| e.to_string())?;
            bin = Some(v);
        }
    }
    let bin = bin.ok_or("the release archive has no tts-engine binary")?;
    let tmp = exe.with_file_name(format!(".tts-engine-update-{}", std::process::id()));
    let r = (|| -> Res<()> {
        std::fs::write(&tmp, &bin).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        let out = std::process::Command::new(&tmp).arg("--version").env("TTE_NO_UPDATE", "1").output().map_err(|e| format!("new binary does not run: {e}"))?;
        let v = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() || parse_version(v.trim().trim_start_matches("tts-engine ")) != parse_version(tag) {
            return Err(format!("new binary reports {:?}, expected {tag}", v.trim()));
        }
        std::fs::rename(&tmp, exe).map_err(|e| format!("{}: {e}", exe.display()))
    })();
    if r.is_err() { let _ = std::fs::remove_file(&tmp); }
    r
}

/// Before a command: updates when a newer release is out, then runs the same command line with the new binary
/// (this call does not return then). Problems are reported in one line and the command runs as it is.
pub fn before_command() {
    if !enabled() { return; }
    match check(false) {
        Ok(Some((tag, exe))) => {
            use std::os::unix::process::CommandExt;
            eprintln!("tts-engine: updated {} -> {}", env!("CARGO_PKG_VERSION"), tag.trim_start_matches('v'));
            // (current_exe() would now name the replaced file, which Linux reports as deleted)
            let e = std::process::Command::new(exe).args(std::env::args_os().skip(1)).env("TTE_UPDATED", &tag).exec();
            eprintln!("tts-engine: could not start the updated binary ({e}); continuing with this one");
        }
        Ok(None) => {}
        Err(e) => if std::env::var_os("TTE_TRACE").is_some() { eprintln!("tts-engine: update check: {e}") },
    }
}

/// `tts-engine update`: checks now and reports.
pub fn update_cmd() -> Res<()> {
    if option_env!("TTE_SELF_UPDATE").is_none() {
        return Err("this build does not update itself (built from source); reinstall with the install script for updates".into());
    }
    let r = check(true)?;
    println!("{}", serde_json::json!({"ok": true, "version": r.as_ref().map(|(t, _)| t.trim_start_matches('v')).unwrap_or(env!("CARGO_PKG_VERSION")), "updated": r.is_some()}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert_eq!(parse_version("v0.10.2\n"), Some((0, 10, 2)));
        assert_eq!(parse_version("0.2.0"), Some((0, 2, 0)));
        assert!(parse_version("v0.3.0") > parse_version("v0.2.9"));
        assert_eq!(parse_version("v1.2"), None);
        assert_eq!(parse_version("v1.2.3.4"), None);
        assert!(archive().is_some());
    }
}
