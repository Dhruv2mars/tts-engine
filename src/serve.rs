//! Background engine. `speak` hands its request to a resident `tts-engine serve` process that keeps the
//! model mapped and the codec and tokenizer loaded, so repeated requests skip setup. The engine exits after
//! `TTE_IDLE_MINUTES` (default 15) without a request, which frees its memory; the next `speak` starts it again.
//! The caller passes its stdin, stdout, stderr and working directory as file descriptors, so the engine reads and
//! writes exactly what an in-process run would. Requests run one at a time.

use crate::store::{Res, Store};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn sock_path() -> PathBuf {
    crate::fetch::home().join("serve.sock")
}

/// Identifies the engine a caller can use: same binary (version and build) and the same TTE_* settings.
fn key() -> String {
    let exe = std::env::current_exe().ok();
    let built = exe.and_then(|e| e.metadata().ok()).and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    let mut env: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("TTE_") && !matches!(k.as_str(), "TTE_UPDATED" | "TTE_NO_UPDATE" | "TTE_UPDATE_MINUTES" | "TTE_SERVE"))
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    env.sort();
    format!("{} {built} {}", env!("CARGO_PKG_VERSION"), env.join(" "))
}

fn idle() -> Duration {
    let m = std::env::var("TTE_IDLE_MINUTES").ok().and_then(|v| v.parse::<f64>().ok()).filter(|m| *m >= 0.0).unwrap_or(15.0);
    Duration::try_from_secs_f64(m * 60.0).unwrap_or(Duration::MAX)
}

// ------------------------------------------------------------------ caller side

/// Runs `speak` in the background engine, starting it when none runs. None: use this process instead
/// (TTE_SERVE=0, no model yet, or the engine could not be reached before it accepted the request).
pub fn speak(args: &[String]) -> Option<Res<()>> {
    if std::env::var("TTE_SERVE").is_ok_and(|v| v == "0") || !crate::fetch::model_dir().join("model.tte").exists() {
        return None;
    }
    let started = std::time::SystemTime::now();
    for _ in 0..3 {
        let conn = match UnixStream::connect(sock_path()) {
            Ok(c) => Some(c).filter(same_user)?,
            // sandboxes that forbid Unix sockets: no engine possible, run here at once
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return None,
            Err(_) => wait_connect(start()?)?,
        };
        match request(conn, "speak", args, started) {
            Some(Reply::Done(r)) => return Some(r),
            Some(Reply::Restart) => continue, // an engine of another build or settings has just exited
            None => continue,                 // it exited before taking the request (idle timeout)
        }
    }
    None
}

/// Stops the background engine; true when one was running.
pub fn stop() -> bool {
    connect().is_some_and(|c| matches!(request(c, "stop", &[], std::time::SystemTime::now()), Some(Reply::Done(_))))
}

/// Connects to the engine, if one runs as this user.
fn connect() -> Option<UnixStream> {
    UnixStream::connect(sock_path()).ok().filter(same_user)
}

/// Whether the other end of `c` runs as this process's user.
fn same_user(c: &UnixStream) -> bool {
    let fd = c.as_raw_fd();
    #[cfg(target_os = "linux")]
    let uid = unsafe {
        let mut cr: libc::ucred = std::mem::zeroed();
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        (libc::getsockopt(fd, libc::SOL_SOCKET, libc::SO_PEERCRED, &mut cr as *mut _ as *mut _, &mut len) == 0).then_some(cr.uid)
    };
    #[cfg(not(target_os = "linux"))]
    let uid = unsafe {
        let (mut uid, mut gid) = (0, 0);
        (libc::getpeereid(fd, &mut uid, &mut gid) == 0).then_some(uid)
    };
    uid == Some(unsafe { libc::getuid() })
}

/// Waits for the engine `child` (or one another caller started) to listen. Gives up as soon as `child` exits
/// without one listening, e.g. where a sandbox forbids the socket.
fn wait_connect(mut child: std::process::Child) -> Option<UnixStream> {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(5) {
        if let Some(c) = connect() { return Some(c); }
        if !matches!(child.try_wait(), Ok(None)) { return connect(); }
        std::thread::sleep(Duration::from_millis(10));
    }
    None
}

fn start() -> Option<std::process::Child> {
    use std::os::unix::process::CommandExt;
    let exe = std::env::current_exe().ok()?;
    let home = crate::fetch::home();
    let log = std::fs::create_dir_all(&home).ok()
        .and_then(|_| std::fs::OpenOptions::new().create(true).append(true).open(home.join("serve.log")).ok());
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("serve").stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null());
    if let Some(f) = log { cmd.stderr(f); } else { cmd.stderr(std::process::Stdio::null()); }
    // its own session: no controlling terminal, so the caller's Ctrl-C or hangup does not reach it
    unsafe { cmd.pre_exec(|| { libc::setsid(); Ok(()) }); }
    cmd.spawn().ok()
}

enum Reply {
    Done(Res<()>),
    Restart,
}

/// Sends a request with this process's stdin, stdout, stderr and working directory. None when the engine
/// closed the connection before accepting it (nothing ran, so the caller may retry).
fn request(conn: UnixStream, cmd: &str, args: &[String], started: std::time::SystemTime) -> Option<Reply> {
    let umask = unsafe { let m = libc::umask(0o022); libc::umask(m); m };
    // when the caller started, so reported times include starting the engine and waiting for it
    let started = started.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs_f64();
    let body = serde_json::json!({"key": key(), "cmd": cmd, "args": args, "umask": umask, "started": started}).to_string();
    let cwd = std::fs::File::open(".").ok()?;
    let fds = [0, 1, 2, cwd.as_raw_fd()];
    send_fds(&conn, &(body.len() as u32).to_le_bytes(), &fds).ok()?;
    (&conn).write_all(body.as_bytes()).ok()?;
    drop(cwd);
    let mut out = String::new();
    let _ = (&conn).read_to_string(&mut out);
    let mut lines = out.lines();
    match lines.next()? {
        "accepted" => {}
        "restart" => {
            // the engine removed its socket and is exiting; let it release its lock first
            std::thread::sleep(Duration::from_millis(50));
            return Some(Reply::Restart);
        }
        l => return Some(Reply::Done(Err(format!("background engine: unexpected reply {l:?}")))),
    }
    let r = match lines.next().and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok()) {
        Some(v) if v["ok"] == true => Ok(()),
        Some(v) => Err(v["error"].as_str().unwrap_or("background engine failed").to_string()),
        None => Err(format!("the background engine stopped during the request (log: {})", crate::fetch::home().join("serve.log").display())),
    };
    Some(Reply::Done(r))
}

// ------------------------------------------------------------------ engine side

/// The connection of the request being served, watched by `watch_caller`.
static CALLER: Mutex<Option<UnixStream>> = Mutex::new(None);

/// Exits the engine when the caller of the running request goes away (Ctrl-C, killed), wherever the request
/// is (generating, or blocked reading the caller's stdin or writing its stdout). The next `speak` starts a
/// fresh engine.
fn watch_caller() {
    loop {
        std::thread::sleep(Duration::from_millis(100));
        let g = CALLER.lock().unwrap();
        let Some(c) = g.as_ref() else { continue };
        let mut p = libc::pollfd { fd: c.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // the caller sends nothing after its request, so readable means closed
        if unsafe { libc::poll(&mut p, 1, 0) } > 0 {
            let _ = std::fs::remove_file(sock_path());
            unsafe { libc::_exit(1) };
        }
    }
}

/// Closes the descriptors above stderr that the process inherited (e.g. a pipe the first caller's parent waits
/// on), so the engine does not hold them open for as long as it runs.
fn close_inherited() {
    let fds: Vec<RawFd> = std::fs::read_dir("/dev/fd").map(|d| d.filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok()).collect()).unwrap_or_default();
    for fd in fds.into_iter().filter(|&fd| fd > 2) {
        unsafe { libc::close(fd) };
    }
}

pub fn serve() -> Res<()> {
    close_inherited();
    // a fixed absolute home: requests change into their caller's directory
    let home = std::path::absolute(crate::fetch::home()).map_err(|e| e.to_string())?;
    std::env::set_var("TTS_ENGINE_HOME", &home);
    std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(home.join("serve.lock")).map_err(|e| e.to_string())?;
    // one engine per home: wait briefly for an exiting one to let go, but leave a live one alone
    let t = Instant::now();
    while unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        if connect().is_some() || t.elapsed() > Duration::from_secs(3) { return Ok(()); }
        std::thread::sleep(Duration::from_millis(10));
    }
    let path = sock_path();
    let _ = std::fs::remove_file(&path);
    let old = unsafe { libc::umask(0o177) }; // socket only for this user
    let listener = UnixListener::bind(&path);
    unsafe { libc::umask(old) };
    let listener = listener.map_err(|e| format!("{}: {e}", path.display()))?;
    let r = serve_on(&listener);
    let _ = std::fs::remove_file(&path);
    if let Err(e) = &r { eprintln!("tts-engine serve: {e}"); }
    drop(lock);
    r
}

fn serve_on(listener: &UnixListener) -> Res<()> {
    let key = key();
    let t = Instant::now();
    let mut store = Store::open(&crate::fetch::model_dir().join("model.tte"))?;
    if std::env::var_os("TTE_HUGEPAGES").is_some() {
        store.make_resident(&crate::pool::Pool::new(crate::cli::threads(None)), |n| crate::cli::ar_tensor(n, false))?;
    }
    let store: &'static Store = Box::leak(Box::new(store)); // freed when the process exits
    let warm = crate::cli::Warm::load(store)?;
    eprintln!("tts-engine serve: {} ready in {:.2}s", env!("CARGO_PKG_VERSION"), t.elapsed().as_secs_f64());
    std::thread::spawn(watch_caller);
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let idle = idle();
    let mut last = Instant::now();
    loop {
        let left = idle.saturating_sub(last.elapsed());
        if left.is_zero() {
            eprintln!("tts-engine serve: idle for {:.1} min, exiting", idle.as_secs_f64() / 60.0);
            return Ok(());
        }
        let mut p = libc::pollfd { fd: listener.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        if unsafe { libc::poll(&mut p, 1, left.as_millis().min(i32::MAX as u128) as i32) } <= 0 { continue; }
        let Ok((conn, _)) = listener.accept() else { continue };
        let _ = conn.set_nonblocking(false);
        let exit = handle(conn, &key, store, &warm);
        last = Instant::now();
        if exit { return Ok(()); }
    }
}

/// Serves one connection; true when the engine should exit.
fn handle(conn: UnixStream, key: &str, store: &Store, warm: &crate::cli::Warm) -> bool {
    if !same_user(&conn) { return false; }
    let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
    let Some((req, fds)) = read_request(&conn) else { return false };
    let _ = conn.set_read_timeout(None);
    let reply = |s: &str| { let _ = (&conn).write_all(s.as_bytes()); };
    if req["key"] != key || req["cmd"] == "stop" {
        // another build or other settings (or a stop): exit, so the caller can start a fitting engine
        let _ = std::fs::remove_file(sock_path());
        reply(if req["cmd"] == "stop" { "accepted\n{\"ok\":true}\n" } else { "restart\n" });
        return true;
    }
    if req["cmd"] != "speak" || fds.len() != 4 {
        reply("accepted\n{\"error\":\"bad request\"}\n");
        return false;
    }
    let args: Vec<String> = req["args"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
    let umask = req["umask"].as_u64().unwrap_or(0o022) as libc::mode_t & 0o777;
    let waited = req["started"].as_f64().and_then(|s| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok().map(|n| n.as_secs_f64() - s));
    let t_start = waited.filter(|w| (0.0..3600.0).contains(w)).and_then(|w| Instant::now().checked_sub(Duration::from_secs_f64(w))).unwrap_or_else(Instant::now);
    reply("accepted\n");
    *CALLER.lock().unwrap() = conn.try_clone().ok();
    let old = unsafe { libc::umask(umask) };
    let r = with_caller_io(&fds, || crate::cli::speak_with(&args, Some((store, warm, t_start))));
    unsafe { libc::umask(old) };
    *CALLER.lock().unwrap() = None;
    let line = match r {
        Ok(()) => "{\"ok\":true}".to_string(),
        Err(e) => serde_json::json!({"error": e}).to_string(),
    };
    reply(&format!("{line}\n"));
    false
}

/// Runs `f` with the caller's stdin, stdout, stderr and working directory in place of this process's.
fn with_caller_io<T>(fds: &[OwnedFd], f: impl FnOnce() -> Res<T>) -> Res<T> {
    let here = std::fs::File::open(".").map_err(|e| e.to_string())?;
    let saved: Vec<RawFd> = (0..3).map(|i| unsafe { libc::dup(i) }).collect();
    if saved.iter().any(|&s| s < 0) {
        saved.iter().filter(|&&s| s >= 0).for_each(|&s| unsafe { libc::close(s); });
        return Err("dup failed".into());
    }
    let ok = (0..3).all(|i| unsafe { libc::dup2(fds[i].as_raw_fd(), i as RawFd) } >= 0) && unsafe { libc::fchdir(fds[3].as_raw_fd()) } == 0;
    let r = if ok { f() } else { Err("could not take over the caller's terminal or directory".into()) };
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    for (i, &s) in saved.iter().enumerate() {
        unsafe { libc::dup2(s, i as RawFd); libc::close(s); }
    }
    unsafe { libc::fchdir(here.as_raw_fd()); }
    r
}

fn read_request(conn: &UnixStream) -> Option<(serde_json::Value, Vec<OwnedFd>)> {
    let mut len = [0u8; 4];
    let (n, fds) = recv_fds(conn, &mut len).ok()?;
    if n < 4 { (&*conn).read_exact(&mut len[n..]).ok()?; }
    let len = u32::from_le_bytes(len) as usize;
    if len > 64 << 20 { return None; }
    let mut body = vec![0u8; len];
    (&*conn).read_exact(&mut body).ok()?;
    Some((serde_json::from_slice(&body).ok()?, fds))
}

// ------------------------------------------------------------------ descriptor passing (SCM_RIGHTS)

const MAX_FDS: usize = 4;

fn send_fds(conn: &UnixStream, data: &[u8], fds: &[RawFd]) -> std::io::Result<()> {
    assert!(fds.len() <= MAX_FDS && !data.is_empty());
    let mut cbuf = [0u64; 8]; // aligned room for CMSG_SPACE(4 fds)
    let fd_bytes = std::mem::size_of_val(fds) as u32;
    unsafe {
        let mut iov = libc::iovec { iov_base: data.as_ptr() as *mut _, iov_len: data.len() };
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr() as *mut _;
        msg.msg_controllen = libc::CMSG_SPACE(fd_bytes) as _;
        let c = libc::CMSG_FIRSTHDR(&msg);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(fd_bytes) as _;
        std::ptr::copy_nonoverlapping(fds.as_ptr(), libc::CMSG_DATA(c) as *mut RawFd, fds.len());
        let n = libc::sendmsg(conn.as_raw_fd(), &msg, 0);
        if n < 0 { return Err(std::io::Error::last_os_error()); }
        (&*conn).write_all(&data[n as usize..])
    }
}

fn recv_fds(conn: &UnixStream, buf: &mut [u8]) -> std::io::Result<(usize, Vec<OwnedFd>)> {
    let mut cbuf = [0u64; 8];
    let mut fds = Vec::new();
    unsafe {
        let mut iov = libc::iovec { iov_base: buf.as_mut_ptr() as *mut _, iov_len: buf.len() };
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf.as_mut_ptr() as *mut _;
        msg.msg_controllen = std::mem::size_of_val(&cbuf) as _;
        let n = libc::recvmsg(conn.as_raw_fd(), &mut msg, 0);
        if n < 0 { return Err(std::io::Error::last_os_error()); }
        let mut c = libc::CMSG_FIRSTHDR(&msg);
        while !c.is_null() {
            if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                let count = ((*c).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / std::mem::size_of::<RawFd>();
                let p = libc::CMSG_DATA(c) as *const RawFd;
                for i in 0..count {
                    let fd = p.add(i).read_unaligned();
                    libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
                    fds.push(OwnedFd::from_raw_fd(fd));
                }
            }
            c = libc::CMSG_NXTHDR(&msg, c);
        }
        Ok((n as usize, fds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_descriptors() {
        let (a, b) = UnixStream::pair().unwrap();
        let (r, w) = UnixStream::pair().unwrap();
        send_fds(&a, b"hi!!", &[w.as_raw_fd()]).unwrap();
        let mut buf = [0u8; 4];
        let (n, fds) = recv_fds(&b, &mut buf).unwrap();
        assert_eq!((n, &buf), (4, b"hi!!"));
        assert_eq!(fds.len(), 1);
        let mut got = std::fs::File::from(fds.into_iter().next().unwrap());
        got.write_all(b"via passed fd").unwrap();
        drop((got, w));
        let mut s = String::new();
        (&r).read_to_string(&mut s).unwrap();
        assert_eq!(s, "via passed fd");
    }
}
