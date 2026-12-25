//! HTTPS GETs for mods, made by the host sockets helper ([`crate::host_sockets`]) on the
//! machine's network with curl, as PengVIn makes its own requests.
//!
//! The title hands the helper one request message ([`Get::encode`]) with one end of a socket pair
//! of its own attached. The helper answers on that socket: a head message (errno `i32`, status
//! `u32`, flags `u32`, body length `u64`, little-endian), then the body in messages of at most
//! [`CHUNK`] bytes. The title closing its end cancels the request: curl is stopped and nothing
//! more is sent.

use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::programs::{receive, send};

/// The most body bytes a request may keep.
pub const MOST_BODY: u64 = 16 << 20;
/// The longest URL.
pub const MOST_URL: usize = 8 << 10;
/// The most header bytes.
pub const MOST_HEADERS: usize = 16 << 10;
/// The longest a request may take.
pub const MOST_TIMEOUT_MS: u32 = 120_000;
/// The longest body message.
pub const CHUNK: usize = 64 << 10;

const TAG: [u8; 4] = *b"GET\0";
/// Tag, timeout, connect timeout, body cap, URL length, headers length.
const FIXED: usize = 4 + 4 + 4 + 8 + 4 + 4;
/// The longest request message.
pub const MOST_REQUEST: usize = FIXED + MOST_URL + MOST_HEADERS;
const HEAD: usize = 4 + 4 + 4 + 8;

/// The body was longer than the request's cap and is cut there.
pub const TRUNCATED: u32 = 1 << 0;

/// One GET.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Get {
    url: String,
    /// `Name: value` lines.
    headers: Vec<String>,
    timeout_ms: u32,
    connect_timeout_ms: u32,
    body_cap: u64,
}

impl Get {
    /// A GET of the `https://` `url` with `headers` (`Name: value` lines ended by `\r\n` or
    /// `\n`), giving up after `timeout_ms` in all and after `connect_timeout_ms` to resolve and
    /// connect (0: `timeout_ms`), keeping at most `body_cap` body bytes; `None` when any of them
    /// is out of bounds or not well formed.
    pub fn new(url: &str, headers: &str, timeout_ms: u32, connect_timeout_ms: u32, body_cap: u64) -> Option<Get> {
        let https = url.get(..8).is_some_and(|scheme| scheme.eq_ignore_ascii_case("https://"));
        (https && url.len() > 8).then_some(())?;
        Get::any_scheme(url, headers, timeout_ms, connect_timeout_ms, body_cap)
    }

    fn any_scheme(url: &str, headers: &str, timeout_ms: u32, connect_timeout_ms: u32, body_cap: u64) -> Option<Get> {
        let connect_timeout_ms = if connect_timeout_ms == 0 { timeout_ms } else { connect_timeout_ms };
        let bounded = (1..=MOST_TIMEOUT_MS).contains(&timeout_ms)
            && (1..=timeout_ms).contains(&connect_timeout_ms)
            && (1..=MOST_BODY).contains(&body_cap)
            && url.len() <= MOST_URL
            && headers.len() <= MOST_HEADERS;
        if !bounded || !url.bytes().all(|b| b.is_ascii_graphic()) {
            return None;
        }
        let headers = headers
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
            .filter(|line| !line.is_empty())
            .map(|line| header_line(line).map(str::to_owned))
            .collect::<Option<Vec<_>>>()?;
        Some(Get { url: url.to_owned(), headers, timeout_ms, connect_timeout_ms, body_cap })
    }

    /// The request message.
    pub fn encode(&self) -> Vec<u8> {
        let headers = self.headers.iter().fold(String::new(), |all, line| all + line + "\n");
        let mut out = Vec::with_capacity(FIXED + self.url.len() + headers.len());
        out.extend_from_slice(&TAG);
        out.extend_from_slice(&self.timeout_ms.to_le_bytes());
        out.extend_from_slice(&self.connect_timeout_ms.to_le_bytes());
        out.extend_from_slice(&self.body_cap.to_le_bytes());
        out.extend_from_slice(&(self.url.len() as u32).to_le_bytes());
        out.extend_from_slice(&(headers.len() as u32).to_le_bytes());
        out.extend_from_slice(self.url.as_bytes());
        out.extend_from_slice(headers.as_bytes());
        out
    }

    /// Whether `message` is a request message rather than another kind.
    pub fn is_request(message: &[u8]) -> bool {
        message.len() >= FIXED && message[..4] == TAG
    }

    /// The request in `message`, checked as [`Get::new`] checks it but for the scheme, which
    /// curl's protocols decide.
    pub fn decode(message: &[u8]) -> Option<Get> {
        if !Get::is_request(message) {
            return None;
        }
        let u32_at = |at: usize| u32::from_le_bytes(message[at..at + 4].try_into().unwrap());
        let body_cap = u64::from_le_bytes(message[12..20].try_into().unwrap());
        let (url_len, headers_len) = (u32_at(20) as usize, u32_at(24) as usize);
        if message.len() != FIXED.checked_add(url_len)?.checked_add(headers_len)? {
            return None;
        }
        let url = std::str::from_utf8(&message[FIXED..FIXED + url_len]).ok()?;
        let headers = std::str::from_utf8(&message[FIXED + url_len..]).ok()?;
        Get::any_scheme(url, headers, u32_at(4), u32_at(8), body_cap)
    }
}

/// `line` when it is `Name: value` with a token name and a value of no control bytes but tabs.
fn header_line(line: &str) -> Option<&str> {
    let (name, value) = line.split_once(':')?;
    let token = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
    let name_ok = !name.is_empty() && name.bytes().all(token);
    let value_ok = value.bytes().all(|b| b == b'\t' || !b.is_ascii_control());
    (name_ok && value_ok).then_some(line)
}

/// What a GET came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    /// 0, or the errno it failed with.
    pub error: i32,
    /// The last HTTP status received; 0 when it failed.
    pub status: u32,
    /// [`TRUNCATED`].
    pub flags: u32,
    pub body: Vec<u8>,
}

impl Answer {
    fn failed(errno: i32) -> Answer {
        Answer { error: errno, status: 0, flags: 0, body: Vec::new() }
    }
}

/// How the helper runs curl.
pub struct Curl {
    pub program: &'static str,
    /// curl's `--proto` and `--proto-redir`.
    pub protocols: &'static str,
}

/// curl from the `PATH`, HTTPS only, redirects too.
pub const CURL: Curl = Curl { program: "curl", protocols: "=https" };

/// The errno for curl's exit `code`.
fn errno_of(code: i32) -> i32 {
    match code {
        3 => libc::EINVAL,
        5 | 6 => libc::EHOSTUNREACH,
        7 => libc::ECONNREFUSED,
        28 => libc::ETIMEDOUT,
        47 => libc::ELOOP,
        52 | 55 | 56 => libc::ECONNRESET,
        1 | 8 | 16 | 35 | 53 | 54 | 58 | 59 | 60 | 64 | 66 | 77 | 80 | 82 | 83 | 90 | 91 | 92 | 98 => libc::EPROTO,
        _ => libc::EIO,
    }
}

/// The status of the last response head in curl's dumped `heads` (one per redirect).
fn last_status(heads: &[u8]) -> Option<u32> {
    String::from_utf8_lossy(heads)
        .lines()
        .rfind(|line| line.starts_with("HTTP/"))
        .and_then(|line| line.split_whitespace().nth(1)?.parse().ok())
}

fn seconds(ms: u32) -> String {
    format!("{}.{:03}", ms / 1000, ms % 1000)
}

/// Makes `get` with `curl`; `None` once anything happens on `cancel`, the title's end, which
/// sends nothing: it closed.
pub fn run(curl: &Curl, get: &Get, cancel: RawFd) -> Option<Answer> {
    let mut child = match Command::new(curl.program)
        // `--globoff`: the URL is one request as written; curl would read `[..]`/`{..}` as globs.
        .args(["-q", "--silent", "--globoff", "--location", "--max-redirs", "10"])
        .args(["--proto", curl.protocols, "--proto-redir", curl.protocols])
        .args(["--connect-timeout", &seconds(get.connect_timeout_ms), "--max-time", &seconds(get.timeout_ms)])
        // No User-Agent unless the request gives one; the heads go to stderr as they come.
        .args(["--user-agent", "", "--dump-header", "/dev/stderr", "--header", "@-", "--url", &get.url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Some(Answer::failed(libc::ENOSYS)),
        Err(e) => return Some(Answer::failed(e.raw_os_error().unwrap_or(libc::EIO))),
    };
    if let Some(mut stdin) = child.stdin.take() {
        for line in &get.headers {
            let _ = writeln!(stdin, "{line}");
        }
    }
    let heads = child.stderr.take().map(|mut stderr| {
        std::thread::spawn(move || {
            let mut heads = Vec::new();
            let _ = stderr.by_ref().take(1 << 20).read_to_end(&mut heads);
            heads
        })
    });
    let mut stdout = child.stdout.take()?;
    let mut body = Vec::new();
    let mut truncated = false;
    let mut cancelled = false;
    let mut ended = false;
    let give_up = Instant::now() + Duration::from_millis(u64::from(get.timeout_ms)) + Duration::from_secs(5);
    let mut buf = vec![0u8; CHUNK];
    loop {
        let left = give_up.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        let mut fds = [
            libc::pollfd { fd: stdout.as_raw_fd(), events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: cancel, events: libc::POLLIN, revents: 0 },
        ];
        // SAFETY: `fds` lives for the call.
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), 2, left.as_millis().min(i32::MAX as u128) as i32) };
        if ready < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if fds[1].revents != 0 {
            cancelled = true;
            break;
        }
        if fds[0].revents == 0 {
            continue;
        }
        match stdout.read(&mut buf) {
            Ok(0) => {
                ended = true;
                break;
            }
            Ok(n) => {
                body.extend_from_slice(&buf[..n]);
                if body.len() as u64 > get.body_cap {
                    body.truncate(get.body_cap as usize);
                    truncated = true;
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    // Its output ended: it is done or about to be. Otherwise it is stopped.
    if !ended {
        let _ = child.kill();
    }
    let code = child.wait().ok().and_then(|status| status.code());
    let heads = heads.and_then(|reading| reading.join().ok()).unwrap_or_default();
    if cancelled {
        return None;
    }
    let status = last_status(&heads);
    Some(match (truncated, code, status) {
        (true, _, Some(status)) => Answer { error: 0, status, flags: TRUNCATED, body },
        (false, Some(0), Some(status)) => Answer { error: 0, status, flags: 0, body },
        (false, Some(0), None) => Answer::failed(libc::EPROTO),
        (false, Some(code), _) => Answer::failed(errno_of(code)),
        // Killed past its own time limit, or a body past the cap before any head.
        _ => Answer::failed(libc::ETIMEDOUT),
    })
}

/// Sends `answer` on `socket`, the title's end of the request.
pub fn send_answer(socket: RawFd, answer: &Answer) -> io::Result<()> {
    let mut head = [0u8; HEAD];
    head[..4].copy_from_slice(&answer.error.to_le_bytes());
    head[4..8].copy_from_slice(&answer.status.to_le_bytes());
    head[8..12].copy_from_slice(&answer.flags.to_le_bytes());
    head[12..].copy_from_slice(&(answer.body.len() as u64).to_le_bytes());
    send(socket, &head, None)?;
    for chunk in answer.body.chunks(CHUNK) {
        send(socket, chunk, None)?;
    }
    Ok(())
}

/// Reads an answer sent by [`send_answer`] from `socket`; an error when the other end closed
/// before it was all sent or sent something else.
pub fn receive_answer(socket: RawFd) -> io::Result<Answer> {
    let gone = || io::Error::new(io::ErrorKind::UnexpectedEof, "the request's answer was cut short");
    let mut head = [0u8; HEAD + 1];
    let (got, _) = receive(socket, &mut head, 0)?;
    if got != HEAD {
        return Err(gone());
    }
    let len = u64::from_le_bytes(head[12..HEAD].try_into().unwrap());
    if len > MOST_BODY {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a body past the most a request keeps"));
    }
    let mut body = Vec::with_capacity(len as usize);
    let mut chunk = vec![0u8; CHUNK + 1];
    while (body.len() as u64) < len {
        let (got, _) = receive(socket, &mut chunk, 0)?;
        if got == 0 || got > CHUNK || body.len() as u64 + got as u64 > len {
            return Err(gone());
        }
        body.extend_from_slice(&chunk[..got]);
    }
    Ok(Answer {
        error: i32::from_le_bytes(head[..4].try_into().unwrap()),
        status: u32::from_le_bytes(head[4..8].try_into().unwrap()),
        flags: u32::from_le_bytes(head[8..12].try_into().unwrap()),
        body,
    })
}
