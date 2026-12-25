use std::borrow::Cow;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Maximum queued log bytes held in memory before excess lines are dropped with a summary count
/// instead of blocking title threads on stalled disk writeback (#1898 / P193).
const MAX_PENDING_BYTES: usize = 4 * 1024 * 1024;

/// Upper bound on how long [`flush`] waits for the writer thread to drain before returning.
const FLUSH_TIMEOUT: Duration = Duration::from_secs(2);

struct QueueState {
    pending: Vec<u8>,
    dropped_lines: u64,
    writing: bool,
    started: bool,
    closed: bool,
}

struct AsyncLogInner {
    max_pending: usize,
    state: Mutex<QueueState>,
    /// Dedicated sink lock held by `worker_loop` during writes and by post-shutdown / fallback
    /// direct writers so concurrent threads never race and drop a line.
    sink: Mutex<Box<dyn Write + Send>>,
    work_cv: Condvar,
    drained_cv: Condvar,
    handle: Mutex<Option<JoinHandle<()>>>,
    has_pending: AtomicBool,
    pending_bytes: AtomicUsize,
    started_flag: AtomicBool,
    /// Whether the writer thread may start. Until it may, lines are written on the calling thread,
    /// so a process that must stay single-threaded (to `unshare` its network) can still log.
    may_start: AtomicBool,
}

impl AsyncLogInner {
    fn with_start(sink: Box<dyn Write + Send>, max_pending: usize, may_start: bool) -> Arc<Self> {
        Arc::new(Self {
            max_pending,
            state: Mutex::new(QueueState {
                pending: Vec::new(),
                dropped_lines: 0,
                writing: false,
                started: false,
                closed: false,
            }),
            sink: Mutex::new(sink),
            work_cv: Condvar::new(),
            drained_cv: Condvar::new(),
            handle: Mutex::new(None),
            has_pending: AtomicBool::new(false),
            pending_bytes: AtomicUsize::new(0),
            started_flag: AtomicBool::new(false),
            may_start: AtomicBool::new(may_start),
        })
    }

    fn ensure_worker(self: &Arc<Self>) {
        if self.started_flag.load(Ordering::Acquire) {
            return;
        }
        let mut handle_guard = self.handle.lock().unwrap_or_else(|e| e.into_inner());
        if self.started_flag.load(Ordering::Relaxed) {
            return;
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.closed || st.started {
                self.started_flag.store(true, Ordering::Release);
                return;
            }
            st.started = true;
        }
        let worker_inner = Arc::clone(self);
        match thread::Builder::new()
            .name("pengvin-log".into())
            .spawn(move || worker_loop(worker_inner))
        {
            Ok(jh) => {
                *handle_guard = Some(jh);
            }
            Err(_) => {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                st.closed = true;
                st.started = false;
                self.has_pending.store(false, Ordering::Release);
                self.pending_bytes.store(0, Ordering::Release);
            }
        }
        self.started_flag.store(true, Ordering::Release);
    }

    fn enqueue(self: &Arc<Self>, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if !self.may_start.load(Ordering::Acquire) {
            let mut sink = self.sink.lock().unwrap_or_else(|e| e.into_inner());
            let _ = sink.write_all(bytes);
            let _ = sink.flush();
            return;
        }
        self.ensure_worker();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            drop(st);
            let mut sink = self.sink.lock().unwrap_or_else(|e| e.into_inner());
            let _ = sink.write_all(bytes);
            let _ = sink.flush();
            return;
        }
        if st.pending.len().saturating_add(bytes.len()) <= self.max_pending {
            st.pending.extend_from_slice(bytes);
            self.pending_bytes.fetch_add(bytes.len(), Ordering::Release);
        } else {
            st.dropped_lines = st.dropped_lines.saturating_add(1);
        }
        self.has_pending.store(true, Ordering::Release);
        self.work_cv.notify_one();
    }

    fn flush(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.started {
            return;
        }
        while !st.pending.is_empty() || st.dropped_lines != 0 || st.writing {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if rem.is_zero() {
                break;
            }
            let (next, res) = self
                .drained_cv
                .wait_timeout(st, rem)
                .unwrap_or_else(|e| e.into_inner());
            st = next;
            if res.timed_out() {
                break;
            }
        }
    }

    fn shutdown(&self) {
        let handle = {
            let mut h = self.handle.lock().unwrap_or_else(|e| e.into_inner());
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.closed = true;
            self.started_flag.store(true, Ordering::Release);
            self.work_cv.notify_all();
            drop(st);
            h.take()
        };
        if let Some(jh) = handle {
            let _ = jh.join();
        }
    }
}

fn worker_loop(inner: Arc<AsyncLogInner>) {
    let mut batch = Vec::new();
    loop {
        let dropped;
        {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.pending.is_empty() && st.dropped_lines == 0 && !st.closed {
                inner.has_pending.store(false, Ordering::Release);
                inner.drained_cv.notify_all();
                st = inner.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.pending.is_empty() && st.dropped_lines == 0 && st.closed {
                st.writing = false;
                inner.has_pending.store(false, Ordering::Release);
                inner.drained_cv.notify_all();
                return;
            }
            std::mem::swap(&mut batch, &mut st.pending);
            dropped = std::mem::take(&mut st.dropped_lines);
            st.writing = true;
        }

        // Write completely outside the queue mutex so caller threads never wait on disk writeback.
        let batch_len = batch.len();
        {
            let mut sink = inner.sink.lock().unwrap_or_else(|e| e.into_inner());
            if !batch.is_empty() {
                let _ = sink.write_all(&batch);
                batch.clear();
            }
            if dropped > 0 {
                let _ = writeln!(sink, "pengvin: async log queue full; dropped {dropped} lines");
            }
            let _ = sink.flush();
        }
        if batch_len > 0 {
            inner.pending_bytes.fetch_sub(batch_len, Ordering::Release);
        }

        {
            let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.writing = false;
            if st.pending.is_empty() && st.dropped_lines == 0 {
                inner.has_pending.store(false, Ordering::Release);
                inner.drained_cv.notify_all();
            }
        }
    }
}

/// Per-event line buffer passed to `tracing_subscriber::fmt`: formats in memory and hands the
/// completed line to [`AsyncLogInner`] on drop without touching disk on the caller thread.
struct LineWriter {
    inner: Arc<AsyncLogInner>,
    buf: Vec<u8>,
}

impl Write for LineWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for LineWriter {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            self.inner.enqueue(&self.buf);
        }
    }
}

#[derive(Clone)]
struct AsyncMakeWriter(Arc<AsyncLogInner>);

impl<'a> MakeWriter<'a> for AsyncMakeWriter {
    type Writer = LineWriter;

    fn make_writer(&'a self) -> Self::Writer {
        LineWriter {
            inner: Arc::clone(&self.0),
            buf: Vec::with_capacity(256),
        }
    }
}

static GLOBAL: OnceLock<Arc<AsyncLogInner>> = OnceLock::new();

fn global_logger() -> &'static Arc<AsyncLogInner> {
    GLOBAL.get_or_init(|| AsyncLogInner::with_start(Box::new(io::stderr()), MAX_PENDING_BYTES, false))
}

/// Drains and stops the background log writer when dropped at process exit.
pub struct Guard {
    active: bool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        if self.active {
            global_logger().shutdown();
        }
    }
}

/// Installs the global tracing subscriber. Lines are written on the calling thread until
/// [`start_writer`] starts the `pengvin-log` thread, so a process can still `unshare` its network
/// (which needs a single thread) after logging.
///
/// Call [`start_writer`] from the main thread, so `pengvin-log` inherits the default process CPU
/// affinity and signal mask rather than a pinned title thread's. Because
/// `tracing` lines are flushed asynchronously on `pengvin-log` while direct `println!`/`eprintln!`
/// calls write synchronously, relative ordering between the two is not strictly interleaved unless
/// [`flush`] is called.
///
/// The returned [`Guard`] drains pending log lines when dropped; panics also flush pending lines
/// before printing the panic message.
pub fn init() -> Guard {
    let inner = Arc::clone(global_logger());
    let installed = tracing_subscriber::registry()
        .with(LevelFilter::INFO)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(AsyncMakeWriter(Arc::clone(&inner))),
        )
        .try_init()
        .is_ok();
    if installed {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            flush();
            prev(info);
        }));
    }
    Guard { active: installed }
}

/// Starts the `pengvin-log` thread; from then on lines are queued and title threads no longer
/// wait on the disk to log. A process that isolates its network calls this after it has.
pub fn start_writer() {
    let inner = global_logger();
    inner.may_start.store(true, Ordering::Release);
    inner.ensure_worker();
}

/// Waits briefly for all queued log lines to be written to stderr.
///
/// Registered with `pengvin_linux::sys::register_exit_flush` so `exit_now`, `abort_now`, `exec`,
/// and `std::process::exit` (via `atexit`) drain queued lines automatically.
pub fn flush() {
    if let Some(inner) = GLOBAL.get() {
        inner.flush(FLUSH_TIMEOUT);
    }
}

/// Async-signal-safe indicator that queued or in-flight log lines have not finished draining yet.
///
/// Crash handlers can poll this flag briefly without taking any lock so pre-crash log lines reach
/// stderr before the crash dump is emitted.
pub fn pending_flag() -> &'static AtomicBool {
    &global_logger().has_pending
}

/// Async-signal-safe byte count of log lines currently queued or being written to stderr.
pub fn pending_bytes() -> &'static AtomicUsize {
    &global_logger().pending_bytes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub level: Option<Level>,
    pub text: String,
}

/// The bytes without their colour codes (`ESC [ ... final byte`, or `ESC` and the next character).
/// A code cut off by the end of the input or of a line is dropped; the line end is always kept.
/// Every other byte is kept as it is.
pub fn without_codes(raw: &[u8]) -> Cow<'_, [u8]> {
    let Some(first) = raw.iter().position(|&byte| byte == 0x1b) else {
        return Cow::Borrowed(raw);
    };
    let mut kept = Vec::with_capacity(raw.len());
    kept.extend_from_slice(&raw[..first]);
    let mut bytes = raw[first..].iter().copied().peekable();
    while let Some(byte) = bytes.next() {
        if byte != 0x1b {
            kept.push(byte);
        } else if bytes.next_if_eq(&b'[').is_some() {
            while let Some(byte) = bytes.next_if(|byte| !matches!(byte, b'\n' | b'\r')) {
                if (0x40..=0x7e).contains(&byte) {
                    break;
                }
            }
        } else if bytes.next_if(|byte| !matches!(byte, b'\n' | b'\r')).is_some() {
            while bytes.next_if(|byte| byte & 0xc0 == 0x80).is_some() {}
        }
    }
    Cow::Owned(kept)
}

fn plain(raw: &str) -> String {
    let mut text = String::with_capacity(raw.len());
    for c in String::from_utf8_lossy(&without_codes(raw.as_bytes())).chars() {
        match c {
            '\t' => text.push_str("    "),
            c if c.is_control() => {}
            c => text.push(c),
        }
    }
    text
}

pub fn line(raw: &str) -> Line {
    let text = plain(raw);
    let mut words = text.split_whitespace();
    let stamped = words.next().is_some_and(|stamp| {
        stamp.len() >= 20 && stamp.ends_with('Z') && stamp.as_bytes()[10] == b'T' && stamp.is_char_boundary(10)
    });
    let level = stamped
        .then(|| match words.next()? {
            "ERROR" => Some(Level::Error),
            "WARN" => Some(Level::Warn),
            "INFO" => Some(Level::Info),
            "DEBUG" => Some(Level::Debug),
            "TRACE" => Some(Level::Trace),
            _ => None,
        })
        .flatten();
    Line { level, text }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_before_the_writer_may_start_are_written_in_place_without_a_thread() {
        // Arrange: a logger that may not start its thread yet, as a process that still has to
        // `unshare` its network (which needs a single thread).
        let output = Arc::new(Mutex::new(Vec::<u8>::new()));
        struct Sink(Arc<Mutex<Vec<u8>>>);
        impl Write for Sink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let log = AsyncLogInner::with_start(Box::new(Sink(Arc::clone(&output))), 4096, false);

        // Act
        log.enqueue(b"before\n");

        // Assert: written by the time the call returns, and no writer thread exists.
        assert_eq!(output.lock().unwrap().as_slice(), b"before\n");
        assert!(log.handle.lock().unwrap().is_none(), "a thread started before it was allowed");

        // Once allowed, lines are queued on the writer thread.
        log.may_start.store(true, Ordering::Release);
        log.enqueue(b"after\n");
        assert!(log.handle.lock().unwrap().is_some());
        log.shutdown();
        assert_eq!(output.lock().unwrap().as_slice(), b"before\nafter\n");
    }
}
