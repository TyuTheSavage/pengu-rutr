use std::io::{Error, Result};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

const MAP_CREATE: i32 = 0;
const MAP_LOOKUP: i32 = 1;
const MAP_UPDATE: i32 = 2;
const PROG_LOAD: i32 = 5;
const TRACE_OPEN: i32 = 17;
const BTF_LOAD: i32 = 18;
const MAP_FREEZE: i32 = 22;
const LINK_CREATE: i32 = 28;
const TRACING_PROGRAM: u32 = 26;
const STRUCT_OPS_PROGRAM: u32 = 27;
const TRACEPOINT: u32 = 23;
const STRUCT_OPS_ATTACH: u32 = 44;
const LOG: usize = 1 << 20;

#[repr(C, align(8))]
struct Attr([u8; 144]);

impl Attr {
    fn new() -> Self {
        Self([0; 144])
    }

    fn word(mut self, at: usize, value: u32) -> Self {
        self.0[at..at + 4].copy_from_slice(&value.to_le_bytes());
        self
    }

    fn pointer<T: ?Sized>(mut self, at: usize, value: *const T) -> Self {
        self.0[at..at + 8].copy_from_slice(&(value.cast::<u8>() as u64).to_le_bytes());
        self
    }

    fn fd(self, at: usize, fd: &OwnedFd) -> Self {
        self.word(at, fd.as_raw_fd() as u32)
    }

    fn name(mut self, at: usize, name: &str) -> Self {
        let short = &name.as_bytes()[..name.len().min(15)];
        self.0[at..at + short.len()].copy_from_slice(short);
        self
    }

    unsafe fn call(&self, command: i32) -> Result<i32> {
        let done = unsafe { libc::syscall(libc::SYS_bpf, command, self.0.as_ptr(), self.0.len()) };
        if done < 0 { Err(Error::last_os_error()) } else { Ok(done as i32) }
    }

    unsafe fn open(&self, command: i32) -> Result<OwnedFd> {
        unsafe { self.call(command).map(|fd| OwnedFd::from_raw_fd(fd)) }
    }
}

#[derive(Default)]
pub struct Shape<'a> {
    pub kind: u32,
    pub flags: u32,
    pub key: u32,
    pub value: u32,
    pub entries: u32,
    pub types: Option<(&'a OwnedFd, u32, u32)>,
    pub kernel_value: u32,
}

pub fn types(bytes: &[u8]) -> Result<OwnedFd> {
    unsafe { Attr::new().pointer(0, bytes.as_ptr()).word(16, bytes.len() as u32).open(BTF_LOAD) }
}

pub fn map(name: &str, shape: &Shape) -> Result<OwnedFd> {
    let mut attr = Attr::new()
        .word(0, shape.kind)
        .word(4, shape.key)
        .word(8, shape.value)
        .word(12, shape.entries)
        .word(16, shape.flags)
        .name(28, name)
        .word(60, shape.kernel_value);
    if let Some((types, key, value)) = shape.types {
        attr = attr.fd(48, types).word(52, key).word(56, value);
    }
    unsafe { attr.open(MAP_CREATE) }
}

fn element(map: &OwnedFd, value: *const u8, command: i32) -> Result<()> {
    let key = 0u32;
    unsafe { Attr::new().fd(0, map).pointer(8, &raw const key).pointer(16, value).call(command).map(drop) }
}

pub fn set(map: &OwnedFd, value: &[u8]) -> Result<()> {
    element(map, value.as_ptr(), MAP_UPDATE)
}

pub fn get(map: &OwnedFd, size: usize) -> Result<Vec<u8>> {
    let mut value = vec![0; size.next_multiple_of(8)];
    element(map, value.as_mut_ptr(), MAP_LOOKUP)?;
    Ok(value)
}

pub fn freeze(map: &OwnedFd) -> Result<()> {
    unsafe { Attr::new().fd(0, map).call(MAP_FREEZE).map(drop) }
}

pub enum Hook {
    Operation { of: u32, member: u32, sleeps: bool },
    Tracepoint(u32),
}

pub fn program(name: &str, code: &[u64], hook: &Hook) -> std::result::Result<OwnedFd, String> {
    let (kind, attach, of, flags) = match *hook {
        Hook::Operation { of, member, sleeps } => (STRUCT_OPS_PROGRAM, member, of, if sleeps { 1 << 4 } else { 0 }),
        Hook::Tracepoint(of) => (TRACING_PROGRAM, TRACEPOINT, of, 0),
    };
    let plain = || {
        Attr::new()
            .word(0, kind)
            .word(4, code.len() as u32)
            .pointer(8, code.as_ptr())
            .pointer(16, c"GPL".as_ptr())
            .word(44, flags)
            .name(48, name)
            .word(68, attach)
            .word(108, of)
    };
    let refused = match unsafe { plain().open(PROG_LOAD) } {
        Ok(program) => return Ok(program),
        Err(error) => error,
    };
    let mut log = vec![0u8; LOG];
    if let Ok(program) = unsafe { plain().word(24, 1).word(28, LOG as u32).pointer(32, log.as_mut_ptr()).open(PROG_LOAD) } {
        return Ok(program);
    }
    let log = String::from_utf8_lossy(&log[..log.iter().position(|&byte| byte == 0).unwrap_or(0)]).into_owned();
    let last: Vec<&str> = log.lines().rev().take(12).collect();
    Err(format!("the kernel refused {name}: {refused}\n{}", last.into_iter().rev().collect::<Vec<_>>().join("\n")))
}

pub fn trace(program: &OwnedFd) -> Result<OwnedFd> {
    unsafe { Attr::new().fd(8, program).open(TRACE_OPEN) }
}

pub fn attach(operations: &OwnedFd) -> Result<OwnedFd> {
    unsafe { Attr::new().fd(0, operations).word(8, STRUCT_OPS_ATTACH).open(LINK_CREATE) }
}
