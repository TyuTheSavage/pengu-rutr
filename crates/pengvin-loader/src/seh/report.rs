use std::ffi::{CStr, c_char, c_void};
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, Ordering};

use super::dispatch::frames_from;
use super::*;

pub(crate) fn place(address: u64) -> String {
    if crate::native_loader::module_at(address as usize).is_some() {
        return crate::native_loader::place(address as usize);
    }
    match table::find(address) {
        Some(t) => format!("{address:#x} ({}+{:#x})", t.name, address as usize - t.base),
        None => format!("{address:#x} (no mapped image)"),
    }
}

/// At most 15 bytes (the longest x86 instruction), none past its page, read through `pengvin_linux::fault::read` so an unreadable page never faults.
fn instruction_bytes(at: usize) -> String {
    let bytes = pengvin_linux::crash::instruction_bytes_in_page(at);
    if bytes.is_empty() {
        return "<unreadable>".into();
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ")
}

/// # Safety
/// `p` are the parameters of a live MSVC throw.
unsafe fn thrown(p: &[usize]) -> Option<String> {
    let image = crate::native_loader::image_range(p[2])?;
    let rva = |at: usize| -> Option<usize> {
        (at >= image.start && at + 4 <= image.end)
            // SAFETY: four bytes inside the throwing image.
            .then(|| unsafe { (at as *const u32).read_unaligned() } as usize)
    };
    let types = p[3] + rva(p[2] + 12)?;
    let name = |i: usize| -> Option<String> {
        let descriptor = p[3] + rva(p[3] + rva(types + 4 + 4 * i)? + 4)?;
        (descriptor + 16 < image.end)
            // SAFETY: the descriptor's name, NUL-terminated inside its image.
            .then(|| unsafe { CStr::from_ptr((descriptor + 16) as *const c_char) }.to_string_lossy().into_owned())
    };
    let first = name(0)?;
    let count = rva(types)?;
    let value = match first.as_str() {
        ".H" | ".I" | ".J" | ".K" if p[1] != 0 => {
            // SAFETY: the thrown integer.
            format!(" = {:#010x}", unsafe { (p[1] as *const u32).read_unaligned() })
        }
        // std::exception keeps its message after the table pointer.
        _ if (0..count.min(16)).any(|i| name(i).as_deref() == Some(".?AVexception@std@@")) => {
            // SAFETY: a std::exception's data member.
            let message = unsafe { (p[1] as *const *const c_char).add(1).read() };
            if message.is_null() {
                String::new()
            } else {
                // SAFETY: its message, NUL-terminated.
                format!(": {}", unsafe { CStr::from_ptr(message) }.to_string_lossy())
            }
        }
        _ => String::new(),
    };
    Some(format!("{first}{value}"))
}

/// # Safety
/// `record` and `context` describe an exception of this thread.
pub(crate) unsafe fn describe(what: &str, record: &ExceptionRecord, context: &Context, reason: Option<&str>) -> String {
    let count = (record.count as usize).min(record.information.len());
    let p = &record.information[..count];
    let inferred;
    let p = if record.code == EXCEPTION_ACCESS_VIOLATION && p == [0, usize::MAX] {
        let bytes = pengvin_linux::crash::instruction_bytes_in_page(record.address);
        inferred = memory_access(context.rip, &context.gpr, &bytes)
            .filter(|_| record.address == context.rip as usize)
            .map(|(kind, at)| [usize::from(kind == Operation::Write), at as usize]);
        inferred.as_ref().map_or(&[][..], |p| p.as_slice())
    } else {
        p
    };
    let detail = match record.code {
        EXCEPTION_ACCESS_VIOLATION | EXCEPTION_IN_PAGE_ERROR if p.len() >= 2 => {
            let kind = match p[0] {
                0 => "read",
                1 => "write",
                _ => "execute",
            };
            format!(" ({kind} {:#x}, {})", p[1], crate::crash::memory_at(p[1]))
        }
        // SAFETY: a live MSVC throw: its magic checked.
        CXX_EXCEPTION if p.len() >= 4 && (0x1993_0520..=0x1993_0522).contains(&p[0]) => match unsafe { thrown(p) } {
            Some(t) => format!(" (C++ {t} thrown)"),
            None => " (C++)".to_owned(),
        },
        EXCEPTION_ILLEGAL_INSTRUCTION | EXCEPTION_PRIV_INSTRUCTION => {
            format!(" (code {})", instruction_bytes(record.address))
        }
        STATUS_STACK_BUFFER_OVERRUN if !p.is_empty() => format!(" (fail-fast code {})", p[0]),
        _ => String::new(),
    };
    let mut text = format!("[seh] {what} {:#010x} at {}{detail}\n", record.code, place(record.address as u64));
    let g = &context.gpr;
    if let Some(why) = reason {
        let _ = writeln!(text, "  {why}");
    }
    if record.code == EXCEPTION_ACCESS_VIOLATION && p.len() >= 2 && let Some(s) = crate::SERVICES.get() {
        for line in (s.access_fault)(record.address, p[1], g) {
            let _ = writeln!(text, "{line}");
        }
    }
    let _ = writeln!(
        text,
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        g[RAX], g[RBX], g[RCX], g[RDX], g[RSI], g[RDI], g[RSP], g[RBP]
    );
    let _ = writeln!(
        text,
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        g[R8], g[R9], g[10], g[11], g[R12], g[R13], g[R14], g[R15]
    );
    let mut walk = *context;
    for pc in frames_from(&mut walk).take(40) {
        let _ = writeln!(text, "  frame {}", place(pc));
    }
    text
}

static WATCHDOG_STACKS_DUMPED: AtomicBool = AtomicBool::new(false);

use pengvin_linux::crash::external::{Operation, Reported, Source, Watchdog};

pub(super) fn watchdog_reason(record: &ExceptionRecord, context: &Context) -> Option<(Watchdog, String)> {
    let count = (record.count as usize).min(record.information.len());
    let p = &record.information[..count];
    let written = (record.code == EXCEPTION_ACCESS_VIOLATION && p.len() >= 2 && p[0] == 1).then(|| p[1]);
    if written != Some(0) {
        return None;
    }
    let (module, base) = crate::native_loader::module_at(record.address)?;
    let g = &context.gpr;
    (crate::SERVICES.get()?.watchdog)(
        &module,
        record.address - base,
        &pengvin_linux::crash::instruction_bytes_in_page(record.address),
        g[RBX],
        g[RBP],
    )
}

fn collect_watchdog_stacks() -> String {
    super::stacks::register();
    pengvin_linux::thread::collect::report(Some("title hang watchdog"))
}

fn memory_access(pc: u64, gpr: &[u64; 16], bytes: &[u8]) -> Option<(Operation, u64)> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, InstructionInfoFactory, OpAccess, OpKind, Register};

    let instruction = Decoder::with_ip(64, bytes, pc, DecoderOptions::NONE).decode();
    if instruction.is_invalid() || instruction.flow_control() != FlowControl::Next
        || !instruction.op_kinds().any(|kind| kind == OpKind::Memory)
    {
        return None;
    }
    let mut info = InstructionInfoFactory::new();
    let [operand] = info.info(&instruction).used_memory() else { return None };
    let operation = match operand.access() {
        OpAccess::Read => Operation::Read,
        OpAccess::Write | OpAccess::ReadWrite => Operation::Write,
        _ => return None,
    };
    let address = operand.virtual_address(0, |reg, _, _| match reg {
        Register::DS | Register::ES | Register::SS | Register::CS => Some(0),
        r if r.is_gpr64() || r.is_gpr32() => gpr.get(r.number()).copied(),
        _ => None,
    })?;
    Some((operation, address))
}

pub fn resolve_exception_access(event: &mut Reported, instruction: impl FnOnce(u64) -> Vec<u8>) {
    if event.source == Source::Exception && event.code == EXCEPTION_ACCESS_VIOLATION
        && event.operation == Operation::Read && event.address == u64::MAX
    {
        (event.operation, event.address) = event.registers
            .and_then(|r| memory_access(r.rip, &r.gpr, &instruction(r.rip)))
            .unwrap_or((Operation::None, 0));
    }
}

/// # Safety
/// `pointers` is an exception being dispatched on this thread.
pub(crate) unsafe fn unhandled(pointers: *const ExceptionPointers) {
    // SAFETY: the caller's contract.
    let Some(pointers) = (unsafe { pointers.as_ref() }) else {
        return;
    };
    // SAFETY: as above.
    let (Some(record), Some(context)) = (unsafe { pointers.record.as_ref() }, unsafe { pointers.context.as_ref() }) else {
        return;
    };
    let reason = watchdog_reason(record, context);
    if reason.is_some()
        && let Some(services) = crate::SERVICES.get()
    {
        (services.froze)();
    }
    publish(record, context, reason.as_ref().map_or(Watchdog::None, |r| r.0));
    // SAFETY: as above.
    let mut text = unsafe { describe("unhandled exception", record, context, reason.as_ref().map(|r| r.1.as_str())) };
    text.extend(crate::SERVICES.get().and_then(|s| (s.script_state)()));
    crate::crash::log_crash(&text);
    if record.code == EXCEPTION_BREAKPOINT
        && let Some(why) = crate::crash::breakpoint(record.address, &context.gpr)
    {
        crate::crash::log_supplement(&format!("  {why}\n"));
    }
    crate::crash::write_supplement();
    // Log first so the crash summary and saved ranges are on disk before signaling sibling threads.
    if reason.is_some() && !WATCHDOG_STACKS_DUMPED.swap(true, Ordering::AcqRel) {
        crate::crash::log_supplement(&collect_watchdog_stacks());
    }
}

fn publish(record: &ExceptionRecord, context: &Context, watchdog: Watchdog) {
    use pengvin_linux::crash::external::{Thrown, exception};
    let count = (record.count as usize).min(record.information.len());
    let p = &record.information[..count];
    let access = matches!(record.code, EXCEPTION_ACCESS_VIOLATION | EXCEPTION_IN_PAGE_ERROR) && p.len() >= 2;
    let operation = match p.first() {
        _ if !access => Operation::None,
        Some(0) => Operation::Read,
        Some(1) => Operation::Write,
        _ => Operation::Execute,
    };
    exception(&Thrown {
        code: record.code,
        operation,
        address: if access { p[1] as u64 } else { 0 },
        watchdog,
        gpr: &context.gpr,
        rip: record.address as u64,
        flags: u64::from(context.eflags),
    });
}

/// # Safety
/// `info` is an exception being dispatched on this thread.
pub unsafe fn report_unhandled(info: *const c_void) {
    // SAFETY: the caller's contract.
    unsafe { unhandled(info.cast()) }
}

pub(crate) fn abort(why: &str) -> ! {
    eprintln!("[seh] {why} - aborting");
    pengvin_linux::sys::abort_now()
}
