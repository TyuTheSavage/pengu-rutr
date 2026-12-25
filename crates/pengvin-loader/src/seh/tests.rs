use std::process::Output;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Once;
use pengvin_probe::Mutex;

use super::table::{self, Owner};
use super::*;

core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl pengvin_seh_test_base",
    "pengvin_seh_test_base:",

    ".globl pengvin_seh_test_int3",
    "pengvin_seh_test_int3:",
    "mov eax, 1",
    "int3",
    "add eax, 1",
    "ret",
    "pengvin_seh_test_int3_end:",

    ".globl pengvin_seh_test_ymm",
    "pengvin_seh_test_ymm:",
    "vmovdqu ymm1, [rcx]",
    "int3",
    "vmovdqu [rdx], ymm1",
    "vzeroupper",
    "ret",
    "pengvin_seh_test_ymm_end:",

    ".globl pengvin_seh_test_guarded",
    "pengvin_seh_test_guarded:",
    "sub rsp, 0x28",
    ".globl pengvin_seh_test_guarded_load",
    "pengvin_seh_test_guarded_load:",
    "mov rax, [rcx]",
    "add rsp, 0x28",
    "ret",
    "pengvin_seh_test_guarded_end:",

    ".globl pengvin_seh_test_outer",
    "pengvin_seh_test_outer:",
    "push rbx",
    "sub rsp, 0x20",
    "mov rbx, rcx",
    "call pengvin_seh_test_middle",
    ".globl pengvin_seh_test_outer_return",
    "pengvin_seh_test_outer_return:",
    "nop",
    "mov eax, 1",
    "add rsp, 0x20",
    "pop rbx",
    "ret",
    ".globl pengvin_seh_test_landing",
    "pengvin_seh_test_landing:",
    "add rsp, 0x20",
    "pop rbx",
    "ret",
    "pengvin_seh_test_outer_end:",

    ".globl pengvin_seh_test_middle",
    "pengvin_seh_test_middle:",
    "sub rsp, 0x28",
    "mov rax, rcx",
    "mov ecx, 0xe0001234",
    "xor edx, edx",
    "xor r8d, r8d",
    "xor r9d, r9d",
    "call rax",
    ".globl pengvin_seh_test_middle_return",
    "pengvin_seh_test_middle_return:",
    "nop",
    "add rsp, 0x28",
    "ret",
    "pengvin_seh_test_middle_end:",

    "pengvin_seh_test_catcher:",
    "push rbx",
    "push rsi",
    "push rdi",
    "sub rsp, 0x40",
    "mov rsi, rdx",
    "mov rdi, r9",
    "call {note_catch}",
    "test rax, rax",
    "jz 2f",
    "mov rcx, rsi",
    "lea rdx, [rip + pengvin_seh_test_landing]",
    "mov r8, rax",
    "mov r9d, 0x55",
    "mov rax, [rdi + 0x28]",
    "mov [rsp + 0x20], rax",
    "mov qword ptr [rsp + 0x28], 0",
    "call pengvin_seh_rtl_unwind_ex",
    "ud2",
    "2:",
    "mov eax, 1",
    "add rsp, 0x40",
    "pop rdi",
    "pop rsi",
    "pop rbx",
    "ret",
    "pengvin_seh_test_catcher_end:",

    ".globl pengvin_seh_test_consolidate",
    "pengvin_seh_test_consolidate:",
    "sub rsp, 0x28",
    "xor ecx, ecx",
    "mov edx, 8",
    "lea r8, [rip + {frames}]",
    "xor r9d, r9d",
    "call pengvin_seh_back_trace",
    "lea rax, [rip + pengvin_seh_test_landing]",
    "add rsp, 0x28",
    "ret",
    "pengvin_seh_test_consolidate_end:",

    "pengvin_seh_test_guard_handler:",
    "jmp {guard}",
    "pengvin_seh_test_finally_handler:",
    "jmp {finally}",

    ".p2align 2",
    "pengvin_seh_test_leaf_xdata:",
    ".byte 0x01, 0, 0, 0",
    "pengvin_seh_test_guarded_xdata:",
    ".byte 0x09, 4, 1, 0",
    ".byte 4, 0x42, 0, 0",
    ".long pengvin_seh_test_guard_handler - pengvin_seh_test_base",
    "pengvin_seh_test_outer_xdata:",
    ".byte 0x19, 5, 2, 0",
    ".byte 5, 0x32, 1, 0x30",
    ".long pengvin_seh_test_catcher - pengvin_seh_test_base",
    "pengvin_seh_test_middle_xdata:",
    ".byte 0x11, 4, 1, 0",
    ".byte 4, 0x42, 0, 0",
    ".long pengvin_seh_test_finally_handler - pengvin_seh_test_base",
    "pengvin_seh_test_catcher_xdata:",
    ".byte 0x01, 7, 4, 0",
    ".byte 7, 0x72, 3, 0x70, 2, 0x60, 1, 0x30",
    "pengvin_seh_test_consolidate_xdata:",
    ".byte 0x01, 4, 1, 0",
    ".byte 4, 0x42, 0, 0",

    ".p2align 2",
    ".globl pengvin_seh_test_functions",
    "pengvin_seh_test_functions:",
    ".long pengvin_seh_test_int3 - pengvin_seh_test_base",
    ".long pengvin_seh_test_int3_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_leaf_xdata - pengvin_seh_test_base",
    ".long pengvin_seh_test_ymm - pengvin_seh_test_base",
    ".long pengvin_seh_test_ymm_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_leaf_xdata - pengvin_seh_test_base",
    ".long pengvin_seh_test_guarded - pengvin_seh_test_base",
    ".long pengvin_seh_test_guarded_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_guarded_xdata - pengvin_seh_test_base",
    ".long pengvin_seh_test_outer - pengvin_seh_test_base",
    ".long pengvin_seh_test_outer_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_outer_xdata - pengvin_seh_test_base",
    ".long pengvin_seh_test_middle - pengvin_seh_test_base",
    ".long pengvin_seh_test_middle_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_middle_xdata - pengvin_seh_test_base",
    ".long pengvin_seh_test_catcher - pengvin_seh_test_base",
    ".long pengvin_seh_test_catcher_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_catcher_xdata - pengvin_seh_test_base",
    ".long pengvin_seh_test_consolidate - pengvin_seh_test_base",
    ".long pengvin_seh_test_consolidate_end - pengvin_seh_test_base",
    ".long pengvin_seh_test_consolidate_xdata - pengvin_seh_test_base",
    note_catch = sym note_catch,
    guard = sym guard,
    finally = sym finally,
    frames = sym FRAMES,
);

unsafe extern "win64" {
    fn pengvin_seh_test_guarded(at: usize) -> u64;
    fn pengvin_seh_test_outer(raise: usize) -> u64;
}

unsafe extern "C" {
    static pengvin_seh_test_base: u8;
    static pengvin_seh_test_functions: [RuntimeFunction; 7];
    static pengvin_seh_test_guarded_load: u8;
    static pengvin_seh_test_landing: u8;
    static pengvin_seh_test_consolidate: u8;
}

fn address(of: *const u8) -> usize {
    of.addr()
}

fn title_code() {
    static ADDED: Once = Once::new();
    // SAFETY: `pengvin_seh_test_functions` is the 7 entries assembled above, relative to
    // `pengvin_seh_test_base`, with their .xdata; in .text, so they stay put while registered.
    ADDED.call_once(|| unsafe {
        let base = address(&raw const pengvin_seh_test_base);
        let functions = std::ptr::addr_of!(pengvin_seh_test_functions).cast::<RuntimeFunction>();
        table::add_functions(functions, 7, base, "seh-test", Owner::Title).unwrap();
        frames::register();
    });
}

static EVENTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

static RAISING: Mutex<()> = Mutex::new(());

fn note(event: String) {
    EVENTS.lock().unwrap().push(event);
}

fn events() -> Vec<String> {
    std::mem::take(&mut *EVENTS.lock().unwrap())
}

static MODE: AtomicU32 = AtomicU32::new(0);
static FRAMES: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];

/// # Safety
/// The dispatcher's arguments to a language handler.
unsafe extern "win64" fn note_catch(
    record: *mut ExceptionRecord,
    establisher: u64,
    _context: *mut Context,
    dc: *mut DispatcherContext,
) -> *mut ExceptionRecord {
    // SAFETY: the dispatcher's arguments to a language handler: a live record and dispatcher context.
    let (r, dc) = unsafe { (&mut *record, &*dc) };
    if r.flags & EXCEPTION_UNWINDING != 0 {
        note(format!("catch unwind {:#x} target {}", r.code, r.flags & EXCEPTION_TARGET_UNWIND != 0));
        return std::ptr::null_mut();
    }
    assert_eq!(dc.establisher_frame, establisher);
    note(format!("catch {:#x}", r.code));
    match MODE.load(Ordering::SeqCst) {
        0 => record,
        1 => {
            // Leaked: the unwind reads the record after this handler returns.
            let callback = address(&raw const pengvin_seh_test_consolidate);
            let consolidate = ExceptionRecord::new(STATUS_UNWIND_CONSOLIDATE, EXCEPTION_NONCONTINUABLE, 0, &[callback]);
            std::ptr::from_mut(Box::leak(Box::new(consolidate)))
        }
        _ => std::ptr::null_mut(),
    }
}

/// # Safety
/// The dispatcher's arguments to a termination handler.
unsafe extern "win64" fn finally(record: *mut ExceptionRecord, _: u64, _: *mut Context, _: *mut DispatcherContext) -> i32 {
    // SAFETY: the dispatcher's arguments to a termination handler: a live record.
    let r = unsafe { &*record };
    if r.flags & EXCEPTION_UNWINDING != 0 {
        note(format!("finally {:#x}", r.code));
    }
    DISPOSITION_CONTINUE_SEARCH
}

/// # Safety
/// The dispatcher's arguments to an exception handler.
unsafe extern "win64" fn guard(record: *mut ExceptionRecord, establisher: u64, context: *mut Context, dc: *mut DispatcherContext) -> i32 {
    // SAFETY: the dispatcher's arguments to an exception handler: live record, context, dispatcher
    // context, the context ours to change.
    let (r, context, dc) = unsafe { (&*record, &mut *context, &*dc) };
    let load = address(&raw const pengvin_seh_test_guarded_load) as u64;
    note(format!("guard {:#x} {:?}", r.code, &r.information[..r.count as usize]));
    assert_eq!((dc.control_pc, r.address as u64, context.rip), (load, load, load));
    assert_eq!(establisher, context.rsp(), "a frame without a frame register is established at its rsp");
    context.gpr[RAX] = 0x7777;
    context.rip += 3;
    DISPOSITION_CONTINUE_EXECUTION
}

fn export(name: &str) -> usize {
    super::export(name).unwrap_or_else(|| panic!("{name} is answered")) as usize
}

/// Runs `body` alone in a child process, so it shares no process-wide state (signal handlers, TEB setup, vectored handlers) with the other tests.
pub(crate) fn own_process(test: &str, body: fn()) -> Option<Output> {
    const CHILD: &str = "own-process";
    if std::env::args().any(|a| a == CHILD) {
        body();
        return None;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--include-ignored", "--nocapture", "--test-threads=1", CHILD])
        .output()
        .unwrap();
    Some(out)
}

pub(crate) fn passed(out: Option<Output>) {
    if let Some(out) = out {
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
    }
}

pub(crate) fn on_a_title_thread() -> crate::teb_peb::TebPeb {
    title_code();
    let info = crate::teb_peb::tests::bare_info(Vec::new());
    let base = address(&raw const pengvin_seh_test_base);
    // SAFETY: an image with no TLS and no entry, so nothing of it is read; `own_process` runs this
    // once, in a child of its own.
    unsafe { crate::teb_peb::set_up_process(&[(base, &info)]).unwrap() };
    install_signal_handlers().unwrap();
    let (low, high) = crate::teb_peb::stack_range().unwrap();
    crate::teb_peb::TebPeb::enter(low, high).unwrap()
}

use super::fault::install_signal_handlers;

#[test]
fn a_catch_unwinds_through_a_termination_handler_to_its_frame() {
    let _alone = RAISING.lock().unwrap_or_else(|e| e.into_inner());
    title_code();
    MODE.store(0, Ordering::SeqCst);
    let raise = export("RaiseException");
    // SAFETY: `outer` is the asm win64 function above, registered by `title_code`, and `raise` our
    // RaiseException; the unwind ends at `outer`'s landing, which returns here normally.
    let value = unsafe { pengvin_seh_test_outer(raise) };
    assert_eq!(value, 0x55, "the unwind's value, at the landing");
    assert_eq!(
        events(),
        ["catch 0xe0001234", "finally 0xe0001234", "catch unwind 0xe0001234 target true"]
    );
}

#[test]
fn a_consolidation_callback_runs_under_a_frame_that_walks_to_the_target() {
    let _alone = RAISING.lock().unwrap_or_else(|e| e.into_inner());
    title_code();
    MODE.store(1, Ordering::SeqCst);
    let raise = export("RaiseException");
    // SAFETY: as above: the registered asm `outer` and our RaiseException; the consolidated unwind
    // ends at `outer`'s landing, which returns here normally.
    let value = unsafe { pengvin_seh_test_outer(raise) };
    MODE.store(0, Ordering::SeqCst);
    assert_eq!(value, 0x55);
    assert_eq!(
        events(),
        ["catch 0xe0001234", "finally 0x80000029", "catch unwind 0x80000029 target true"]
    );
    let frames: Vec<usize> = FRAMES.iter().map(|f| f.load(Ordering::SeqCst)).collect();
    let consolidate = address(&raw const pengvin_seh_test_consolidate);
    let landing = address(&raw const pengvin_seh_test_landing);
    assert!((consolidate..consolidate + 0x40).contains(&frames[0]), "{frames:x?}");
    assert_eq!(table::find(frames[1] as u64).map(|t| t.owner), Some(Owner::Ours), "{frames:x?}");
    assert_eq!(frames[2], landing, "the walk crosses our frames to the unwind's target: {frames:x?}");
}

fn bad_read_handled_by_its_frame() {
    let _teb = on_a_title_thread();
    // SAFETY: the registered asm reads [0x10], which faults in its own frame; its guard handler
    // resumes it with rax = 0x7777.
    assert_eq!(unsafe { pengvin_seh_test_guarded(0x10) }, 0x7777);
    assert_eq!(events(), ["guard 0xc0000005 [0, 16]"], "a read of 0x10");
}

#[test]
fn an_access_violation_in_title_code_reaches_its_frame_handler() {
    passed(own_process("seh::tests::an_access_violation_in_title_code_reaches_its_frame_handler", bad_read_handled_by_its_frame));
}
