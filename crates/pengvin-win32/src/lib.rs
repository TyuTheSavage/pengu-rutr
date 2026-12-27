macro_rules! resolve_exports {
    ($name:ident; $($function:ident),+ $(,)?) => {
        resolve_exports! { $name; $($function),+; _ => return None, }
    };
    ($name:ident; $($function:ident),+; $($special:tt)+) => {
        Some(match $name {
            $(stringify!($function) => $function as *const () as usize,)+
            $($special)*
        })
    };
}

macro_rules! stubs {
    ($(
        $(#[$meta:meta])*
        fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $(= $body:expr)?;
    )+) => {$(
        $(#[$meta])*
        #[unsafe(link_section = concat!(".text.pengvin.", stringify!($name)))]
        pub(crate) unsafe extern "win64" fn $name($($arg: $ty),*) $(-> $ret)? {
            $($body)?
        }
    )+};
}

macro_rules! text_pairs {
    ($vis:vis type Ansi = $byte:ty; $(
        $(#[$meta:meta])*
        fn $ansi:ident, $wide:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block
    )+) => {
        mod ansi_exports {
            use super::*;
            type T = $byte;
            $(
                $(#[$meta])*
                #[unsafe(link_section = concat!(".text.pengvin.", stringify!($ansi)))]
                $vis unsafe extern "win64" fn $ansi($($arg: $ty),*) $(-> $ret)? $body
            )+
        }
        mod wide_exports {
            use super::*;
            type T = u16;
            $(
                $(#[$meta])*
                #[unsafe(link_section = concat!(".text.pengvin.", stringify!($wide)))]
                $vis unsafe extern "win64" fn $wide($($arg: $ty),*) $(-> $ret)? $body
            )+
        }
        $vis use {ansi_exports::*, wide_exports::*};
    };
    ($($pairs:tt)+) => {
        text_pairs! { pub(crate) type Ansi = std::ffi::c_char; $($pairs)+ }
    };
}

macro_rules! aligned_trampolines {
    ($($trampoline:ident => $function:ident($stack_args:literal)),+ $(,)?) => {
        $(
            std::arch::global_asm!(
                ".text",
                concat!(".globl ", stringify!($trampoline)),
                concat!(stringify!($trampoline), ":"),
                "push rbp",
                "mov rbp, rsp",
                "and rsp, -16",
                "sub rsp, {frame}",
                ".set .Larg, 32",
                ".rept {slots}",
                "mov rax, [rbp + 16 + .Larg]",
                "mov [rsp + .Larg], rax",
                ".set .Larg, .Larg + 8",
                ".endr",
                "call {function}",
                "mov rsp, rbp",
                "pop rbp",
                "ret",
                frame = const 32 + (($stack_args + 1) / 2) * 16,
                slots = const $stack_args,
                function = sym $function,
            );
        )+
        unsafe extern "C" {
            $(fn $trampoline();)+
        }

        fn aligned_export(name: &str) -> Option<usize> {
            Some(match name {
                $(stringify!($function) => $trampoline as *const () as usize,)+
                _ => return None,
            })
        }
    };
}

#[track_caller]
pub(crate) fn locked<T>(mutex: &pengvin_probe::Mutex<T>) -> pengvin_probe::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn reading<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn writing<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn fail<R>(code: u32, failed: R) -> R {
    thread::set_last_error(code);
    failed
}

pub(crate) fn guard<R>(failed: R, body: impl FnOnce() -> Result<R, u32>) -> R {
    body().unwrap_or_else(|code| fail(code, failed))
}

pub(crate) fn require(holds: bool, code: u32) -> Result<(), u32> {
    if holds { Ok(()) } else { Err(code) }
}

pub(crate) unsafe fn put<T>(out: *mut T, value: T) {
    if !out.is_null() {
        unsafe { out.write_unaligned(value) };
    }
}

pub mod owner;

pub use owner::{Slice, claims, owner};

pub mod achievements;
pub mod apc;
pub mod avrt;
pub mod com;
pub mod crt;
pub mod d2d1;
pub mod dwrite;
pub mod file_hooks;
pub mod file_overlay;
pub mod fs;
pub mod keys;
mod keyboard_layout;
pub mod loader;
pub mod look;
pub mod media;
pub mod nt;
pub mod printf;
pub mod psm;
pub mod resource;
pub mod settings;
pub mod stdio;
pub mod steam_focus;
pub mod steam_input;
pub mod steam_overlay;
pub mod stubs;
pub mod sync;
pub mod thread;
pub mod time;
pub mod ucrt;
pub mod version;
pub mod vk_thunk;
pub mod watch;
pub mod wayland;
pub mod wic;
pub mod window;
pub mod winerror;
pub mod winmem;
pub mod winsock;
pub mod x11;
pub mod xaudio2;
pub mod xinput;

/// A child holds every descriptor of this test process from its fork until it execs or exits, and
/// one without `O_CLOEXEC` past its exec too. Tests that start a process take [`forks::starting`];
/// tests that a child holding one of their descriptors breaks (a pipe's end of file, a released
/// lock) take [`forks::alone`], so no child exists while they run.
#[cfg(test)]
pub(crate) mod forks {
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    static FORKS: RwLock<()> = RwLock::new(());

    pub(crate) fn starting() -> RwLockReadGuard<'static, ()> {
        FORKS.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn alone() -> RwLockWriteGuard<'static, ()> {
        FORKS.write().unwrap_or_else(|e| e.into_inner())
    }
}
