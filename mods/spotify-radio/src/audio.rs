// SPDX-License-Identifier: GPL-3.0-or-later
use crate::Services;
use std::{ffi::c_void, sync::Mutex};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Output {
    context: *mut c_void,
    write: unsafe extern "C" fn(*mut c_void, *const f32, usize) -> usize,
    flush: unsafe extern "C" fn(*mut c_void),
}
// The C backend borrows this box until its joined destruction completes.
pub struct Audio {
    services: &'static Services,
    handle: u32,
    lock: Mutex<()>,
}
impl Audio {
    pub fn open(services: &'static Services) -> Option<Box<Self>> {
        Some(Box::new(Self {
            services,
            handle: services.streams.open(48000, 2, 1.)?,
            lock: Mutex::new(()),
        }))
    }
    pub fn output(&self) -> Output {
        Output {
            context: (self as *const Self).cast_mut().cast(),
            write,
            flush,
        }
    }
}
impl Drop for Audio {
    fn drop(&mut self) {
        self.services.streams.close(self.handle);
    }
}
unsafe extern "C" fn write(context: *mut c_void, data: *const f32, len: usize) -> usize {
    if context.is_null() || data.is_null() || len > 16384 || !len.is_multiple_of(2) {
        return 0;
    }
    let audio = unsafe { &*context.cast::<Audio>() };
    let _lock = audio.lock.lock().unwrap_or_else(|e| e.into_inner());
    // Bound latency after device stalls; never replay an old vehicle's audio.
    if audio.services.streams.queued(audio.handle) > 1920 {
        unsafe {
            (audio.services.audio.stream_flush)(audio.services.audio.ctx, audio.handle);
        }
    }
    audio.services.streams.write(audio.handle, unsafe {
        std::slice::from_raw_parts(data, len)
    })
}
unsafe extern "C" fn flush(context: *mut c_void) {
    if context.is_null() {
        return;
    }
    let audio = unsafe { &*context.cast::<Audio>() };
    let _lock = audio.lock.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        (audio.services.audio.stream_flush)(audio.services.audio.ctx, audio.handle);
    }
}
