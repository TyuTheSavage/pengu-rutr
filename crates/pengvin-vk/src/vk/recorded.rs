use super::{VkContext, ffi::*};
use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

static ENABLED: AtomicBool = AtomicBool::new(false);
static PAUSED: AtomicBool = AtomicBool::new(false);

pub fn enable() {
    ENABLED.store(true, Ordering::Release);
}

pub fn pause(paused: bool) {
    PAUSED.store(paused, Ordering::Release);
}

pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

struct Buffer {
    tag: Arc<AtomicU32>,
    calls: Vec<(u32, &'static str)>,
    converted: u64,
}

fn buffers(cmd: VkCommandBuffer) -> std::sync::MutexGuard<'static, HashMap<VkCommandBuffer, Buffer>> {
    type Shard = Mutex<HashMap<VkCommandBuffer, Buffer>>;
    static SHARDS: OnceLock<[Shard; 64]> = OnceLock::new();
    let i = cmd.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58;
    SHARDS.get_or_init(|| std::array::from_fn(|_| Mutex::default()))[i]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone)]
pub struct Cursor {
    cmd: VkCommandBuffer,
    tag: Arc<AtomicU32>,
}

impl Cursor {
    pub fn set(&self, cmd: VkCommandBuffer, tag: u32) {
        if self.cmd == cmd {
            self.tag.store(tag, Ordering::Relaxed);
        } else if let Some(buffer) = buffers(cmd).get(&cmd) {
            buffer.tag.store(tag, Ordering::Relaxed);
        }
    }
}

pub fn begin(cmd: VkCommandBuffer, tag: u32) -> Cursor {
    let tag = Arc::new(AtomicU32::new(tag));
    buffers(cmd).insert(
        cmd,
        Buffer {
            tag: tag.clone(),
            calls: Vec::new(),
            converted: 0,
        },
    );
    Cursor { cmd, tag }
}

pub fn converted(cmd: VkCommandBuffer, bytes: u64) {
    if !enabled() || PAUSED.load(Ordering::Relaxed) {
        return;
    }
    if let Some(b) = buffers(cmd).get_mut(&cmd) {
        b.converted += bytes;
    }
}

pub fn take(cmd: VkCommandBuffer) -> Option<(Vec<(u32, &'static str)>, u64)> {
    buffers(cmd).remove(&cmd).map(|b| (b.calls, b.converted))
}

pub fn stream(ctx: &VkContext, cmd: VkCommandBuffer) -> Option<[u64; 259]> {
    type Read = unsafe extern "system" fn(VkCommandBuffer, u32, *mut u64) -> VkBool32;
    let read: Read = unsafe { load_device_fn(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetRecordedWorkPENGVIN")? };
    let mut result = [0; 259];
    (unsafe { read(cmd, result.len() as u32, result.as_mut_ptr()) } != 0).then_some(result)
}

pub fn image_shape(image: VkImage) -> Option<[u64; 16]> {
    type Read = unsafe extern "system" fn(VkImage, u32, *mut u64) -> VkBool32;
    static READ: OnceLock<Option<Read>> = OnceLock::new();
    let read = (*READ.get_or_init(|| {
        let ctx = VkContext::global().ok()?;
        unsafe { load_device_fn(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetImageShapePENGVIN") }
    }))?;
    let mut shape = [0; 16];
    (unsafe { read(image, shape.len() as u32, shape.as_mut_ptr()) } != 0).then_some(shape)
}

fn call(cmd: VkCommandBuffer, name: &'static str) {
    if PAUSED.load(Ordering::Relaxed) {
        return;
    }
    if let Some(b) = buffers(cmd).get_mut(&cmd) {
        b.calls.push((b.tag.load(Ordering::Relaxed), name));
    }
}

pub(crate) trait Entry<F: 'static> {
    const NAME: &'static CStr;
    fn original() -> &'static OnceLock<F>;
}

thread_local! {
    static OUTPUT: std::cell::RefCell<Vec<(usize, &'static str)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn collect(storage: Vec<(usize, &'static str)>) -> Vec<(usize, &'static str)> {
    OUTPUT.replace(storage)
}

pub(crate) trait Name {
    const NAME: &'static CStr;
}

pub(crate) trait Count: Sized + Copy + 'static {
    fn counted<Slot: Entry<Self>>(self) -> Self;
    fn offline<Slot: Name, const COLLECT: bool>() -> Self;
}

const fn name(raw: &'static CStr) -> &'static str {
    match raw.to_str() {
        Ok(value) => value,
        Err(_) => panic!("invalid Vulkan command name"),
    }
}

macro_rules! commands {
    ($($arg:ident)*) => {
        impl<R: Default + 'static, $($arg: 'static),*> Count for unsafe extern "system" fn(usize, $($arg),*) -> R {
            fn offline<Slot: Name, const COLLECT: bool>() -> Self {
                unsafe extern "system" fn record<R: Default, $($arg,)* Slot: Name, const COLLECT: bool>(cmd: usize, $(_: $arg),*) -> R {
                    if COLLECT {
                        OUTPUT.with_borrow_mut(|out| out.push((cmd, const { name(Slot::NAME) })));
                    }
                    R::default()
                }
                record::<R, $($arg,)* Slot, COLLECT>
            }

            fn counted<Slot: Entry<Self>>(self) -> Self {
                #[allow(non_snake_case)]
                unsafe extern "system" fn counted<R: 'static, $($arg: 'static,)* Slot: Entry<unsafe extern "system" fn(usize, $($arg),*) -> R>>(cmd: usize, $($arg: $arg),*) -> R {
                    call(cmd, const { name(Slot::NAME) });
                    unsafe { Slot::original().get().unwrap()(cmd, $($arg),*) }
                }
                let original = Slot::original().get_or_init(|| self);
                if std::ptr::fn_addr_eq(*original, self) {
                    counted::<R, $($arg,)* Slot>
                } else {
                    self
                }
            }
        }
    };
}

commands!();
commands!(A);
commands!(A B);
commands!(A B C);
commands!(A B C D);
commands!(A B C D E);
commands!(A B C D E F);
commands!(A B C D E F G);
commands!(A B C D E F G H);
commands!(A B C D E F G H I);
commands!(A B C D E F G H I J);

macro_rules! observe {
    ($found:expr, $name:expr, PFN_vkCreateGraphicsPipelines) => {
        $found
    };
    ($found:expr, $name:expr, $ty:ty) => {{
        let found: Option<$ty> = $found;
        #[cfg(feature = "frame-work")]
        let found = if $name.to_bytes().starts_with(b"vkCmd") && crate::vk::recorded::enabled() {
            use crate::vk::recorded::{Count, Entry};
            struct Command;
            impl Entry<$ty> for Command {
                const NAME: &'static std::ffi::CStr = $name;
                fn original() -> &'static std::sync::OnceLock<$ty> {
                    static ORIGINAL: std::sync::OnceLock<$ty> = std::sync::OnceLock::new();
                    &ORIGINAL
                }
            }
            found.map(Count::counted::<Command>)
        } else {
            found
        };
        found
    }};
}

pub(crate) use observe;
