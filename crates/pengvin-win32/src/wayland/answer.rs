use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::time::{Duration, Instant};

use wayland_client::protocol::{wl_callback, wl_display};

use super::{Wayland, WlArgument, WlDisplay, WlEventQueue, WlMessage, WlProxy, interface, wayland};
use crate::window::NativeWindow;

pub struct Question {
    wl: &'static Wayland,
    display: *mut WlDisplay,
    wrapper: *mut c_void,
    queue: *mut WlEventQueue,
    asked: *mut WlProxy,
    answered: Box<Cell<bool>>,
}

unsafe extern "C" fn dispatch_answer(
    user_data: *const c_void,
    _target: *mut c_void,
    _opcode: u32,
    _msg: *const WlMessage,
    _args: *mut WlArgument,
) -> c_int {
    unsafe { (*user_data.cast::<Cell<bool>>()).set(true) };
    0
}

impl Question {
    pub fn of(window: NativeWindow) -> Option<Self> {
        let NativeWindow::Wayland { display, .. } = window else { return None };
        let wl = wayland().ok()?;
        unsafe {
            let queue = (wl.display_create_queue)(display);
            if queue.is_null() {
                return None;
            }
            let wrapper = (wl.proxy_create_wrapper)(display);
            if wrapper.is_null() {
                (wl.event_queue_destroy)(queue);
                return None;
            }
            (wl.proxy_set_queue)(wrapper, queue);
            Some(Self { wl, display, wrapper, queue, asked: ptr::null_mut(), answered: Box::default() })
        }
    }

    pub fn answered(&mut self, wait: Duration) -> bool {
        let wl = self.wl;
        let until = Instant::now() + wait;
        unsafe {
            if self.asked.is_null() {
                let mut args = [WlArgument { o: ptr::null() }];
                self.asked = wl.send(
                    self.wrapper,
                    wl_display::REQ_SYNC_OPCODE,
                    interface::<wl_callback::WlCallback>(),
                    &mut args,
                );
                if self.asked.is_null() {
                    return true;
                }
                self.answered.set(false);
                let told = ptr::from_ref(&*self.answered).cast::<c_void>();
                (wl.proxy_add_dispatcher)(self.asked, dispatch_answer, told, told.cast_mut());
            }
            loop {
                if (wl.display_dispatch_queue_pending)(self.display, self.queue) < 0 {
                    return true;
                }
                if self.answered.get() {
                    self.forget();
                    return true;
                }
                if (wl.display_prepare_read_queue)(self.display, self.queue) != 0 {
                    continue;
                }
                (wl.display_flush)(self.display);
                let left = until.saturating_duration_since(Instant::now()).as_millis();
                let mut fd = libc::pollfd {
                    fd: (wl.display_get_fd)(self.display),
                    events: libc::POLLIN,
                    revents: 0,
                };
                let ready = libc::poll(&raw mut fd, 1, left.min(i32::MAX as u128) as c_int);
                if ready > 0 {
                    if (wl.display_read_events)(self.display) < 0 {
                        return true;
                    }
                    continue;
                }
                let interrupted = ready < 0
                    && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
                (wl.display_cancel_read)(self.display);
                if !interrupted {
                    return false;
                }
            }
        }
    }

    fn forget(&mut self) {
        if !self.asked.is_null() {
            unsafe { (self.wl.proxy_destroy)(self.asked) };
            self.asked = ptr::null_mut();
        }
    }
}

impl Drop for Question {
    fn drop(&mut self) {
        self.forget();
        unsafe {
            (self.wl.proxy_wrapper_destroy)(self.wrapper);
            (self.wl.event_queue_destroy)(self.queue);
        }
    }
}
