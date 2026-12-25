use std::cell::Cell;
use std::sync::{Arc, Mutex};

use pengvin_mod::Utf8;
use pengvin_mod::events::{EVENT_DEFERRED as DEFERRED, EVENT_EXCLUDE_SELF as EXCLUDE_SELF, EventFn, EventsApi};

use super::Callbacks;

const MAX_NAME_LEN: usize = 128;
const MAX_PAYLOAD_LEN: usize = 32768;
const MAX_RECURSION_DEPTH: u8 = 16;
const MAX_QUEUED: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmitError {
    Invalid,
    Unavailable,
}

struct Subscription {
    handle: u64,
    owner: Arc<Callbacks>,
    topic: Box<str>,
    listener: Box<dyn Fn(&str, &str) + Send + Sync>,
}

enum Message {
    Notify(String, String, bool),
    Hud(Option<i32>),
    Spawn(Option<(u64, [f32; 3], f32)>),
}

#[derive(Default)]
struct State {
    next: u64,
    listeners: Vec<Option<Arc<Subscription>>>,
    queue: Vec<(Option<Arc<Callbacks>>, Message)>,
}

#[derive(Clone, Default)]
pub(super) struct Bus(Arc<Mutex<State>>);

pub(super) struct Client {
    owner: Arc<Callbacks>,
    bus: Bus,
}

impl Bus {
    pub(super) fn client(&self, owner: Arc<Callbacks>) -> Client {
        Client {
            owner,
            bus: self.clone(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn post(&self, sender: Option<&Arc<Callbacks>>, message: Message, immediate: bool) -> Result<(), EmitError> {
        if immediate && sender.is_none_or(|owner| owner.active()) {
            self.dispatch(sender, message, false);
        } else {
            let mut state = self.state();
            if state.queue.len() == MAX_QUEUED || sender.is_some_and(|owner| owner.closed()) {
                return Err(EmitError::Unavailable);
            }
            state.queue.push((sender.cloned(), message));
        }
        Ok(())
    }

    pub(super) fn drain(&self) -> bool {
        let pending = std::mem::take(&mut self.state().queue);
        if pending.is_empty() {
            return false;
        }
        for (owner, message) in pending {
            self.dispatch(owner.as_ref(), message, true);
        }
        true
    }

    pub(super) fn drain_init(&self) {
        for _ in 0..8 {
            if !self.drain() {
                break;
            }
        }
    }

    pub(super) fn emit_host(&self, name: &str, payload: &str) {
        if valid(name, payload) {
            let _ = self.post(
                None,
                Message::Notify(name.into(), payload.into(), false),
                super::natives::on_script_thread(),
            );
        }
    }

    fn dispatch(&self, sender: Option<&Arc<Callbacks>>, message: Message, draining: bool) {
        let _sender = match sender {
            Some(owner) => match owner.enter() {
                Some(call) => Some(call),
                None => return,
            },
            None => None,
        };
        let (topic, payload) = match message {
            Message::Notify(name, payload, exclude) => {
                return self.deliver(&name, &payload, if exclude { sender } else { None });
            }
            Message::Hud(delta) => (
                "pengvin:hud.level",
                delta.map_or_else(crate::hud::level, crate::hud::step).label(),
            ),
            Message::Spawn(Some((key, at, heading))) => {
                return crate::script_hook::queue_mod_vehicle_spawn(key, at, heading);
            }
            Message::Spawn(None) => ("pengvin:spawn_vehicle_result", "err:invalid spawn_vehicle payload"),
        };
        if draining {
            self.deliver(topic, payload, None);
        } else {
            self.emit_host(topic, payload);
        }
    }

    fn deliver(&self, name: &str, payload: &str, exclude: Option<&Arc<Callbacks>>) {
        thread_local! { static DEPTH: Cell<u8> = const { Cell::new(0) }; }
        let depth = DEPTH.get();
        if depth >= MAX_RECURSION_DEPTH {
            return;
        }
        struct DepthGuard(u8);
        impl Drop for DepthGuard {
            fn drop(&mut self) {
                DEPTH.set(self.0);
            }
        }
        DEPTH.set(depth + 1);
        let _guard = DepthGuard(depth);
        let mut state = self.state();
        let last = state.next;
        let mut index = 0;
        while index < state.listeners.len() {
            let slot = &state.listeners[index];
            index += 1;
            let Some(sub) = slot else { continue };
            if sub.handle > last
                || exclude.is_some_and(|owner| Arc::ptr_eq(owner, &sub.owner))
                || (sub.topic.as_ref() != "*" && sub.topic.as_ref() != name)
            {
                continue;
            }
            let sub = sub.clone();
            drop(state);
            if let Some(_call) = sub.owner.enter() {
                (sub.listener)(name, payload);
            }
            state = self.state();
        }
    }
}

impl Client {
    pub(super) unsafe fn api(&self) -> EventsApi {
        EventsApi {
            ctx: std::ptr::from_ref(self) as usize,
            subscribe: subscribe_ffi,
            unsubscribe: unsubscribe_ffi,
            emit: emit_ffi,
        }
    }

    fn subscribe(&self, name: &str, listener: impl Fn(&str, &str) + Send + Sync + 'static) -> Option<u64> {
        if !valid_name(name) {
            return None;
        }
        let mut state = self.bus.state();
        if self.owner.closed() {
            return None;
        }
        state.next = state.next.checked_add(1)?;
        let handle = state.next;
        let subscription = Some(Arc::new(Subscription {
            handle,
            owner: self.owner.clone(),
            topic: name.into(),
            listener: Box::new(listener),
        }));
        if let Some(slot) = state.listeners.iter_mut().find(|s| s.is_none()) {
            *slot = subscription;
        } else {
            state.listeners.push(subscription);
        }
        Some(handle)
    }

    pub(super) unsafe fn listen(&self, name: Utf8, listener: impl Fn(&str, &str) + Send + Sync + 'static) -> u64 {
        unsafe { name.text(MAX_NAME_LEN) }
            .and_then(|s| self.subscribe(s, listener))
            .unwrap_or(0)
    }

    fn unsubscribe(&self, handle: u64) -> bool {
        let mut state = self.bus.state();
        let Some(slot) = state.listeners.iter_mut().find(|s| {
            s.as_ref()
                .is_some_and(|sub| sub.handle == handle && Arc::ptr_eq(&sub.owner, &self.owner))
        }) else {
            return false;
        };
        *slot = None;
        true
    }

    fn emit(&self, name: &str, payload: &str, flags: u32) -> Result<(), EmitError> {
        if flags & !(DEFERRED | EXCLUDE_SELF) != 0 || !valid(name, payload) {
            return Err(EmitError::Invalid);
        }
        let message = match name {
            "pengvin:hud.step" => Message::Hud(Some(
                payload
                    .trim()
                    .trim_matches('"')
                    .parse()
                    .map_err(|_| EmitError::Invalid)?,
            )),
            "pengvin:hud.query" => Message::Hud(None),
            "pengvin:spawn_vehicle" => Message::Spawn(super::parse_spawn_vehicle(payload)),
            _ => {
                if !payload.is_empty() && serde_json::from_str::<serde::de::IgnoredAny>(payload).is_err() {
                    return Err(EmitError::Invalid);
                }
                Message::Notify(name.into(), payload.into(), flags & EXCLUDE_SELF != 0)
            }
        };
        let invalid = matches!(message, Message::Spawn(None));
        let immediate =
            flags & DEFERRED == 0 && (!matches!(message, Message::Notify(..)) || super::natives::on_script_thread());
        self.bus.post(Some(&self.owner), message, immediate)?;
        if invalid { Err(EmitError::Invalid) } else { Ok(()) }
    }

    pub(super) fn close(&self) -> bool {
        if !self.owner.stop() {
            return false;
        }
        let mut state = self.bus.state();
        for slot in &mut state.listeners {
            if slot.as_ref().is_some_and(|sub| Arc::ptr_eq(&sub.owner, &self.owner)) {
                *slot = None;
            }
        }
        state
            .queue
            .retain(|(sender, _)| sender.as_ref().is_none_or(|s| !Arc::ptr_eq(s, &self.owner)));
        true
    }
}

fn valid(name: &str, payload: &str) -> bool {
    valid_name(name) && name != "*" && payload.len() <= MAX_PAYLOAD_LEN && !payload.contains('\0')
}

fn valid_name(name: &str) -> bool {
    (1..=MAX_NAME_LEN).contains(&name.len()) && !name.contains('\0')
}

unsafe fn client_ref<'a>(ctx: usize) -> Option<&'a Client> {
    unsafe { (ctx as *const Client).as_ref() }
}

unsafe extern "C" fn subscribe_ffi(ctx: usize, name: Utf8, callback: EventFn, user: usize) -> u64 {
    let Some(client) = (unsafe { client_ref(ctx) }) else {
        return 0;
    };
    unsafe {
        client.listen(name, move |event, payload| {
            callback(user, Utf8::new(event), Utf8::new(payload))
        })
    }
}

unsafe extern "C" fn unsubscribe_ffi(ctx: usize, raw: u64) -> bool {
    unsafe { client_ref(ctx) }.is_some_and(|c| c.unsubscribe(raw))
}

unsafe extern "C" fn emit_ffi(ctx: usize, name: Utf8, payload: Utf8, flags: u32) -> bool {
    let Some(c) = (unsafe { client_ref(ctx) }) else {
        return false;
    };
    let (Some(name), Some(payload)) = (unsafe { name.text(MAX_NAME_LEN) }, unsafe {
        payload.text(MAX_PAYLOAD_LEN)
    }) else {
        return false;
    };
    c.emit(name, payload, flags).is_ok()
}
