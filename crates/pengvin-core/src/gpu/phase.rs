use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    static CURRENT: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Restores the thread's previous active render phase on drop.
#[must_use = "the active render phase is restored when this guard drops"]
pub struct Scope {
    previous: Option<u32>,
    _not_send: PhantomData<*const ()>,
}

impl Scope {
    pub fn enter(id: u32) -> Self {
        let previous = CURRENT.replace(Some(id));
        Self {
            previous,
            _not_send: PhantomData,
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.previous);
    }
}

pub fn current() -> Option<u32> {
    CURRENT.get()
}

pub fn lookup(names: &'static [(u32, &'static str)], id: u32) -> Option<&'static str> {
    names
        .binary_search_by_key(&id, |&(phase_id, _)| phase_id)
        .ok()
        .map(|idx| names[idx].1)
}
