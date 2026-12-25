use std::ops::Range;
use std::sync::{Mutex, MutexGuard};

use super::super::table::{Table, transact};
use super::{kernel, pages};

static OWNED: Mutex<Vec<Range<usize>>> = Mutex::new(Vec::new());

fn owned() -> MutexGuard<'static, Vec<Range<usize>>> {
    OWNED.lock().unwrap_or_else(|error| error.into_inner())
}

#[derive(Debug)]
pub struct Own(Range<usize>);

fn free(table: &Table, range: &Range<usize>) -> bool {
    match table.reservation(range.start) {
        Some(held) => range.end <= held.range.end && table.watched(range.start).is_none(),
        None => table.reservation(range.end - 1).is_none(),
    }
}

impl Own {
    pub fn new(at: usize, len: usize) -> Option<Self> {
        if !kernel::fast_drain_supported() {
            return None;
        }
        let range = pages(at, len).ok()?;
        transact(|table| {
            if !free(table, &range)
                || kernel::register(range.start, range.len()).is_err()
                || kernel::drain(range.start, range.end, &mut Vec::new()).is_err()
            {
                return None;
            }
            owned().push(range.clone());
            Some(Self(range.clone()))
        })
    }

    pub fn drain(&self, pages: &mut Vec<usize>) -> bool {
        transact(|table| {
            free(table, &self.0) && kernel::drain(self.0.start, self.0.end, pages).is_ok()
        })
    }
}

impl Drop for Own {
    fn drop(&mut self) {
        transact(|_| {
            let mut owned = owned();
            if let Some(at) = owned.iter().position(|range| *range == self.0) {
                owned.swap_remove(at);
            }
            let _ = kernel::unprotect(self.0.start, self.0.len());
        });
    }
}

pub(super) fn give_back(watched: &Range<usize>) {
    for range in owned().iter() {
        if range.start < watched.end && watched.start < range.end {
            let _ = kernel::unprotect(range.start, range.len());
        }
    }
}
