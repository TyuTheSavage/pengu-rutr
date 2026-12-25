use std::cell::Cell;

pub const COMMON: &[u8; 32] = include_bytes!(concat!(env!("OUT_DIR"), "/layout"));
pub const UNITS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/units"));
const WORDS: usize = (UNITS.len() / 32).div_ceil(64);

thread_local! {
    static USED: [Cell<u64>; WORDS] = const { [const { Cell::new(0) }; WORDS] };
}

#[inline(always)]
pub(crate) fn record(index: usize) {
    USED.with(|used| {
        let word = &used[index / 64];
        word.set(word.get() | (1 << (index % 64)));
    });
}

pub struct Trace([u64; WORDS]);

impl Trace {
    fn take() -> Self {
        USED.with(|used| Self(std::array::from_fn(|i| used[i].replace(0))))
    }

    pub(crate) fn replay(&self) {
        USED.with(|used| {
            for (word, &bits) in used.iter().zip(&self.0) {
                word.set(word.get() | bits);
            }
        });
    }

    pub fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|part| part.to_le_bytes()).collect()
    }
}

pub struct Recording(Trace);

impl Recording {
    pub fn start() -> Self {
        Self(Trace::take())
    }

    pub fn finish(self) -> Trace {
        Trace::take()
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.0.replay();
    }
}

pub fn trace<T>(translate: impl FnOnce() -> T) -> (T, Trace) {
    let recording = Recording::start();
    (translate(), recording.finish())
}
