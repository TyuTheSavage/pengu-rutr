use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use pengvin_formats::xma::{Decoder, Error, Overlap, Stand};

use super::Voice;

const GENERATION: usize = 12 << 20;

pub(super) struct Stood {
    stand: Stand,
    id: Id,
}

type Id = [u64; 2];

struct Mix(Id);

impl Mix {
    fn from(seed: Id) -> Self {
        Self([
            seed[0] ^ 0x9e37_79b9_7f4a_7c15,
            seed[1] ^ 0xbf58_476d_1ce4_e5b9,
        ])
    }

    #[inline]
    fn word(&mut self, w: u64) {
        let [a, b] = self.0;
        self.0 = [
            (a ^ w).wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(29),
            (b.rotate_left(23) ^ w).wrapping_mul(0x94d0_49bb_1331_11eb),
        ];
    }

    fn end(self) -> Id {
        self.0.map(|mut x| {
            x ^= x >> 32;
            x = x.wrapping_mul(0xd6e8_feb8_6659_fd93);
            x ^ x >> 32
        })
    }
}

impl Stood {
    fn new(stand: Stand) -> Self {
        let mut mix = Mix::from([0; 2]);
        stand.words(|w| mix.word(w));
        Self {
            stand,
            id: mix.end(),
        }
    }

    pub(super) fn overlap(&self) -> Overlap {
        self.stand.overlap()
    }
}

#[derive(Default)]
struct Passed(u64);

impl Hasher for Passed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }

    fn write_u64(&mut self, i: u64) {
        self.0 = self.0.rotate_left(1) ^ i;
    }
}

struct Heard {
    pcm: Box<[i16]>,
    after: Arc<Stood>,
}

type Kept = HashMap<(u64, u64), Heard, BuildHasherDefault<Passed>>;

#[derive(Default)]
struct Repeats {
    decoders: Vec<((usize, u32), Box<Decoder>)>,
    young: Kept,
    old: Kept,
    bytes: usize,
}

thread_local! {
    static REPEATS: RefCell<Repeats> = RefCell::default();
}

impl Repeats {
    fn decoder(&mut self, form: (usize, u32)) -> &mut Decoder {
        let i = self
            .decoders
            .iter()
            .position(|held| held.0 == form)
            .unwrap_or_else(|| {
                self.decoders
                    .push((form, Box::new(Decoder::new(form.0, form.1))));
                self.decoders.len() - 1
            });
        &mut self.decoders[i].1
    }

    fn keep(&mut self, key: (u64, u64), heard: Heard) {
        self.bytes += size_of_val(&*heard.pcm) + size_of::<Stood>() + size_of::<Heard>();
        self.young.insert(key, heard);
        if self.bytes > GENERATION {
            self.old = std::mem::take(&mut self.young);
            self.bytes = 0;
        }
    }

    fn frame(
        &mut self,
        before: &Stood,
        form: (usize, u32),
        data: &[u8],
        bits: usize,
        pcm: &mut Vec<i16>,
    ) -> (Result<(), Error>, Arc<Stood>) {
        let mut mix = Mix::from(before.id);
        mix.word((bits as u64) << 32 | u64::from(form.1) << 2 | form.0 as u64);
        let (words, rest) = data.as_chunks::<8>();
        words.iter().for_each(|&w| mix.word(u64::from_le_bytes(w)));
        let mut last = [0u8; 8];
        last[..rest.len()].copy_from_slice(rest);
        mix.word(u64::from_le_bytes(last));
        mix.word(data.len() as u64);
        let [a, b] = mix.end();
        let key = (a, b);
        if let Some(heard) = self.old.remove(&key) {
            self.keep(key, heard);
        }
        if let Some(heard) = self.young.get(&key).or_else(|| self.old.get(&key)) {
            pcm.extend_from_slice(&heard.pcm);
            return (Ok(()), heard.after.clone());
        }
        let start = pcm.len();
        let decoder = self.decoder(form);
        decoder.take_up(&before.stand);
        let result = decoder.decode(data, bits, pcm);
        let after = Arc::new(Stood::new(decoder.stand()));
        if result.is_ok() {
            self.keep(
                key,
                Heard {
                    pcm: Box::from(&pcm[start..]),
                    after: after.clone(),
                },
            );
        }
        (result, after)
    }
}

pub(super) fn frame(
    voice: &mut Voice,
    channels: usize,
    rate: u32,
    data: &[u8],
    bits: usize,
) -> Result<(), Error> {
    let form = *voice.form.get_or_insert((channels, rate));
    let before = voice
        .stood
        .take()
        .unwrap_or_else(|| Arc::new(Stood::new(Stand::start(voice.carried.take().as_ref()))));
    let (result, after) = REPEATS.with(|repeats| {
        repeats
            .borrow_mut()
            .frame(&before, form, data, bits, &mut voice.pcm)
    });
    voice.stood = Some(after);
    result
}

pub(super) fn flush(voice: &mut Voice) {
    if let Some((stood, form)) = voice.stood.as_ref().zip(voice.form) {
        voice.last = Some(stood.overlap());
        REPEATS.with(|repeats| {
            let mut repeats = repeats.borrow_mut();
            let decoder = repeats.decoder(form);
            decoder.take_up(&stood.stand);
            decoder.flush(&mut voice.pcm);
        });
    }
}
