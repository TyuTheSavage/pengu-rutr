use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::rc::Rc;

use kodecs_opus::{Decoder, Error, Mapping};

use super::Voice;

const MAX_FRAMES: usize = 960;
const MAX_BYTES: usize = 1276;
const LISTED: usize = 500;
const VARIANTS: usize = 8;
const LONG_KEPT: usize = 4096;
const BUDGET: usize = 32 << 20;
const DECODER_BYTES: usize = 96 << 10;
const POOLED: usize = 32;
const REPLAYED_CHEAPLY: usize = 48;

pub(super) struct Clip {
    key: u64,
    channels: usize,
    said: Vec<Rc<[u8]>>,
    heard: VecDeque<Rc<[f32]>>,
    trimmed: usize,
    tail: Option<Decoder>,
    listed: bool,
    readers: Vec<(u32, usize)>,
    used: u64,
}

type Shared = Rc<RefCell<Clip>>;

#[derive(Default)]
pub(super) enum History {
    #[default]
    Start,
    Clip(Shared, usize),
    Live,
}

impl Clip {
    fn new(key: u64, channels: usize, tail: Decoder) -> Self {
        Self {
            key,
            channels,
            said: Vec::new(),
            heard: VecDeque::new(),
            trimmed: 0,
            tail: Some(tail),
            listed: true,
            readers: Vec::new(),
            used: 0,
        }
    }

    fn bytes(&self) -> usize {
        self.heard
            .iter()
            .map(|pcm| size_of_val::<[f32]>(pcm))
            .sum::<usize>()
            + self.said.iter().map(|data| data.len()).sum::<usize>()
            + if self.tail.is_some() {
                DECODER_BYTES
            } else {
                0
            }
    }

    fn at(&mut self, stream: u32, pos: usize) {
        match self.readers.iter_mut().find(|reader| reader.0 == stream) {
            Some(reader) => reader.1 = pos,
            None => self.readers.push((stream, pos)),
        }
        if self.listed {
            return;
        }
        let first = self
            .readers
            .iter()
            .map(|reader| reader.1)
            .min()
            .unwrap_or(pos);
        while self.trimmed < first && self.heard.pop_front().is_some() {
            self.trimmed += 1;
        }
    }

    fn leave(&mut self, stream: u32) {
        self.readers.retain(|reader| reader.0 != stream);
    }

    fn holds(&self, pos: usize, data: &[u8], samples: usize) -> bool {
        self.said.get(pos).is_some_and(|said| said.as_ref() == data)
            && pos
                .checked_sub(self.trimmed)
                .and_then(|i| self.heard.get(i))
                .is_some_and(|pcm| pcm.len() == samples)
    }
}

pub(super) struct Decoders([Vec<Decoder>; 2]);

impl Decoders {
    pub(super) fn new() -> Self {
        Self([Vec::new(), Vec::new()])
    }

    pub(super) fn acquire(&mut self, channels: usize) -> Result<Decoder, Error> {
        if let Some(bucket) = self.0.get_mut(channels.wrapping_sub(1))
            && let Some(mut existing) = bucket.pop()
            && existing.reset().is_ok()
        {
            return Ok(existing);
        }
        let layout = Mapping::family0(u8::try_from(channels).map_err(|_| Error::BadArg)?)?;
        Decoder::new(48_000, &layout)
    }

    pub(super) fn release(&mut self, channels: usize, decoder: Decoder) {
        if let Some(bucket) = self.0.get_mut(channels.wrapping_sub(1))
            && bucket.len() < POOLED
        {
            bucket.push(decoder);
        }
    }

    #[inline(never)]
    fn replayed(
        &mut self,
        channels: usize,
        said: &[Rc<[u8]>],
        samples: usize,
    ) -> Result<Decoder, Error> {
        let mut decoder = self.acquire(channels)?;
        let mut scratch = vec![0.; samples.max(MAX_FRAMES * channels)];
        for data in said {
            decoder.decode_float(data, &mut scratch)?;
        }
        Ok(decoder)
    }
}

#[derive(Default)]
pub(super) struct Clips {
    by_first: HashMap<u64, Vec<Shared>>,
    long: HashMap<u64, usize>,
    bytes: usize,
    now: u64,
}

impl Clips {
    pub(super) fn finish(&mut self, history: &mut History, stream: u32) {
        if let History::Clip(clip, _) = std::mem::take(history) {
            clip.borrow_mut().leave(stream);
        }
    }

    fn start(&mut self, channels: usize, data: &[u8], decoders: &mut Decoders) -> History {
        let mut h = DefaultHasher::new();
        (channels, data).hash(&mut h);
        let key = h.finish();
        if self.long.get(&key).is_some_and(|&most| most >= LISTED) {
            return History::Live;
        }
        if let Some(variants) = self.by_first.get(&key)
            && let Some(first) = variants.first()
        {
            let same = {
                let clip = first.borrow();
                clip.channels == channels
                    && clip.said.first().is_some_and(|said| said.as_ref() == data)
            };
            return if same {
                History::Clip(first.clone(), 0)
            } else {
                History::Live
            };
        }
        let Ok(decoder) = decoders.acquire(channels) else {
            return History::Live;
        };
        self.bytes += DECODER_BYTES;
        let clip = Rc::new(RefCell::new(Clip::new(key, channels, decoder)));
        self.by_first.insert(key, vec![clip.clone()]);
        History::Clip(clip, 0)
    }

    fn sibling(&self, mine: &Shared, pos: usize, data: &[u8], samples: usize) -> Option<Shared> {
        let clip = mine.borrow();
        self.by_first
            .get(&clip.key)?
            .iter()
            .find(|other| {
                !Rc::ptr_eq(other, mine) && {
                    let other = other.borrow();
                    other.holds(pos, data, samples) && other.said[..pos] == clip.said[..pos]
                }
            })
            .cloned()
    }

    fn unlist(&mut self, clip: &Shared) {
        let mut held = clip.borrow_mut();
        if !std::mem::replace(&mut held.listed, false) {
            return;
        }
        self.bytes = self.bytes.saturating_sub(held.bytes());
        if let Some(variants) = self.by_first.get_mut(&held.key) {
            variants.retain(|other| !Rc::ptr_eq(other, clip));
            if variants.is_empty() {
                self.by_first.remove(&held.key);
            }
        }
    }

    fn make_room(&mut self, decoders: &mut Decoders) {
        if self.bytes <= BUDGET {
            return;
        }
        let mut idle: Vec<Shared> = self
            .by_first
            .values()
            .flatten()
            .filter(|clip| Rc::strong_count(clip) == 1)
            .cloned()
            .collect();
        idle.sort_unstable_by_key(|clip| clip.borrow().used);
        for clip in idle {
            if self.bytes <= BUDGET / 8 * 7 {
                return;
            }
            let (short, tail, channels) = {
                let mut held = clip.borrow_mut();
                (
                    held.said.len() <= REPLAYED_CHEAPLY,
                    held.tail.take(),
                    held.channels,
                )
            };
            if let Some(tail) = tail {
                self.bytes = self.bytes.saturating_sub(DECODER_BYTES);
                decoders.release(channels, tail);
                if short {
                    continue;
                }
            }
            self.unlist(&clip);
        }
    }

    pub(super) fn decode(
        &mut self,
        voice: &mut Voice,
        stream: u32,
        data: &[u8],
        out: &mut [f32],
        decoders: &mut Decoders,
    ) -> Result<usize, Error> {
        let channels = voice.channels;
        let frames = out.len() / channels;
        let eligible = frames <= MAX_FRAMES && data.len() <= MAX_BYTES;
        self.now += 1;
        if matches!(voice.history, History::Start) {
            voice.history = if eligible {
                self.start(channels, data, decoders)
            } else {
                History::Live
            };
        }
        let History::Clip(clip, pos) = &voice.history else {
            return voice.live(decoders)?.decode_float(data, out);
        };
        let (mut clip, pos) = (clip.clone(), *pos);
        if !clip.borrow().holds(pos, data, out.len())
            && let Some(sibling) = self.sibling(&clip, pos, data, out.len())
        {
            clip.borrow_mut().leave(stream);
            clip = sibling;
        }
        if clip.borrow().holds(pos, data, out.len()) {
            let mut held = clip.borrow_mut();
            out.copy_from_slice(&held.heard[pos - held.trimmed]);
            held.used = self.now;
            held.at(stream, pos + 1);
            drop(held);
            voice.history = History::Clip(clip, pos + 1);
            return Ok(frames);
        }
        let diverged = pos < clip.borrow().said.len();
        if diverged || clip.borrow().tail.is_none() {
            let made = decoders.replayed(channels, &clip.borrow().said[..pos], out.len())?;
            if diverged {
                match self.forked(&clip, pos, eligible) {
                    Some(fork) => {
                        clip.borrow_mut().leave(stream);
                        clip = fork;
                    }
                    None => {
                        self.finish(&mut voice.history, stream);
                        voice.history = History::Live;
                        voice.decoder = Some(made);
                        return voice.live(decoders)?.decode_float(data, out);
                    }
                }
            }
            clip.borrow_mut().tail = Some(made);
            if clip.borrow().listed {
                self.bytes += DECODER_BYTES;
            }
        }
        let mut decoder = clip.borrow_mut().tail.take().ok_or(Error::BadArg)?;
        if clip.borrow().listed {
            self.bytes = self.bytes.saturating_sub(DECODER_BYTES);
        }
        let result = decoder.decode_float(data, out);
        let alone = clip
            .borrow()
            .readers
            .iter()
            .all(|reader| reader.0 == stream);
        let full = pos >= LISTED;
        if !eligible || !result.as_ref().is_ok_and(|&n| n == frames) || (full && alone) {
            if full {
                if self.long.len() >= LONG_KEPT {
                    self.long.clear();
                }
                self.long.insert(clip.borrow().key, pos);
                self.unlist(&clip);
            }
            self.finish(&mut voice.history, stream);
            voice.history = History::Live;
            voice.decoder = Some(decoder);
            return result;
        }
        if full {
            self.unlist(&clip);
        }
        {
            let mut held = clip.borrow_mut();
            held.tail = Some(decoder);
            held.said.push(Rc::from(data));
            held.heard.push_back(Rc::from(&*out));
            held.used = self.now;
            held.at(stream, pos + 1);
            if held.listed {
                self.bytes += size_of_val(out) + data.len() + DECODER_BYTES;
            }
        }
        voice.history = History::Clip(clip, pos + 1);
        self.make_room(decoders);
        result
    }

    fn forked(&mut self, from: &Shared, pos: usize, eligible: bool) -> Option<Shared> {
        let held = from.borrow();
        if !eligible || held.trimmed != 0 || !held.listed {
            return None;
        }
        let variants = self.by_first.get_mut(&held.key)?;
        if variants.len() >= VARIANTS {
            return None;
        }
        let fork = Clip {
            key: held.key,
            channels: held.channels,
            said: held.said[..pos].to_vec(),
            heard: held.heard.iter().take(pos).cloned().collect(),
            trimmed: 0,
            tail: None,
            listed: true,
            readers: Vec::new(),
            used: self.now,
        };
        self.bytes += fork.bytes();
        let fork = Rc::new(RefCell::new(fork));
        variants.push(fork.clone());
        Some(fork)
    }
}
