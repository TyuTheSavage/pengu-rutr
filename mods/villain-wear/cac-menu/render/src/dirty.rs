//! Dirty rectangles. A frame carries a bounded set of changed rectangles (never more than `MAX_RECTS`, never
//! allocated on the Present side); overflow collapses to a covering rectangle or to "everything". `TileDiff`
//! finds the changed tiles between two canvases by hashing, so a still UI costs the GPU nothing.

pub const MAX_RECTS: usize = 16;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    pub fn new(x: u32, y: u32, w: u32, h: u32) -> Rect {
        Rect { x, y, w, h }
    }
    pub fn right(&self) -> u32 {
        self.x.saturating_add(self.w)
    }
    pub fn bottom(&self) -> u32 {
        self.y.saturating_add(self.h)
    }
    pub fn area(&self) -> u64 {
        self.w as u64 * self.h as u64
    }
    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }
    pub fn union(&self, o: &Rect) -> Rect {
        if self.is_empty() {
            return *o;
        }
        if o.is_empty() {
            return *self;
        }
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Rect { x, y, w: self.right().max(o.right()) - x, h: self.bottom().max(o.bottom()) - y }
    }
    pub fn touches(&self, o: &Rect) -> bool {
        self.x <= o.right() && o.x <= self.right() && self.y <= o.bottom() && o.y <= self.bottom()
    }
    pub fn contains(&self, o: &Rect) -> bool {
        o.x >= self.x && o.y >= self.y && o.right() <= self.right() && o.bottom() <= self.bottom()
    }
    pub fn clamp_to(&self, w: u32, h: u32) -> Rect {
        let x = self.x.min(w);
        let y = self.y.min(h);
        Rect { x, y, w: self.right().min(w).saturating_sub(x), h: self.bottom().min(h).saturating_sub(y) }
    }
}

/// A bounded set of rectangles, or "the whole canvas".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtySet {
    rects: [Rect; MAX_RECTS],
    len: u8,
    full: bool,
    /// Canvas size this set refers to (for the "mostly dirty, so everything" rule and clamping).
    w: u32,
    h: u32,
}

impl DirtySet {
    pub fn empty(w: u32, h: u32) -> DirtySet {
        DirtySet { rects: [Rect::default(); MAX_RECTS], len: 0, full: false, w, h }
    }
    pub fn full(w: u32, h: u32) -> DirtySet {
        DirtySet { full: true, ..DirtySet::empty(w, h) }
    }
    pub fn is_full(&self) -> bool {
        self.full
    }
    pub fn is_empty(&self) -> bool {
        !self.full && self.len == 0
    }
    pub fn rects(&self) -> &[Rect] {
        &self.rects[..self.len as usize]
    }
    pub fn size(&self) -> (u32, u32) {
        (self.w, self.h)
    }
    pub fn make_full(&mut self) {
        self.full = true;
        self.len = 0;
    }

    /// Adds a rectangle. Never grows past `MAX_RECTS`: when full, the two rectangles whose union wastes the
    /// least area are merged; if the set then covers most of the canvas it becomes `full`.
    pub fn add(&mut self, r: Rect) {
        let r = r.clamp_to(self.w, self.h);
        if self.full || r.is_empty() {
            return;
        }
        // absorb into a rectangle it touches
        for i in 0..self.len as usize {
            if self.rects[i].contains(&r) {
                return;
            }
        }
        let mut r = r;
        let mut i = 0;
        while i < self.len as usize {
            if r.touches(&self.rects[i]) {
                r = r.union(&self.rects[i]);
                self.rects[i] = self.rects[self.len as usize - 1];
                self.len -= 1;
                i = 0;
            } else {
                i += 1;
            }
        }
        if (self.len as usize) < MAX_RECTS {
            self.rects[self.len as usize] = r;
            self.len += 1;
        } else {
            // overflow: merge the pair (including `r`) that wastes the least area
            let mut all: Vec<Rect> = self.rects[..self.len as usize].to_vec();
            all.push(r);
            let (mut bi, mut bj, mut best) = (0, 1, u64::MAX);
            for a in 0..all.len() {
                for b in a + 1..all.len() {
                    let u = all[a].union(&all[b]);
                    let waste = u.area().saturating_sub(all[a].area() + all[b].area());
                    if waste < best {
                        (bi, bj, best) = (a, b, waste);
                    }
                }
            }
            let merged = all[bi].union(&all[bj]);
            all.remove(bj);
            all[bi] = merged;
            self.len = 0;
            for x in all {
                self.rects[self.len as usize] = x;
                self.len += 1;
            }
        }
        let covered: u64 = self.rects().iter().map(|r| r.area()).sum();
        if self.w as u64 * self.h as u64 > 0 && covered * 10 >= self.w as u64 * self.h as u64 * 6 {
            self.make_full();
        }
    }

    /// Everything dirty in `o` is dirty here too.
    pub fn merge(&mut self, o: &DirtySet) {
        if o.full || (o.w, o.h) != (self.w, self.h) {
            self.make_full();
            return;
        }
        for r in o.rects() {
            self.add(*r);
        }
    }

    /// Whether every pixel of `r` is inside this set (exact: coordinate compression over at most MAX_RECTS rects).
    pub fn covers(&self, r: &Rect) -> bool {
        if self.full || r.is_empty() {
            return true;
        }
        let (x1, y1) = (r.right(), r.bottom());
        let mut xs = vec![r.x, x1];
        let mut ys = vec![r.y, y1];
        for q in self.rects() {
            for v in [q.x, q.right()] {
                if v > r.x && v < x1 {
                    xs.push(v);
                }
            }
            for v in [q.y, q.bottom()] {
                if v > r.y && v < y1 {
                    ys.push(v);
                }
            }
        }
        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();
        for yw in ys.windows(2) {
            for xw in xs.windows(2) {
                let (x, y) = (xw[0], yw[0]);
                if !self.rects().iter().any(|q| x >= q.x && x < q.right() && y >= q.y && y < q.bottom()) {
                    return false;
                }
            }
        }
        true
    }
}

/// Changed-tile finder: hashes fixed-size tiles of each canvas and compares with the previous one.
pub struct TileDiff {
    tile: u32,
    hashes: Vec<u64>,
    w: u32,
    h: u32,
}

fn hash_tile(px: &[u8], w: u32, x0: u32, y0: u32, tw: u32, th: u32) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for y in y0..y0 + th {
        let start = (y as usize * w as usize + x0 as usize) * 4;
        let row = &px[start..start + tw as usize * 4];
        let mut chunks = row.chunks_exact(8);
        for c in &mut chunks {
            h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x9E3779B97F4A7C15);
            h ^= h >> 32;
        }
        for &b in chunks.remainder() {
            h = (h ^ b as u64).wrapping_mul(0x9E3779B97F4A7C15);
            h ^= h >> 32;
        }
    }
    h
}

impl TileDiff {
    pub fn new(tile: u32) -> TileDiff {
        TileDiff { tile: tile.max(8), hashes: vec![], w: 0, h: 0 }
    }

    /// The dirty set between the previous canvas given to this and `px`. The first canvas, a size change, and
    /// `force_full` all give `full`.
    pub fn update(&mut self, w: u32, h: u32, px: &[u8], force_full: bool) -> DirtySet {
        assert_eq!(Some(px.len()), (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(4)));
        let t = self.tile;
        let (cols, rows) = (w.div_ceil(t), h.div_ceil(t));
        let resized = (w, h) != (self.w, self.h) || self.hashes.len() != (cols * rows) as usize;
        let mut new = Vec::with_capacity((cols * rows) as usize);
        let mut set = DirtySet::empty(w, h);
        for ty in 0..rows {
            let mut run: Option<Rect> = None;
            for tx in 0..cols {
                let (x0, y0) = (tx * t, ty * t);
                let (tw, th) = (t.min(w - x0), t.min(h - y0));
                let hv = hash_tile(px, w, x0, y0, tw, th);
                new.push(hv);
                let changed = resized || self.hashes[(ty * cols + tx) as usize] != hv;
                if changed {
                    let r = Rect::new(x0, y0, tw, th);
                    run = Some(run.map_or(r, |q| q.union(&r)));
                } else if let Some(q) = run.take() {
                    set.add(q);
                }
            }
            if let Some(q) = run {
                set.add(q);
            }
        }
        self.hashes = new;
        self.w = w;
        self.h = h;
        if resized || force_full {
            return DirtySet::full(w, h);
        }
        set
    }
}
