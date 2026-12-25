use crate::app::Key;
use crate::canvas::Rect;

#[derive(Clone, Debug, PartialEq)]
pub struct Spots<T>(pub Vec<(T, Rect)>);

impl<T> Default for Spots<T> {
    fn default() -> Self {
        Spots(Vec::new())
    }
}

pub fn dir(k: Key) -> Option<(f32, f32)> {
    match k {
        Key::Left => Some((-1.0, 0.0)),
        Key::Right => Some((1.0, 0.0)),
        Key::Up => Some((0.0, -1.0)),
        Key::Down => Some((0.0, 1.0)),
        _ => None,
    }
}

fn mid(r: &Rect) -> (f32, f32) {
    (r.x + r.w / 2.0, r.y + r.h / 2.0)
}

impl<T: Copy + PartialEq> Spots<T> {
    pub fn push(&mut self, t: T, r: Rect) {
        self.0.push((t, r));
    }

    pub fn at(&self, x: f32, y: f32) -> Option<T> {
        self.0.iter().find(|(_, r)| r.contains(x, y)).map(|s| s.0)
    }

    pub fn rect(&self, t: T) -> Option<Rect> {
        self.0.iter().find(|s| s.0 == t).map(|s| s.1)
    }

    pub fn has(&self, t: T) -> bool {
        self.0.iter().any(|s| s.0 == t)
    }

    pub fn first(&self) -> Option<T> {
        self.0.first().map(|s| s.0)
    }

    pub fn last(&self) -> Option<T> {
        self.0.last().map(|s| s.0)
    }

    pub fn step(&self, t: T, d: i32) -> Option<T> {
        let i = self.0.iter().position(|s| s.0 == t)? as i32;
        Some(self.0[(i + d).clamp(0, self.0.len() as i32 - 1) as usize].0)
    }

    pub fn only(&self, keep: impl Fn(T) -> bool) -> Spots<T> {
        Spots(self.0.iter().copied().filter(|s| keep(s.0)).collect())
    }

    pub fn row(&self, t: T, down: bool) -> Option<T> {
        let (cx, cy) = mid(&self.rect(t)?);
        let ys = self.0.iter().map(|(_, r)| mid(r).1).filter(|&y| if down { y > cy + 1.0 } else { y < cy - 1.0 });
        let row_y = if down { ys.min_by(f32::total_cmp)? } else { ys.max_by(f32::total_cmp)? };
        self.0.iter().filter(|(_, r)| (mid(r).1 - row_y).abs() < 1.0).min_by(|a, b| (mid(&a.1).0 - cx).abs().total_cmp(&(mid(&b.1).0 - cx).abs())).map(|x| x.0)
    }

    pub fn toward(&self, t: T, k: Key, edge: bool, side_w: f32) -> Option<T> {
        let from = self.rect(t)?;
        let (dx, dy) = dir(k)?;
        let (fx, fy) = mid(&from);
        let gap = |a0: f32, a1: f32, b0: f32, b1: f32| (b0 - a1).max(a0 - b1).max(0.0);
        let mut best: Option<(f32, T)> = None;
        for &(s, r) in &self.0 {
            let (cx, cy) = mid(&r);
            let along = (cx - fx) * dx + (cy - fy) * dy;
            let ahead = match (edge, dx as i32, dy as i32) {
                (false, _, _) => along > 4.0,
                (true, 0, -1) => r.bottom() <= from.y + 4.0,
                (true, 0, 1) => r.y >= from.bottom() - 4.0,
                (true, -1, 0) => r.right() <= from.x + 4.0,
                (true, _, _) => r.x >= from.right() - 4.0,
            };
            if s == t || !ahead {
                continue;
            }
            let side = if dy != 0.0 { gap(from.x, from.right(), r.x, r.right()) + (cx - fx).abs() * 0.1 } else { gap(from.y, from.bottom(), r.y, r.bottom()) + (cy - fy).abs() * 0.1 };
            let score = along.abs() + side * side_w;
            if best.is_none_or(|(b, _)| score < b) {
                best = Some((score, s));
            }
        }
        best.map(|(_, s)| s)
    }
}
