use std::cmp::Reverse;
use std::ops::Range;

pub(super) const LARGE: usize = 32;
const FRAMES: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct Life {
    pub first: u32,
    pub last: u32,
    pub pages: usize,
}

impl Life {
    fn grain(&self) -> usize {
        self.pages.next_power_of_two().min(LARGE)
    }

    fn meets(&self, other: &Life) -> bool {
        self.first <= other.last && other.first <= self.last
    }
}

pub(super) struct Plan {
    pub pages: Vec<Range<usize>>,
    pub at: Vec<usize>,
    pub room: usize,
    pub top: usize,
    pub way: &'static str,
}

struct Run {
    index: usize,
    page: usize,
    len: usize,
}

fn runs(numbers: &[usize]) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (index, page) in numbers.iter().map(|number| number / FRAMES).enumerate() {
        match runs.last_mut() {
            Some(run) if run.page + run.len == page => run.len += 1,
            _ => runs.push(Run { index, page, len: 1 }),
        }
    }
    runs
}

fn place(runs: &[Run], taken: &[(Range<usize>, u32)], from: usize, life: &Life) -> Option<usize> {
    let grain = life.grain();
    runs.iter().find_map(|run| {
        let mut at = run.page.max(from).next_multiple_of(grain);
        for (taken, _) in taken {
            if taken.end <= at {
                continue;
            }
            if at + life.pages <= taken.start {
                break;
            }
            at = taken.end.next_multiple_of(grain);
        }
        (at + life.pages <= run.page + run.len).then_some(at)
    })
}

fn apart(lives: &[Life], runs: &[Run]) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..lives.len()).collect();
    order.sort_by_key(|&i| (lives[i].first, Reverse(lives[i].pages)));
    let mut starts = vec![0; lives.len()];
    let mut taken: Vec<(Range<usize>, u32)> = Vec::new();
    let mut next = 0;
    for i in order {
        let life = &lives[i];
        taken.retain(|&(_, last)| last >= life.first);
        let at = place(runs, &taken, next, life).or_else(|| place(runs, &taken, 0, life))?;
        next = at + life.pages;
        let slot = taken.partition_point(|(range, _)| range.start < at);
        taken.insert(slot, (at..next, life.last));
        starts[i] = at;
    }
    Some(starts)
}

fn packed(lives: &[Life], runs: &[Run]) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..lives.len()).collect();
    order.sort_by_key(|&i| (Reverse(lives[i].pages), lives[i].first));
    let mut starts = vec![0; lives.len()];
    for (done, &i) in order.iter().enumerate() {
        let mut taken: Vec<(Range<usize>, u32)> = order[..done]
            .iter()
            .filter(|&&j| lives[j].meets(&lives[i]))
            .map(|&j| (starts[j]..starts[j] + lives[j].pages, lives[j].last))
            .collect();
        taken.sort_unstable_by_key(|(range, _)| range.start);
        starts[i] = place(runs, &taken, 0, &lives[i])?;
    }
    Some(starts)
}

fn laid(pages: Vec<Range<usize>>, lives: &[Life], way: &'static str) -> Plan {
    let mut room: usize = 0;
    let at = lives
        .iter()
        .map(|life| {
            let at = room.next_multiple_of(life.grain());
            room = at + life.pages;
            at
        })
        .collect();
    let top = pages.iter().map(|range| range.end).max().unwrap_or(0);
    Plan { pages, at, room, top, way }
}

pub(super) fn large(lives: &[Life], numbers: &[usize]) -> Option<Plan> {
    let runs = runs(numbers);
    let (starts, way) = apart(lives, &runs)
        .map(|starts| (starts, "apart"))
        .or_else(|| packed(lives, &runs).map(|starts| (starts, "packed")))?;
    let pages = starts
        .iter()
        .zip(lives)
        .map(|(&at, life)| {
            let run = runs.iter().find(|run| (run.page..run.page + run.len).contains(&at))?;
            let first = run.index + at - run.page;
            Some(first..first + life.pages)
        })
        .collect::<Option<Vec<_>>>()?;
    Some(laid(pages, lives, way))
}
