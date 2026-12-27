use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::pass::{Kind, Place};
use crate::vk::ffi::VkCommandBuffer;
use crate::vk::trail::Slots;

const SLOTS: usize = 1 << 17;
const LISTS: usize = 1 << 11;

static BOARD: OnceLock<Option<Slots>> = OnceLock::new();
static LISTED: Mutex<VecDeque<Arc<Listed>>> = Mutex::new(VecDeque::new());
static KEPT: Mutex<Option<HashMap<VkCommandBuffer, Arc<Listed>>>> = Mutex::new(None);

#[derive(Clone, Copy, Debug)]
pub(in crate::d3d12x) struct Passed {
    pub pass: u32,
    pub kind: Kind,
    pub program: u32,
    pub place: Place,
}

struct Listed {
    family: Option<u32>,
    passes: Vec<Passed>,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::d3d12x) struct Left {
    pub family: Option<u32>,
    pub list: u32,
    pub at: u32,
    pub of: u32,
    pub started: bool,
    pub passed: Passed,
}

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

fn board() -> Option<&'static Slots> {
    BOARD.get_or_init(|| Slots::open(SLOTS)).as_ref()
}

fn sent(list: Arc<Listed>) {
    let mut lists = held(&LISTED);
    if lists.len() == LISTS {
        lists.pop_front();
    }
    lists.push_back(list);
}

pub(super) struct Marks {
    board: &'static Slots,
    cmd: VkCommandBuffer,
    turns: usize,
    list: Listed,
}

impl Marks {
    pub(super) fn of(cmd: VkCommandBuffer, turns: usize, family: Option<u32>) -> Option<Self> {
        Some(Self { board: board()?, cmd, turns, list: Listed { family, passes: Vec::with_capacity(turns) } })
    }

    pub(super) fn start(&mut self, passed: Passed) {
        self.board.start(self.cmd, passed.pass);
        self.list.passes.push(passed);
    }

    pub(super) fn end(&self) {
        if let Some(last) = self.list.passes.last() {
            self.board.end(self.cmd, last.pass, self.list.passes.len() == self.turns);
        }
    }

    pub(super) fn close(self, keeps: bool) {
        let list = Arc::new(self.list);
        if keeps {
            held(&KEPT).get_or_insert_default().insert(self.cmd, Arc::clone(&list));
        }
        sent(list);
    }
}

pub(super) fn again(cmd: VkCommandBuffer) {
    let Some(board) = board() else { return };
    let Some(list) = held(&KEPT).as_ref().and_then(|kept| kept.get(&cmd).cloned()) else { return };
    list.passes.iter().for_each(|passed| board.forget(passed.pass));
    held(&LISTED).retain(|old| !Arc::ptr_eq(old, &list));
    sent(list);
}

fn left_of(board: &Slots, at: u32, list: &Listed, follow: usize, out: &mut Vec<Left>) {
    let told: Vec<_> = list.passes.iter().map(|passed| board.told(passed.pass)).collect();
    let Some(newest) = told.iter().rposition(|told| told.started) else { return };
    let ended = told.iter().rposition(|told| told.ended).map_or(0, |last| last + 1);
    let clear = told.iter().rposition(|told| told.clear).unwrap_or(0);
    let from = ended.max(clear);
    let passes = list.passes.iter().enumerate().skip(from).take_while(|&(turn, _)| turn <= newest + follow);
    out.extend(passes.map(|(turn, &passed)| Left {
        family: list.family,
        list: at,
        at: turn as u32,
        of: list.passes.len() as u32,
        started: turn <= newest,
        passed,
    }));
}

pub(in crate::d3d12x) fn left(follow: usize, most: usize) -> Vec<Left> {
    let Some(board) = BOARD.get().and_then(Option::as_ref) else { return Vec::new() };
    let Ok(lists) = LISTED.try_lock() else { return Vec::new() };
    let mut out = Vec::new();
    for (list, at) in lists.iter().zip(0..) {
        left_of(board, at, list, follow, &mut out);
        if out.len() >= most {
            break;
        }
    }
    out.truncate(most);
    out
}
