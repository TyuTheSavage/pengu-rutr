use std::cell::Cell;
use std::ffi::c_void;

use pengvin_core::cuts::Cut;

use super::ffi::{VkCommandBuffer, VkSemaphore, VkSemaphoreSubmitInfo, VkStructureType};

const VK_STRUCTURE_TYPE_SEMAPHORE_LABEL_PENGVIN: VkStructureType = 1_000_999_020;

type Point = (VkSemaphore, u64);

#[repr(C)]
#[derive(Clone, Copy)]
struct VkSemaphoreLabelPENGVIN {
    s_type: VkStructureType,
    next: *const c_void,
    address: u64,
    value: u32,
}

const _: () = assert!(size_of::<VkSemaphoreLabelPENGVIN>() == 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label {
    pub address: u64,
    pub value: u32,
    pub turn: u64,
    pub written_in: VkCommandBuffer,
}

#[derive(Clone, Copy)]
struct Noted {
    point: Point,
    label: Label,
    info: VkSemaphoreLabelPENGVIN,
}

impl Noted {
    fn new(point: Point, label: Label) -> Self {
        let info = VkSemaphoreLabelPENGVIN {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_LABEL_PENGVIN,
            next: std::ptr::null(),
            address: label.address,
            value: label.value,
        };
        Self { point, label, info }
    }
}

static ON_CARD: Cut = Cut::new(6);
static BY_LABEL: Cut = Cut::new(21);
static PROLOGUE_APART: Cut = Cut::new(22);
static PARKED: Cut = Cut::new(23);

thread_local! {
    static NOTED: Cell<Option<Noted>> = const { Cell::new(None) };
}

pub fn register() {
    BY_LABEL.register("async-labels");
    PROLOGUE_APART.register("async-prologue");
    PARKED.register("async-parked-waits");
}

pub fn prologue_apart() -> bool {
    PROLOGUE_APART.on()
}

pub fn on() -> bool {
    BY_LABEL.on() && ON_CARD.on()
}

#[must_use]
pub struct Held(());

impl Drop for Held {
    fn drop(&mut self) {
        NOTED.set(None);
    }
}

pub fn hold(noted: Option<(Point, Label)>) -> Held {
    NOTED.set(noted.map(|(point, label)| Noted::new(point, label)));
    Held(())
}

pub fn covers(point: Point, label: Option<Label>, in_any_list: bool) -> bool {
    let Some(noted) = NOTED.get().filter(|noted| noted.point == point) else {
        return true;
    };
    let Some(label) = label else { return false };
    if label.address != noted.label.address && !in_any_list && label.written_in != noted.label.written_in {
        return false;
    }
    if label.turn > noted.label.turn {
        NOTED.set(Some(Noted::new(point, label)));
    }
    true
}

pub fn whole(point: Point) {
    if NOTED.get().is_some_and(|noted| noted.point == point) {
        NOTED.set(None);
    }
}

pub(super) fn wait(&point: &Point) -> VkSemaphoreSubmitInfo {
    let mut info = VkSemaphoreSubmitInfo::point(point.0, point.1);
    NOTED.with(|cell| {
        if let Some(noted) = unsafe { &*cell.as_ptr() }
            && noted.point == point
        {
            info.pNext = (&raw const noted.info).cast();
        }
    });
    info
}
