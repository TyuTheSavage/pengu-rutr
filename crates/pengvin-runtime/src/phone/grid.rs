//! The objects behind the grid's tiles. The title makes them in its fill; past that none can be
//! made, so what the grid shows changes by giving each object another place and other fields.

/// The bytes of a tile's item past its class: the next object starts right after them.
pub(super) const ITEM_SIZE: usize = 0x18;
/// The bytes of them that say what the tile shows.
pub(super) const ITEM_SHOWN: usize = 0x13;
pub(super) const ITEM_ID: u64 = 0x0;
pub(super) const ITEM_LABEL: u64 = 0x4;
pub(super) const ITEM_ICON: u64 = 0x8;
pub(super) const ITEM_DOT: u64 = 0x10;
const ITEM_ENABLED: u64 = 0x11;
const ITEM_PULSE: u64 = 0x12;

/// What a tile shows: its item's fields, and the word beside the item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Cell {
    pub fields: [u8; ITEM_SIZE],
    pub word: u64,
}

impl Cell {
    fn part<const N: usize>(&self, at: u64) -> [u8; N] {
        std::array::from_fn(|i| self.fields[at as usize + i])
    }

    fn set(&mut self, at: u64, bytes: &[u8]) {
        self.fields[at as usize..][..bytes.len()].copy_from_slice(bytes);
    }

    pub(super) fn id(&self) -> u32 {
        u32::from_le_bytes(self.part(ITEM_ID))
    }

    pub(super) fn label(&self) -> u32 {
        u32::from_le_bytes(self.part(ITEM_LABEL))
    }

    pub(super) fn icon(&self) -> u64 {
        u64::from_le_bytes(self.part(ITEM_ICON))
    }

    /// The mark of something new.
    pub(super) fn dot(&self) -> bool {
        self.fields[ITEM_DOT as usize] != 0
    }

    pub(super) fn set_dot(&mut self, dot: bool) {
        self.set(ITEM_DOT, &[u8::from(dot)]);
    }

    /// Whether it can be opened; one that cannot is faded.
    pub(super) fn enabled(&self) -> bool {
        self.fields[ITEM_ENABLED as usize] != 0
    }

    /// This tile as one of PengVIn's, with picture `icon` when it has one.
    pub(super) fn made(mut self, id: u32, label: u32, icon: Option<u64>, dot: bool) -> Self {
        self.set(ITEM_ID, &id.to_le_bytes());
        self.set(ITEM_LABEL, &label.to_le_bytes());
        if let Some(icon) = icon {
            self.set(ITEM_ICON, &icon.to_le_bytes());
        }
        self.set_dot(dot);
        self.set(ITEM_ENABLED, &[1]);
        self.set(ITEM_PULSE, &[0]);
        self
    }
}

/// An object of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    /// What it shows, or last did.
    pub cell: Cell,
    /// Which of the title's tiles it was made for, if it was for one.
    pub title: Option<usize>,
}

/// The grid's objects in the order of its storage; the first `shown` are on the grid.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Board {
    /// The title's tiles as its script made them.
    pub title: Vec<Cell>,
    pub slots: Vec<Slot>,
    pub shown: usize,
}

impl Board {
    /// The grid as the script filled it.
    pub(super) fn new(title: Vec<Cell>) -> Self {
        let slots = title.iter().enumerate().map(|(i, &cell)| Slot {
            cell,
            title: Some(i),
        });
        Self {
            slots: slots.collect(),
            shown: title.len(),
            title,
        }
    }

    /// The tile a new one copies: the last with an icon, else the last.
    pub(super) fn template(&self) -> Option<Cell> {
        let mut last = self.title.iter().rev();
        let icon = last.clone().find(|c| c.icon() != 0);
        icon.or(last.next()).copied()
    }

    /// The ids on the grid.
    pub(super) fn ids(&self) -> Vec<u32> {
        self.slots[..self.shown]
            .iter()
            .map(|s| s.cell.id())
            .collect()
    }

    /// Which object goes to each place for the grid to show the tiles `wanted`: first those on it,
    /// then the rest. The script keeps hold of the objects it made, so each of its tiles stays on
    /// its own; one of a faded tile stays faded, so PengVIn's take those last.
    pub(super) fn plan(&self, wanted: &[u32]) -> Option<Vec<usize>> {
        let mut free: Vec<usize> = (0..self.slots.len()).collect();
        let mut order = vec![None; wanted.len()];
        let made_for = |slot: usize| self.slots[slot].title.map(|t| self.title[t]);
        let mut give = |fits: &dyn Fn(usize, u32) -> bool| {
            for (place, &id) in order.iter_mut().zip(wanted) {
                if place.is_none()
                    && let Some(at) = free.iter().position(|&slot| fits(slot, id))
                {
                    *place = Some(free.remove(at));
                }
            }
        };
        give(&|slot, id| made_for(slot).is_some_and(|cell| cell.id() == id));
        give(&|slot, id| self.slots[slot].cell.id() == id);
        give(&|slot, _| made_for(slot).is_none());
        give(&|slot, _| made_for(slot).is_some_and(|cell| cell.enabled()));
        give(&|_, _| true);
        let mut order: Vec<usize> = order.into_iter().collect::<Option<_>>()?;
        order.extend(free);
        Some(order)
    }
}
