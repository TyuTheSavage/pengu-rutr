//! The title 1.0.2.1's phone: its home object, its grid and the functions that change them. Every
//! read and write is guarded; a title function that faults ends the phone apps for the session.

use pengvin_loader::title_read;

use super::grid::{
    Board, Cell, ITEM_DOT, ITEM_ICON, ITEM_ID, ITEM_LABEL, ITEM_SHOWN, ITEM_SIZE, Slot,
};
use super::landing;
use super::state::{Focus, GRID_FIELD, Home, Pill, SPARE_ID};
use super::{COLUMNS, ROWS};

/// Code of the title's: what it is, where, and the bytes there.
pub(super) type Code = (&'static str, usize, &'static [u8]);

/// The size of the title's image.
const IMAGE: usize = 184_995_840;
/// The title's functions this uses.
pub(super) const NEW: usize = 0x7C_D470;
pub(super) const ARRAY_STORE: usize = 0x3DF_DBB0;
/// Makes an array: its length, its room and the class of what it holds.
pub(super) const NEW_ARRAY: usize = 0xAE_B590;
pub(super) const NEW_ARRAY_BYTES: [u8; 16] = [
    0x56, 0x48, 0x83, 0xEC, 0x20, 0x85, 0xD2, 0x89, 0xCE, 0x0F, 0x44, 0xD1, 0x4C, 0x89, 0xC1, 0xE8,
];
/// Where the scripts' new objects are and where the older ones, and how much of each there is.
pub(super) const YOUNG: usize = 0xABC_E178;
const YOUNG_SIZE: u64 = 0x20_0000;
pub(super) const OLD: usize = 0xABC_E1E8;
const OLD_SIZE: u64 = 0x100_0000;
/// A byte for each 512 of the older ones: whether any there holds a new one. The collector looks only
/// at those.
pub(super) const CARDS: usize = 0xABC_E1F8;
const CARD: u32 = 9;
pub(super) const NOTIFY_FIELD: usize = 0x151_7F10;
pub(super) const NOTIFY_APPENDED: usize = 0x44D_1310;
/// What the title's own clear of a list runs: the views let go of its tiles.
const NOTIFY_CLEARED: usize = 0x5A7_4BB0;
/// Runs a script's function: the script's thread, the function, how many arguments and where they
/// are, where its results go and how many.
pub(super) const SCRIPT_CALL: usize = 0x3DE_1F10;
pub(super) const LOCK: usize = 0x4B40;
pub(super) const UNLOCK: usize = 0x4D9_DAB0;
/// The scripts' UI lock.
const LOCK_OBJECT: usize = 0xAAD_44E0;

pub(super) const FUNCTIONS: [Code; 8] = [
    (
        "new",
        NEW,
        &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0x5C, 0x24, 0x28, 0x48, 0x89,
            0xCE, 0x48, 0x89, 0xD7,
        ],
    ),
    (
        "array store",
        ARRAY_STORE,
        &[
            0x4C, 0x8B, 0x49, 0x20, 0x48, 0x89, 0xC8, 0x45, 0x8B, 0x51, 0x6C, 0x41, 0xF6, 0xC2,
            0x1C, 0x74, 0x50,
        ],
    ),
    (
        "field notify",
        NOTIFY_FIELD,
        &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x89, 0xCE, 0xE8,
        ],
    ),
    (
        "append notify",
        NOTIFY_APPENDED,
        &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60, 0x48, 0x8D, 0x54, 0x24, 0x20, 0x48, 0xC7,
            0x02, 0, 0, 0, 0, 0xE8,
        ],
    ),
    (
        "clear notify",
        NOTIFY_CLEARED,
        &[
            0x56, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0x54, 0x24, 0x20, 0x48, 0xC7, 0x02, 0, 0, 0,
            0, 0xE8,
        ],
    ),
    (
        "UI lock",
        LOCK,
        &[
            0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x69,
            0x1C,
        ],
    ),
    (
        "UI unlock",
        UNLOCK,
        &[
            0x48, 0x8B, 0x01, 0xFF, 0x49, 0x10, 0x75, 0x2A, 0x49, 0xB8, 0, 0, 0, 0, 0xFF, 0xFF,
        ],
    ),
    (
        "object of a number",
        NUMBERED,
        &[
            0x56, 0x48, 0x83, 0xEC, 0x30, 0x85, 0xC9, 0x0F, 0x84, 0x8D, 0, 0, 0, 0x89, 0xCE,
        ],
    ),
];

/// The title's check for a text: it takes the texts' lock and looks in any table.
pub(super) const TEXT_EXISTS: usize = 0x1CD_5270;
const TEXT_EXISTS_BYTES: [u8; 10] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0x3D];
/// Finds a text's entry in the tables its first argument points to the number of.
pub(super) const FIND_TEXT: usize = 0x375_80D0;
pub(super) const FIND_TEXT_BYTES: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78,
];
pub(super) const ANY_TABLE: u64 = 0xFFFF_FFFF_0000_0000;
/// The second function of the class of an entry that is plain text; its words are its first field.
pub(super) const TEXT_WORDS: usize = 0x375_6770;
const MOST_TEXT: usize = 128;

/// The home's name and its class's type.
pub(super) const HOME_NAME: u32 = 0x5AF9_E133;
const HOME_CLASS: u32 = 0x910D_6A0F;
const WRAPPER_CLASS: u32 = 0x3300_F2B0;
const ITEM_CLASS: u32 = 0x5E56_4F80;
/// A class's type, and its flags: a wrapper with a finalizer or of a value class is no template.
pub(super) const CLASS_TYPE: u64 = 0x18;
const CLASS_FLAGS: u64 = 0x6C;
const CLASS_FLAGS_REFUSED: u32 = 0x405C;

/// The home's fields.
pub(super) const INPUTS: u64 = 0x40;
/// The key of the picture behind the grid.
pub(super) const BACKGROUND: u64 = 0x50;
pub(super) const PILL_LABEL: u64 = 0x44;
/// The fields of its [`Pill`], and whether each is a byte.
const PILL: [(u64, bool); 4] = [
    (PILL_LABEL, false),
    (0x48, false),
    (0x90, true),
    (0x98, true),
];

/// The list of the reminders, the key of the weather's picture and how warm it is.
pub(super) const REMINDERS: u64 = 0x30;
const WEATHER: u64 = 0x68;
const WARMTH: u64 = 0x70;

const LIST_STORAGE: u64 = 0x8;
const LIST_COUNT: u64 = 0x10;
const LIST_CHANGES: u64 = 0x14;
const ARRAY_LENGTH: u64 = 0x8;
const ARRAY_ROOM: u64 = 0xC;
const ARRAY_CLASS: u64 = 0x20;
const ARRAY_ELEMENTS: u64 = 0x28;
const MAX_ROOM: u32 = 64;
const WRAPPER_ITEM: u64 = 0x8;
const WRAPPER_WORD: u64 = 0x10;
/// An item's fields start past its class.
const ITEM_FIELDS: u64 = 0x8;

/// The objects the scripts registered: in how many groups, and past that where the first is.
pub(super) const REGISTRY: usize = 0x9E2_4948;
const FIRST_GROUP: u64 = 0x8;
const MOST_GROUPS: u32 = 64;
/// A group has a byte for each of its places, negative for a free one, and then the places.
const GROUP: u64 = 0x190;
const GROUP_PLACES: u32 = 16;
/// A place: the name, and past that what the title keeps of the object.
const PLACE: u64 = 0x18;
const PLACE_KEPT: u64 = 0x8;
/// The collector's number for the object.
const KEPT_NUMBER: u64 = 0x4C0;
/// Finds the object of such a number.
pub(super) const NUMBERED: usize = 0x154_0FD0;

/// Why the title's phone cannot take PengVIn's apps any more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Fault(pub &'static str);

pub(super) fn read<T: Copy + Default>(at: u64) -> Option<T> {
    let mut value = T::default();
    // SAFETY: `T` is plain data; the bytes are its own.
    let bytes =
        unsafe { std::slice::from_raw_parts_mut((&raw mut value).cast::<u8>(), size_of::<T>()) };
    title_read::read(at, bytes).then_some(value)
}

pub(super) fn write<T: Copy>(at: u64, value: T) -> bool {
    // SAFETY: as in `read`.
    let bytes =
        unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) };
    title_read::write(at as usize, bytes)
}

#[derive(Clone, Copy)]
pub(super) struct Title {
    pub base: usize,
}

/// Why the grid did not take a change; the title goes on.
pub(super) type Refused = &'static str;

const MOVED: Refused = "the collector ran";

/// The grid's list as it stands. The collector moves it, the home and all it holds whenever the title
/// allocates: read it again after any call that can.
#[derive(Debug, Clone, Copy)]
struct Grid {
    list: u64,
    storage: u64,
    length: u32,
    count: u32,
    changes: u32,
    room: u32,
}

impl Title {
    /// Whether the title has `bytes` at `rva`.
    fn has(self, rva: usize, bytes: &[u8]) -> bool {
        let mut seen = vec![0; bytes.len()];
        title_read::read((self.base + rva) as u64, &mut seen) && seen == bytes
    }

    /// Whether the title has each of `code`, named, at its place.
    pub(super) fn known(self, code: &[Code]) -> Result<(), String> {
        match code.iter().find(|(_, rva, bytes)| !self.has(*rva, bytes)) {
            Some((name, ..)) => Err(format!("the title's {name} is not as known")),
            None => Ok(()),
        }
    }

    fn call(self, rva: usize, args: [u64; 3], what: &'static str) -> Result<u64, Fault> {
        let all = [args[0], args[1], args[2], 0, 0, 0, 0, 0];
        // SAFETY: a title function checked by its bytes, given the arguments it takes.
        unsafe { title_read::call_win64_guarded_at(self.base + rva, &all) }
            .map_err(|_why| Fault(what))
    }

    /// The object a script's `handle` names, 0 for none; `rva` is the title's own look-up.
    pub(super) fn object(self, rva: usize, handle: [u64; 2]) -> Result<u64, Fault> {
        let args = [(&raw const handle) as u64, 0, 0];
        self.call(rva, args, "looking up an object faulted")
    }

    /// Calls the title's function at `rva` for an `element` of its interface, under its lock.
    pub(super) fn changed(self, rva: usize, element: u64, what: u64) -> Result<(), Fault> {
        self.call(rva, [element, what, 0], "a change of the interface faulted")
            .map(drop)
    }

    /// The skeleton of `entity`, 0 for none, as the function at `at` of its class gives it.
    pub(super) fn skeleton(self, entity: u64, at: u64) -> Result<u64, Fault> {
        let class = read::<u64>(entity).filter(|&class| class != 0);
        let Some(get) = class.and_then(|class| read::<u64>(class + at)) else {
            return Ok(0);
        };
        let Some(rva) = (get as usize)
            .checked_sub(self.base)
            .filter(|&rva| rva < IMAGE)
        else {
            return Ok(0);
        };
        self.call(rva, [entity, 0, 0], "looking up a skeleton faulted")
    }

    /// The bone of `skeleton` with the name hashed as `name`; `rva` is the title's own look-up.
    pub(super) fn bone(self, rva: usize, skeleton: u64, name: u32) -> Result<Option<u32>, Fault> {
        let mut bone = -1i32;
        let args = [skeleton, u64::from(name), (&raw mut bone) as u64];
        let found = self.call(rva, args, "looking up a bone faulted")? as u8 != 0;
        Ok(u32::try_from(bone).ok().filter(|_| found))
    }

    /// Runs `function` on the script's `thread` with one result, as [`SCRIPT_CALL`] takes them.
    pub(super) fn run_script(
        self,
        thread: u64,
        function: u64,
        args: &[u64],
        result: u64,
    ) -> Result<(), Fault> {
        let at = args.as_ptr() as u64;
        let all = [thread, function, args.len() as u64, at, result, 1, 0, 0];
        // SAFETY: a title function checked by its bytes, given the arguments it takes.
        unsafe { title_read::call_win64_guarded_at(self.base + SCRIPT_CALL, &all) }
            .map(drop)
            .map_err(|_why| Fault("a function of the phone's script faulted"))
    }

    pub(super) fn lock(self) -> Result<(), Fault> {
        self.call(
            LOCK,
            [(self.base + LOCK_OBJECT) as u64, 0, 0],
            "the UI lock faulted",
        )
        .map(drop)
    }

    pub(super) fn unlock(self) -> Result<(), Fault> {
        self.call(
            UNLOCK,
            [(self.base + LOCK_OBJECT) as u64, 0, 0],
            "the UI unlock faulted",
        )
        .map(drop)
    }

    /// The lock of the title's texts, when what finds them is as known.
    pub(super) fn text_lock(self) -> Option<usize> {
        let exists = (self.base + TEXT_EXISTS) as u64;
        let known =
            self.has(TEXT_EXISTS, &TEXT_EXISTS_BYTES) && self.has(FIND_TEXT, &FIND_TEXT_BYTES);
        let next = exists + TEXT_EXISTS_BYTES.len() as u64;
        let far = read::<i32>(next).filter(|_| known)?;
        Some((next + 4).wrapping_add_signed(far.into()) as usize)
    }

    /// The title's text of `hash`, under `lock`: other threads of the title change the tables.
    pub(super) fn text(self, lock: usize, hash: u32) -> Result<Option<String>, Fault> {
        let mut table = ANY_TABLE;
        let args = [(&raw mut table) as u64, hash.into(), 1];
        self.call(LOCK, [lock as u64, 0, 0], "the texts' lock faulted")?;
        let found = self.call(FIND_TEXT, args, "finding a text faulted");
        let text = found.as_ref().ok().and_then(|&entry| self.words(entry));
        self.call(UNLOCK, [lock as u64, 0, 0], "the texts' unlock faulted")?;
        found.map(|_| text)
    }

    /// The words of a text's `entry`.
    fn words(self, entry: u64) -> Option<String> {
        let class = read::<u64>(entry).filter(|&c| entry != 0 && c != 0)?;
        if read::<u64>(class + 8)? != (self.base + TEXT_WORDS) as u64 {
            return None;
        }
        Self::line(read::<u64>(entry + 8)?)
    }

    /// The text at `words`, up to its NUL.
    fn line(words: u64) -> Option<String> {
        let words = Some(words).filter(|&w| w != 0)?;
        let bytes = (0..MOST_TEXT as u64).map_while(|i| read::<u8>(words + i).filter(|&b| b != 0));
        let text = String::from_utf8_lossy(&bytes.collect::<Vec<_>>()).into_owned();
        Some(text).filter(|text| !text.is_empty())
    }

    /// The notify of the home's `field` under the scripts' UI lock, as the title's own natives call it.
    fn notify_field(self, home: Home, field: u64) -> Result<(), Fault> {
        let Some(at) = self.at(home) else {
            return Ok(());
        };
        self.lock()?;
        let notified = self.call(NOTIFY_FIELD, [at + field, 0, 0], "a notify faulted");
        self.unlock()?;
        notified.map(drop)
    }

    /// The home whose object a registration names, if it is the home.
    pub(super) fn home_of(name: u32, object: u64) -> Option<u64> {
        if name != HOME_NAME || object == 0 {
            return None;
        }
        let class = read::<u64>(object).filter(|&c| c != 0)?;
        (read::<u32>(class + CLASS_TYPE)? == HOME_CLASS).then_some(object + 8)
    }

    /// The collector's number for the home the scripts registered, 0 when it is not found.
    pub(super) fn home_number(self) -> Result<u32, Fault> {
        self.lock()?;
        let number = self.number();
        self.unlock()?;
        if number.is_none() {
            tracing::warn!("phone: the home has no number; it is lost once the title moves it");
        }
        Ok(number.unwrap_or(0))
    }

    /// That number as the registry has it, under the scripts' UI lock.
    fn number(self) -> Option<u32> {
        let registry = (self.base + REGISTRY) as u64;
        let groups = read::<u32>(registry)?.min(MOST_GROUPS);
        let first = read::<u64>(registry + FIRST_GROUP)?;
        let kept = (0..groups * GROUP_PLACES).find_map(|i| {
            let (group, at) = (i / GROUP_PLACES, u64::from(i % GROUP_PLACES));
            let group = first + u64::from(group) * GROUP;
            let place = group + u64::from(GROUP_PLACES) + at * PLACE;
            let taken = read::<i8>(group + at)? >= 0 && read::<u32>(place)? == HOME_NAME;
            let kept = taken.then(|| read::<u64>(place + PLACE_KEPT)).flatten();
            kept.filter(|&kept| kept != 0)
        })?;
        read(kept + KEPT_NUMBER)
    }

    /// Where `home` is now, if the title still has it.
    pub(super) fn find(self, home: Home) -> Result<Option<u64>, Fault> {
        let object = match home.number {
            0 => home.at.wrapping_sub(8),
            number => self.call(NUMBERED, [number.into(), 0, 0], "finding the home faulted")?,
        };
        Ok(Self::home_of(HOME_NAME, object))
    }

    /// The same, anew for each use: any call of the title's may have moved the home. A fault is left
    /// for [`super::home`] to tell of.
    fn at(self, home: Home) -> Option<u64> {
        self.find(home).ok().flatten()
    }

    fn grid(self, home: Home) -> Option<Grid> {
        Self::list(self.at(home)? + GRID_FIELD)
    }

    /// The list whose object `field` names.
    fn list(field: u64) -> Option<Grid> {
        let list = read::<u64>(field).filter(|&l| l != 0)?;
        let storage = read::<u64>(list + LIST_STORAGE).filter(|&s| s != 0)?;
        let grid = Grid {
            list,
            storage,
            length: read(storage + ARRAY_LENGTH)?,
            count: read(list + LIST_COUNT)?,
            changes: read(list + LIST_CHANGES)?,
            room: read(storage + ARRAY_ROOM)?,
        };
        let sane = grid.count <= grid.room
            && grid.room <= MAX_ROOM
            && grid.count <= grid.length
            && grid.length <= MAX_ROOM;
        sane.then_some(grid)
    }

    fn element(grid: &Grid, index: u32) -> Option<u64> {
        read::<u64>(grid.storage + ARRAY_ELEMENTS + u64::from(index) * 8).filter(|&w| w != 0)
    }

    fn class_of(object: u64, kind: u32) -> Option<u64> {
        let class = read::<u64>(object).filter(|&c| c != 0)?;
        (read::<u32>(class + CLASS_TYPE)? == kind).then_some(class)
    }

    /// The wrapper at `slot` of the storage and its item, when they are a tile.
    fn tile(grid: &Grid, slot: u32) -> Option<(u64, u64)> {
        let wrapper = Self::element(grid, slot)?;
        let class = Self::class_of(wrapper, WRAPPER_CLASS)?;
        if read::<u32>(class + CLASS_FLAGS)? & CLASS_FLAGS_REFUSED != 0 {
            return None;
        }
        let item = read::<u64>(wrapper + WRAPPER_ITEM).filter(|&i| i != 0)?;
        Self::class_of(item, ITEM_CLASS)?;
        Some((wrapper, item + ITEM_FIELDS))
    }

    fn id_at(grid: &Grid, slot: u32) -> Option<u32> {
        read(Self::tile(grid, slot)?.1 + ITEM_ID)
    }

    fn cell((wrapper, item): (u64, u64)) -> Option<Cell> {
        let mut fields = [0u8; ITEM_SIZE];
        let word = read::<u64>(wrapper + WRAPPER_WORD)?;
        title_read::read(item, &mut fields).then_some(Cell { fields, word })
    }

    /// The grid of `home` as the script filled it.
    pub(super) fn board(self, home: Home) -> Option<Board> {
        let grid = self.grid(home).filter(|g| g.count != 0)?;
        let cells = (0..grid.count).map(|slot| Self::cell(Self::tile(&grid, slot)?));
        Some(Board::new(cells.collect::<Option<_>>()?))
    }

    fn new_object(self, class: u64) -> Result<u64, Fault> {
        let mut object = 0u64;
        self.call(
            NEW,
            [(&raw mut object) as u64, class, 0],
            "allocating a tile faulted",
        )?;
        Ok(object)
    }

    /// Makes the tiles that are not shown yet, as many as the grid of `home` can need. Only in the
    /// script's fill, the one time PengVIn may allocate.
    pub(super) fn make_spares(
        self,
        home: Home,
        board: &mut Board,
    ) -> Result<Result<(), Refused>, Fault> {
        let Some(spare) = board.template().map(|c| c.made(SPARE_ID, 0, None, false)) else {
            return Ok(Err("no tile to copy"));
        };
        // The rows can all show others than the title's faded ones.
        let faded = board.title.iter().filter(|cell| !cell.enabled()).count();
        let wanted = ROWS * COLUMNS + faded;
        let mut done = Ok(());
        if self.grid(home).is_some_and(|g| (g.room as usize) < wanted) {
            done = self.grow(home, board, wanted as u32)?;
        }
        let room = self.grid(home).map_or(0, |g| g.room as usize).min(wanted);
        while board.slots.len() < room {
            let mut made = self.make_spare(home, board, spare)?;
            if made == Err(MOVED) {
                made = self.make_spare(home, board, spare)?;
            }
            if let Err(why) = made {
                return Ok(Err(why));
            }
            board.slots.push(Slot {
                cell: spare,
                title: None,
            });
        }
        Ok(done)
    }

    /// Gives the grid of `home`, which is as `board` has it, a storage with room for `room` tiles or
    /// more, as the title does when a list is full.
    fn grow(self, home: Home, board: &Board, room: u32) -> Result<Result<(), Refused>, Fault> {
        let grid = || self.grid(home).filter(|g| g.count as usize == board.shown);
        let known = self.has(NEW_ARRAY, &NEW_ARRAY_BYTES);
        let Some(was) = grid().filter(|_| known) else {
            return Ok(Err("larger storage"));
        };
        let room = room.max(was.room * 2).min(MAX_ROOM);
        let class = |storage: u64| read::<u64>(storage + ARRAY_CLASS).filter(|&c| c != 0);
        let Some(held) = class(was.storage) else {
            return Ok(Err("storage class"));
        };
        let args = [was.count.into(), room.into(), held];
        let storage = self.call(NEW_ARRAY, args, "allocating a storage faulted")?;
        // Every address is read again after an allocation; nothing below makes another.
        let Some(now) = grid() else {
            return Ok(Err("grid after storage"));
        };
        let made = (
            read(storage + ARRAY_LENGTH),
            read(storage + ARRAY_ROOM),
            class(storage),
        );
        if made != (Some(was.count), Some(room), class(now.storage)) {
            return Ok(Err("storage alloc"));
        }
        let holder = now.list + LIST_STORAGE;
        let Some(card) = self.card(holder, storage) else {
            return Ok(Err("storage place"));
        };
        let new = Grid { storage, ..now };
        for slot in 0..now.count {
            let Some(wrapper) = Self::element(&now, slot) else {
                return Ok(Err("storage tiles"));
            };
            self.store(&new, slot, wrapper)?;
        }
        let marked = card.is_none_or(|card| write(card, 1u8));
        Ok(if marked && write(holder, storage) {
            Ok(())
        } else {
            Err("storage field")
        })
    }

    /// The card to mark for the field at `field` to hold the new object `value`, if it needs one;
    /// none when either is not where the title keeps such.
    fn card(self, field: u64, value: u64) -> Option<Option<u64>> {
        let start = |at: usize| read::<u64>((self.base + at) as u64).filter(|&start| start != 0);
        let (young, old, cards) = (start(YOUNG)?, start(OLD)?, start(CARDS)?);
        let new = |at: u64| at.checked_sub(young).is_some_and(|at| at < YOUNG_SIZE);
        if !new(value) {
            return None;
        }
        let place = field.checked_sub(old).filter(|&at| at < OLD_SIZE);
        match place {
            Some(at) => Some(Some(cards + (at >> CARD))),
            None => new(field).then_some(None),
        }
    }

    fn make_spare(
        self,
        home: Home,
        board: &Board,
        cell: Cell,
    ) -> Result<Result<(), Refused>, Fault> {
        let slot = board.slots.len() as u32;
        // Every address is read again after an allocation.
        let grid = || {
            self.grid(home)
                .filter(|g| g.count as usize == board.shown && slot < g.room)
        };
        let classes = |grid: &Grid| {
            let (wrapper, item) = Self::tile(grid, 0)?;
            Some((read::<u64>(wrapper)?, read::<u64>(item - ITEM_FIELDS)?))
        };
        let Some((wrapper_class, _)) = grid().as_ref().and_then(classes) else {
            return Ok(Err("grid read"));
        };
        // The wrapper first, parked past the count where the script does not look; the array's
        // store keeps the collector's books.
        let wrapper = self.new_object(wrapper_class)?;
        if wrapper == 0 {
            return Ok(Err("wrapper alloc"));
        }
        let Some(now) = grid() else {
            return Ok(Err("grid after wrapper"));
        };
        self.store(&now, slot, wrapper)?;
        // The collector scans the array's length: it covers the parked wrapper before the item's
        // allocation.
        if !write(now.storage + ARRAY_LENGTH, now.length.max(slot + 1)) {
            return Ok(Err("array length"));
        }
        let parked = || grid().and_then(|g| Self::element(&g, slot));
        let Some((_, item_class)) = grid().as_ref().and_then(classes) else {
            return Ok(Err("grid before item"));
        };
        let before = parked();
        let item = self.new_object(item_class)?;
        if item == 0 {
            return Ok(Err("item alloc"));
        }
        let Some(wrapper) = parked() else {
            return Ok(Err("grid after item"));
        };
        // The collector ran: it takes the wrapper for an old object now, and would not see that it
        // holds a new one.
        if before != Some(wrapper) {
            return Ok(Err(MOVED));
        }
        let written = title_read::write((item + ITEM_FIELDS) as usize, &cell.fields)
            && write(wrapper + WRAPPER_ITEM, item)
            && write(wrapper + WRAPPER_WORD, cell.word);
        Ok(if written { Ok(()) } else { Err("tile fields") })
    }

    fn store(self, grid: &Grid, slot: u32, wrapper: u64) -> Result<(), Fault> {
        let args = [grid.storage, u64::from(slot), wrapper];
        self.call(ARRAY_STORE, args, "an array store faulted")
            .map(drop)
    }

    /// Makes the grid of `home` show `wanted`, the title's tiles by their id alone and PengVIn's as
    /// they are to look; `board` is the grid as it was last left. `Ok(Ok(true))` when the grid's
    /// view was built anew, as it is when `moves`: the focus then goes to the tile at `land`.
    pub(super) fn arrange(
        self,
        home: Home,
        board: &mut Board,
        wanted: &[(u32, Option<Cell>)],
        (land, moves): (usize, bool),
    ) -> Result<Result<bool, Refused>, Fault> {
        self.lock()?;
        let done = self.arrange_locked(home, board, wanted, (land, moves));
        self.unlock()?;
        done
    }

    /// Whether `grid` is as `board` has it.
    fn is(grid: &Grid, board: &Board) -> bool {
        grid.count as usize == board.shown
            && grid.length as usize >= board.slots.len()
            && board
                .slots
                .iter()
                .enumerate()
                .all(|(slot, known)| Self::id_at(grid, slot as u32) == Some(known.cell.id()))
    }

    /// Shows the tiles there are past those the grid shows, up to `count` in all.
    fn append(
        self,
        home: Home,
        board: &mut Board,
        count: usize,
    ) -> Result<Result<(), Refused>, Fault> {
        for slot in board.shown..count {
            let id = board.slots[slot].cell.id();
            // The notifies may allocate.
            let grid = self.grid(home).filter(|g| g.count as usize == slot);
            let there = grid.filter(|g| Self::id_at(g, slot as u32) == Some(id));
            if !there.is_some_and(|g| Self::count(&g, slot as u32 + 1)) {
                return Ok(Err("tile check"));
            }
            board.shown = slot + 1;
            self.notify(NOTIFY_APPENDED, home)?;
        }
        Ok(Ok(()))
    }

    fn arrange_locked(
        self,
        home: Home,
        board: &mut Board,
        wanted: &[(u32, Option<Cell>)],
        (land, moves): (usize, bool),
    ) -> Result<Result<bool, Refused>, Fault> {
        let ids: Vec<u32> = wanted.iter().map(|&(id, _)| id).collect();
        let Some(order) = board.plan(&ids) else {
            return Ok(Err("too few tiles"));
        };
        let Some(grid) = self.grid(home) else {
            return Ok(Err("grid read"));
        };
        if !Self::is(&grid, board) {
            return Ok(Err("the title changed the grid"));
        }
        // More tiles after the ones there are is what the title does itself. For all else its view
        // starts over: one whose tiles change under it loses the focus.
        let shown = board.shown;
        let grows = shown <= ids.len() && board.ids() == ids[..shown];
        let anew = moves || !(grows && order.iter().take(shown).copied().eq(0..shown));
        let mut done = self.reorder(home, board, &order)?;
        if done.is_ok() {
            done = self.dress_all(home, board, wanted)?;
        }
        if let (Err(why), false) = (done, anew) {
            return Ok(Err(why));
        }
        // From here on the grid shows all it can, whatever went wrong before.
        let made = board.slots[..ids.len()].iter();
        let count = made.take_while(|s| s.cell.id() != SPARE_ID).count();
        if anew {
            landing::want(land.min(count.saturating_sub(1)), count);
            let Some(grid) = self.grid(home).filter(|g| Self::count(g, 0)) else {
                return Ok(Err("count"));
            };
            debug_assert_eq!(grid.count as usize, shown);
            board.shown = 0;
            self.notify(NOTIFY_CLEARED, home)?;
        }
        let shown = self.append(home, board, count)?;
        Ok(shown.and(done).map(|()| anew))
    }

    /// Makes the objects of the grid, which are in order, show `wanted`.
    fn dress_all(
        self,
        home: Home,
        board: &mut Board,
        wanted: &[(u32, Option<Cell>)],
    ) -> Result<Result<(), Refused>, Fault> {
        for (slot, &(_, ours)) in wanted.iter().enumerate() {
            let known = board.slots[slot];
            // One of the title's own that was never another keeps what the script wrote since.
            let Some(cell) = ours.or(known.title.map(|t| board.title[t])) else {
                return Ok(Err("tile"));
            };
            let foreign = ours.is_none() && known.cell.id() != cell.id();
            if (ours.is_some() || foreign) && known.cell != cell {
                if !self.dress(home, slot as u32, known.cell, cell)? {
                    return Ok(Err("tile fields"));
                }
                board.slots[slot].cell = cell;
            }
        }
        Ok(Ok(()))
    }

    /// Puts the object now at `order[i]` of the storage at `i`, for each `i`.
    fn reorder(
        self,
        home: Home,
        board: &mut Board,
        order: &[usize],
    ) -> Result<Result<(), Refused>, Fault> {
        // Where each object is now, as they change places in pairs: the storage never lacks more
        // than one, and nothing here allocates.
        let mut at: Vec<usize> = (0..order.len()).collect();
        for (to, &object) in order.iter().enumerate() {
            let from = at.iter().position(|&o| o == object).unwrap_or(to);
            if from == to {
                continue;
            }
            let pair = self.grid(home).and_then(|g| {
                let element = |slot: usize| Self::element(&g, slot as u32);
                Some((g, element(from)?, element(to)?))
            });
            let Some((grid, one, other)) = pair else {
                return Ok(Err("tile order"));
            };
            self.store(&grid, to as u32, one)?;
            self.store(&grid, from as u32, other)?;
            at.swap(from, to);
            board.slots.swap(from, to);
        }
        Ok(Ok(()))
    }

    /// Makes the tile at `slot`, which shows `old`, show `new`; false when it cannot be written.
    fn dress(self, home: Home, slot: u32, old: Cell, new: Cell) -> Result<bool, Fault> {
        let tile = || self.grid(home).and_then(|g| Self::tile(&g, slot));
        let Some((_, item)) = tile() else {
            return Ok(false);
        };
        if !title_read::write(item as usize, &new.fields[..ITEM_SHOWN]) {
            return Ok(false);
        }
        let fields = [
            (ITEM_ID, old.id() != new.id()),
            (ITEM_ICON, old.icon() != new.icon()),
            (ITEM_DOT, old.dot() != new.dot()),
            (ITEM_LABEL, old.label() != new.label()),
        ];
        for (field, _) in fields.into_iter().filter(|&(_, changed)| changed) {
            let Some((_, item)) = tile() else {
                return Ok(false);
            };
            self.call(NOTIFY_FIELD, [item + field, 0, 0], "a notify faulted")?;
        }
        Ok(true)
    }

    /// Writes how many tiles the grid shows, as the title does.
    fn count(grid: &Grid, count: u32) -> bool {
        write(grid.list + LIST_COUNT, count)
            && write(grid.list + LIST_CHANGES, grid.changes.wrapping_add(1))
    }

    fn notify(self, notify: usize, home: Home) -> Result<(), Fault> {
        let Some(at) = self.at(home) else {
            return Ok(());
        };
        self.call(notify, [at + GRID_FIELD, 0, 0], "a notify faulted")
            .map(drop)
    }

    /// Changes the id of the tile at `slot` on the grid of `home` from `from` to `to`, unseen by its
    /// view; false when it is another.
    pub(super) fn change_id(self, home: Home, slot: u32, from: u32, to: u32) -> bool {
        let grid = self.grid(home).filter(|g| slot < g.count);
        let Some((_, item)) = grid.and_then(|g| Self::tile(&g, slot)) else {
            return false;
        };
        read::<u32>(item + ITEM_ID) == Some(from) && write(item + ITEM_ID, to)
    }

    /// Whether the title marks the tile at `slot` of the storage, when that is tile `id`.
    pub(super) fn dot(self, home: Home, slot: usize, id: u32) -> Option<bool> {
        let grid = self.grid(home)?;
        let cell = Self::cell(Self::tile(&grid, slot as u32)?)?;
        (cell.id() == id).then(|| cell.dot())
    }

    /// Puts picture `key` behind the home's grid.
    pub(super) fn set_background(self, home: Home, key: u64) -> Result<(), Fault> {
        if self.at(home).is_some_and(|at| write(at + BACKGROUND, key)) {
            self.notify_field(home, BACKGROUND)?;
        }
        Ok(())
    }

    /// The key of the home's background.
    pub(super) fn background(self, home: Home) -> Option<u64> {
        read(self.at(home)? + BACKGROUND)
    }

    /// The key of the picture of the weather on `home`, and how warm it is.
    pub(super) fn weather(self, home: Home) -> Option<(u64, i32)> {
        let at = self.at(home)?;
        let picture = read::<u64>(at + WEATHER).filter(|&key| key != 0)?;
        Some((picture, read(at + WARMTH)?))
    }

    /// How many reminders there are on `home`.
    pub(super) fn reminders(self, home: Home) -> usize {
        let list = self.at(home).and_then(|at| Self::list(at + REMINDERS));
        list.map_or(0, |list| list.count as usize)
    }

    /// The home's name pill and Select state.
    pub(super) fn pill(self, home: Home) -> Option<Pill> {
        let mut pill = Pill::default();
        for (which, field) in pill.0.iter_mut().enumerate() {
            *field = self.pill_value(home, which)?;
        }
        Some(pill)
    }

    /// What pill field `which` of the home is.
    pub(super) fn pill_value(self, home: Home, which: usize) -> Option<u32> {
        let at = self.at(home)?;
        match PILL[which] {
            (field, true) => read::<u8>(at + field).map(u32::from),
            (field, false) => read(at + field),
        }
    }

    fn set_pill(self, home: Home, which: usize, value: u32) -> bool {
        self.at(home).is_some_and(|at| match PILL[which] {
            (field, true) => write(at + field, value as u8),
            (field, false) => write(at + field, value),
        })
    }

    /// Shows `pill` on the home.
    pub(super) fn show(self, home: Home, pill: Pill) -> Result<(), Fault> {
        let written: [bool; PILL.len()] =
            std::array::from_fn(|which| self.set_pill(home, which, pill.0[which]));
        for ((field, _), _) in PILL.into_iter().zip(written).filter(|&(_, done)| done) {
            self.notify_field(home, field)?;
        }
        Ok(())
    }

    /// Puts back the title's pill where it still shows that of `focus`.
    pub(super) fn restore(self, home: Home, focus: Focus) -> Result<(), Fault> {
        let now: [Option<u32>; PILL.len()] =
            std::array::from_fn(|which| self.pill_value(home, which));
        for (which, now) in now.into_iter().enumerate() {
            if now == Some(focus.shown.0[which]) {
                self.write_pill(home, which, focus.kept.0[which])?;
            }
        }
        Ok(())
    }

    /// Which pill field `field` is, 0 to 3, on the home that is at `home`.
    pub(super) fn pill_field(home: u64, field: u64) -> Option<usize> {
        PILL.iter().position(|&(at, _)| home + at == field)
    }

    /// Writes pill field `which` as `value`.
    pub(super) fn write_pill(self, home: Home, which: usize, value: u32) -> Result<(), Fault> {
        if self.set_pill(home, which, value) {
            self.notify_field(home, PILL[which].0)?;
        }
        Ok(())
    }
}
