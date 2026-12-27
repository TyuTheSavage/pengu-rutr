//! The phone on a title of the test's own: its home, its grid's objects and its event queue in
//! memory, with functions where the title's are.

use std::collections::VecDeque;
use std::sync::Once;

use super::grid::{ITEM_DOT, ITEM_ICON, ITEM_ID, ITEM_LABEL};
use super::state::{GRID_FIELD, LAUNCH};
use super::title::{
    ANY_TABLE, ARRAY_STORE, CARDS, FIND_TEXT, FIND_TEXT_BYTES, LOCK, NEW, NEW_ARRAY,
    NEW_ARRAY_BYTES, NOTIFY_APPENDED, NOTIFY_FIELD, OLD, TEXT_EXISTS, TEXT_WORDS, UNLOCK, YOUNG,
    read, write,
};
use super::*;

const NOTIFY_CLEARED: usize = 0x5A7_4BB0;
const STOCK: [u32; 12] = [
    0xDE4C_1007,
    0xC703_DB5F,
    0xDAAF_4950,
    0x2558_4DB6,
    0xC7_2788,
    0x94_5AD8,
    0x1A7E_17BC,
    0x590C_3B27,
    0x6EAF_6B7D,
    0x5E18_DE2B,
    0xC55F_9698,
    0xA4FE_B6F7,
];
const ROOM: usize = 16;
/// The one of the title's tiles that cannot be opened.
const FADED: usize = 1;

/// For the tests of what there is one of: they run one at a time, each on a phone nobody touched.
pub(crate) fn alone() -> MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    static WITH_SETTINGS: Once = Once::new();
    let one = super::lock(&ALONE);
    WITH_SETTINGS.call_once(|| {
        use rico::settings::{KeyBinds, Rico, Settings, Style, install};
        install(Settings {
            keyboard_mouse: false,
            style: Style::Rdr2,
            key_binds: KeyBinds::BuiltIn,
            mouse_tune: None,
            mouse_invert_y: false,
            rico: Rico::default(),
        });
    });
    apps::forget();
    *phone() = None;
    *records() = [[0; 24]; 2];
    open_apps(|o| *o = Apps::default());
    set_home_up(false);
    uncover();
    scroll::hide();
    screen::hide();
    set_phone(None);
    set_walks_in_apps(true);
    landing::pretend(0, 0);
    BASE.store(0, Ordering::Release);
    TEXTS.store(0, Ordering::Release);
    for flag in [&WATCHING, &ENDED, &SEALED, &CHANGED] {
        flag.store(false, Ordering::Release);
    }
    seen(|s| *s = Seen::default());
    one
}

const WALL: u64 = 0xAB;
/// Where the texts' lock is, and a text that says the same as the label of one of the tiles.
const TEXT_LOCK: usize = 0x200_0000;
const SAME: u32 = 0x77;

/// What the title's functions and script did.
#[derive(Default)]
struct Seen {
    locks: i32,
    text_locks: i32,
    /// The tiles the view shows: gone at a clear, one more at each append.
    view: Vec<u32>,
    clears: usize,
    /// The tile the view has a ring round, by its place.
    ring: Option<usize>,
    /// The object that is no tile any more after the next notify.
    breaks: Option<u64>,
}
static SEEN: Mutex<Seen> = Mutex::new(Seen {
    locks: 0,
    text_locks: 0,
    view: Vec::new(),
    clears: 0,
    ring: None,
    breaks: None,
});

fn seen<R>(f: impl FnOnce(&mut Seen) -> R) -> R {
    f(&mut super::lock(&SEEN))
}

/// Zeroed memory that stays where it is.
fn object(words: usize) -> u64 {
    Box::leak(vec![0u64; words].into_boxed_slice()).as_ptr() as u64
}

fn get<T: Copy + Default>(at: u64) -> T {
    read(at).unwrap()
}

fn put_in<T: Copy>(at: u64, value: T) {
    assert!(write(at, value));
}

/// The title makes its objects one right after the other, each as large as its class says.
extern "win64" fn new(out: *mut u64, class: u64) {
    static FREE: Mutex<u64> = Mutex::new(0);
    let mut free = FREE.lock().unwrap();
    if *free == 0 {
        *free = object(0x1000);
    }
    let made = *free;
    let size = match get::<u32>(class + 0x18) {
        0x3300_F2B0 => 0x18,
        _ => 0x20,
    };
    *free += size;
    put_in(made, class);
    put_in(out as u64, made);
}
/// What the title's own calls to make an array of `room`, once it has its length.
extern "win64" fn array(class: u64, room: u32) -> u64 {
    let made = object(5 + room as usize);
    put_in(made + 0xC, room);
    put_in(made + 0x20, class);
    put_in((BASE.load(Ordering::Acquire) + YOUNG) as u64, made - 0x100);
    made
}
extern "win64" fn store(storage: u64, slot: u32, wrapper: u64) {
    put_in(storage + 0x28 + u64::from(slot) * 8, wrapper);
}
extern "win64" fn field(_: u64) {
    assert!(seen(|s| s.locks) > 0);
    if let Some(object) = seen(|s| s.breaks.take()) {
        put_in(object, 0u64);
    }
}
extern "win64" fn appended(field: u64) {
    let list = get::<u64>(field);
    let count = get::<u32>(list + 0x10);
    let id = get::<u32>(item(field - GRID_FIELD, count as usize - 1) + ITEM_ID);
    seen(|s| {
        assert!(s.locks > 0);
        assert_eq!(s.view.len() + 1, count as usize, "one tile at a time");
        s.view.push(id);
    });
}
extern "win64" fn emptied(field: u64) {
    assert_eq!(get::<u32>(get::<u64>(field) + 0x10), 0);
    seen(|s| {
        assert!(s.locks > 0);
        s.view.clear();
        s.ring = None;
        s.clears += 1;
    });
}
fn is_text_lock(lock: u64) -> bool {
    lock as usize == BASE.load(Ordering::Acquire) + TEXT_LOCK
}
extern "win64" fn lock(lock: u64) {
    seen(|s| match is_text_lock(lock) {
        true => s.text_locks += 1,
        false => s.locks += 1,
    });
}
extern "win64" fn unlock(lock: u64) {
    seen(|s| match is_text_lock(lock) {
        true => s.text_locks -= 1,
        false => s.locks -= 1,
    });
}
extern "win64" fn find_text(table: u64, hash: u32, hashed: u8, unused: u64) -> u64 {
    assert_eq!(seen(|s| s.text_locks), 1);
    assert_eq!((get::<u64>(table), hashed, unused), (ANY_TABLE, 1, 0));
    let label = if hash == SAME { STOCK[4] ^ 1 } else { hash };
    let words = std::ffi::CString::new(format!("Title {label:x}")).unwrap();
    let (entry, class) = (object(2), object(2));
    put_in(class + 8, BASE.load(Ordering::Acquire) + TEXT_WORDS);
    put_in(entry, class);
    put_in(entry + 8, words.into_raw() as u64);
    entry
}

/// The fields of the item in the grid's storage at `slot`.
fn item(home: u64, slot: usize) -> u64 {
    let storage = get::<u64>(get::<u64>(home + GRID_FIELD) + 8);
    get::<u64>(get::<u64>(storage + 0x28 + slot as u64 * 8) + 8) + 8
}

struct Script {
    home: u64,
    classes: (u64, u64),
    items: Vec<u64>,
    queue: VecDeque<[u32; 3]>,
    record: u64,
    /// What the script was given to act on, and the tile it would open.
    heard: Vec<[u32; 3]>,
}

impl Script {
    fn new() -> Self {
        // SAFETY: memory of the test's own, as large as the title's image, touched where used.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                0xB00_0000,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        } as usize;
        let far = (TEXT_LOCK - TEXT_EXISTS - 14) as i32;
        let exists = [0x56u8, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0x3D];
        let t = Title { base };
        put_in((base + FIND_TEXT) as u64, FIND_TEXT_BYTES);
        assert_eq!(t.text_lock(), None, "the check for a text is another");
        put_in((base + TEXT_EXISTS) as u64, exists);
        put_in((base + TEXT_EXISTS + 10) as u64, far);
        assert_eq!(t.text_lock(), Some(base + TEXT_LOCK));
        TEXTS.store(base + TEXT_LOCK, Ordering::Release);
        for (rva, function) in [
            (FIND_TEXT, find_text as *const () as usize),
            (NEW, new as *const () as usize),
            (ARRAY_STORE, store as *const () as usize),
            (NOTIFY_FIELD, field as *const () as usize),
            (NOTIFY_APPENDED, appended as *const () as usize),
            (NOTIFY_CLEARED, emptied as *const () as usize),
            (LOCK, lock as *const () as usize),
            (UNLOCK, unlock as *const () as usize),
        ] {
            // mov rax, function; jmp rax
            let mut jump = vec![0x48, 0xB8];
            jump.extend(function.to_le_bytes());
            jump.extend([0xFF, 0xE0]);
            // SAFETY: within the mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(jump.as_ptr(), (base + rva) as *mut u8, jump.len());
            }
        }
        // The call it goes on to, and then: mov [rax + 8], esi; add rsp, 0x20; pop rsi; ret
        const ARRAY: usize = 0x100;
        let (calls, far) = (NEW_ARRAY + 16, (ARRAY as i32).to_le_bytes());
        let far = i32::from_le_bytes(far) - (calls as i32 + 4);
        put_in((base + NEW_ARRAY) as u64, NEW_ARRAY_BYTES);
        put_in((base + calls) as u64, far);
        put_in(
            (base + calls + 4) as u64,
            [0x89u8, 0x70, 8, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0xC3],
        );
        put_in((base + ARRAY) as u64, [0x48u8, 0xB8]);
        put_in((base + ARRAY + 2) as u64, array as *const () as u64);
        put_in((base + ARRAY + 10) as u64, [0xFFu8, 0xE0]);
        BASE.store(base, Ordering::Release);
        // The hooks are the test's own calls.
        WATCHING.store(true, Ordering::Release);
        seen(|s| *s = Seen::default());
        let class = |kind: u32| {
            let class = object(16);
            put_in(class + 0x18, kind);
            class
        };
        let (home, list, storage) = (object(64), object(8), object(5 + ROOM));
        put_in(home, class(0x910D_6A0F));
        let home = home + 8;
        put_in(home + GRID_FIELD, list);
        put_in(home + title::INPUTS, 1u8);
        put_in(home + title::BACKGROUND, WALL);
        put_in(list + 8, storage);
        put_in(storage + 0xC, ROOM as u32);
        let classes = (class(0x3300_F2B0), class(0x5E56_4F80));
        put_in(storage + 0x20, classes.0);
        put_in((base + OLD) as u64, list - 0x400);
        put_in((base + CARDS) as u64, object(0x1000));
        Self {
            home,
            classes,
            items: Vec::new(),
            queue: VecDeque::new(),
            record: object(8),
            heard: Vec::new(),
        }
    }

    /// The phone comes up: the script registers the home, clears its grid and fills it.
    fn open_phone(&mut self) {
        let mut results = [0u64; 1];
        let cells = [u64::from(title::HOME_NAME), self.home - 8];
        let list = get::<u64>(self.home + GRID_FIELD);
        let storage = get::<u64>(list + 8);
        // SAFETY: the natives' cells, as the watch lends them.
        unsafe {
            registered(0, 0, cells.as_ptr(), 2, results.as_ptr());
            put_in(list + 0x10, 0u32);
            seen(|s| s.view.clear());
            cleared(0, 0, [self.home + GRID_FIELD].as_ptr(), 1, results.as_ptr());
            self.items.clear();
            for (i, id) in STOCK.into_iter().enumerate() {
                let (wrapper, item) = (object(8), object(8));
                put_in(wrapper, self.classes.0);
                put_in(wrapper + 8, item);
                put_in(item, self.classes.1);
                put_in(item + 8 + ITEM_ID, id);
                put_in(item + 8 + ITEM_LABEL, id ^ 1);
                put_in(item + 8 + ITEM_ICON, 0x1000 + i as u64);
                put_in(item + 8 + ITEM_DOT + 1, u8::from(i != FADED));
                self.items.push(item + 8);
                store(storage, i as u32, wrapper);
                seen(|s| s.view.push(id));
            }
            put_in(list + 0x10, STOCK.len() as u32);
            put_in(storage + 8, STOCK.len() as u32);
            let text = [0, 0xCC80_8DDD, 0];
            before(0, 0, text.as_ptr(), 3, results.as_mut_ptr());
            text_created(0, 0, text.as_ptr(), 3, results.as_ptr());
        }
    }

    /// The script reads its queue until it is empty, as it does each frame.
    fn frame(&mut self) {
        for _ in 0..16 {
            let mut results = [u64::from(!self.queue.is_empty())];
            let cells = [u64::from(CHANNEL), self.record, 0];
            if let Some(event) = self.queue.front() {
                put_in(self.record, *event);
            }
            // SAFETY: as above.
            unsafe {
                before(0, 0, cells.as_ptr(), 3, results.as_mut_ptr());
                peeked(0, 0, cells.as_ptr(), 3, results.as_ptr());
            }
            if results[0] == 0 {
                return;
            }
            let event = get::<[u32; 3]>(self.record);
            if event[0] != 0 {
                self.heard.push(event);
            }
            if event[0] == FOCUS {
                self.name(event[2]);
            }
            // SAFETY: as above.
            if !unsafe { popping(0, 0, cells.as_ptr(), 1, results.as_mut_ptr()) } {
                self.queue
                    .pop_front()
                    .expect("only an event of the queue is popped");
            }
        }
        panic!("the queue never ran dry");
    }

    /// The player taps the tile at `slot`.
    fn tap(&mut self, slot: usize) {
        self.event(SELECT, slot, LAUNCH);
    }

    fn event(&mut self, kind: u32, index: usize, param: u32) {
        self.queue.push_back([kind, index as u32, param]);
        self.frame();
    }

    /// The script shows the name of the title's tile `id`.
    fn name(&self, id: u32) {
        put_in(self.home + title::PILL_LABEL, id ^ 1);
    }

    /// The player moves to the tile `id`.
    fn select(&mut self, id: u32) {
        let at = self.view().iter().position(|&v| v == id);
        let at = at.unwrap_or_else(|| panic!("{id:#x} is not on the grid"));
        seen(|s| s.ring = Some(at));
        self.event(FOCUS, at, get::<u32>(item(self.home, at) + ITEM_ID));
    }

    /// What the view shows, which is what the grid holds, with the title's tiles on their objects.
    fn view(&self) -> Vec<u32> {
        let view = seen(|s| {
            assert_eq!(s.locks, 0);
            s.view.clone()
        });
        let list = get::<u64>(self.home + GRID_FIELD);
        assert_eq!(get::<u32>(list + 0x10) as usize, view.len());
        for (slot, id) in view.iter().enumerate() {
            let item = item(self.home, slot);
            if let Some(stock) = STOCK.iter().position(|s| s == id) {
                assert_eq!(item, self.items[stock], "{id:#x} left its object");
                assert_eq!(get::<u32>(item + ITEM_LABEL), id ^ 1);
            } else {
                assert_ne!(item, self.items[FADED], "{id:#x} is faded");
            }
        }
        view
    }
}

struct Quiet;
impl App for Quiet {
    fn opened(&self) {}
    fn press(&self, _: u8, _: bool) -> bool {
        false
    }
}

/// The phone up with `count` apps of PengVIn's, and their ids.
fn phone_with(count: usize) -> (Script, Vec<u32>) {
    let add = |n| {
        let listing = Listing {
            name: format!("App {n}"),
            ..Listing::default()
        };
        add_app(&format!("app{n}"), listing, Arc::new(Quiet)).unwrap()
    };
    let own = (0..count).map(add).collect();
    let mut script = Script::new();
    script.open_phone();
    (script, own)
}

#[test]
fn apps_go_after_the_title_s_on_a_grid_with_room_for_them() {
    let _one = alone();
    let (script, own) = phone_with(12);
    let named = listed().into_iter().map(|tile| tile.name).next();
    assert_eq!(named, Some(format!("Title {:x}", STOCK[0] ^ 1)));
    assert_eq!(seen(|s| s.text_locks), 0);
    assert_eq!(script.view(), [&STOCK[..], &own[..4]].concat());
    assert_eq!(seen(|s| s.clears), 0, "tiles at the end need no new view");
    // The title's list has more room than it made it with, and its collector is told.
    let list = get::<u64>(script.home + GRID_FIELD);
    assert_eq!(get::<u32>(get::<u64>(list + 8) + 0xC), 2 * ROOM as u32);
    let cards = get::<u64>((BASE.load(Ordering::Acquire) + CARDS) as u64);
    let marked = (0..0x8000).filter(|card| get::<u8>(cards + card) != 0);
    assert_eq!(marked.collect::<Vec<_>>(), [0x408 >> 9]);
}

#[test]
fn a_title_with_other_code_is_not_known() {
    static CODE: [u8; 3] = [1, 2, 3];
    let title = Title {
        base: CODE.as_ptr() as usize,
    };
    let first = ("first", 0, &[1, 2][..]);
    assert_eq!(title.known(&[first, ("last", 2, &[3])]), Ok(()));
    let why = title.known(&[first, ("last", 2, &[4])]).unwrap_err();
    assert!(why.contains("last"), "{why}");
}

/// An app that notes what it is told.
#[derive(Default)]
struct Noted(Mutex<Vec<&'static str>>);
impl Noted {
    fn note(&self, what: &'static str) {
        self.0.lock().unwrap().push(what);
    }
}
impl App for Noted {
    fn chosen(&self) {
        self.note("chosen");
    }
    fn opened(&self) {
        self.note("opened");
    }
    fn press(&self, press: u8, _: bool) -> bool {
        self.note(if press == BACK { "back" } else { "press" });
        false
    }
    fn closed(&self, _: Why) {
        self.note("closed");
    }
}

const PICTURE: u64 = 0xF00D;
/// The place of the first app of PengVIn's.
const OURS: usize = STOCK.len();

fn listing(name: &str, does: Does) -> Listing {
    Listing {
        name: name.into(),
        face: Face::Title(PICTURE, None),
        does,
        ..Listing::default()
    }
}

/// The phone up with none, and then an app that has the focus.
fn phone_with_late(does: Does) -> (Script, u32, Arc<Noted>) {
    let mut script = Script::new();
    assert!(prepare());
    script.open_phone();
    assert_eq!(script.view(), STOCK);
    let app = Arc::new(Noted::default());
    let id = add_app("late", listing("Late", does), app.clone()).unwrap();
    script.frame();
    assert_eq!(script.view(), [&STOCK[..], &[id]].concat());
    script.select(id);
    (script, id, app)
}

/// An app that does something as it is chosen.
struct AsChosen<F>(F);
impl<F: Fn() + Send + Sync + 'static> App for AsChosen<F> {
    fn chosen(&self) {
        (self.0)();
    }
    fn opened(&self) {}
    fn press(&self, _: u8, _: bool) -> bool {
        false
    }
}

#[test]
fn an_app_can_be_removed_from_its_own_call() {
    let _one = alone();
    let (mut script, id, _) = phone_with_late(Does::Opens);
    let (done, removed) = std::sync::mpsc::channel();
    let chosen = AsChosen(move || done.send(remove_app(id)).unwrap());
    assert!(change_app(
        id,
        listing("Late", Does::Opens),
        Arc::new(chosen)
    ));
    script.tap(OURS);
    assert_eq!(removed.try_recv(), Ok(true));
}
