//! Offline wardrobe-menu benchmark on the real catalogs and the mock game (not shipped).
//! usage: cargo run --release --example menu_bench
//! Prints one `metric<TAB>value` line per measurement: wall time per operation, allocation count and bytes (a counting
//! global allocator), peak and retained heap. Needs the system fonts.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;

use cac_core::{BaseTable, Catalog, Gender};
use cac_ui::app::{Hit, App, Input, Key};
use cac_ui::canvas::Canvas;
use cac_ui::mock::MockBackend;
use cac_ui::text::Text;

struct Counting;
// `--sites`: one allocation in 1024 keeps its backtrace; the report lists the app-side callers that allocate most
static SITES_ON: AtomicUsize = AtomicUsize::new(0);
static SAMPLES: std::sync::Mutex<Vec<std::backtrace::Backtrace>> = std::sync::Mutex::new(Vec::new());
thread_local! { static IN_SAMPLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

fn sample() {
    if IN_SAMPLE.with(|g| g.replace(true)) {
        return;
    }
    let bt = std::backtrace::Backtrace::force_capture();
    if let Ok(mut v) = SAMPLES.lock() {
        v.push(bt);
    }
    IN_SAMPLE.with(|g| g.set(false));
}

static COUNT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let n = COUNT.fetch_add(1, Relaxed);
        if n % 1024 == 0 && SITES_ON.load(Relaxed) != 0 {
            sample();
        }
        BYTES.fetch_add(l.size(), Relaxed);
        let live = LIVE.fetch_add(l.size(), Relaxed) + l.size();
        PEAK.fetch_max(live, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        COUNT.fetch_add(1, Relaxed);
        if n > l.size() {
            BYTES.fetch_add(n - l.size(), Relaxed);
        }
        let live = LIVE.fetch_add(n, Relaxed) + n - l.size();
        LIVE.fetch_sub(l.size(), Relaxed);
        PEAK.fetch_max(live, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;

fn snap() -> (usize, usize) {
    (COUNT.load(Relaxed), BYTES.load(Relaxed))
}

/// Runs `f` `reps` times; reports median-free means: ms, allocs and KiB allocated per call.
fn measure(name: &str, reps: u32, mut f: impl FnMut()) {
    let (c0, b0) = snap();
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    let el = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
    let (c1, b1) = snap();
    println!("{name}.ms\t{el:.4}");
    println!("{name}.allocs\t{}", (c1 - c0) / reps as usize);
    println!("{name}.alloc_kib\t{:.1}", (b1 - b0) as f64 / 1024.0 / reps as f64);
}

static HASH_FRAMES: AtomicUsize = AtomicUsize::new(0);
static FRAME_HASH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0xcbf29ce484222325);

fn frame(app: &mut App, cv: &mut Canvas, mouse: Option<(f32, f32)>, f: impl FnOnce(&mut Input)) {
    let mut i = Input { mouse, dt_ms: 16, ..Input::default() };
    f(&mut i);
    app.frame(&i, cv);
    if HASH_FRAMES.load(Relaxed) != 0 {
        // `--hash`: fold every frame's pixels into one value, to prove a change draws the same pictures
        let mut h = FRAME_HASH.load(Relaxed);
        for b in cv.px.chunks_exact(8) {
            h = (h ^ u64::from_le_bytes(b.try_into().unwrap())).wrapping_mul(0x0100_0000_01b3);
        }
        FRAME_HASH.store(h, Relaxed);
        if std::env::args().any(|a| a == "--trace") {
            println!("frame\t{h:016x}");
        }
    }
}

fn main() {
    HASH_FRAMES.store(std::env::args().any(|a| a == "--hash") as usize, Relaxed);
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
    let rd = |n: &str| std::fs::read_to_string(format!("{root}/{n}")).unwrap();
    let mut cat = Catalog::from_tsv(&rd("catalog-kerosene.tsv")).unwrap();
    cat.merge(Catalog::from_tsv(&rd("catalog-menyoo.tsv")).unwrap());
    cat.set_bases(BaseTable::from_tsv(&rd("catalog-basemesh.tsv")).unwrap());
    let cat = Arc::new(cat);
    let tx = Text::embedded().expect("fonts");
    // `--sites` samples the operations after warm-up, `--init-sites` the start-up
    SITES_ON.store(std::env::args().any(|a| a == "--init-sites") as usize, Relaxed);
    let base_live = LIVE.load(Relaxed);

    let (c0, b0) = snap();
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    let t = Instant::now();
    let mut backend = MockBackend::new(cat.clone(), &[], Gender::Female);
    backend.slow = false;
    let mut app = App::new(Box::new(backend), tx, Gender::Female);
    let init = t.elapsed().as_secs_f64() * 1000.0;
    let (c1, b1) = snap();
    println!("init.ms\t{init:.3}");
    println!("init.allocs\t{}", c1 - c0);
    println!("init.alloc_kib\t{:.1}", (b1 - b0) as f64 / 1024.0);
    let mut cv = Canvas::new(1920, 1080);
    // first frame (layout, first rebuild, first draw)
    let (c0, b0) = snap();
    let t = Instant::now();
    frame(&mut app, &mut cv, None, |_| {});
    println!("first_frame.ms\t{:.3}", t.elapsed().as_secs_f64() * 1000.0);
    let (c1, b1) = snap();
    println!("first_frame.allocs\t{}", c1 - c0);
    println!("first_frame.alloc_kib\t{:.1}", (b1 - b0) as f64 / 1024.0);
    for _ in 0..20 {
        frame(&mut app, &mut cv, None, |_| {});
    }
    app.choose_all_chip();
    frame(&mut app, &mut cv, None, |_| {});
    if std::env::args().any(|a| a == "--sites") {
        SITES_ON.store(1, Relaxed);
    }
    println!("cards_on_all\t{}", app.result_count());

    // idle frame: nothing changes
    measure("idle_frame", 200, || frame(&mut app, &mut cv, None, |_| {}));
    // hover moving over a card each frame
    let p = app.pos(Hit::Card(0)).unwrap_or((400.0, 300.0));
    let mut k = 0.0f32;
    measure("hover_move_frame", 200, || {
        k = (k + 3.0) % 40.0;
        frame(&mut app, &mut cv, Some((p.0 + k, p.1)), |_| {});
    });
    frame(&mut app, &mut cv, None, |_| {});
    // category switch (next chip, wrapping)
    measure("category_switch", 60, || frame(&mut app, &mut cv, None, |i| i.keys.push(Key::CatNext)));
    app.choose_all_chip();
    frame(&mut app, &mut cv, None, |_| {});
    // search: type word by word then clear
    for (name, text) in [("search_type_1", "j"), ("search_type_2", "ja"), ("search_type_3", "jac")] {
        if name == "search_type_1" {
            frame(&mut app, &mut cv, None, |i| i.keys.push(Key::Search));
        }
        measure(name, 1, || frame(&mut app, &mut cv, None, |i| i.typed = text[text.len() - 1..].to_string()));
    }
    measure("search_clear", 3, || frame(&mut app, &mut cv, None, |i| i.keys.push(Key::Backspace)));
    frame(&mut app, &mut cv, None, |i| i.keys.push(Key::Back));
    // fits-body filter toggle
    measure("filter_toggle", 40, || frame(&mut app, &mut cv, None, |i| i.keys.push(Key::Fits)));
    // variant selection on the focused card
    frame(&mut app, &mut cv, None, |i| i.keys.push(Key::Down));
    measure("variant_select", 60, || frame(&mut app, &mut cv, None, |i| i.keys.push(Key::VarNext)));
    // card focus + scroll navigation
    measure("nav_down", 100, || frame(&mut app, &mut cv, None, |i| i.keys.push(Key::Down)));
    // tab switch
    measure("tab_switch", 24, || frame(&mut app, &mut cv, None, |i| i.keys.push(Key::TabNext)));
    // the try-on that follows is timing dependent (worker threads): the hash covers the frames before it
    if HASH_FRAMES.swap(0, Relaxed) != 0 {
        println!("frames_hash\t{:016x}", FRAME_HASH.load(Relaxed));
    }
    // select (hover try-on, then click) on the first card
    let p = app.pos(Hit::Card(0));
    measure("card_hover_select", 20, || {
        frame(&mut app, &mut cv, p, |_| {});
        frame(&mut app, &mut cv, p, |i| i.click = true);
    });
    for _ in 0..60 {
        frame(&mut app, &mut cv, None, |_| {});
    }
    println!("peak_kib\t{:.0}", PEAK.load(Relaxed).saturating_sub(base_live) as f64 / 1024.0);
    println!("retained_kib\t{:.0}", LIVE.load(Relaxed).saturating_sub(base_live) as f64 / 1024.0);
    if SITES_ON.swap(0, Relaxed) != 0 {
        let mut by: std::collections::HashMap<String, usize> = Default::default();
        for bt in SAMPLES.lock().unwrap().iter() {
            let text = format!("{bt}");
            let frames: Vec<&str> = text.lines().filter(|l| l.contains("cac_") && !l.trim_start().starts_with("at ")).collect();
            let key = frames.iter().take(3).map(|l| l.split_once(": ").map_or(*l, |x| x.1).trim()).collect::<Vec<_>>().join(" < ");
            *by.entry(key).or_default() += 1;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        for (k, n) in v.iter().take(40) {
            println!("site\t{n}\t{k}");
        }
    }
    println!("canvas_kib\t{:.0}", (1920 * 1080 * 4) as f64 / 1024.0);
}
