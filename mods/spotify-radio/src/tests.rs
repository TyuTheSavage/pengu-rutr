use super::*;
use pengvin_mod::hud::Panel;
use std::{cell::RefCell, collections::BTreeMap};
thread_local! {static MEMORY:RefCell<BTreeMap<usize,u8>>=RefCell::default();}
static TEST_LOCK: Mutex<()> = Mutex::new(());
const BASE: usize = 0x140000000;
unsafe extern "C" fn read(address: usize, out: *mut u8, len: usize) -> bool {
    MEMORY.with(|m| {
        let m = m.borrow();
        for i in 0..len {
            let Some(v) = m.get(&(address + i)) else {
                return false;
            };
            unsafe { *out.add(i) = *v };
        }
        true
    })
}
unsafe extern "C" fn log(_: usize, _: *const u8, _: usize) {}
unsafe extern "C" fn show(_: usize, _: *const Panel) {}
unsafe extern "C" fn invoke16(_: u64, _: *const u64, _: usize, _: *mut u64) -> bool {
    false
}
extern "C" fn exists(_: u64) -> bool {
    true
}
extern "C" fn script_thread() -> usize {
    0
}
extern "C" fn readable(_: usize, _: usize) -> bool {
    false
}
unsafe extern "C" fn scan(_: usize, _: usize, _: *const u8, _: usize) -> usize {
    0
}
extern "C" fn tid() -> u32 {
    0
}
extern "C" fn block(_: u32) {}
unsafe extern "C" fn pad_state(_: *mut pengvin_mod::session::Pad) -> bool {
    false
}
extern "C" fn in_view() -> bool {
    true
}
unsafe extern "C" fn subscribe(_: usize, _: pengvin_mod::session::KeyEdgeFn, _: usize) -> u64 {
    0
}
unsafe extern "C" fn unsubscribe(_: usize, _: u64) -> bool {
    true
}
pub(super) fn put(at: usize, bytes: &[u8]) {
    MEMORY.with(|m| {
        let mut m = m.borrow_mut();
        for (i, v) in bytes.iter().enumerate() {
            m.insert(at + i, *v);
        }
    });
}
unsafe extern "C" fn stream_open(_: usize, _: u32, _: u16, _: f32) -> u32 {
    0
}
unsafe extern "C" fn stream_write(_: usize, _: u32, _: *const f32, _: usize) -> usize {
    0
}
unsafe extern "C" fn stream_queued(_: usize, _: u32) -> usize {
    0
}
unsafe extern "C" fn stream_volume(_: usize, _: u32, _: f32) {}
unsafe extern "C" fn stream_close(_: usize, _: u32) {}
unsafe extern "C" fn stream_pause(_: usize, _: u32, _: bool) -> bool {
    true
}
unsafe extern "C" fn stream_flush(_: usize, _: u32) -> bool {
    true
}
unsafe extern "C" fn clip_file(_: usize, _: u32, _: *const c_char, _: f32) -> bool {
    false
}
unsafe extern "C" fn clip_pcm(
    _: usize,
    _: u32,
    _: u32,
    _: u16,
    _: *const f32,
    _: usize,
    _: f32,
) -> bool {
    false
}
unsafe extern "C" fn listener(_: usize, _: f32, _: f32, _: f32, _: f32) {}
unsafe extern "C" fn spatial_play(
    _: usize,
    _: *const f32,
    _: usize,
    _: u32,
    _: u16,
    _: f32,
    _: f32,
    _: f32,
    _: f32,
    _: f32,
    _: f32,
) -> u32 {
    0
}
unsafe extern "C" fn spatial_move(_: usize, _: u32, _: f32, _: f32, _: f32) -> bool {
    false
}
unsafe extern "C" fn spatial_volume(_: usize, _: u32, _: f32) -> bool {
    false
}
fn audio_api() -> AudioV25 {
    AudioV25 {
        ctx: 0,
        stream_pause,
        stream_flush,
        clip_play_file_slot: clip_file,
        clip_play_pcm_slot: clip_pcm,
        clip_volume_slot: stream_volume,
        clip_stop_slot: stream_close,
        clip_is_playing_slot: stream_flush,
        spatial_set_listener: listener,
        spatial_play_at: spatial_play,
        spatial_move_voice: spatial_move,
        spatial_set_volume: spatial_volume,
        spatial_set_filter: spatial_volume,
        spatial_stop_voice: stream_flush,
        spatial_is_playing: stream_flush,
    }
}
fn streams_api() -> Streams {
    unsafe {
        Streams::new(
            0,
            stream_open,
            stream_write,
            stream_queued,
            stream_volume,
            stream_close,
        )
    }
}
fn layout() {
    put(
        BASE + 0x4ffe10,
        &[
            0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xc8, 0xf7, 0xd0, 0xa9, 0xff, 0xff, 0x3f, 0,
        ],
    );
    for (r, b) in title::SIGNATURES {
        put(BASE + r, b)
    }
    for (r, b) in [
        (
            0x530d5e0,
            &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x8b][..],
        ),
        (
            0x530d3f2,
            &[0x48, 0x89, 0xf1, 0xe8, 0xe6, 0x01, 0x00, 0x00][..],
        ),
        (
            0x530d61d,
            &[
                0x48, 0x8b, 0x86, 0xe8, 0x12, 0x00, 0x00, 0x48, 0x8b, 0x0c, 0xf8,
            ][..],
        ),
        (
            0x22b8850,
            &[
                0x56, 0x48, 0x83, 0xec, 0x30, 0x8b, 0x02, 0x3d, 0x31, 0xca, 0x44, 0x68,
            ][..],
        ),
        (
            0xb84d20,
            &[
                0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x23, 0x03, 0, 0,
            ][..],
        ),
    ] {
        put(BASE + r, b)
    }
    put(
        BASE + 0x61a2c90 + 0x168,
        &((BASE + 0x22b8850) as u64).to_le_bytes(),
    );
}

thread_local! { static FAIL_WRITE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
const MANAGER: usize = BASE + 0x20000;
thread_local! { static EXPECTED_ORDER: std::cell::Cell<u32> = const { std::cell::Cell::new(24000) }; }
thread_local! { static REORDER_ON_LOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
const NEW_STATION: usize = BASE + 0x30000;
unsafe extern "C" fn registry_write(at: usize, data: *const u8, len: usize) -> bool {
    if FAIL_WRITE.with(|failure| {
        if failure.get() == at {
            failure.set(0);
            true
        } else {
            false
        }
    }) {
        return false;
    }
    put(at, unsafe { std::slice::from_raw_parts(data, len) });
    true
}
unsafe extern "C" fn registry_resolve(name: *const u8, len: usize) -> u64 {
    match unsafe { std::slice::from_raw_parts(name, len) } {
        b"AUDIO::GET_NUM_UNLOCKED_RADIO_STATIONS" => 1,
        b"AUDIO::GET_PLAYER_RADIO_STATION_INDEX" => 2,
        _ => 3,
    }
}
unsafe extern "C" fn registry_invoke(hash: u64, _: *const u64, _: usize, out: *mut u64) -> bool {
    // Registration must work even with a stock station playing.
    unsafe {
        *out = if hash == 1 { 22 } else { 20 };
    }
    true
}
unsafe extern "C" fn registry_call(
    at: usize,
    args: *const u64,
    len: usize,
    out: *mut u64,
    _: *mut u32,
) -> bool {
    let args = unsafe { std::slice::from_raw_parts(args, len) };
    unsafe {
        *out = 0;
    }
    match at - BASE {
        0x4b40 => {
            if REORDER_ON_LOCK.with(|v| v.replace(false)) {
                unlock(&registry_services(), 23, 0);
            }
        }
        0x4d9dab0 => {}
        0x4f97130 => {
            assert_eq!(args, &[0x660]);
            unsafe {
                *out = NEW_STATION as u64;
            }
        }
        0x1984410 => {
            assert_eq!(args[0], NEW_STATION as u64);
            let descriptor = unsafe { std::slice::from_raw_parts(args[1] as *const u8, 80) };
            assert_eq!(
                u32::from_le_bytes(descriptor[8..12].try_into().unwrap()),
                title::STATION_KEY
            );
            assert_eq!(
                u32::from_le_bytes(descriptor[1..5].try_into().unwrap()) & 0x3c,
                0
            );
            assert_eq!(
                u32::from_le_bytes(descriptor[12..16].try_into().unwrap()),
                EXPECTED_ORDER.with(|v| v.get())
            );
            assert_eq!(&descriptor[0x3c..0x40], &[0; 4]);
        }
        0x242ecb0 => assert_eq!(args, &[NEW_STATION as u64]),
        _ => panic!("unexpected title call {at:x}"),
    }
    true
}
pub(super) fn registry_services() -> Services {
    Services {
        host: unsafe { Host::new(BASE, 0x0b06d000, 1794606036, 0, read, log, show) },
        memory: HostExt {
            write: registry_write,
            is_readable: readable,
            call_win64: registry_call,
            find_pattern: scan,
            title_tls_block: script_thread,
            win32_tid: tid,
        },
        natives: unsafe { NativesExt::new(exists, invoke16, script_thread) },
        input: unsafe { InputExt::new(0, block, pad_state, in_view, subscribe, unsubscribe) },
        streams: streams_api(),
        audio: audio_api(),
        resolve: registry_resolve,
        invoke: registry_invoke,
        data: CString::new("unused").unwrap(),
    }
}
fn registry_fixture() -> Vec<u8> {
    layout();
    put(BASE + 0xab5cdf8, &(MANAGER as u64).to_le_bytes());
    put(MANAGER + 0x840, &141u32.to_le_bytes());
    put(MANAGER + 0x964, &22u32.to_le_bytes());
    let mut table = Vec::new();
    for i in 0..141 {
        let station = BASE + 0x40000 + i * 0x1000;
        let data = station + 0x800;
        table.extend_from_slice(&(station as u64).to_le_bytes());
        put(station + 0x360, &(data as u64).to_le_bytes());
        let mut descriptor = [0u8; 80];
        descriptor[0] = 0x10;
        descriptor[1] = if i < 22 { 0 } else { 0x10 };
        let key = match i {
            20 => title::WKTT_KEY,
            140 => 0xc774fde1,
            _ => i as u32 + 1,
        };
        descriptor[8..12].copy_from_slice(&key.to_le_bytes());
        descriptor[12..16].copy_from_slice(&((i as u32 + 2) * 1000).to_le_bytes());
        put(data, &descriptor);
    }
    table.extend_from_slice(&0u64.to_le_bytes());
    put(MANAGER + 0x40, &table);
    table
}
#[test]
fn station_adds_broadcast_preserves_wktt_and_restores_registry() {
    let _guard = TEST_LOCK.lock().unwrap();
    let original = registry_fixture();
    let s = registry_services();
    let mut title = title::Title::validate(&s).unwrap();
    assert_eq!(title.register(&s), Ok(true));
    assert_eq!(s.u32(MANAGER + 0x840), Some(142));
    assert_eq!(s.u32(MANAGER + 0x964), Some(23));
    let mut actual = vec![0; original.len()];
    s.bytes(MANAGER + 0x40, &mut actual).unwrap();
    assert_eq!(&actual[..22 * 8], &original[..22 * 8]);
    assert_eq!(&actual[23 * 8..], &original[22 * 8..141 * 8]);
    assert_eq!(s.ptr(MANAGER + 0x40 + 22 * 8), Some(NEW_STATION));
    assert_eq!(title.register(&s), Ok(true)); // no duplicate station
    title.restore(&s);
    s.bytes(MANAGER + 0x40, &mut actual).unwrap();
    assert_eq!(actual, original);
    assert_eq!(s.u32(MANAGER + 0x840), Some(141));
    assert_eq!(s.u32(MANAGER + 0x964), Some(22));
}

fn table(s: &Services, manager: usize) -> Vec<u8> {
    let mut bytes = vec![0; 142 * 8];
    s.bytes(manager + 0x40, &mut bytes).unwrap();
    bytes
}
fn unlock(s: &Services, slot: usize, destination: usize) {
    let mut bytes = table(s, MANAGER);
    let station: [u8; 8] = bytes[slot * 8..(slot + 1) * 8].try_into().unwrap();
    bytes.copy_within(destination * 8..slot * 8, (destination + 1) * 8);
    bytes[destination * 8..(destination + 1) * 8].copy_from_slice(&station);
    put(MANAGER + 0x40, &bytes);
    put(
        MANAGER + 0x964,
        &(s.u32(MANAGER + 0x964).unwrap() + 1).to_le_bytes(),
    );
}
