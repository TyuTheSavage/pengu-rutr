// SPDX-License-Identifier: GPL-3.0-or-later
use std::ffi::{c_char, c_void};
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct State {
    pub size: u32,
    pub abi: u32,
    pub flags: u32,
    pub reserved: u32,
    pub timestamp_ns: u64,
    pub source: Vec3,
    pub listener: Vec3,
    pub camera: Vec3,
    pub camera_right: Vec3,
    pub receiver_volume: f32,
    pub radio_volume: f32,
}
pub const VALID: u32 = 1;
pub const SELECTED: u32 = 2;
pub const POWERED: u32 = 4;
pub const PAUSED: u32 = 8;
pub const INTERIOR: u32 = 16;
pub const DIALOGUE: u32 = 128;
pub const CINEMATIC: u32 = 256;
pub const FOCUSED: u32 = 512;
pub const WHEEL: u32 = 1024;
// UI power follows the selected game receiver, not Spotify's transport status.
pub fn radio_on(flags: u32) -> bool {
    flags & (VALID | SELECTED | POWERED) == VALID | SELECTED | POWERED
}
impl State {
    pub fn new() -> Self {
        Self {
            size: size_of::<Self>() as u32,
            abi: 2,
            timestamp_ns: now(),
            receiver_volume: 1.,
            radio_volume: 1.,
            ..Self::default()
        }
    }
}
#[repr(C)]
#[derive(Clone)]
pub struct Info {
    pub size: u32,
    pub abi: u32,
    pub title: [u8; 512],
    pub artist: [u8; 512],
    pub status: [u8; 256],
    pub captured: u64,
    pub rendered: u64,
    pub underruns: u64,
    pub overruns: u64,
    pub routed: u32,
    pub playing: u32,
    pub artwork_revision: u64,
}
impl Default for Info {
    fn default() -> Self {
        Self {
            size: size_of::<Self>() as u32,
            abi: 2,
            title: [0; 512],
            artist: [0; 512],
            status: [0; 256],
            captured: 0,
            rendered: 0,
            underruns: 0,
            overruns: 0,
            routed: 0,
            playing: 0,
            artwork_revision: 0,
        }
    }
}
#[repr(C)]
#[derive(Default)]
pub struct PersonalInput {
    pub now_ms: u64,
    pub label_at: u64,
    pub prompt_at: u64,
    pub flags: u32,
    pub shortcut: u32,
    pub station: u32,
    pub prompt: u32,
    pub volume: u32,
    pub style_off: u32,
}
unsafe extern "C" {
    pub fn spotify_radio_create(
        data: *const c_char,
        output: *const crate::audio::Output,
        error: *mut c_char,
        size: u32,
    ) -> *mut c_void;
    pub fn spotify_radio_publish(runtime: *mut c_void, state: *const State) -> i32;
    pub fn spotify_radio_command(runtime: *mut c_void, command: u32) -> i32;
    pub fn spotify_radio_info(runtime: *mut c_void, info: *mut Info) -> i32;
    pub fn spotify_radio_artwork(
        runtime: *mut c_void,
        revision: u64,
        bytes: *mut u8,
        capacity: usize,
    ) -> usize;
    pub fn spotify_radio_destroy(runtime: *mut c_void);
    pub fn spotify_radio_now() -> u64;
    pub fn sr_personal_create() -> *mut c_void;
    pub fn sr_personal_destroy(p: *mut c_void);
    pub fn sr_personal_step(p: *mut c_void, input: *const PersonalInput, state: *mut State);
}
pub fn now() -> u64 {
    unsafe { spotify_radio_now() }
}
