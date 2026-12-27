const LISTS_FOG_TILES: u32 = 0x1ad0_7682;
const BYTES: usize = 2752;
const TILES_PICKED: usize = 0x918;
const PICKS_TILES: u32 = v_cmpx_eq_i32(INLINE_ZERO, 4);

const GRID_SIZE: u32 = 0xb90;
const FOG_CONSTANTS: u32 = 12;
const PIXEL: [u32; 2] = [2, 3];
const TILE: [u32; 2] = [5, 6];
const GRID: [u32; 2] = [10, 11];

const INLINE_ZERO: u32 = 0x80;
const INLINE_TWO: u32 = 0x82;
const S_WAITCNT_LGKMCNT: u32 = 0xbf8c_c07f;

const fn s_buffer_load_dwordx2(to: u32, buffer: u32, offset: u32) -> [u32; 2] {
    [0xf424_0000 | to << 6 | buffer >> 1, 0xfa00_0000 | offset]
}

const fn v_lshrrev_b32(to: u32, by: u32, from: u32) -> u32 {
    0x2c00_0000 | to << 17 | from << 9 | by
}

const fn v_cmpx_eq_i32(scalar: u32, vector: u32) -> u32 {
    0x7d24_0000 | vector << 9 | scalar
}

const fn v_cmpx_gt_u32(scalar: u32, vector: u32) -> u32 {
    0x7da8_0000 | vector << 9 | scalar
}

pub(super) fn keep_on_screen(id: u32, code: &[u8]) -> Option<Vec<u8>> {
    if id != LISTS_FOG_TILES || code.len() != BYTES || code[TILES_PICKED - 4..TILES_PICKED] != PICKS_TILES.to_le_bytes() {
        return None;
    }
    let [load, offset] = s_buffer_load_dwordx2(GRID[0], FOG_CONSTANTS, GRID_SIZE);
    let on_screen = [
        load,
        offset,
        v_lshrrev_b32(TILE[0], INLINE_TWO, PIXEL[0]),
        v_lshrrev_b32(TILE[1], INLINE_TWO, PIXEL[1]),
        S_WAITCNT_LGKMCNT,
        v_cmpx_gt_u32(GRID[0], TILE[0]),
        v_cmpx_gt_u32(GRID[1], TILE[1]),
    ];
    let mut kept = code.to_vec();
    kept.splice(TILES_PICKED..TILES_PICKED, on_screen.iter().flat_map(|word| word.to_le_bytes()));
    Some(kept)
}
