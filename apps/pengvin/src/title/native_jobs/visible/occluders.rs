use super::{base, read, title, write};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

pub(super) const DRAW: usize = 0x4de_9760;
const COVERS: usize = 0x4de_9f00;

const MATRIX: usize = 0x60;
const DEPTH: usize = 0xcc;
const LIMIT: usize = 0xf0;
const RULES: usize = 0xf4;
const COUNT: usize = 0xf8;
const TILES: usize = 0xfc;
const TILE: usize = 0xe00;
const RECORDS: usize = 0xa900;
const SMALL: usize = 0x30;
const ROOM: usize = 0x700;
const FULL: i32 = 0x6fd;
const VERTICES: usize = 256;

const PAST: i32 = 1;
const SNAPPED: i32 = 1 << 1;
const SAMPLED: i32 = 1 << 2;

pub(super) type Draw = unsafe extern "win64" fn(usize, *const f32, *const u8, i32, i32, bool);
type Covers = unsafe extern "win64" fn(*const Triangle) -> bool;

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Triangle {
    offsets: __m128,
    steps: [__m128; 2],
    range: __m128,
}

struct Grid {
    one: __m128,
    left: __m128,
    right: __m128,
    wide: f32,
    tall: f32,
    middle: f32,
    lower: f32,
}

struct Target {
    at: usize,
    rules: i32,
    limit: f32,
    grid: Grid,
}

const _: () = assert!(size_of::<Triangle>() == 0x40);

impl Grid {
    unsafe fn of(base: usize) -> Self {
        unsafe {
            Self {
                one: _mm_set1_ps(read(base + 0x5f4_3778)),
                left: read(base + 0x618_1310),
                right: read(base + 0x618_1320),
                wide: read(base + 0x615_a290),
                tall: read(base + 0x615_aec0),
                middle: read(base + 0x616_2dd8),
                lower: read(base + 0x616_1c54),
            }
        }
    }
}

#[inline(always)]
fn inverse(value: __m128) -> __m128 {
    unsafe {
        let one = _mm_set1_ps(1.0);
        let first = _mm_rcp_ps(value);
        let first = _mm_fnmadd_ps(_mm_fmsub_ps(first, value, one), first, first);
        _mm_fnmadd_ps(_mm_fmsub_ps(first, value, one), first, first)
    }
}

unsafe fn place(at: usize, from: *const f32, count: usize, to: &mut [MaybeUninit<__m128>]) {
    unsafe {
        let axis = |i: usize| _mm256_broadcast_ps(&*((at + MATRIX + i * 0x10) as *const __m128));
        let axes = [axis(0), axis(1), axis(2), axis(3)];
        let depth = _mm256_broadcast_ss(&*((at + DEPTH) as *const f32));
        let one = _mm256_set1_ps(1.0);
        let to = to.as_mut_ptr().cast::<f32>();
        for i in (0..count).step_by(2) {
            let low = _mm_loadu_ps(from.add(i * 4));
            let high = if i + 1 < count {
                _mm_loadu_ps(from.add(i * 4 + 4))
            } else {
                low
            };
            let point = _mm256_set_m128(high, low);
            let x = _mm256_permute_ps::<0x00>(point);
            let y = _mm256_permute_ps::<0x55>(point);
            let z = _mm256_permute_ps::<0xaa>(point);
            let clip = _mm256_fmadd_ps(x, axes[0], axes[3]);
            let clip = _mm256_fmadd_ps(y, axes[1], clip);
            let clip = _mm256_fmadd_ps(z, axes[2], clip);
            let away = _mm256_permute_ps::<0xff>(clip);
            let near = _mm256_rcp_ps(away);
            let near = _mm256_fnmadd_ps(_mm256_fmsub_ps(near, away, one), near, near);
            let near = _mm256_fnmadd_ps(_mm256_fmsub_ps(near, away, one), near, near);
            let screen = _mm256_mul_ps(near, clip);
            let screen = _mm256_blend_ps::<0x44>(screen, _mm256_mul_ps(clip, depth));
            _mm256_storeu_ps(to.add(i * 4), screen);
        }
    }
}

impl Target {
    #[inline(always)]
    unsafe fn add(&self, [a, b, c]: [__m128; 3], to: *mut Triangle, index: u16) -> bool {
        unsafe {
            let zero = _mm_setzero_ps();
            let sign = _mm_set1_ps(-0.0);
            let (low, high) = (_mm_unpacklo_ps(a, c), _mm_unpacklo_ps(b, zero));
            let xs = _mm_unpacklo_ps(low, high);
            let ys = _mm_unpackhi_ps(low, high);
            let dx = _mm_sub_ps(xs, _mm_permute_ps::<0xc9>(xs));
            let dy = _mm_sub_ps(ys, _mm_permute_ps::<0xc9>(ys));
            let (dx0, dx2) = (_mm_permute_ps::<0x00>(dx), _mm_permute_ps::<0xaa>(dx));
            let (dy0, dy2) = (_mm_permute_ps::<0x00>(dy), _mm_permute_ps::<0xaa>(dy));
            let area = _mm_fmsub_ps(dx0, dy2, _mm_mul_ps(dy0, dx2));
            if _mm_movemask_ps(_mm_cmp_ps::<_CMP_NLE_US>(area, zero)) == 0 {
                return false;
            }
            let from = _mm_round_ps::<{ _MM_FROUND_TO_NEG_INF }>(_mm_min_ps(_mm_min_ps(a, b), c));
            let to_edge = _mm_max_ps(_mm_max_ps(a, b), c);
            let size = _mm_sub_ps(to_edge, from);
            let size = _mm_cvtss_f32(_mm_max_ss(size, _mm_movehdup_ps(size)));
            let small = size <= 4.0;
            let tiny = size <= 2.0;
            if tiny {
                let deep = |v: __m128| _mm_cvtss_f32(_mm_movehl_ps(v, v)) > self.limit;
                if self.rules & PAST != 0 && deep(a) && deep(b) && deep(c) {
                    return false;
                }
                if self.rules & SNAPPED != 0 {
                    let half = _mm_set1_ps(0.5);
                    let snap =
                        |v: __m128| _mm_round_ps::<{ _MM_FROUND_TO_ZERO }>(_mm_add_ps(half, v));
                    let (a, b, c) = (snap(a), snap(b), snap(c));
                    let same = |a: __m128, b: __m128| {
                        _mm_movemask_ps(_mm_cmp_ps::<_CMP_EQ_OQ>(a, b)) & 3 == 3
                    };
                    if same(a, b) && same(c, b) {
                        return false;
                    }
                }
            }
            let depths = _mm_unpacklo_ps(_mm_unpackhi_ps(a, c), _mm_unpackhi_ps(b, zero));
            let depths = inverse(depths);
            let dz = _mm_sub_ps(depths, _mm_permute_ps::<0xc9>(depths));
            let (dz0, dz2) = (_mm_permute_ps::<0x00>(dz), _mm_permute_ps::<0xaa>(dz));
            let across = _mm_fmsub_ps(dz2, dy0, _mm_mul_ps(dy2, dz0));
            let down = _mm_fmsub_ps(dz0, dx2, _mm_mul_ps(dz2, dx0));
            let scale = inverse(area);
            let across = _mm_mul_ps(scale, across);
            let down = _mm_mul_ps(scale, down);
            let start = _mm_permute_ps::<0x00>(depths);
            let start = _mm_fmadd_ps(across, _mm_permute_ps::<0x00>(a), start);
            let start = _mm_fmadd_ps(down, _mm_permute_ps::<0x55>(a), start);
            let tall = _mm_insert_ps::<0x30>(dy, across);
            let wide = _mm_blend_ps::<8>(dx, _mm_xor_ps(sign, _mm_permute_ps::<0x00>(down)));
            let edges = _mm_fnmadd_ps(dx, ys, _mm_mul_ps(dy, xs));
            let triangle = Triangle {
                offsets: _mm_insert_ps::<0x30>(edges, start),
                steps: [wide, tall],
                range: _mm_unpacklo_ps(from, to_edge),
            };
            if tiny && self.rules & SAMPLED != 0 && !title::<Covers>(COVERS)(&triangle) {
                return false;
            }
            let grid = &self.grid;
            let less = |a: __m128, b: __m128| _mm_cmp_ps::<_CMP_LT_OS>(a, b);
            let ones = _mm_castsi128_ps(_mm_set1_epi32(-1));
            let mark = _mm_and_ps(
                less(_mm_xor_ps(area, sign), area),
                if small { ones } else { grid.one },
            );
            let step = _mm_mul_ps(wide, _mm_set1_ps(grid.tall));
            let far = _mm_and_ps(
                _mm_cmp_ps::<_CMP_NLT_US>(wide, zero),
                _mm_set1_ps(grid.tall),
            );
            let near = _mm_and_ps(less(tall, zero), _mm_set1_ps(grid.wide));
            let first = _mm_fmsub_ps(tall, near, _mm_mul_ps(wide, far));
            let bound = |edge: __m128, slope: __m128| _mm_fnmadd_ps(grid.left, slope, edge);
            let bounds = [
                bound(_mm_permute_ps::<0x00>(edges), _mm_permute_ps::<0x00>(tall)),
                bound(_mm_permute_ps::<0x55>(edges), _mm_permute_ps::<0x55>(tall)),
                bound(_mm_permute_ps::<0xaa>(edges), _mm_permute_ps::<0xaa>(tall)),
            ];
            let column = _mm_and_ps(
                less(grid.left, _mm_permute_ps::<0x00>(to_edge)),
                less(_mm_permute_ps::<0x00>(from), grid.right),
            );
            let top = _mm_cvtss_f32(_mm_movehdup_ps(from));
            let bottom = _mm_cvtss_f32(_mm_movehdup_ps(to_edge));
            let row = |at: __m128, on: bool| {
                let seen = _mm_and_ps(
                    less(_mm_permute_ps::<0x00>(at), bounds[0]),
                    less(_mm_permute_ps::<0x55>(at), bounds[1]),
                );
                let seen = _mm_and_ps(seen, less(_mm_permute_ps::<0xaa>(at), bounds[2]));
                let on = _mm_castsi128_ps(_mm_set1_epi32(-i32::from(on)));
                let seen = _mm_and_ps(_mm_and_ps(seen, column), _mm_and_ps(on, mark));
                _mm_castps_si128(seen)
            };
            let second = _mm_sub_ps(first, step);
            let third = _mm_sub_ps(second, step);
            let rows = [
                row(first, top < grid.tall && 0.0 < bottom),
                row(second, top < grid.middle && grid.tall < bottom),
                row(third, top < grid.lower && grid.middle < bottom),
            ];
            let any = _mm_or_si128(_mm_or_si128(rows[0], rows[1]), rows[2]);
            if _mm_testz_si128(any, any) != 0 {
                return false;
            }
            to.write(triangle);
            let counts = self.at + if small { SMALL } else { 0 };
            let zero_i = _mm_setzero_si128();
            for (i, &row) in rows.iter().enumerate() {
                if _mm_testz_si128(row, row) != 0 {
                    continue;
                }
                let at = counts + i * 0x10;
                let now_vec = read::<__m128i>(at);
                let now: [i32; 4] = std::mem::transmute(now_vec);
                let mut active =
                    (!_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(row, zero_i)))) & 0xf;
                while active != 0 {
                    let j = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let tile = self.at + TILES + (i * 4 + j) * TILE;
                    write(tile.wrapping_add_signed(now[j] as isize * 2), index);
                }
                write(at, _mm_add_epi32(now_vec, row));
            }
            true
        }
    }
}

pub(super) unsafe fn draw(
    at: usize,
    vertices: *const f32,
    indices: *const u8,
    count: i32,
    used: i32,
) {
    unsafe {
        let first = read::<i32>(at + COUNT);
        if first > FULL {
            return;
        }
        let target = Target {
            at,
            rules: read(at + RULES),
            limit: read(at + LIMIT),
            grid: Grid::of(base()),
        };
        let mut points = [const { MaybeUninit::<__m128>::uninit() }; VERTICES];
        place(at, vertices, used.max(0) as usize, &mut points);
        let points = points.as_ptr().cast::<__m128>();
        let records = (at + RECORDS) as *mut Triangle;
        let first = first as usize;
        let mut next = first;
        for i in (0..count.max(0) as usize).step_by(3) {
            let corner = |k: usize| points.add(usize::from(indices.add(i + k).read())).read();
            let corners = [corner(0), corner(1), corner(2)];
            next += usize::from(target.add(corners, records.add(next), next as u16));
            if next >= ROOM {
                break;
            }
        }
        write(at + COUNT, next as i32);
    }
}
