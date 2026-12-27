use super::ops::*;

pub const FIRST: u32 = 0x8200;
pub const LAST: u32 = 0x82ff;

pub const CONSTANTS: u32 = 0x8200;
pub const LOAD_AT: u32 = 0x8201;
pub const STORE_AT: u32 = 0x8202;
pub const SAMPLE: u32 = 0x8203;
pub const FETCH: u32 = 0x8204;
pub const QUERY_LOD: u32 = 0x8205;
pub const QUERY_SIZE: u32 = 0x8206;
pub const IMAGE_LOAD: u32 = 0x8207;
pub const IMAGE_STORE: u32 = 0x8208;
pub const IMAGE_ATOMIC: u32 = 0x8209;
pub const FMULZ: u32 = 0x8210;
pub const FFMAZ: u32 = 0x8211;
pub const FRCP: u32 = 0x8212;
pub const FSAT: u32 = 0x8213;
pub const UMUL_HIGH: u32 = 0x8214;
pub const IMUL_HIGH: u32 = 0x8215;
pub const PACK_HALF_RTZ: u32 = 0x8216;
pub const IADD3: u32 = 0x8217;
pub const SHIFT_PAIR: u32 = 0x8218;

pub const NONE: u32 = 0;

pub const BUILTIN_WORKGROUP_INDEX: u32 = 0x8000;
pub const SCOPE_WAVE: u32 = 0x8000;
pub const EXEC_MODE_JOINED_GROUPS: u32 = 0x8000;

pub const DIM_1D: u32 = 0;
pub const DIM_2D: u32 = 1;
pub const DIM_3D: u32 = 2;
pub const DIM_CUBE: u32 = 3;
pub const DIM_1D_ARRAY: u32 = 4;
pub const DIM_2D_ARRAY: u32 = 5;
pub const DIM_CUBE_ARRAY: u32 = 6;
pub const DIM_2D_MS: u32 = 7;
pub const DIM_2D_MS_ARRAY: u32 = 8;
pub const DIM_BUFFER: u32 = 9;

pub const LOD_IMPLICIT: u32 = 0;
pub const LOD_BIAS: u32 = 1;
pub const LOD_LEVEL: u32 = 2;
pub const LOD_ZERO: u32 = 3;
pub const LOD_GRADIENTS: u32 = 4;

pub const SAMPLE_LOD_SHIFT: u32 = 4;
pub const SAMPLE_SHADOW: u32 = 1 << 7;
pub const SAMPLE_GATHER: u32 = 1 << 8;
pub const SAMPLE_COMPONENT_SHIFT: u32 = 9;
pub const SAMPLE_OFFSET: u32 = 1 << 11;
pub const SAMPLE_CLAMP: u32 = 1 << 12;

pub const FETCH_LEVEL: u32 = 1 << 4;

pub const IMAGE_COHERENT: u32 = 1 << 4;
pub const IMAGE_FIXED: u32 = 1 << 5;

pub const IN_HEAP: u32 = 1 << 16;
pub const APART: u32 = 1 << 17;

pub const AT_COHERENT: u32 = 1 << 0;
pub const AT_FIXED: u32 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Takes {
    Number,
    Word,
    Long,
    Flag,
    WordOrNone,
    FlagOrNone,
    Data,
    Result,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Gives {
    Nothing,
    Words(u32),
    Memory,
    Atomic,
    Scalar,
}

pub(super) struct Form {
    pub takes: Vec<Takes>,
    pub gives: Gives,
}

pub(super) fn name(op: u32) -> Option<&'static str> {
    Some(match op {
        CONSTANTS => "CONSTANTS",
        LOAD_AT => "LOAD_AT",
        STORE_AT => "STORE_AT",
        SAMPLE => "SAMPLE",
        FETCH => "FETCH",
        QUERY_LOD => "QUERY_LOD",
        QUERY_SIZE => "QUERY_SIZE",
        IMAGE_LOAD => "IMAGE_LOAD",
        IMAGE_STORE => "IMAGE_STORE",
        IMAGE_ATOMIC => "IMAGE_ATOMIC",
        FMULZ => "FMULZ",
        FFMAZ => "FFMAZ",
        FRCP => "FRCP",
        FSAT => "FSAT",
        UMUL_HIGH => "UMUL_HIGH",
        IMUL_HIGH => "IMUL_HIGH",
        PACK_HALF_RTZ => "PACK_HALF_RTZ",
        IADD3 => "IADD3",
        SHIFT_PAIR => "SHIFT_PAIR",
        _ => return None,
    })
}

fn places(dim: u32) -> Option<(usize, usize)> {
    Some(match dim {
        DIM_1D | DIM_BUFFER => (1, 1),
        DIM_2D | DIM_2D_MS => (2, 2),
        DIM_3D | DIM_CUBE => (3, 3),
        DIM_1D_ARRAY => (1, 2),
        DIM_2D_ARRAY | DIM_2D_MS_ARRAY => (2, 3),
        DIM_CUBE_ARRAY => (3, 4),
        _ => return None,
    })
}

pub(super) fn form(op: u32, args: &[u32]) -> Result<Form, &'static str> {
    use Takes::*;
    let how = args.first().copied().unwrap_or(0);
    let place = || places(how & 15).ok_or("no such dimension");
    let several = matches!(how & 15, DIM_2D_MS | DIM_2D_MS_ARRAY);
    let cube = matches!(how & 15, DIM_CUBE | DIM_CUBE_ARRAY);
    let in_heap = how & IN_HEAP != 0;
    let known = |bits: u32| match how & !(bits | IN_HEAP) {
        0 => Ok(()),
        APART if in_heap => Ok(()),
        _ => Err("a bit of HOW that means nothing"),
    };
    let access = |at: usize, known: u32| match args.get(at) {
        Some(flags) if flags & !known != 0 || flags & known == AT_COHERENT | AT_FIXED => Err("flags that mean nothing here"),
        _ => Ok(()),
    };
    let numbered = |words: usize, gives: Gives| {
        let mut takes = vec![Number, Word];
        takes.resize(2 + words, Word);
        Form { takes, gives }
    };
    Ok(match op {
        CONSTANTS => Form { takes: vec![Long, Word, Word, Number, Number, Number], gives: Gives::Memory },
        LOAD_AT => {
            access(5, AT_COHERENT | AT_FIXED)?;
            Form { takes: vec![Long, WordOrNone, FlagOrNone, Number, Number, Number], gives: Gives::Memory }
        }
        STORE_AT => {
            access(6, AT_COHERENT)?;
            Form { takes: vec![Data, Long, WordOrNone, FlagOrNone, Number, Number, Number], gives: Gives::Nothing }
        }
        SAMPLE => {
            known(0x1fff)?;
            let (spatial, coords) = place()?;
            let (lod, gather, shadow) = (how >> SAMPLE_LOD_SHIFT & 7, how & SAMPLE_GATHER != 0, how & SAMPLE_SHADOW != 0);
            if several || how & 15 == DIM_BUFFER || lod > LOD_GRADIENTS {
                return Err("a sample of no such image or level");
            }
            if gather && matches!(lod, LOD_BIAS | LOD_GRADIENTS) {
                return Err("a gather away from the base level");
            }
            if cube && how & SAMPLE_OFFSET != 0 {
                return Err("an offset on a cube");
            }
            if how & SAMPLE_CLAMP != 0 && (gather || matches!(lod, LOD_LEVEL | LOD_ZERO)) {
                return Err("a clamp of a level that is given");
            }
            let level = match lod {
                _ if gather => 0,
                LOD_BIAS | LOD_LEVEL => 1,
                LOD_GRADIENTS => 2 * spatial,
                _ => 0,
            };
            let more = [shadow, how & SAMPLE_OFFSET != 0, how & SAMPLE_CLAMP != 0].iter().filter(|&&on| on).count();
            numbered(usize::from(in_heap) + coords + level + more, Gives::Words(if shadow && !gather { 1 } else { 4 }))
        }
        FETCH => {
            known(15 | FETCH_LEVEL)?;
            let (_, coords) = place()?;
            let level = how & FETCH_LEVEL != 0;
            if cube || level && (several || how & 15 == DIM_BUFFER) {
                return Err("a fetch of no such image or level");
            }
            numbered(coords + usize::from(level || several), Gives::Words(4))
        }
        QUERY_LOD => {
            known(15)?;
            if several || how & 15 == DIM_BUFFER {
                return Err("a level of an image without any");
            }
            numbered(usize::from(in_heap) + place()?.0, Gives::Words(2))
        }
        QUERY_SIZE => {
            known(15)?;
            place()?;
            numbered(1, Gives::Words(4))
        }
        IMAGE_LOAD | IMAGE_STORE | IMAGE_ATOMIC => {
            known(15 | IMAGE_COHERENT | if op == IMAGE_LOAD { IMAGE_FIXED } else { 0 })?;
            let coords = place()?.1 + usize::from(several);
            if cube {
                return Err("a cube written as one");
            }
            match op {
                IMAGE_LOAD => numbered(coords, Gives::Words(4)),
                IMAGE_STORE => numbered(coords + 4, Gives::Nothing),
                _ => {
                    let mut form = numbered(coords, Gives::Atomic);
                    form.takes.insert(1, Number);
                    form.takes.push(Result);
                    if args.get(1) == Some(&OP_ATOMIC_COMPARE_EXCHANGE) {
                        form.takes.push(Result);
                    }
                    form
                }
            }
        }
        FRCP | FSAT => Form { takes: vec![Result], gives: Gives::Scalar },
        FMULZ | UMUL_HIGH | IMUL_HIGH => Form { takes: vec![Result; 2], gives: Gives::Scalar },
        FFMAZ | IADD3 => Form { takes: vec![Result; 3], gives: Gives::Scalar },
        PACK_HALF_RTZ => Form { takes: vec![Word; 2], gives: Gives::Scalar },
        SHIFT_PAIR => Form { takes: vec![Word; 3], gives: Gives::Scalar },
        _ => return Err("no such instruction"),
    })
}

pub(super) fn takes(op: u32, args: &[u32]) -> Result<Vec<Takes>, String> {
    let name = name(op).ok_or_else(|| format!("instruction {op:#x}"))?;
    form(op, args).map(|form| form.takes).map_err(|why| format!("{name}: {why}"))
}

/// Where the numbers lie that say which form an instruction has.
pub(super) fn numbers(op: u32) -> std::ops::Range<usize> {
    match op {
        CONSTANTS | LOAD_AT => 3..6,
        STORE_AT => 4..7,
        IMAGE_ATOMIC => 0..2,
        SAMPLE..=IMAGE_STORE => 0..1,
        _ => 0..0,
    }
}

/// The offset an access moves by, and the number it adds to it.
pub(super) fn offset(op: u32) -> Option<(usize, usize)> {
    match op {
        CONSTANTS | LOAD_AT => Some((1, 3)),
        STORE_AT => Some((2, 4)),
        _ => None,
    }
}

pub(super) const fn head(op: u32) -> (std::ops::Range<usize>, usize) {
    match op {
        CONSTANTS | LOAD_AT => (0..3, usize::MAX),
        STORE_AT => (0..4, usize::MAX),
        IMAGE_ATOMIC => (0..0, 2),
        FMULZ..=LAST => (0..0, 0),
        _ => (0..0, 1),
    }
}

pub(super) fn needed(op: u32) -> bool {
    matches!(
        op,
        FIRST..=LAST | OP_DPDX_FINE | OP_DPDY_FINE | OP_DPDX_COARSE | OP_DPDY_COARSE | OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL | OP_GROUP_NON_UNIFORM_F_ADD | OP_GROUP_NON_UNIFORM_F_MIN
            | OP_GROUP_NON_UNIFORM_F_MAX | OP_GROUP_NON_UNIFORM_QUAD_ALL | OP_GROUP_NON_UNIFORM_QUAD_ANY
    )
}
