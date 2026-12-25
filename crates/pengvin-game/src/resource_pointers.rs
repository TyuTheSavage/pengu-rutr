use pengvin_loader::registers::{R8, RDX};

const REFUSED: usize = 0x4da_6315;
const FIRST_CHUNK: u64 = 0x10;

pub struct Refused {
    pub map: usize,
    pub pointer: u64,
}

pub fn refused(module: &str, offset: usize, gpr: &[u64; 16]) -> Option<Refused> {
    if offset != REFUSED || !module.eq_ignore_ascii_case("game_scarlett_master.exe") {
        return None;
    }
    Some(Refused { map: gpr[R8].checked_sub(FIRST_CHUNK)? as usize, pointer: gpr[RDX] })
}
