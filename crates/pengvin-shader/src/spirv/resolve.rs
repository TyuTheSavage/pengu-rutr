const CMPX_GT_U32: u32 = 0x7da8_0102;
const SAVE_EXEC: u32 = 0xbeea_037e;
const RESTORE_EXEC: u32 = 0xbefe_036a;

fn entry(code: &[u8]) -> Option<()> {
    let word = |at: usize| Some(u32::from_le_bytes(code.get(at..)?.first_chunk().copied()?));
    for at in [0, 12, 24] {
        if word(at)? >> 16 != 0xd580 || word(at + 4)? >> 18 != 0xff {
            return None;
        }
    }
    if word(136)? != CMPX_GT_U32 {
        return None;
    }
    let branch = match (word(140)?, word(144)?) {
        (x, _) if x >> 16 == 0xbf88 => 140,
        (SAVE_EXEC, 0xbf88_0010) if word(212)? == RESTORE_EXEC => 216,
        (SAVE_EXEC, 0xbf88_0019) if word(248)? == RESTORE_EXEC => 252,
        _ => return None,
    };
    let op = word(branch)?;
    if op >> 16 != 0xbf88 {
        return None;
    }
    let target = |at: usize, op: u32| (at + 4).checked_add_signed(4 * isize::from(op as i16)).filter(|&to| to > branch + 4);
    let exit = target(branch, op)?;
    match word(exit)? {
        0xbf81_0000 => Some(()),
        jump if branch == 216 && jump >> 16 == 0xbf82 => (word(target(exit, jump)?)? == 0xbf81_0000).then_some(()),
        _ => None,
    }
}

pub fn resolves_hits(code: &[u8]) -> bool {
    entry(code).is_some()
}
