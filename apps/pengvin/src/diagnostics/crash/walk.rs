use pengvin_linux::thread::collect::Registers;
use pengvin_profile::unwind::{self, Fail, RSP, Rules};

use super::modules::{Code, Modules};

const DEEPEST: usize = 128;

pub struct Walked {
    pub frames: Vec<unwind::Registers>,
    pub end: &'static str,
}

fn guess(
    first: bool,
    registers: &mut unwind::Registers,
    stack: &dyn Fn(u64) -> Option<u64>,
) -> Result<bool, &'static str> {
    let stepped = if first {
        unwind::leaf(registers, stack)
    } else {
        unwind::frame_pointer(registers, stack)
    };
    if stepped {
        Ok(false)
    } else {
        Err("no unwind data")
    }
}

pub fn walk(modules: &Modules, from: Registers, stack: &dyn Fn(u64) -> Option<u64>) -> Walked {
    let mut rules = Rules::new();
    let mut registers = unwind::Registers {
        gpr: from.gpr,
        rip: from.rip,
    };
    let mut frames = Vec::new();
    let mut exact = true;
    loop {
        frames.push(registers);
        if frames.len() == DEEPEST {
            return Walked {
                frames,
                end: "too deep",
            };
        }
        let first = frames.len() == 1;
        let lookup = if exact {
            registers.rip
        } else {
            registers.rip.wrapping_sub(1)
        };
        let before = registers;
        let stepped = match modules.at(lookup).map(|module| &module.code) {
            Some(Code::Elf { bias, file }) => match file
                .cfi()
                .map(|cfi| cfi.step(*bias, &mut registers, exact, stack, &mut rules))
            {
                Some(Ok(Some(signal))) => Ok(signal),
                Some(Ok(None)) => return Walked { frames, end: "" },
                Some(Err(Fail::Cut)) => Err("stack cut"),
                Some(Err(Fail::NoCfi)) | None => {
                    registers = before;
                    guess(first, &mut registers, stack)
                }
            },
            Some(Code::Title(title)) => title
                .step(&mut registers.gpr, &mut registers.rip, stack)
                .map(|()| false),
            Some(Code::Other) => guess(first, &mut registers, stack),
            None if first => guess(true, &mut registers, stack),
            None => Err("left the mapped code"),
        };
        match stepped {
            Err(end) => return Walked { frames, end },
            Ok(_) if registers.rip == 0 => return Walked { frames, end: "" },
            Ok(_) if registers.gpr[RSP] <= before.gpr[RSP] => {
                return Walked {
                    frames,
                    end: "stack did not advance",
                };
            }
            Ok(_) if modules.at(registers.rip.wrapping_sub(1)).is_none() => {
                return Walked {
                    frames,
                    end: "left the mapped code",
                };
            }
            Ok(signal) => exact = signal,
        }
    }
}
