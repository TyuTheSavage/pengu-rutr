use std::collections::{HashMap, VecDeque};

const SHOWN: usize = 8;
const REGISTERS: u32 = 0xb000 / 4;
const PROGRAM: [u32; 4] = [0xb830 / 4, 0xb848 / 4, 0xb84c / 4, 0xb8a0 / 4];
const GROUP: [u32; 3] = [0xb81c / 4, 0xb820 / 4, 0xb824 / 4];
const WAVE32: u32 = 1 << 15;
const PAD: u32 = 0xffff_1000;

const DISPATCH: [u32; 4] = [0x15, 0x16, 0xa7, 0xa8];
const DRAW: [u32; 11] = [0x24, 0x25, 0x27, 0x2c, 0x2d, 0x30, 0x35, 0x38, 0x4c, 0x4d, 0x4e];
const NESTED: u32 = 0x3f;
const SET: [u32; 2] = [0x76, 0x9b];
const SET_PAIRS: u32 = 0xba;
const SET_PACKED: [u32; 2] = [0xbb, 0xbd];

const BUSY: [(&str, &[&str]); 4] = [
    ("GRBM", &["GRBM_STATUS", "GRBM_STATUS2"]),
    ("SE", &["GRBM_STATUS_SE0", "GRBM_STATUS_SE1", "GRBM_STATUS_SE2", "GRBM_STATUS_SE3"]),
    ("CP", &["CP_STALLED_STAT1", "CP_STALLED_STAT2", "CP_STALLED_STAT3"]),
    ("CPF", &["CP_CPF_STATUS", "CP_CPF_STALLED_STAT1"]),
];

#[derive(Default)]
struct Dump<'a> {
    registers: HashMap<&'a str, u32>,
    compute: Vec<(u32, u32)>,
    at: Option<u64>,
    commands: Vec<u32>,
}

fn hex(text: &str) -> Option<u64> {
    u64::from_str_radix(text.trim().strip_prefix("0x")?, 16).ok()
}

impl<'a> Dump<'a> {
    fn read(text: &'a str) -> Self {
        let mut dump = Self::default();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("IB #") {
                if dump.at.is_some() {
                    break;
                }
                dump.at = rest.split_whitespace().nth(1).and_then(hex);
            } else if dump.at.is_some() {
                dump.commands.extend(hex(line).map(|word| word as u32));
            } else if let Some((name, value)) = line
                .strip_prefix("reg")
                .and_then(|line| line.split_once(char::is_whitespace))
                && let Some(value) = hex(value)
            {
                let value = value as u32;
                match name {
                    "CP_HQD_IB_BASE_ADDR" => dump.compute.push((value, 0)),
                    "CP_HQD_IB_RPTR" => {
                        if let Some(queue) = dump.compute.last_mut() {
                            queue.1 = value;
                        }
                    }
                    _ => {
                        dump.registers.entry(name).or_insert(value);
                    }
                }
            }
        }
        dump
    }

    fn register(&self, name: &str) -> Option<u32> {
        self.registers.get(name).copied()
    }

    fn busy(&self) -> Option<String> {
        let told: Vec<String> = BUSY
            .iter()
            .filter_map(|(name, registers)| {
                let values: Vec<String> = registers
                    .iter()
                    .filter_map(|register| self.register(register))
                    .map(|value| format!("{value:08x}"))
                    .collect();
                (!values.is_empty()).then(|| format!("{name} {}", values.join(",")))
            })
            .collect();
        (!told.is_empty()).then(|| format!("card dump: {}", told.join(" ")))
    }

    fn reached(&self) -> Option<usize> {
        let at = self.at? as u32;
        if self.register("CP_IB1_BASE_LO") == Some(at) {
            let left = self.register("CP_IB1_BUFSZ")? as usize;
            return self.commands.len().checked_sub(left);
        }
        let &(_, read) = self.compute.iter().find(|(base, _)| *base == at)?;
        Some(read as usize).filter(|read| *read <= self.commands.len())
    }
}

fn program(registers: &HashMap<u32, u32>, wave32: bool) -> String {
    let of = |register: &u32| registers.get(register).copied().unwrap_or_default();
    let program: Vec<String> = PROGRAM.iter().map(|register| format!("{:08x}", of(register))).collect();
    let group: Vec<String> = GROUP.iter().map(|register| (of(register) & 0xffff).to_string()).collect();
    let wave = if wave32 { 32 } else { 64 };
    format!("compute {} group {} wave {wave}", program.join(" "), group.join("x"))
}

fn work(commands: &[u32]) -> VecDeque<String> {
    let mut seen = VecDeque::new();
    let mut registers = HashMap::new();
    let mut draws = 0;
    let say = |work: String, seen: &mut VecDeque<String>| {
        if seen.len() == SHOWN {
            seen.pop_front();
        }
        seen.push_back(work);
    };
    let mut at = 0;
    while let Some(&header) = commands.get(at) {
        at += 1;
        if header == PAD || header >> 30 != 3 {
            continue;
        }
        let count = ((header >> 16) & 0x3fff) as usize + 1;
        let Some(body) = commands.get(at..at + count) else {
            break;
        };
        at += count;
        let operation = (header >> 8) & 0xff;
        if DRAW.contains(&operation) {
            draws += 1;
            continue;
        }
        if draws != 0 && (operation == NESTED || DISPATCH.contains(&operation)) {
            say(format!("{draws} draws"), &mut seen);
            draws = 0;
        }
        match operation {
            operation if SET.contains(&operation) => {
                let first = REGISTERS + (body[0] & 0xffff);
                registers.extend((first..).zip(body[1..].iter().copied()));
            }
            SET_PAIRS => registers.extend(
                body.as_chunks::<2>().0.iter().map(|[register, value]| (REGISTERS + (register & 0xffff), *value)),
            ),
            operation if SET_PACKED.contains(&operation) => {
                for [pair, first, second] in body[1..].as_chunks::<3>().0 {
                    registers.insert(REGISTERS + (pair & 0xffff), *first);
                    registers.insert(REGISTERS + (pair >> 16), *second);
                }
            }
            operation if DISPATCH.contains(&operation) => {
                let wave32 = body.last().is_some_and(|initiator| initiator & WAVE32 != 0);
                say(program(&registers, wave32), &mut seen);
            }
            NESTED if body.len() >= 3 => {
                say(format!("nested {:08x} of {} dwords", body[0], body[2] & 0xf_ffff), &mut seen);
            }
            _ => {}
        }
    }
    if draws != 0 {
        say(format!("{draws} draws"), &mut seen);
    }
    seen
}

pub(in crate::diagnostics::gpu) fn stood(text: &str) -> Vec<String> {
    let dump = Dump::read(text);
    let mut notes: Vec<String> = dump.busy().into_iter().collect();
    let Some(reached) = dump.reached() else {
        return notes;
    };
    let nested = |name: &str| dump.register(name).unwrap_or_default();
    notes.push(format!(
        "card dump: fetched {reached} of {} dwords, nested {:08x} with {} of {} left",
        dump.commands.len(),
        nested("CP_IB2_BASE_LO"),
        nested("CP_IB2_BUFSZ"),
        nested("CP_IB2_CMD_BUFSZ"),
    ));
    notes.extend(work(&dump.commands[..reached]).into_iter().map(|work| format!("card dump: {work}")));
    notes
}
