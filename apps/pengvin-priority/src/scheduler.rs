use std::collections::HashMap;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;

use crate::bpf::{self, Hook, Shape};
use crate::btf::{self, Btf, Map};
use crate::elf::Elf;

static OBJECT: &[u8] = include_bytes!(env!("SCHEDULER_OBJECT"));

const ARRAY: u32 = 2;
const STRUCT_OPS: u32 = 26;
const TASK_STORAGE: u32 = 29;
const ONLY_READ: u32 = 1 << 7;
const LINKED: u32 = 1 << 13;
const MAX_CPUS: usize = 1024;
const MAX_DOMAINS: usize = 64;
const DOMAIN_CPUS: usize = 64;
const MAX_UNEVEN: usize = 64;
const RESTART: u64 = 1 << 48;

const EARLIER_NAMES: [(&str, &[&str]); 7] = [
    ("scx_bpf_dsq_insert", &["scx_bpf_dispatch"]),
    ("scx_bpf_dsq_insert_vtime", &["scx_bpf_dispatch_vtime"]),
    ("scx_bpf_dsq_move_to_local", &["scx_bpf_dsq_move_to_local___v2", "scx_bpf_dsq_move_to_local", "scx_bpf_consume"]),
    ("scx_bpf_task_set_slice", &["scx_bpf_task_set_slice"]),
    ("scx_bpf_dsq_move", &["scx_bpf_dispatch_from_dsq"]),
    ("scx_bpf_dsq_move_vtime", &["scx_bpf_dispatch_vtime_from_dsq"]),
    ("scx_bpf_dsq_move_set_vtime", &["scx_bpf_dispatch_from_dsq_set_vtime"]),
];

fn cpus(text: &str) -> Vec<usize> {
    text.trim()
        .split(',')
        .filter_map(|part| {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            Some(first.parse::<usize>().ok()?..=last.parse().ok()?)
        })
        .flatten()
        .filter(|&cpu| cpu < MAX_CPUS)
        .collect()
}

fn domains(root: &Path) -> Vec<Vec<usize>> {
    let read = |path: String| std::fs::read_to_string(root.join("system/cpu").join(path)).unwrap_or_default();
    let mut caches: Vec<Vec<usize>> = Vec::new();
    for cpu in cpus(&read("possible".into())) {
        if caches.iter().any(|cache| cache.contains(&cpu)) {
            continue;
        }
        let shared = (0..8)
            .filter(|index| read(format!("cpu{cpu}/cache/index{index}/level")).trim() == "3")
            .map(|index| cpus(&read(format!("cpu{cpu}/cache/index{index}/shared_cpu_list"))))
            .find(|shared| shared.contains(&cpu));
        match shared {
            Some(shared) => caches.push(shared),
            None => match caches.iter_mut().find(|cache| cache.first().is_some_and(|&first| read(format!("cpu{first}/cache/index3/level")).is_empty())) {
                Some(rest) => rest.push(cpu),
                None => caches.push(vec![cpu]),
            },
        }
    }
    caches.iter().flat_map(|cache| cache.chunks(DOMAIN_CPUS)).map(<[usize]>::to_vec).collect()
}

fn uneven(root: &Path) -> Option<(Vec<usize>, Vec<usize>)> {
    let read = |path: &str| std::fs::read_to_string(root.join(path)).ok();
    let (fast, slow) = match (read("cpu_core/cpus"), read("cpu_atom/cpus")) {
        (Some(fast), Some(slow)) => (cpus(&fast), cpus(&slow)),
        _ => {
            let all = cpus(&read("system/cpu/possible")?);
            let speeds: Vec<u64> = all
                .iter()
                .map(|cpu| read(&format!("system/cpu/cpu{cpu}/cpufreq/base_frequency"))?.trim().parse().ok())
                .collect::<Option<_>>()?;
            let (least, most) = (*speeds.iter().min()?, *speeds.iter().max()?);
            if least == 0 || most * 10 < least * 12 {
                return None;
            }
            let of = |fast: bool| {
                let pairs = all.iter().zip(&speeds);
                pairs.filter(|&(_, &speed)| (speed * 2 > least + most) == fast).map(|(&cpu, _)| cpu).collect()
            };
            (of(true), of(false))
        }
    };
    (!fast.is_empty() && !slow.is_empty() && fast.len() <= MAX_UNEVEN && slow.len() <= MAX_UNEVEN).then_some((fast, slow))
}

struct Fixed<'a> {
    elf: &'a Elf<'a>,
    bytes: Vec<u8>,
}

impl Fixed<'_> {
    fn write(&mut self, name: &str, value: &[u8]) -> Result<(), String> {
        let symbol = self.elf.symbols.iter().find(|symbol| symbol.name == name).ok_or_else(|| format!("the scheduler has no {name}"))?;
        let at = symbol.value as usize;
        self.bytes.get_mut(at..at + value.len()).ok_or_else(|| format!("{name} does not fit"))?.copy_from_slice(value);
        Ok(())
    }

    fn write_each(&mut self, name: &str, values: &[u16]) -> Result<(), String> {
        let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.write(name, &bytes)
    }
}

fn fixed<'a>(elf: &'a Elf<'a>, kernel: &Btf, title: u32, root: &Path) -> Result<Fixed<'a>, String> {
    let bytes = elf.section(".rodata").ok_or("the scheduler has no settings")?.bytes.to_vec();
    let mut fixed = Fixed { elf, bytes };
    for symbol in elf.symbols.iter().filter(|symbol| symbol.name.starts_with("SCX_")) {
        fixed.write(symbol.name, &kernel.value(symbol.name).unwrap_or(0).to_le_bytes())?;
    }
    let known = |name: &str| kernel.find(btf::FUNC, name).is_some();
    fixed.write("inserts_packed", &[u8::from(known("__scx_bpf_dsq_insert_vtime"))])?;
    fixed.write("sets_slice", &[u8::from(known("scx_bpf_task_set_slice"))])?;
    fixed.write("title", &title.to_le_bytes())?;
    let field = |of: &str, name: &str| Some(kernel.member(kernel.structure(of)?, name.as_bytes())?.0);
    let groups = [("task_group_at", "task_struct", "sched_task_group"), ("group_idle_at", "task_group", "idle"), ("group_parent_at", "task_group", "parent")];
    if let Some(groups) = groups.iter().map(|&(name, of, member)| Some((name, field(of, member)?))).collect::<Option<Vec<_>>>() {
        for (name, at) in groups {
            fixed.write(name, &at.to_le_bytes())?;
        }
    }
    let domains = domains(root);
    if domains.is_empty() || domains.len() > MAX_DOMAINS {
        return Err(format!("{} groups of cores", domains.len()));
    }
    fixed.write("domains", &(domains.len() as u32).to_le_bytes())?;
    let (mut domain_of, mut place_of, mut cpu_at) = ([0; MAX_CPUS], [0; MAX_CPUS], [0; MAX_DOMAINS * DOMAIN_CPUS]);
    for (at, domain) in domains.iter().enumerate() {
        for (place, &cpu) in domain.iter().enumerate() {
            domain_of[cpu] = at as u16;
            place_of[cpu] = place as u16;
            cpu_at[at * DOMAIN_CPUS + place] = cpu as u16;
        }
    }
    fixed.write_each("domain_of", &domain_of)?;
    fixed.write_each("place_of", &place_of)?;
    fixed.write_each("cpu_at", &cpu_at)?;
    if let Some((fast, slow)) = uneven(root) {
        let mut slower = [0; MAX_CPUS];
        slow.iter().for_each(|&cpu| slower[cpu] = 1);
        fixed.write("slow", &slower)?;
        for (name, count, group) in [("fast_cpu", "fast_cpus", fast), ("slow_cpu", "slow_cpus", slow)] {
            fixed.write(count, &(group.len() as u32).to_le_bytes())?;
            fixed.write_each(name, &group.iter().map(|&cpu| cpu as u16).collect::<Vec<_>>())?;
        }
    }
    Ok(fixed)
}

fn create(map: &Map) -> Result<OwnedFd, String> {
    let types = if map.kind == TASK_STORAGE {
        Some(bpf::types(&btf::storage(map.value)).map_err(|error| format!("describing {}: {error}", map.name))?)
    } else {
        None
    };
    let shape = Shape {
        kind: map.kind,
        flags: map.flags,
        key: map.key,
        value: map.value,
        entries: map.entries,
        types: types.as_ref().map(|types| (types, 1, 4)),
        ..Shape::default()
    };
    bpf::map(&map.name, &shape).map_err(|error| format!("making {}: {error}", map.name))
}

fn relocate(bytes: &[u8]) -> Vec<u64> {
    bytes.as_chunks::<8>().0.iter().map(|code| u64::from_le_bytes(*code)).collect()
}

fn with(code: u64, source: u64, value: u32) -> u64 {
    (code & 0x0000_0000_ffff_0fff) | source << 12 | u64::from(value) << 32
}

struct Moves {
    section: String,
    code: usize,
    offset: u32,
}

fn moves(elf: &Elf, ours: &Btf, kernel: &Btf) -> Result<Vec<Moves>, String> {
    let bytes = elf.section(".BTF.ext").map(|section| section.bytes).unwrap_or_default();
    let word = |at: usize| bytes.get(at..at + 4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]));
    let read = || {
        let header = word(4)? as usize;
        let mut at = header + word(24)? as usize;
        let end = at + word(28)? as usize;
        let size = word(at)? as usize;
        at += 4;
        let mut found = Vec::new();
        while at < end {
            let (section, count) = (ours.text(word(at)?), word(at + 4)? as usize);
            at += 8;
            for _ in 0..count {
                found.push((section, word(at)? as usize / 8, word(at + 4)?, ours.text(word(at + 8)?), word(at + 12)?));
                at += size;
            }
        }
        Some(found)
    };
    read()
        .ok_or("the scheduler does not say which fields it reads")?
        .into_iter()
        .map(|(section, code, kind, path, how)| {
            let path = String::from_utf8_lossy(path);
            let offset = (how == 0).then(|| ours.moved(kernel, kind, &path)).flatten();
            Ok(Moves {
                section: String::from_utf8_lossy(section).into_owned(),
                code,
                offset: offset.ok_or_else(|| format!("this kernel has no field {kind}:{path}"))?,
            })
        })
        .collect()
}

pub struct Ending {
    pub why: String,
    pub again: bool,
}

pub struct Scheduler {
    pub hints: OwnedFd,
    memory: OwnedFd,
    size: usize,
    ending: usize,
    _operations: OwnedFd,
    _link: OwnedFd,
    _traces: Vec<OwnedFd>,
}

impl Scheduler {
    pub fn start(title: u32) -> Result<Self, String> {
        let kernel = std::fs::read("/sys/kernel/btf/vmlinux").map_err(|error| format!("reading the kernel's types: {error}"))?;
        let kernel = Btf::read(&kernel).ok_or("the kernel's types could not be read")?;
        let elf = Elf::read(OBJECT).ok_or("the scheduler could not be read")?;
        let ours = Btf::read(elf.section(".BTF").ok_or("the scheduler has no types")?.bytes).ok_or("the scheduler's types could not be read")?;
        let operations = kernel.structure("sched_ext_ops").ok_or("this kernel takes no schedulers")?;
        let holder = kernel.structure("bpf_struct_ops_sched_ext_ops").ok_or("this kernel takes no schedulers")?;

        let mut maps = HashMap::new();
        for map in ours.maps() {
            maps.insert(map.name.clone(), create(&map)?);
        }
        let hints = maps.get("hints").ok_or("the scheduler has no hints")?.try_clone().map_err(|error| error.to_string())?;
        let settings = fixed(&elf, &kernel, title, Path::new("/sys/devices"))?;
        let size = elf.section(".bss").ok_or("the scheduler has no memory")?.size;
        for (name, bytes, flags) in [(".rodata", settings.bytes, ONLY_READ), (".bss", vec![0; size], 0)] {
            let shape = Shape { kind: ARRAY, flags, key: 4, value: bytes.len() as u32, entries: 1, ..Shape::default() };
            let map = bpf::map(name.trim_start_matches('.'), &shape).map_err(|error| format!("making {name}: {error}"))?;
            let held = bpf::set(&map, &bytes).and_then(|()| if flags == ONLY_READ { bpf::freeze(&map) } else { Ok(()) });
            held.map_err(|error| format!("filling {name}: {error}"))?;
            maps.insert(name.to_owned(), map);
        }

        let moves = moves(&elf, &ours, &kernel)?;
        let (data, _) = kernel.member(holder, b"data").ok_or("this kernel takes no schedulers")?;
        let mut value = vec![0u8; kernel.size(holder).ok_or("this kernel takes no schedulers")?];
        let mut put = |field: &str, bytes: &[u8]| {
            if let Some((offset, _)) = kernel.member(operations, field.as_bytes()) {
                let at = (data + offset) as usize;
                value[at..at + bytes.len()].copy_from_slice(bytes);
            }
        };
        put("name", b"pengvin");
        put("timeout_ms", &10_000u32.to_le_bytes());
        let mut programs = Vec::new();
        let mut traces = Vec::new();
        for (index, section) in elf.sections.iter().enumerate() {
            let Some((kind, name)) = section.name.split_once('/') else { continue };
            let hook = match kind {
                "struct_ops" | "struct_ops.s" => {
                    kernel.position(operations, name).map(|member| Hook::Operation { of: operations, member: member as u32, sleeps: kind.ends_with(".s") })
                }
                "tp_btf" => kernel.find(btf::TYPEDEF, &format!("btf_trace_{name}")).map(Hook::Tracepoint),
                _ => None,
            };
            let Some(hook) = hook else { continue };
            let mut code = relocate(section.bytes);
            for moved in moves.iter().filter(|moved| moved.section == section.name) {
                let was = code[moved.code];
                code[moved.code] = match was & 7 {
                    1..=3 => was & !0xffff_0000 | u64::from(moved.offset as u16) << 16,
                    _ => was & 0xffff_ffff | u64::from(moved.offset) << 32,
                };
            }
            for relocation in elf.relocations(index) {
                let at = relocation.at / 8;
                let symbol = &elf.symbols[relocation.symbol];
                if symbol.section == 0 {
                    let names = EARLIER_NAMES.iter().find(|(name, _)| *name == symbol.name);
                    let known = names
                        .into_iter()
                        .flat_map(|(_, others)| others.iter().filter(|other| other.ends_with("___v2")))
                        .chain([&symbol.name])
                        .chain(names.into_iter().flat_map(|(_, others)| others.iter()))
                        .find_map(|name| kernel.find(btf::FUNC, name));
                    code[at] = known.map_or(0xb7, |id| with(code[at], 2, id));
                    continue;
                }
                let of = elf.sections[symbol.section].name;
                let map = maps.get(if of == ".maps" { symbol.name } else { of }).ok_or_else(|| format!("the scheduler names an unknown {of}"))?;
                let source = if of == ".maps" { 1 } else { 2 };
                let offset = if of == ".maps" { 0 } else { (code[at] >> 32) as u32 + symbol.value as u32 };
                code[at] = with(code[at], source, map.as_raw_fd() as u32);
                code[at + 1] = with(code[at + 1], 0, offset);
            }
            if let Hook::Tracepoint(_) = hook {
                traces.push(bpf::program(name, &code, &hook));
                continue;
            }
            let program = bpf::program(name, &code, &hook)?;
            put(name, &u64::from(program.as_raw_fd() as u32).to_le_bytes());
            programs.push(program);
        }

        let types = bpf::types(&btf::storage(8)).map_err(|error| format!("describing the scheduler: {error}"))?;
        let shape = Shape {
            kind: STRUCT_OPS,
            flags: LINKED,
            key: 4,
            value: value.len() as u32,
            entries: 1,
            types: Some((&types, 0, 0)),
            kernel_value: holder,
        };
        let all = bpf::map("pengvin", &shape).map_err(|error| format!("making the scheduler: {error}"))?;
        bpf::set(&all, &value).map_err(|error| format!("checking the scheduler: {error}"))?;
        let link = bpf::attach(&all).map_err(|error| match error.raw_os_error() {
            Some(libc::EBUSY) => "busy".to_owned(),
            _ => format!("starting the scheduler: {error}"),
        })?;
        let traces: Result<Vec<_>, String> = traces.into_iter().map(|program| bpf::trace(&program?).map_err(|error| error.to_string())).collect();
        let traces = traces.unwrap_or_else(|why| {
            eprintln!("programs stopped inside the kernel are not moved ahead: {why}");
            Vec::new()
        });
        let ending = elf.symbols.iter().find(|symbol| symbol.name == "ending").map(|symbol| symbol.value as usize);
        Ok(Self {
            hints,
            memory: maps.remove(".bss").ok_or("the scheduler has no memory")?,
            size,
            ending: ending.ok_or("the scheduler does not say how it ends")?,
            _operations: all,
            _link: link,
            _traces: traces,
        })
    }

    pub fn ended(&self) -> Option<Ending> {
        let memory = bpf::get(&self.memory, self.size).ok()?;
        let ending = memory.get(self.ending..self.ending + 336)?;
        if ending[8..12] == [0; 4] {
            return None;
        }
        let text = |bytes: &[u8]| String::from_utf8_lossy(&bytes[..bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len())]).trim().to_owned();
        let (reason, message) = (text(&ending[12..76]), text(&ending[76..332]));
        let code = u64::from_le_bytes(ending[..8].try_into().ok()?);
        Some(Ending {
            why: if message.is_empty() { reason } else { format!("{reason}: {message}") },
            again: code & RESTART != 0,
        })
    }
}
