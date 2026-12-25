use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use pengvin_linux::crash::external::{Operation, Reported, Source};

use super::modules::{Code, Modules};
use super::process::{Region, Snapshot};

const SIGNATURE: u32 = 0x504d_444d;
const VERSION: u32 = 0xa793;
const THREAD_LIST: u32 = 3;
const MODULE_LIST: u32 = 4;
const MEMORY_LIST: u32 = 5;
const EXCEPTION: u32 = 6;
const SYSTEM_INFO: u32 = 7;
const THREAD_NAMES: u32 = 24;
const LINUX_PROC_STATUS: u32 = 0x4767_0006;
const LINUX_MAPS: u32 = 0x4767_0009;
const AMD64: u16 = 9;
const LINUX: u32 = 0x8201;
const CONTEXT: usize = 1232;
const CONTEXT_FULL: u32 = 0x0010_0003;
const BUILD_ID: u32 = 0x4270_454c;

#[derive(Default)]
struct Out {
    bytes: Vec<u8>,
}

impl Out {
    fn at(&self) -> u32 {
        self.bytes.len() as u32
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn zeros(&mut self, count: usize) {
        self.bytes.resize(self.bytes.len() + count, 0);
    }

    fn blob(&mut self, bytes: &[u8]) -> (u32, u32) {
        let at = self.at();
        self.bytes.extend_from_slice(bytes);
        self.zeros(self.bytes.len().next_multiple_of(8) - self.bytes.len());
        (bytes.len() as u32, at)
    }

    fn string(&mut self, text: &str) -> u32 {
        let units: Vec<u16> = text.encode_utf16().collect();
        let mut bytes = (units.len() as u32 * 2).to_le_bytes().to_vec();
        bytes.extend(units.iter().chain([&0]).flat_map(|unit| unit.to_le_bytes()));
        self.blob(&bytes).1
    }

    fn set(&mut self, at: usize, value: u32) {
        self.bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
}

fn context(gpr: &[u64; 16], rip: u64, flags: u64) -> Vec<u8> {
    let mut out = vec![0u8; CONTEXT];
    out[0x30..0x34].copy_from_slice(&CONTEXT_FULL.to_le_bytes());
    out[0x38..0x3a].copy_from_slice(&0x33u16.to_le_bytes());
    out[0x42..0x44].copy_from_slice(&0x2bu16.to_le_bytes());
    out[0x44..0x48].copy_from_slice(&(flags as u32).to_le_bytes());
    for (index, value) in gpr.iter().chain([&rip]).enumerate() {
        out[0x78 + index * 8..0x80 + index * 8].copy_from_slice(&value.to_le_bytes());
    }
    out
}

struct Object {
    base: u64,
    end: u64,
    path: String,
    build_id: Vec<u8>,
}

fn objects(regions: &[Region], modules: &Modules) -> Vec<Object> {
    let mut objects: Vec<Object> = Vec::new();
    for module in modules.all() {
        let (path, build_id) = match &module.code {
            Code::Elf { file, .. } => (&module.path, file.build_id().to_vec()),
            Code::Title(_) => (&module.path, Vec::new()),
            Code::Other => continue,
        };
        let mapped = regions.iter().filter(|region| &region.path == path);
        let (start, end) = match &module.code {
            Code::Title(_) => (module.start, module.end),
            _ => mapped.fold((module.start, module.end), |(start, end), region| {
                (start.min(region.start), end.max(region.end))
            }),
        };
        match objects
            .iter()
            .position(|object| &object.path == path && !matches!(module.code, Code::Title(_)))
        {
            Some(known) => {
                (objects[known].base, objects[known].end) =
                    (objects[known].base.min(start), objects[known].end.max(end))
            }
            None => objects.push(Object {
                base: start,
                end,
                path: path.clone(),
                build_id,
            }),
        }
    }
    objects
}

fn build(
    snapshot: &Snapshot,
    regions: &[Region],
    modules: &Modules,
    event: Option<&Reported>,
) -> Vec<u8> {
    let mut out = Out::default();
    let streams = 7 + u32::from(event.is_some());
    out.u32(SIGNATURE);
    out.u32(VERSION);
    out.u32(streams);
    out.u32(32);
    out.u32(0);
    out.u32(snapshot.at as u32);
    out.u64(0);
    let directory = out.at() as usize;
    out.zeros(streams as usize * 12);
    let mut listed = 0usize;
    let mut list = |out: &mut Out, kind: u32, (size, at): (u32, u32)| {
        out.set(directory + listed * 12, kind);
        out.set(directory + listed * 12 + 4, size);
        out.set(directory + listed * 12 + 8, at);
        listed += 1;
    };

    let threads: Vec<_> = snapshot
        .threads
        .iter()
        .filter_map(|thread| thread.registers.map(|registers| (thread, registers)))
        .collect();
    let mut placed = Vec::new();
    for (thread, registers) in &threads {
        let stack = out.blob(&thread.stack);
        let context = out.blob(&context(&registers.gpr, registers.rip, thread.flags));
        placed.push((stack, context));
    }
    let mut stream = Out::default();
    stream.u32(threads.len() as u32);
    for ((thread, registers), (stack, context)) in threads.iter().zip(&placed) {
        stream.u32(thread.tid as u32);
        stream.zeros(12);
        stream.u64(0);
        stream.u64(registers.rsp());
        stream.u32(stack.0);
        stream.u32(stack.1);
        stream.u32(context.0);
        stream.u32(context.1);
    }
    let at = out.blob(&stream.bytes);
    list(&mut out, THREAD_LIST, at);

    let names: Vec<u32> = threads
        .iter()
        .map(|(thread, _)| out.string(&thread.name))
        .collect();
    let mut stream = Out::default();
    stream.u32(threads.len() as u32);
    for ((thread, _), name) in threads.iter().zip(&names) {
        stream.u32(thread.tid as u32);
        stream.u64(u64::from(*name));
    }
    let at = out.blob(&stream.bytes);
    list(&mut out, THREAD_NAMES, at);

    let objects = objects(regions, modules);
    let described: Vec<(u32, (u32, u32))> = objects
        .iter()
        .map(|object| {
            let name = out.string(&object.path);
            let record = if object.build_id.is_empty() {
                (0, 0)
            } else {
                out.blob(&[&BUILD_ID.to_le_bytes()[..], &object.build_id].concat())
            };
            (name, record)
        })
        .collect();
    let mut stream = Out::default();
    stream.u32(objects.len() as u32);
    for (object, (name, record)) in objects.iter().zip(&described) {
        stream.u64(object.base);
        stream.u32((object.end - object.base).min(u64::from(u32::MAX)) as u32);
        stream.zeros(8);
        stream.u32(*name);
        stream.zeros(52);
        stream.u32(record.0);
        stream.u32(record.1);
        stream.zeros(24);
    }
    let at = out.blob(&stream.bytes);
    list(&mut out, MODULE_LIST, at);

    let code = snapshot
        .code
        .as_ref()
        .map(|(from, bytes)| (*from, out.blob(bytes)));
    let mut stream = Out::default();
    stream.u32(threads.len() as u32 + u32::from(code.is_some()));
    for ((_, registers), (stack, _)) in threads.iter().zip(&placed) {
        stream.u64(registers.rsp());
        stream.u32(stack.0);
        stream.u32(stack.1);
    }
    if let Some((from, (size, at))) = code {
        stream.u64(from);
        stream.u32(size);
        stream.u32(at);
    }
    let at = out.blob(&stream.bytes);
    list(&mut out, MEMORY_LIST, at);

    if let Some(event) = event {
        let context = threads
            .iter()
            .zip(&placed)
            .find(|((thread, _), _)| thread.tid == event.tid)
            .map_or((0, 0), |(_, (_, context))| *context);
        let rip = event.registers.map_or(0, |registers| registers.rip);
        let (code, flags, address, parameters) = match event.source {
            Source::Signal => (
                event.signal as u32,
                event.si_code as u32,
                event.address,
                Vec::new(),
            ),
            Source::Exception => {
                let parameters = match event.operation {
                    Operation::None => Vec::new(),
                    Operation::Read => vec![0, event.address],
                    Operation::Write => vec![1, event.address],
                    Operation::Execute => vec![8, event.address],
                };
                (event.code, 0, rip, parameters)
            }
            Source::Panic => (0xe06d_7363, 0, rip, Vec::new()),
        };
        let mut stream = Out::default();
        stream.u32(event.tid as u32);
        stream.u32(0);
        stream.u32(code);
        stream.u32(flags);
        stream.u64(0);
        stream.u64(address);
        stream.u32(parameters.len() as u32);
        stream.u32(0);
        for index in 0..15 {
            stream.u64(parameters.get(index).copied().unwrap_or(0));
        }
        stream.u32(context.0);
        stream.u32(context.1);
        let at = out.blob(&stream.bytes);
        list(&mut out, EXCEPTION, at);
    }

    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    let system = out.string(&format!("Linux {}", release.trim()));
    let mut stream = Out::default();
    stream.u16(AMD64);
    stream.zeros(4);
    stream
        .bytes
        .push(std::thread::available_parallelism().map_or(1, |count| count.get().min(255) as u8));
    stream.bytes.push(0);
    stream.zeros(12);
    stream.u32(LINUX);
    stream.u32(system);
    stream.zeros(28);
    let at = out.blob(&stream.bytes);
    list(&mut out, SYSTEM_INFO, at);

    let at = out.blob(snapshot.maps.as_bytes());
    list(&mut out, LINUX_MAPS, at);
    let at = out.blob(snapshot.status.as_bytes());
    list(&mut out, LINUX_PROC_STATUS, at);
    out.bytes
}

pub fn write(
    folder: &Path,
    snapshot: &Snapshot,
    regions: &[Region],
    modules: &Modules,
    event: Option<&Reported>,
) -> std::io::Result<PathBuf> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(folder)?;
    let path = folder.join(format!("crash-{}-{}.dmp", snapshot.at, snapshot.pid));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)?;
    file.write_all(&build(snapshot, regions, modules, event))?;
    Ok(path)
}
