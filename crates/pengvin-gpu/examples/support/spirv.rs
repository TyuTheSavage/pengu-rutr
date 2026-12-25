#![allow(dead_code)]

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use pengvin_probe::Mutex;

pub const MAGIC: u32 = 0x0723_0203;

pub fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty(), "a module of whole words");
    words.iter().copied().map(u32::from_le_bytes).collect()
}

pub fn read(path: impl AsRef<Path>) -> Result<Vec<u32>, String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (words, tail) = bytes.as_chunks::<4>();
    let words: Vec<u32> = words.iter().copied().map(u32::from_le_bytes).collect();
    if !tail.is_empty() || words.first() != Some(&MAGIC) {
        return Err(format!("{}: expected little-endian SPIR-V words", path.display()));
    }
    Ok(words)
}

pub fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

pub fn instructions(words: &[u32]) -> impl Iterator<Item = (u32, &[u32])> + '_ {
    let mut at = 5;
    std::iter::from_fn(move || {
        let first = *words.get(at)?;
        let count = (first >> 16) as usize;
        let inst = words.get(at..at + count).filter(|_| count != 0)?;
        at += count;
        Some((first & 0xffff, inst))
    })
}

pub fn entry_model(words: &[u32]) -> Option<u32> {
    instructions(words)
        .take_while(|&(op, _)| op != 54)
        .find_map(|(op, inst)| inst.get(1).filter(|_| op == 15).copied())
}

pub fn validator() -> Result<(), String> {
    Command::new("spirv-val")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(drop)
        .map_err(|e| format!("spirv-val (SPIRV-Tools) not found: {e}"))
}

pub fn validate(bytes: &[u8]) -> Result<(), String> {
    let failed = |e: std::io::Error| format!("spirv-val failed: {e}");
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(failed)?;
    let _ = child.stdin.take().expect("piped").write_all(bytes);
    let out = child.wait_with_output().map_err(failed)?;
    if out.status.success() {
        return Ok(());
    }
    Err(String::from_utf8_lossy(&out.stderr).lines().next().unwrap_or("spirv-val failed").to_owned())
}

pub fn validating<T: Send, R>(check: impl Fn(T) + Sync, produce: impl FnOnce(std::sync::mpsc::SyncSender<T>) -> R) -> R {
    let (send, receive) = std::sync::mpsc::sync_channel::<T>(64);
    let receive = Mutex::new(receive);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| {
                loop {
                    let Ok(item) = receive.lock().unwrap().recv() else {
                        return;
                    };
                    check(item);
                }
            });
        }
        produce(send)
    })
}
