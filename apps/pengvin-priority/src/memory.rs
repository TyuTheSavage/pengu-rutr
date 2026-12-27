use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

const GIB: u64 = 1 << 30;
const STEP: u64 = 32 << 20;

struct Kept {
    file: File,
    before: String,
    now: String,
    bytes: u64,
}

pub struct Memory {
    most: u64,
    used: File,
    above: Vec<Kept>,
    own: Option<Kept>,
}

fn read(file: &File) -> Option<String> {
    let mut text = [0; 64];
    let got = file.read_at(&mut text, 0).ok()?;
    Some(String::from_utf8_lossy(&text[..got]).trim().to_owned())
}

fn total() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find_map(|line| line.strip_prefix("MemTotal:"))?;
    Some(line.trim().split(' ').next()?.parse::<u64>().ok()? << 10)
}

fn for_the_title(total: u64) -> u64 {
    total.saturating_sub((total / 4).max(4 * GIB))
}

impl Kept {
    fn new(file: &Path) -> Option<Self> {
        let file = OpenOptions::new().read(true).write(true).open(file).ok()?;
        let before = read(&file)?;
        Some(Self { file, now: before.clone(), bytes: before.parse().unwrap_or(u64::MAX), before })
    }

    fn untouched(&self) -> bool {
        read(&self.file).is_some_and(|now| now == self.now)
    }

    fn set(&mut self, bytes: u64) {
        let least = self.before.parse().unwrap_or(u64::MAX);
        let bytes = bytes.max(least);
        if bytes.abs_diff(self.bytes) < STEP || !self.untouched() || self.file.write_at(bytes.to_string().as_bytes(), 0).is_err() {
            return;
        }
        self.bytes = bytes;
        self.now = read(&self.file).unwrap_or_default();
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        if self.now != self.before && self.untouched() {
            let _ = self.file.write_at(self.before.as_bytes(), 0);
        }
    }
}

impl Memory {
    pub fn keep(title: u32) -> Option<Self> {
        let groups = std::fs::read_to_string(format!("/proc/{title}/cgroup")).ok()?;
        let group = groups.lines().find_map(|line| line.strip_prefix("0::/"))?;
        let most = for_the_title(total()?);
        if group.is_empty() || most == 0 {
            return None;
        }
        let mut folder = PathBuf::from("/sys/fs/cgroup");
        let mut above = Vec::new();
        for part in group.split('/') {
            folder.push(part);
            above.push(Kept::new(&folder.join("memory.low"))?);
        }
        let own = above.pop();
        let mut memory = Self { most, used: File::open(folder.join("memory.current")).ok()?, above, own };
        memory.follow();
        Some(memory)
    }

    pub fn follow(&mut self) {
        let Some(used) = read(&self.used).and_then(|used| used.parse::<u64>().ok()) else { return };
        for kept in &mut self.above {
            kept.set(used.min(self.most));
        }
        if let Some(own) = &mut self.own {
            own.set(self.most);
        }
    }
}
