use std::io::Read as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

const LINES: usize = 160;
const LONG: usize = 300;
const ABOUT: [&str; 12] =
    ["nouveau", "nvkm", "nvrm", "xid", "gsp", "drm", "dmar", "iommu", "pcieport", "aer:", "watchdog:", "call trace"];
const NEVER: [&str; 9] =
    ["command line", "modules linked in", "comm:", "comm=", "audit", "uuid", ": gpu-", "serial number", "/home/"];
const KILLED: &str = "killed process ";
const OURS: &str = "pengvin";
const MAIN: &str = "title main";
const UNKNOWN: &str = "<unknown>";
const USERS: u32 = 300;

pub(super) struct Since {
    wall: u64,
    up: f64,
}

impl Since {
    pub(super) fn now() -> Self {
        Self::at(SystemTime::now())
    }

    pub(super) fn at(when: SystemTime) -> Self {
        let wall = when.duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs());
        let ago = SystemTime::now().duration_since(when).map_or(0.0, |ago| ago.as_secs_f64());
        Self { wall, up: up() - ago }
    }

    pub(super) fn told(&self, ours: &[u32]) -> Vec<String> {
        self.timed(ours).into_iter().map(|(_, line)| line).collect()
    }

    pub(super) fn timed(&self, ours: &[u32]) -> Vec<(Option<f64>, String)> {
        let lines = self.journal().or_else(|| self.ring());
        let Some(lines) = lines else {
            return vec![(None, "the kernel log cannot be read by this user".to_owned())];
        };
        let secrets = crate::benchmark::provenance::identity_secrets();
        let mut kept = Vec::new();
        for (at, line) in lines {
            let Some(line) = shared(&line, ours, &secrets) else { continue };
            if line.contains("error fencing pushbuf:") && kept.last().is_some_and(|(_, last)| last == &line) {
                continue;
            }
            kept.push((at, line));
            if kept.len() == LINES {
                break;
            }
        }
        kept
    }

    fn journal(&self) -> Option<Vec<(Option<f64>, String)>> {
        let output = Command::new("journalctl")
            .args(["_TRANSPORT=kernel", "--since", &format!("@{}", self.wall), "-o", "short-monotonic", "--no-pager", "-q"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()
            .filter(|output| output.status.success() && !output.stdout.is_empty())?;
        let text = String::from_utf8_lossy(&output.stdout);
        Some(text.lines().filter_map(|line| {
            let (header, said) = line.split_once(" kernel: ")?;
            let at = header.split_once(']').and_then(|(stamp, _)| stamp.trim_start_matches('[').trim().parse().ok());
            Some((at, said.to_owned()))
        }).collect())
    }

    fn ring(&self) -> Option<Vec<(Option<f64>, String)>> {
        if self.up < 0.0 {
            return None;
        }
        let mut ring = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open("/dev/kmsg").ok()?;
        let mut record = [0; 8192];
        let mut lines = Vec::new();
        loop {
            match ring.read(&mut record) {
                Ok(0) => break,
                Ok(read) => lines.extend(said_after(&String::from_utf8_lossy(&record[..read]), self.up)),
                Err(why) if why.kind() == std::io::ErrorKind::BrokenPipe => {}
                Err(_) => break,
            }
        }
        Some(lines)
    }
}

pub(super) fn fault_addresses(lines: &[String]) -> Vec<u64> {
    let mut found = Vec::new();
    for line in lines {
        let Some((_, after)) = line.split_once("fault_addr:") else { continue };
        let digits = after.split(|c: char| !c.is_ascii_hexdigit()).next().unwrap_or("");
        if let Ok(at) = u64::from_str_radix(digits, 16)
            && at != 0
            && !found.contains(&at)
        {
            found.push(at);
        }
    }
    found
}

pub(super) fn nvidia_fault_addresses(lines: &[String]) -> Vec<u64> {
    let mut found = Vec::new();
    let pid = format!("pid={},", std::process::id());
    for line in lines {
        let Some((before, after)) = line.split_once("faulted @ ") else { continue };
        if !before.contains("MMU Fault:") || !before.contains(&pid) {
            continue;
        }
        let digits = after.trim_start().trim_start_matches("0x");
        let digits = digits.split(|c: char| !c.is_ascii_hexdigit() && c != '_').next().unwrap_or("");
        if let Ok(at) = u64::from_str_radix(&digits.replace('_', ""), 16)
            && !found.contains(&at)
        {
            found.push(at);
        }
    }
    found
}

fn shared(line: &str, ours: &[u32], secrets: &[String]) -> Option<String> {
    let lower = line.to_ascii_lowercase();
    if let Some((_, victim)) = lower.split_once(KILLED) {
        let id = victim.split(' ').next().and_then(|id| id.parse().ok());
        let name = victim.split_once('(').map_or("", |(_, name)| name);
        return Some(format!("the kernel ran out of memory and closed {}", who(name, id, ours)));
    }
    let holds = |words: &[&str]| words.iter().any(|word| lower.contains(word));
    let names_another = lower.contains(" pid ") && !lower.contains(OURS);
    if !holds(&ABOUT) || holds(&NEVER) || names_another || secrets.iter().any(|secret| lower.contains(secret.as_str())) {
        return None;
    }
    Some(nameless(line, ours).chars().filter(|c| !c.is_control()).take(LONG).collect())
}

fn who(name: &str, id: Option<u32>, ours: &[u32]) -> &'static str {
    if name.starts_with(OURS) || name == MAIN || id.is_some_and(|id| ours.contains(&id)) {
        OURS
    } else if name == UNKNOWN {
        UNKNOWN
    } else if ours.is_empty() {
        "a program"
    } else {
        "another program"
    }
}

fn nameless(line: &str, ours: &[u32]) -> String {
    let mut line = line.split(", CPU#").next().unwrap_or(line).to_owned();
    if let Some((before, after)) = line.split_once("name=") {
        let name = after.split(", ").next().unwrap_or(after);
        let id = before.split_once("pid=").and_then(|(_, id)| id.split(',').next()?.trim().parse().ok());
        line = format!("{before}name={}{}", who(name, id, ours), &after[name.len()..]);
    }
    let lockup = line.starts_with("watchdog:");
    let (mut out, mut kept, mut from) = (String::new(), 0, 0);
    while let Some(open) = line[from..].find('[').map(|at| from + at) {
        from = open + 1;
        let Some(inside) = line[from..].split_once(']').map(|(inside, _)| inside) else { break };
        let named = inside.rsplit_once(':').filter(|_| lockup);
        let (name_at, name, id) = match named {
            Some((name, id)) => (from, name, id),
            None => {
                let name_at = kept + last_name(&line[kept..open]);
                (name_at, &line[name_at..open], inside)
            }
        };
        let Some(id) = id.parse::<u32>().ok().filter(|id| *id >= USERS) else { continue };
        if name.is_empty() || name.ends_with(' ') {
            continue;
        }
        out.push_str(&line[kept..name_at]);
        out.push_str(who(name, Some(id), ours));
        kept = name_at + name.len();
    }
    out + &line[kept..]
}

fn last_name(text: &str) -> usize {
    let start = [": ", ", ", "[", "("].iter().filter_map(|mark| text.rfind(mark).map(|at| at + mark.len())).max().unwrap_or(0);
    match text[start..].split_once(' ') {
        Some((address, _)) if address.len() > 4 && address.bytes().all(|byte| byte.is_ascii_hexdigit()) => start + address.len() + 1,
        _ => start,
    }
}

fn up() -> f64 {
    let text = std::fs::read_to_string("/proc/uptime").unwrap_or_default();
    text.split(' ').next().and_then(|seconds| seconds.parse().ok()).unwrap_or(0.0)
}

fn said_after(record: &str, up: f64) -> Option<(Option<f64>, String)> {
    let (head, said) = record.split_once(';')?;
    let at: f64 = head.split(',').nth(2)?.parse().ok()?;
    (at / 1e6 >= up - 1.0).then(|| (Some(at / 1e6), said.lines().next().unwrap_or_default().to_owned()))
}
