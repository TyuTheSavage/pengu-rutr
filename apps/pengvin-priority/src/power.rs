use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const FIRMWARE: &str = "/sys/kernel/debug/asus-nb-wmi";
const USUAL: &str = "/sys/class/firmware-attributes/asus-armoury/attributes";
const SUPPLIES: &str = "/sys/class/power_supply";
const REPEAT: Duration = Duration::from_secs(15);
const RAISED: &str = "raised";

struct Limit {
    method: u32,
    name: &'static str,
    usual: u32,
    docked: u32,
}

struct Handheld {
    board: &'static str,
    raising: [Limit; 3],
}

const HANDHELDS: [Handheld; 1] = [Handheld {
    board: "RC73XA",
    raising: [
        Limit { method: 0x0012_00C1, name: "ppt_pl3_fppt", usual: 55, docked: 55 },
        Limit { method: 0x0012_00A0, name: "ppt_pl2_sppt", usual: 45, docked: 45 },
        Limit { method: 0x0012_00A3, name: "ppt_pl1_spl", usual: 35, docked: 45 },
    ],
}];

fn this() -> Option<&'static Handheld> {
    let board = fs::read_to_string("/sys/class/dmi/id/board_name").ok()?;
    HANDHELDS.iter().find(|handheld| handheld.board == board.trim())
}

fn plugged_in() -> bool {
    fs::read_dir(SUPPLIES).into_iter().flatten().flatten().any(|supply| {
        let says = |name: &str| fs::read_to_string(supply.path().join(name)).unwrap_or_default();
        says("type").trim() != "Battery" && says("online").trim() == "1"
    })
}

struct Firmware {
    method: File,
    value: File,
    call: File,
}

impl Firmware {
    fn open() -> Result<Self, String> {
        let open = |name: &str, writes: bool| {
            let path = Path::new(FIRMWARE).join(name);
            File::options().read(!writes).write(writes).open(&path).map_err(|error| format!("{}: {error}", path.display()))
        };
        Ok(Self { method: open("dev_id", true)?, value: open("ctrl_param", true)?, call: open("devs", false)? })
    }

    fn set(&self, limit: &Limit, watts: u32) -> Result<(), String> {
        let mut said = [0; 128];
        let got = self
            .method
            .write_all_at(format!("{:#x}\n", limit.method).as_bytes(), 0)
            .and_then(|()| self.value.write_all_at(format!("{watts}\n").as_bytes(), 0))
            .and_then(|()| self.call.read_at(&mut said, 0))
            .map_err(|error| format!("{} at {watts} W: {error}", limit.name))?;
        let said = String::from_utf8_lossy(&said[..got]);
        if said.trim().ends_with("= 0x1") { Ok(()) } else { Err(format!("the firmware refused {} at {watts} W: {}", limit.name, said.trim())) }
    }

    fn raise(&self, handheld: &Handheld) -> Result<(), String> {
        handheld.raising.iter().try_for_each(|limit| self.set(limit, limit.docked))
    }

    fn lower(&self, handheld: &Handheld) -> Result<(), String> {
        handheld.raising.iter().rev().try_for_each(|limit| {
            let asked = fs::read_to_string(Path::new(USUAL).join(limit.name).join("current_value"));
            let asked = asked.ok().and_then(|text| text.trim().parse().ok()).filter(|watts| (5..=limit.usual).contains(watts));
            self.set(limit, asked.unwrap_or(limit.usual))
        })
    }
}

fn mark() -> Option<PathBuf> {
    std::env::var_os("RUNTIME_DIRECTORY").map(|folder| Path::new(&folder).join(RAISED))
}

pub struct Docked {
    handheld: &'static Handheld,
    firmware: Result<(Firmware, File), String>,
    asked: bool,
    raised: Option<Instant>,
}

impl Docked {
    pub fn here() -> Option<Self> {
        let handheld = this()?;
        let firmware = Firmware::open().and_then(|firmware| {
            let mark = mark().ok_or("its service has no folder")?;
            Ok((firmware, File::create(&mark).map_err(|error| format!("{}: {error}", mark.display()))?))
        });
        Some(Self { handheld, firmware, asked: false, raised: None })
    }

    pub fn ask(&mut self) {
        self.asked = true;
    }

    pub fn follow(&mut self) -> Option<Result<u32, String>> {
        if !self.asked {
            return None;
        }
        let (firmware, mark) = match &self.firmware {
            Ok(firmware) => firmware,
            Err(why) => {
                self.asked = false;
                return Some(Err(why.clone()));
            }
        };
        let plugged_in = plugged_in();
        let done = match self.raised {
            Some(at) if plugged_in && at.elapsed() < REPEAT => return None,
            None if !plugged_in => return None,
            Some(_) if !plugged_in => firmware.lower(self.handheld),
            _ => mark.write_all_at(b"1", 0).map_err(|error| error.to_string()).and_then(|()| firmware.raise(self.handheld)),
        };
        let news = self.raised.is_some() != plugged_in;
        self.raised = plugged_in.then(Instant::now);
        match done {
            Err(why) => {
                self.asked = false;
                Some(Err(why))
            }
            Ok(()) if news => Some(Ok(if plugged_in { self.handheld.raising[2].docked } else { 0 })),
            Ok(()) => None,
        }
    }
}

pub fn settle() -> Result<(), String> {
    let raised = mark().is_some_and(|mark| fs::metadata(mark).is_ok_and(|mark| mark.len() > 0));
    match this().filter(|_| raised) {
        Some(handheld) => Firmware::open()?.lower(handheld),
        None => Ok(()),
    }
}
