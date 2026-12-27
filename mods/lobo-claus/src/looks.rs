//! His looks: props of our own, made by `model/prop.py`, that the title gets to know beside its own. No file of the title is
//! changed or copied.

use std::path::Path;

use pengvin_mod::Host;

macro_rules! files {
    ($($name:literal),+ $(,)?) => {
        [$(($name, include_bytes!(concat!("../assets/", $name)))),+]
    };
}

/// The pieces, then the file that lists them.
const FILES: [(&str, &[u8]); 9] = files![
    "lobo_claus_body.zdr",
    "lobo_claus_head.zdr",
    "lobo_claus_tip.zdr",
    "lobo_claus_wing_l.zdr",
    "lobo_claus_wing_r.zdr",
    "lobo_claus_foot_l.zdr",
    "lobo_claus_foot_r.zdr",
    "pengu_claus.zdr",
    "lobo_claus.ztyp",
];

/// What the title keeps loose files in, and its functions that take a file in and that keep a list of props loaded: in the
/// build `Spawner::new` checks for.
const LOOSE: usize = 0x7BC_7FC0;
const LOOSE_KIND: usize = 0x631_CDD0;
const FIND: usize = 0x2A8;
const TAKE_IN: usize = 0x258_E220;
const STORE: usize = 0x55A_EC90;
const SLOT: usize = 0x4DA_24A0;
const KEEP: usize = 0x1A2_4810;
/// The kind of file that lists props.
const LISTS: u64 = 74;

/// Where the title finds a file of this PC.
fn title_path(host: Host, path: &Path) -> Option<String> {
    let mut out = vec![0u8; 1024];
    let session = &host.raw().session;
    let path = path.to_str()?;
    // SAFETY: the text and the room for the answer are lent for the call.
    let long =
        unsafe { (session.to_title_path)(session.ctx, path.into(), out.as_mut_ptr(), out.len()) };
    (1..out.len()).contains(&long).then(|| out.truncate(long))?;
    String::from_utf8(out).ok()
}

pub struct Looks {
    host: Host,
    paths: Vec<String>,
}

impl Looks {
    /// Puts the files where the title can read them.
    pub fn lay_out(host: Host) -> Result<Self, String> {
        let dir = Path::new(host.data_dir()).join("looks");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let paths = FILES.iter().map(|(name, bytes)| {
            let path = dir.join(name);
            if std::fs::read(&path).ok().as_deref() != Some(*bytes) {
                std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
            }
            title_path(host, &path)
                .ok_or_else(|| "the title cannot see the mod's folder".to_owned())
        });
        Ok(Self {
            host,
            paths: paths.collect::<Result<_, _>>()?,
        })
    }

    fn word(&self, at: usize) -> Option<usize> {
        let mut bytes = [0; 8];
        self.host
            .memory()
            .read(at, &mut bytes)
            .then(|| usize::from_le_bytes(bytes))
            .filter(|word| *word >= 0x1_0000)
    }

    fn call(&self, at: usize, cells: &[u64]) -> Result<u64, String> {
        // SAFETY: only `hand_over` calls this, with the title's functions and what they take.
        unsafe { self.host.memory().call_win64(at, cells) }.map_err(|s| format!("signal {s}"))
    }

    /// Hands the files to the title, once it is ready for them. On the script thread, and only once.
    pub fn hand_over(&self) -> Option<Result<(), String>> {
        let base = self.host.title_base();
        let loose = self.word(base + LOOSE)?;
        let kind = self.word(loose).filter(|kind| *kind == base + LOOSE_KIND)?;
        let find = self.word(kind + FIND)?;
        Some(self.hand_over_to(base, loose, find))
    }

    fn hand_over_to(&self, base: usize, loose: usize, find: usize) -> Result<(), String> {
        for path in &self.paths {
            let text = format!("{path}\0");
            let entry = self.call(find, &[loose as u64, text.as_ptr() as u64])? & 0xFFFF;
            if entry == 0xFFFF {
                return Err(format!("the title does not find {path}"));
            }
            let mut index = u32::MAX;
            self.call(TAKE_IN + base, &[&raw mut index as u64, entry])?;
            if index == u32::MAX {
                return Err(format!("the title did not take {path}"));
            }
            if path.ends_with(".ztyp") {
                self.keep(base, index)?;
            }
        }
        Ok(())
    }

    /// Has the title load the list of the props, and keep it.
    fn keep(&self, base: usize, index: u32) -> Result<(), String> {
        #[repr(C, align(16))]
        #[derive(Default)]
        struct Found([u64; 4]);
        let store = self.call(base + STORE, &[LISTS])?;
        let mut head = [0u8; 16];
        if !self.host.memory().read(store as usize, &mut head) {
            return Err("the title has no lists of props".into());
        }
        let half =
            |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        let own = index
            .checked_sub(half(8))
            .ok_or("the list of props is in another store")?;
        let slot = (half(12) & 0x3F) << 22 | own;
        let place = self.call(base + SLOT, &[store, slot.into()])? as usize + 12;
        let mut flags = [0u8];
        if !self.host.memory().read(place, &mut flags) {
            return Err("the list of props has no slot".into());
        }
        // SAFETY: the flags of our own file, which nothing has asked for yet.
        unsafe { (place as *mut u8).write(flags[0] | 1) };
        let (mut found, how) = (Found::default(), 2u16);
        self.call(
            base + KEEP,
            &[
                &raw mut found as u64,
                &raw const slot as u64,
                &raw const index as u64,
                &raw const how as u64,
            ],
        )?;
        Ok(())
    }
}
