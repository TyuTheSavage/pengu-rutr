use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

pub const PREFIX: &str = "dev.gpu.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Host {
    Nvidia,
    Nvk,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Starts {
    Always,
    Nvidia,
    Nvk,
    NvidiaAndNvk,
    Other,
    Never,
}

impl Starts {
    pub const fn on(self, host: Host) -> bool {
        match self {
            Self::Always => true,
            Self::Nvidia => matches!(host, Host::Nvidia),
            Self::Nvk => matches!(host, Host::Nvk),
            Self::NvidiaAndNvk => matches!(host, Host::Nvidia | Host::Nvk),
            Self::Other => matches!(host, Host::Other),
            Self::Never => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applies {
    Live,
    Launch,
}

pub struct Switch {
    key: &'static str,
    help: &'static str,
    starts: Starts,
    applies: Applies,
    changed: Option<fn(bool)>,
    suspected: bool,
    fixes: bool,
    guards: bool,
    probes: bool,
    tells: bool,
    on: AtomicBool,
}

impl Switch {
    pub const fn new(key: &'static str, starts: Starts, applies: Applies, changed: Option<fn(bool)>, help: &'static str) -> Self {
        assert!(named(key), "a switch's key is dev.gpu. and lowercase letters, digits or _");
        assert!(!help.is_empty());
        Self { key, help, starts, applies, changed, suspected: false, fixes: false, guards: false, probes: false, tells: false, on: AtomicBool::new(starts.on(Host::Other)) }
    }

    pub const fn suspect(self) -> Self {
        Self { suspected: true, ..self }
    }

    pub const fn fix(self) -> Self {
        Self { fixes: true, ..self }
    }

    pub const fn guard(self) -> Self {
        Self { guards: true, ..self }
    }

    pub const fn probe(self) -> Self {
        Self { probes: true, ..self }
    }

    pub const fn tool(self) -> Self {
        Self { tells: true, ..self }
    }

    pub fn suspected(&self) -> bool {
        self.suspected
    }

    pub fn fixes(&self) -> bool {
        self.fixes
    }

    pub fn tells(&self) -> bool {
        self.tells
    }

    pub fn probes(&self) -> bool {
        self.probes
    }

    pub fn guards(&self) -> bool {
        self.guards
    }

    #[inline(always)]
    pub fn on(&self) -> bool {
        self.on.load(Relaxed)
    }

    pub fn key(&self) -> &'static str {
        self.key
    }

    pub fn name(&self) -> &'static str {
        &self.key[PREFIX.len()..]
    }

    pub fn help(&self) -> &'static str {
        self.help
    }

    pub fn starts(&self) -> Starts {
        self.starts
    }

    pub fn applies(&self) -> Applies {
        self.applies
    }

    pub fn flip(&self, on: bool) -> bool {
        if self.applies != Applies::Live {
            return false;
        }
        if self.on.swap(on, Relaxed) != on
            && let Some(changed) = self.changed
        {
            changed(on);
        }
        true
    }
}

const fn named(key: &str) -> bool {
    let (key, prefix) = (key.as_bytes(), PREFIX.as_bytes());
    if key.len() <= prefix.len() || key.len() > 64 {
        return false;
    }
    let mut at = 0;
    while at < key.len() {
        let right = if at < prefix.len() {
            key[at] == prefix[at]
        } else {
            matches!(key[at], b'a'..=b'z' | b'0'..=b'9' | b'_')
        };
        if !right {
            return false;
        }
        at += 1;
    }
    true
}

#[repr(transparent)]
pub struct Listed(pub Option<&'static Switch>);

const _: () = assert!(size_of::<Listed>() == 8);

unsafe extern "C" {
    static __start_pvswitches: usize;
    static __stop_pvswitches: usize;
}

#[used]
#[unsafe(link_section = "pvswitches")]
static FIRST: Listed = Listed(None);

pub fn all() -> Vec<&'static Switch> {
    let (start, stop) = (&raw const __start_pvswitches, &raw const __stop_pvswitches);
    let listed = unsafe { std::slice::from_raw_parts(start.cast::<Listed>(), stop.offset_from(start) as usize) };
    let mut all: Vec<_> = listed.iter().filter_map(|listed| listed.0).collect();
    all.sort_unstable_by_key(|switch| switch.key);
    all
}

pub fn find(name: &str) -> Option<&'static Switch> {
    all().into_iter().find(|switch| switch.name() == name)
}

pub fn unknown(asked: &BTreeMap<String, bool>) -> Vec<&str> {
    let all = all();
    asked.keys().map(String::as_str).filter(|name| !all.iter().any(|switch| switch.name() == *name)).collect()
}

pub fn install(host: Host, asked: &BTreeMap<String, bool>) {
    for switch in all() {
        switch.on.store(asked.get(switch.name()).copied().unwrap_or_else(|| switch.starts.on(host)), Relaxed);
    }
}

pub fn changed(host: Host, asked: &BTreeMap<String, bool>) -> Vec<(&'static str, bool)> {
    all()
        .into_iter()
        .filter(|switch| switch.applies == Applies::Launch)
        .filter_map(|switch| {
            let on = *asked.get(switch.name())?;
            (on != switch.starts.on(host)).then_some((switch.name(), on))
        })
        .collect()
}

#[macro_export]
macro_rules! switch {
    ($(#[$meta:meta])* $vis:vis $name:ident = $key:literal, $starts:ident, $applies:ident $(=> $changed:expr)?, $help:literal $(, $mark:ident)*) => {
        $(#[$meta])*
        $vis static $name: $crate::switch::Switch = $crate::switch::Switch::new(
            $key,
            $crate::switch::Starts::$starts,
            $crate::switch::Applies::$applies,
            $crate::switch!(@changed $($changed)?),
            $help,
        )$(.$mark())*;
        $(#[$meta])*
        const _: () = {
            #[used]
            #[unsafe(link_section = "pvswitches")]
            static LISTED: $crate::switch::Listed = $crate::switch::Listed(::std::option::Option::Some(&$name));
        };
    };
    (@changed) => { ::std::option::Option::None };
    (@changed $changed:expr) => { ::std::option::Option::Some($changed) };
}
