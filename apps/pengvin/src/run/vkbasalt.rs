use std::collections::BTreeMap;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

pub enum Filter {
    Disable,
    Keep(String),
}

pub fn filtered(env: &BTreeMap<String, String>) -> Option<Filter> {
    let var = |key: &str| {
        env.get(key)
            .map(Into::into)
            .or_else(|| std::env::var_os(key))
    };
    if var("ENABLE_VKBASALT")?.as_encoded_bytes() != b"1" || var("DISABLE_VKBASALT").is_some() {
        return None;
    }
    let user = |key, fallback| {
        var(key)
            .map(PathBuf::from)
            .unwrap_or_else(|| pengvin_core::paths::home().join(fallback))
            .join("vkBasalt/vkBasalt.conf")
    };
    let path = var("VKBASALT_CONFIG_FILE")
        .map(PathBuf::from)
        .into_iter()
        .chain([
            PathBuf::from("vkBasalt.conf"),
            user("XDG_CONFIG_HOME", ".config"),
            user("XDG_DATA_HOME", ".local/share"),
            PathBuf::from("/etc/vkBasalt.conf"),
            PathBuf::from("/etc/vkBasalt/vkBasalt.conf"),
            PathBuf::from("/usr/share/vkBasalt/vkBasalt.conf"),
        ]);
    let file = path
        .filter_map(|path| {
            std::fs::File::options()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(path)
                .ok()
        })
        .next()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut config = String::new();
    if file.take(65537).read_to_string(&mut config).ok()? > 65536 {
        return None;
    }
    let options: BTreeMap<_, _> = config.split('\n').filter_map(option).collect();
    let effects = options.get("effects")?;
    let mut kept = Vec::new();
    let mut skipped = false;
    for effect in effects.split_terminator(':') {
        if !matches!(effect, "fxaa" | "cas" | "deband" | "smaa" | "lut" | "dls")
            && let Some(path) = options.get(effect)
            && matches!(Path::new(path).try_exists(), Ok(false))
        {
            skipped = true;
        } else {
            kept.push(effect);
        }
    }
    if !skipped {
        return None;
    }
    if kept.is_empty() {
        return Some(Filter::Disable);
    }
    config.push_str(&format!("\neffects = \"{}\"\n", kept.join(":")));
    Some(Filter::Keep(config))
}

fn option(line: &str) -> Option<(String, String)> {
    let (mut key, mut value) = (String::new(), String::new());
    let mut part = &mut key;
    let mut quoted = false;
    for ch in line.chars() {
        match ch {
            '"' => quoted = !quoted,
            '#' if !quoted => break,
            '=' if !quoted => part = &mut value,
            ' ' | '\t' if !quoted => (),
            _ => part.push(ch),
        }
    }
    (!key.is_empty() && !value.is_empty()).then_some((key, value))
}
