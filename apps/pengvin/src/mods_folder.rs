//! The mods folder `title.mods` names, as a start sees it: whether it loads anything, and its
//! one-time migration from before the native loader.
use std::io::ErrorKind;
use std::path::Path;

use pengvin_runtime::mods::{discover_packages, migrate_legacy_state};
use rustix::fs::{CWD, RenameFlags, renameat_with};
use rustix::io::Errno;

/// Returns whether any mod is enabled and ready to load from `mods`.
pub fn has_enabled_mods(mods: Option<&Path>) -> bool {
    mods.is_some_and(|root| !discover_packages(root).load_order.is_empty())
}

const MAX_MIGRATE_FILE_BYTES: u64 = 16 * 1024 * 1024;
const VW_MIGRATED_MARKER: &str = ".migrated";

/// One-time migration from pre-native-loader `main`:
/// 0. Moves each mod's data from `<mods>/.data/<id>/` into `<mods>/.pengvin/data/<id>/`, leaving
///    behind what the new folder already has.
/// 1. Copies user-written Villain Wear files (saved looks, settings, eye colours, `vicky-swap.ini`,
///    material overrides, character exports) once from a custom `title.villain_wear_dir` and/or
///    `<saves>/villain-wear/` into `<mods>/.pengvin/data/villain-wear/` without overwriting
///    anything already present, recording `.migrated` so later deletions stay deleted.
/// 2. When `<mods>/.pengvin/state.toml` does not exist yet and legacy signals are present,
///    seeds it once with every library/package `main` would have loaded switched on plus
///    `villain-wear` / `cheat-menu` from the retired settings.
/// 3. With more than one Kerosene switched on, keeps one and switches the others off: the
///    community package over the `Kerosene.so` PengVIn used to build, which nothing updates now.
pub fn migrate_legacy_setup(
    mods_root: &Path,
    default_mods: &Path,
    saves_dir: &Path,
    game_configured: bool,
    prefs: &crate::settings::LegacyModPrefs,
) {
    let can_seed_root = mods_root.is_dir() || mods_root == default_mods;
    if !can_seed_root {
        return;
    }

    move_old_data(mods_root);

    let legacy_saves_vw = saves_dir.join("villain-wear");
    let has_legacy_saves = game_configured && legacy_saves_vw.is_dir();
    let custom_vw = prefs.villain_wear_dir.as_deref().filter(|p| p.is_dir());

    // 1. Copy missing Villain Wear user-written files once into `.pengvin/data/villain-wear/`.
    let target_vw = mods_root.join(".pengvin/data/villain-wear");
    let vw_marker = target_vw.join(VW_MIGRATED_MARKER);
    if (custom_vw.is_some() || has_legacy_saves) && vw_marker.symlink_metadata().is_err() {
        // Both run, so one that fails still lets the other copy what it can; the marker waits
        // until nothing failed, so the next start tries again.
        let custom_copied = custom_vw.is_none_or(|custom| copy_missing_villain_wear_user_files(custom, &target_vw));
        let saves_copied = !has_legacy_saves || copy_missing_villain_wear_user_files(&legacy_saves_vw, &target_vw);
        if custom_copied && saves_copied && std::fs::create_dir_all(&target_vw).is_ok() {
            let _ = std::fs::write(&vw_marker, b"");
        }
    }

    #[cfg(feature = "launcher")]
    crate::mod_builds::retire_christmas_default(mods_root);
    seed_state(mods_root, has_legacy_saves, game_configured, prefs);

    #[cfg(feature = "launcher")]
    if mods_root.is_dir() {
        match crate::gui::keep_one_kerosene(mods_root) {
            Ok(off) => {
                for path in off {
                    tracing::info!(path = %path.display(), "mods: switched off a second Kerosene");
                }
            }
            Err(why) => tracing::warn!(root = %mods_root.display(), "mods: failed switching off a second Kerosene: {why:#}"),
        }
    }
}

fn seed_state(
    mods_root: &Path,
    has_legacy_saves: bool,
    game_configured: bool,
    prefs: &crate::settings::LegacyModPrefs,
) {
    // 2. Seed `.pengvin/state.toml` once if upgrading from main.
    let vw_on = match prefs.villain_wear {
        Some(explicit) => explicit,
        None => has_legacy_saves || (game_configured && prefs.config_found),
    };
    let cm_on = prefs.cheat_menu.unwrap_or(false);
    let seed = [("villain-wear", vw_on), ("cheat-menu", cm_on)];
    if let Err(why) = migrate_legacy_state(mods_root, &seed, prefs.has_any() || has_legacy_saves) {
        tracing::warn!(root = %mods_root.display(), %why, "mods: failed migrating legacy state.toml");
    }
}

fn is_folder(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|meta| meta.is_dir())
}

fn move_old_data(mods_root: &Path) {
    let old = mods_root.join(".data");
    if !is_folder(&old) {
        return;
    }
    let new = mods_root.join(".pengvin/data");
    if std::fs::create_dir_all(&new).is_err() || !is_folder(&mods_root.join(".pengvin")) || !is_folder(&new) {
        return;
    }
    for entry in std::fs::read_dir(&old).into_iter().flatten().flatten() {
        let name = entry.file_name();
        if !name.as_encoded_bytes().starts_with(b".") && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            move_missing(&entry.path(), &new.join(name));
        }
    }
    let _ = std::fs::remove_dir(&old);
}

fn move_missing(from: &Path, to: &Path) {
    let moved = match renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE) {
        Err(Errno::INVAL) if to.symlink_metadata().is_err_and(|e| e.kind() == ErrorKind::NotFound) => {
            std::fs::rename(from, to).is_ok()
        }
        result => result.is_ok(),
    };
    if moved || !is_folder(from) || !is_folder(to) {
        return;
    }
    for entry in std::fs::read_dir(from).into_iter().flatten().flatten() {
        move_missing(&entry.path(), &to.join(entry.file_name()));
    }
    let _ = std::fs::remove_dir(from);
}

fn is_migratable_vw_file(name: &str) -> bool {
    if name.starts_with('.')
        || name.eq_ignore_ascii_case("villain-wear-styles.tsv")
        || name.eq_ignore_ascii_case("villain-wear-probe-journal.txt")
    {
        return false;
    }
    Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("txt")
                || ext.eq_ignore_ascii_case("ini")
                || ext.eq_ignore_ascii_case("tsv")
        })
}

/// Copies `src` to `dst` unless `dst` is there or `src` is not a regular file small enough to
/// migrate. False when a copy it should make fails.
fn copy_missing_regular_file(src: &Path, dst: &Path) -> bool {
    if dst.symlink_metadata().is_ok() {
        return true;
    }
    let Ok(meta) = src.symlink_metadata() else {
        return false;
    };
    if !meta.is_file() || meta.len() > MAX_MIGRATE_FILE_BYTES {
        return true;
    }
    dst.parent().is_none_or(|parent| std::fs::create_dir_all(parent).is_ok()) && std::fs::copy(src, dst).is_ok()
}

/// Copies the Villain Wear files a player wrote from `src_dir` into `dst_dir`, as far as it can.
/// False when one of them could not be read or copied.
fn copy_missing_villain_wear_user_files(src_dir: &Path, dst_dir: &Path) -> bool {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(src_dir), std::fs::canonicalize(dst_dir))
        && a == b
    {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(src_dir) else {
        return false;
    };
    let mut copied = true;
    for entry in entries {
        let Ok(entry) = entry else {
            copied = false;
            continue;
        };
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let path = entry.path();
        let Ok(meta) = path.symlink_metadata() else {
            copied = false;
            continue;
        };
        if meta.is_file() && is_migratable_vw_file(name_str) {
            copied &= copy_missing_regular_file(&path, &dst_dir.join(name_str));
        } else if meta.is_dir() && name_str == "villain-wear-characters" {
            let Ok(chars) = std::fs::read_dir(&path) else {
                copied = false;
                continue;
            };
            let dst_chars = dst_dir.join(name_str);
            for child in chars {
                let Ok(child) = child else {
                    copied = false;
                    continue;
                };
                let child_name = child.file_name();
                let Some(child_str) = child_name.to_str() else {
                    continue;
                };
                if is_migratable_vw_file(child_str) {
                    copied &= copy_missing_regular_file(&child.path(), &dst_chars.join(child_str));
                }
            }
        }
    }
    copied
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn migrate_legacy_setup_preserves_enabled_mods_and_copies_villain_wear_user_files() {
        let tmp = tempfile::tempdir().unwrap();
        let mods = tmp.path().join("mods");
        let saves = tmp.path().join("saves");
        let legacy_vw = saves.join("villain-wear");
        let custom_vw = tmp.path().join("custom-vw");
        fs::create_dir_all(&mods).unwrap();
        fs::create_dir_all(legacy_vw.join("villain-wear-characters")).unwrap();
        fs::create_dir_all(legacy_vw.join("villain-wear-meshpatch")).unwrap();
        fs::create_dir_all(&custom_vw).unwrap();

        // Pre-existing mods on main
        fs::write(mods.join("Kerosene.so"), b"elf").unwrap();
        fs::write(mods.join("villain_fps.so"), b"elf").unwrap();
        fs::write(mods.join("Off.so.disabled"), b"elf").unwrap();
        fs::create_dir_all(mods.join("NSFWear")).unwrap();
        fs::write(mods.join("NSFWear/libnsfwear.so"), b"elf").unwrap();

        // Legacy user-written files in default saves/villain-wear and custom villain_wear_dir
        fs::write(legacy_vw.join("villain-wear-looks-lucia.txt"), "from-saves").unwrap();
        fs::write(legacy_vw.join("villain-wear-eye-colours.txt"), "eyes-saves").unwrap();
        fs::write(legacy_vw.join("villain-wear-mat-colours.txt"), "mats-saves").unwrap();
        fs::write(legacy_vw.join("villain-wear-characters/hero.txt"), "char").unwrap();
        fs::write(legacy_vw.join("villain-wear-styles.tsv"), "big-pack").unwrap();
        fs::write(legacy_vw.join("villain-wear-meshpatch/index.tsv"), "mesh").unwrap();
        fs::write(legacy_vw.join("villain-wear.log"), "log").unwrap();
        // Custom dir overrides overlapping files (copied first) and adds vicky-swap.ini
        fs::write(custom_vw.join("villain-wear-looks-lucia.txt"), "from-custom").unwrap();
        fs::write(custom_vw.join("vicky-swap.ini"), "slot=1").unwrap();

        // Pre-existing file in new data dir must never be overwritten
        let new_vw = mods.join(".pengvin/data/villain-wear");
        fs::create_dir_all(&new_vw).unwrap();
        fs::write(new_vw.join("villain-wear-mat-colours.txt"), "already-migrated").unwrap();

        let prefs = crate::settings::LegacyModPrefs {
            villain_wear: Some(true),
            cheat_menu: Some(true),
            villain_wear_dir: Some(custom_vw.clone()),
            config_found: true,
        };
        migrate_legacy_setup(&mods, &mods, &saves, true, &prefs);

        // User-written files copied with custom > saves priority, never clobbering existing files.
        assert_eq!(
            fs::read_to_string(new_vw.join("villain-wear-looks-lucia.txt")).unwrap(),
            "from-custom"
        );
        assert_eq!(
            fs::read_to_string(new_vw.join("vicky-swap.ini")).unwrap(),
            "slot=1"
        );
        assert_eq!(
            fs::read_to_string(new_vw.join("villain-wear-eye-colours.txt")).unwrap(),
            "eyes-saves"
        );
        assert_eq!(
            fs::read_to_string(new_vw.join("villain-wear-mat-colours.txt")).unwrap(),
            "already-migrated"
        );
        assert_eq!(
            fs::read_to_string(new_vw.join("villain-wear-characters/hero.txt")).unwrap(),
            "char"
        );
        // Asset pack and logs are NOT duplicated into .pengvin/data/villain-wear.
        assert!(!new_vw.join("villain-wear-styles.tsv").exists());
        assert!(!new_vw.join("villain-wear-meshpatch").exists());
        assert!(!new_vw.join("villain-wear.log").exists());

        // state.toml seeded with all active mods + the retired settings' switches
        let state = fs::read_to_string(mods.join(".pengvin/state.toml")).unwrap();
        assert!(state.contains("Kerosene = true"), "{state}");
        assert!(state.contains("villain_fps = true"), "{state}");
        assert!(state.contains("NSFWear = true"), "{state}");
        assert!(state.contains("villain-wear = true"), "{state}");
        assert!(state.contains("cheat-menu = true"), "{state}");
        assert!(!state.contains("Off = true"), "{state}");
        assert!(new_vw.join(VW_MIGRATED_MARKER).is_file());

        // Clearing/deleting migrated files must persist across subsequent runs.
        fs::remove_file(new_vw.join("vicky-swap.ini")).unwrap();
        fs::remove_file(new_vw.join("villain-wear-characters/hero.txt")).unwrap();
        migrate_legacy_setup(&mods, &mods, &saves, true, &prefs);
        assert!(!new_vw.join("vicky-swap.ini").exists());
        assert!(!new_vw.join("villain-wear-characters/hero.txt").exists());
    }
}
