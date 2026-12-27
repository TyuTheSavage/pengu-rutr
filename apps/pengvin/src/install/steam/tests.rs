use super::*;

// Steam's binary KeyValues wire format, including an opaque, non-UTF-8 string.
const EXISTING: &[u8] = b"\0shortcuts\0\x000\0\x02appid\0\x01\x02\x03\x84\x01AppName\0Other app\0\x01Exe\0\"/other app\"\0\x01opaque\0\xff\xfe\0\0tags\0\x010\0Favorites\0\x08\x08\x08\x08";

fn entry(bytes: &[u8], name: &str) -> Map {
    let root = vdf::parse(bytes).unwrap();
    let Value::Map(entries) = vdf::get(&root, "shortcuts").unwrap() else {
        panic!("shortcuts map")
    };
    entries
        .iter()
        .find_map(|(_, value)| match value {
            Value::Map(entry) if vdf::get(entry, "AppName") == Some(&vdf::string(name)) => {
                Some(entry.clone())
            }
            _ => None,
        })
        .unwrap()
}

fn launcher(distrobox: Option<&super::super::Distrobox>) -> Shortcut {
    Shortcut::prepare(
        Target::Launcher,
        Path::new("/opt/PengVIn/pengvin"),
        distrobox,
        Path::new("/opt/PengVIn"),
        Path::new("/config with spaces.toml"),
        Some("My \"profile\" $HOME `test`"),
        None,
    )
    .unwrap()
}

#[test]
fn shortcuts_preserve_other_entries_and_user_fields_when_added_again() {
    let shortcut = launcher(None);
    let (bytes, appid) = shortcut
        .update(EXISTING, Path::new("/steam/config"))
        .unwrap();
    assert_eq!(appid, 0xc2b8500b); // Steam CRC32 of the quoted executable followed by the name.
    assert_eq!(entry(&bytes, "Other app"), entry(EXISTING, "Other app"));
    let added = entry(&bytes, "PengVIn Launcher");
    assert_eq!(
        vdf::get(&added, "LaunchOptions"),
        Some(&vdf::string(
            "gui --config \"/config with spaces.toml\" --profile \"My \\\"profile\\\" \\$HOME \\`test\\`\""
        ))
    );
    assert_eq!(vdf::get(&added, "appid"), Some(&vdf::int(appid)));
    let mut root = vdf::parse(&bytes).unwrap();
    let Value::Map(entries) = &mut root[0].1 else {
        unreachable!()
    };
    let Value::Map(added) = &mut entries[1].1 else {
        unreachable!()
    };
    vdf::set(added, "appid", vdf::int(0x87654321));
    vdf::set(added, "LastPlayTime", vdf::int(42));
    vdf::set(
        added,
        "tags",
        Value::Map(vec![(b"0".to_vec(), vdf::string("Favorites"))]),
    );
    let customized = vdf::encode(&root);

    let (updated, id) = shortcut
        .update(&customized, Path::new("/steam/config"))
        .unwrap();
    let (again, _) = shortcut
        .update(&updated, Path::new("/steam/config"))
        .unwrap();

    assert_eq!(id, 0x87654321);
    assert_eq!(again, updated);
    let kept = entry(&updated, "PengVIn Launcher");
    assert_eq!(vdf::get(&kept, "LastPlayTime"), Some(&vdf::int(42)));
    assert_eq!(
        vdf::get(&kept, "tags"),
        vdf::get(&entry(&customized, "PengVIn Launcher"), "tags")
    );

    let boxed = launcher(Some(&super::super::Distrobox {
        enter: "/usr/bin/distrobox".to_owned(),
        name: "pengvin".to_owned(),
    }));
    let (taken, boxed_id) = boxed.update(&updated, Path::new("/steam/config")).unwrap();
    let (taken_again, _) = boxed.update(&taken, Path::new("/steam/config")).unwrap();
    assert_eq!(boxed_id, 0x87654321);
    assert_eq!(taken_again, taken);
    let taken_root = vdf::parse(&taken).unwrap();
    let Some(Value::Map(taken_entries)) = vdf::get(&taken_root, "shortcuts") else {
        panic!("shortcuts map")
    };
    assert_eq!(taken_entries.len(), 2);
    assert_eq!(entry(&taken, "Other app"), entry(EXISTING, "Other app"));
    let migrated = entry(&taken, "PengVIn Launcher");
    assert_eq!(
        vdf::get(&migrated, "Exe"),
        Some(&vdf::string("\"/usr/bin/env\""))
    );
    assert_eq!(
        vdf::get(&migrated, "LaunchOptions"),
        Some(&vdf::string(
            "-u LD_PRELOAD \"/usr/bin/distrobox\" enter -n \"pengvin\" -- \"/opt/PengVIn/pengvin\" gui --config \"/config with spaces.toml\" --profile \"My \\\"profile\\\" \\$HOME \\`test\\`\""
        ))
    );
    assert_eq!(vdf::get(&migrated, "LastPlayTime"), Some(&vdf::int(42)));
    assert_eq!(
        vdf::get(&migrated, "tags"),
        vdf::get(&entry(&customized, "PengVIn Launcher"), "tags")
    );
}

#[test]
fn malformed_vdf_is_rejected_without_rewriting_any_account() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a");
    let b = dir.path().join("b");
    for config in [&a, &b] {
        fs::create_dir(config).unwrap();
    }
    fs::write(a.join("shortcuts.vdf"), EXISTING).unwrap();
    let shortcut = launcher(None);
    for bad in [
        b"\0shortcuts\0\x08".as_slice(),
        b"\0wrong\0\x08\x08",
        b"\0shortcuts\0\x05bad\0\x08\x08",
        b"\0shortcuts\0\x01oops\0value\0\x08\x08",
    ] {
        fs::write(b.join("shortcuts.vdf"), bad).unwrap();
        assert!(shortcut.write(&[a.clone(), b.clone()], || Ok(())).is_err());
        assert_eq!(fs::read(a.join("shortcuts.vdf")).unwrap(), EXISTING);
        assert_eq!(fs::read(b.join("shortcuts.vdf")).unwrap(), bad);
        assert!(!a.join("grid").exists());
    }
    for length in 1..EXISTING.len() {
        assert!(
            vdf::parse(&EXISTING[..length]).is_err(),
            "truncation at {length}"
        );
    }
    assert_eq!(vdf::encode(&vdf::parse(EXISTING).unwrap()), EXISTING);
}
