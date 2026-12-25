//! Native build prerequisites and recognition of Spotify Radio's earlier generated package.
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

// Before the shared package system, the installer used this exact generated manifest to
// identify its packages. Keep that ownership rule for upgrades; edited manifests stay private.
const LEGACY_MANIFEST: &str = "name = 'Spotify Radio'\nauthor = 'Dot'\nlibrary = 'spotify-radio.so'\nenabled = false\n";

pub(super) fn legacy_package(folder: &Path) -> bool {
    fs::symlink_metadata(folder).is_ok_and(|meta| meta.is_dir())
        && fs::read_to_string(folder.join("mod.toml")).is_ok_and(|text| text == LEGACY_MANIFEST)
}

/// Diagnose native dependencies before cargo's generic build-script error hides their names.
/// This runs off the UI thread and is repeated when building, so Refresh can recover after install.
pub(super) fn build_problem() -> Option<String> {
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
    let cxx = cxx.split_whitespace().next().unwrap_or("c++");
    let distro = fs::read_to_string("/etc/os-release").unwrap_or_default();
    let immutable = crate::setup::tool::is_immutable_host(
        &distro,
        Path::new("/run/ostree-booted").exists(),
        crate::setup::tool::in_container(),
    );
    dependency_problem(&distro, immutable, |name| {
        let mut cmd = if name == "C++20 compiler" {
            Command::new(cxx)
        } else {
            Command::new("pkg-config")
        };
        if name == "C++20 compiler" || name == "pkg-config" {
            cmd.arg("--version");
        } else {
            cmd.args(["--exists", name]);
        }
        cmd.stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    })
}

fn dependency_problem(distro: &str, immutable: bool, available: impl Fn(&str) -> bool) -> Option<String> {
    let missing: Vec<_> = [
        "C++20 compiler",
        "pkg-config",
        "dbus-1",
        "libpipewire-0.3",
        "libcurl",
        "libcrypto",
    ]
    .into_iter()
    .filter(|name| !available(name))
    .collect();
    if missing.is_empty() {
        return None;
    }
    if immutable {
        return Some(format!(
            "Spotify Radio needs {}. {}",
            missing.join(", "),
            crate::setup::tool::IMMUTABLE_DISTROBOX_NOTE,
        ));
    }
    let hint = dependency_packages(distro);
    Some(format!(
        "Spotify Radio needs {}. {hint}. Install these packages, then refresh the mod list.",
        missing.join(", ")
    ))
}

fn dependency_packages(distro: &str) -> &'static str {
    const FEDORA: &str =
        "Fedora: gcc-c++ pkgconf-pkg-config dbus-devel pipewire-devel libcurl-devel openssl-devel";
    const DEBIAN: &str = "Debian/Ubuntu: g++ pkg-config libdbus-1-dev libpipewire-0.3-dev libcurl4-openssl-dev libssl-dev";
    const ARCH: &str = "Arch: gcc pkgconf dbus libpipewire curl openssl";
    for key in ["ID", "ID_LIKE"] {
        for line in distro.lines() {
            if let Some((name, value)) = line.split_once('=')
                && name == key
            {
                for id in value.trim_matches(['\"', '\'']).split_whitespace() {
                    match id {
                        "fedora" | "rhel" | "centos" => return FEDORA,
                        "debian" | "ubuntu" => return DEBIAN,
                        "arch" => return ARCH,
                        _ => {}
                    }
                }
            }
        }
    }
    "a C++20 compiler, pkg-config and D-Bus, PipeWire, libcurl and OpenSSL development packages (Fedora: gcc-c++ pkgconf-pkg-config dbus-devel pipewire-devel libcurl-devel openssl-devel; Debian/Ubuntu: g++ pkg-config libdbus-1-dev libpipewire-0.3-dev libcurl4-openssl-dev libssl-dev; Arch: gcc pkgconf dbus libpipewire curl openssl)"
}
