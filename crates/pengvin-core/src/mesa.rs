pub const TAG: &str = "mesa-26.3.1";
pub const COMMIT: &str = "fec8830e9c94b1d67f3d8469467d5529fb2978cd";

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Driver {
    Radv,
    Nvk,
}

impl Driver {
    pub fn title(self) -> &'static str {
        match self {
            Self::Radv => "Patched RADV",
            Self::Nvk => "Patched NVK",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Radv => "RADV",
            Self::Nvk => "NVK",
        }
    }

    /// Its name for folders and keys, as the settings write it.
    pub fn id(self) -> &'static str {
        match self {
            Self::Radv => "radv",
            Self::Nvk => "nvk",
        }
    }

    pub fn library(self) -> &'static str {
        match self {
            Self::Radv => "libvulkan_radeon.so",
            Self::Nvk => "libvulkan_nouveau.so",
        }
    }

    /// Where the build leaves the library, from the build folder.
    pub fn target(self) -> &'static str {
        match self {
            Self::Radv => "src/amd/vulkan/libvulkan_radeon.so",
            Self::Nvk => "src/nouveau/vulkan/libvulkan_nouveau.so",
        }
    }

    pub fn install_dir(self) -> &'static str {
        match self {
            Self::Radv => "mesa-inst",
            Self::Nvk => "nvk-inst",
        }
    }

    pub fn icd(self) -> std::path::PathBuf {
        let file = match self {
            Self::Radv => "radeon_icd.x86_64.json",
            Self::Nvk => "nouveau_icd.x86_64.json",
        };
        std::path::Path::new(self.install_dir()).join("share/vulkan/icd.d").join(file)
    }

    fn flags(self) -> [&'static str; 22] {
        let (vulkan, llvm, spirv) = match self {
            Self::Radv => ("-Dvulkan-drivers=amd", "-Dllvm=disabled", "-Dspirv-tools=disabled"),
            Self::Nvk => ("-Dvulkan-drivers=nouveau", "-Dllvm=enabled", "-Dspirv-tools=enabled"),
        };
        [
            "--buildtype",
            "release",
            "-Dc_args=-march=native",
            "-Dcpp_args=-march=native",
            "-Db_ndebug=true",
            vulkan,
            "-Dgallium-drivers=",
            "-Dplatforms=x11,wayland",
            llvm,
            "-Dgles1=disabled",
            "-Dgles2=disabled",
            "-Dopengl=false",
            "-Dgbm=disabled",
            "-Dglx=disabled",
            "-Degl=disabled",
            "-Dvideo-codecs=",
            "-Dvulkan-layers=",
            "-Dtools=",
            "-Ddisplay-info=disabled",
            spirv,
            "-Dallow-fallback-for=libdrm",
            "-Dlibdrm:default_library=static",
        ]
    }

    fn own_flags(self) -> &'static [&'static str] {
        match self {
            Self::Radv => &[],
            Self::Nvk => &["-Drust_args=-Ccodegen-units=1 -Ctarget-cpu=native"],
        }
    }

    pub fn options(self) -> String {
        [&self.flags()[..], self.own_flags()].concat().join(" ")
    }

    pub fn meson(self, build_id: &str) -> impl Iterator<Item = String> {
        let id = (self == Self::Radv).then(|| format!("-Dradv-build-id={build_id}"));
        self.flags().into_iter().chain(self.own_flags().iter().copied()).map(str::to_owned).chain(id)
    }
}

/// What of Mesa only the other driver is built from. A change there leaves this one as it is.
pub fn foreign(driver: Driver) -> &'static [&'static str] {
    match driver {
        Driver::Radv => &["src/nouveau/", "include/drm-uapi/nouveau_drm.h"],
        Driver::Nvk => &["src/amd/"],
    }
}

/// The part of a Mesa patch that a driver is built from.
pub fn part_for(driver: Driver, patch: &[u8]) -> Vec<u8> {
    let foreign = |path: &str| foreign(driver).iter().any(|dir| path.starts_with(dir));
    let mut keep = true;
    let mut part = Vec::with_capacity(patch.len());
    for line in patch.split_inclusive(|&byte| byte == b'\n') {
        if let Some(paths) = line.strip_prefix(b"diff --git a/") {
            let paths = String::from_utf8_lossy(paths);
            keep = !paths.split_once(" b/").is_some_and(|(old, new)| foreign(old) && foreign(new));
        }
        if keep {
            part.extend_from_slice(line);
        }
    }
    part
}
