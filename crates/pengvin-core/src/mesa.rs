pub const TAG: &str = "mesa-26.3.1";
pub const COMMIT: &str = "fec8830e9c94b1d67f3d8469467d5529fb2978cd";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

    pub fn options(self) -> String {
        self.flags().join(" ")
    }

    pub fn meson(self, build_id: &str) -> impl Iterator<Item = String> {
        let id = (self == Self::Radv).then(|| format!("-Dradv-build-id={build_id}"));
        self.flags().into_iter().map(str::to_owned).chain(id)
    }
}
