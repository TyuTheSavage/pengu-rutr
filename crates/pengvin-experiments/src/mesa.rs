use crate::{
    compiler,
    executor::{elf_digest, regular},
    model, sandbox, storage,
};
use anyhow::{Result, ensure};
use pengvin_core::mesa::{COMMIT, Driver, part_for};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    process::Stdio,
    time::{Duration, SystemTime},
};
use tokio::{process::Command, sync::watch};

const BINARY_LIMIT: u64 = 128 << 20;

pub fn recipe(driver: Driver) -> String {
    let name = match driver {
        Driver::Radv => "radv-1".to_owned(),
        // Parts of NVK are written in Rust, so a build from another toolchain is another driver.
        Driver::Nvk => format!("nvk-1 rust-{}", sandbox::channel().unwrap_or_default()),
    };
    model::digest(format!("{name} {COMMIT} {}", driver.options()).as_bytes())
}

/// The driver this PC can build and run.
pub fn available(profile: &sandbox::Profile) -> Option<Driver> {
    let ready = profile.builds_mesa
        && profile.deps.join("mesa/.git/objects").is_dir()
        && profile.deps.join("venv/bin/python").is_file();
    profile.mesa.filter(|_| ready)
}

/// What of a setup's patch the driver is built from. RADV keeps taking all of it: launchers before protocol
/// `NVK_BUILDS` check the whole patch, and the builds they have are named after it.
fn own(driver: Driver, patch: Vec<u8>) -> Vec<u8> {
    match driver {
        Driver::Radv => patch,
        Driver::Nvk => part_for(driver, &patch),
    }
}

fn radv() -> Driver {
    Driver::Radv
}

fn is_radv(driver: &Driver) -> bool {
    *driver == radv()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    #[serde(default = "radv", skip_serializing_if = "is_radv")]
    pub driver: Driver,
    pub upstream: String,
    pub recipe: String,
    pub patches: Vec<String>,
}

impl Plan {
    pub fn new(driver: Driver, patches: Vec<Vec<u8>>) -> Self {
        Self {
            driver,
            upstream: COMMIT.into(),
            recipe: recipe(driver),
            patches: patches.into_iter().map(|patch| model::digest(&own(driver, patch))).collect(),
        }
    }
    /// The first protocol whose launchers can read this plan.
    pub fn protocol(&self) -> u16 {
        match self.driver {
            Driver::Radv => 1,
            Driver::Nvk => model::NVK_BUILDS,
        }
    }
    pub fn valid(&self, variants: usize) -> bool {
        model::hex(&self.upstream, 40)
            && model::hex(&self.recipe, 64)
            && self.patches.len() == variants
            && self.patches.iter().all(|v| model::hex(v, 64))
    }
    pub fn key(&self, variant: usize) -> String {
        model::digest(format!("{}:{}", self.recipe, self.patches[variant]).as_bytes())
    }
    /// Names this PC's own build. The plan is the same on every PC, but a driver built before an update of the compiler
    /// or LLVM is another one, and may no longer load.
    pub fn build_key(&self, variant: usize) -> String {
        let tools = ["cc", "c++", "llvm-config"].map(|tool| {
            let path = sandbox::on_path(tool)?.canonicalize().ok()?;
            let changed = path.metadata().ok()?.modified().ok()?;
            Some((path, changed))
        });
        model::digest(format!("{} {tools:?}", self.key(variant)).as_bytes())
    }
    fn current(&self) -> bool {
        self.upstream == COMMIT && self.recipe == recipe(self.driver)
    }
    pub fn supported(&self, profile: &sandbox::Profile) -> bool {
        self.current() && available(profile) == Some(self.driver)
    }
    pub fn cached(&self, variant: usize) -> Option<Artifact> {
        if !self.current() {
            return None;
        }
        let folder = cache(self.driver).join(self.build_key(variant));
        let binary = folder.join(self.driver.library());
        let digest = checksum(&binary).ok()?;
        if fs::read_to_string(folder.join("checksum")).ok()? != digest {
            return None;
        }
        let _ = File::open(&folder).and_then(|f| f.set_modified(SystemTime::now()));
        Some(Artifact { binary, digest })
    }
    pub async fn build(
        &self,
        variant: usize,
        profile: &sandbox::Profile,
        tree: &Path,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<Artifact> {
        ensure!(self.supported(profile), "this {} toolchain is unavailable", self.driver.name());
        let patch = tree.join("patches/mesa.patch");
        let mut data = Vec::new();
        regular(&patch, model::EXPANDED_LIMIT as u64)?.read_to_end(&mut data)?;
        let data = own(self.driver, data);
        ensure!(
            model::digest(&data) == self.patches[variant],
            "Mesa patch does not match the plan"
        );
        let key = self.build_key(variant);
        let folder = cache(self.driver);
        storage::folder(&folder)?;
        let draft = tempfile::tempdir_in(&folder)?;
        let patch = draft.path().join("mesa.patch");
        fs::write(&patch, data)?;
        let archive = draft.path().join("mesa.tar");
        let mut archive_cmd = Command::new("git");
        archive_cmd
            .args(["--no-lazy-fetch", "-C"])
            .arg(profile.deps.join("mesa"))
            .args(["archive", "--format=tar", COMMIT])
            .stdin(Stdio::null())
            .stdout(File::create(&archive)?)
            .kill_on_drop(true);
        compiler::run(
            archive_cmd,
            draft.path(),
            cancel,
            Duration::from_secs(120),
            None::<fn(u64)>,
        )
        .await?;
        let root = draft.path().join("work");
        storage::folder(&root)?;
        compiler::run(
            sandbox::mesa(self.driver, &root, &archive, &patch, profile, &key)?,
            &root,
            cancel,
            Duration::from_secs(2400),
            None::<fn(u64)>,
        )
        .await?;
        let built = root.join(self.driver.library());
        let digest = checksum(&built)?;
        let stage = tempfile::tempdir_in(&folder)?;
        fs::copy(&built, stage.path().join(self.driver.library()))?;
        fs::write(stage.path().join("checksum"), &digest)?;
        let dest = folder.join(&key);
        if dest.exists() {
            fs::remove_dir_all(&dest)?;
        }
        fs::rename(stage.path(), &dest)?;
        Ok(Artifact {
            binary: dest.join(self.driver.library()),
            digest,
        })
    }
}

fn cache(driver: Driver) -> PathBuf {
    storage::cache().join(driver.id())
}

pub fn prune(active: &Plan) {
    let protected = (0..active.patches.len())
        .map(|i| active.build_key(i))
        .collect::<Vec<_>>();
    let mut entries = fs::read_dir(cache(active.driver))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            if !model::hex(&name, 64) || protected.contains(&name) {
                return None;
            }
            Some((e.metadata().ok()?.modified().ok()?, e.path()))
        })
        .collect::<Vec<_>>();
    entries.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
    for (_, path) in entries
        .into_iter()
        .skip(12usize.saturating_sub(protected.len()))
    {
        let _ = fs::remove_dir_all(path);
    }
}

fn checksum(path: &Path) -> Result<String> {
    elf_digest(path, BINARY_LIMIT, "invalid driver library")
}

pub struct Artifact {
    pub binary: PathBuf,
    pub digest: String,
}
