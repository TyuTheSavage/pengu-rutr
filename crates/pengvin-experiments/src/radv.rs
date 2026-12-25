use crate::{
    compiler,
    executor::{elf_digest, regular},
    model, sandbox, storage,
};
use anyhow::{Result, ensure};
use pengvin_core::mesa::{COMMIT, Driver};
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

pub fn recipe() -> String {
    model::digest(format!("radv-1 {COMMIT} {}", Driver::Radv.options()).as_bytes())
}

pub fn available(profile: &sandbox::Profile) -> bool {
    profile.mesa == Some(Driver::Radv)
        && profile.deps.join("mesa/.git/objects").is_dir()
        && profile.deps.join("venv/bin/python").is_file()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub upstream: String,
    pub recipe: String,
    pub patches: Vec<String>,
}

impl Plan {
    pub fn new(patches: Vec<String>) -> Self {
        Self {
            upstream: COMMIT.into(),
            recipe: recipe(),
            patches,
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
    fn current(&self) -> bool {
        self.upstream == COMMIT && self.recipe == recipe()
    }
    pub fn supported(&self, profile: &sandbox::Profile) -> bool {
        self.current() && available(profile)
    }
    pub fn cached(&self, variant: usize) -> Option<Artifact> {
        if !self.current() {
            return None;
        }
        let folder = cache().join(self.key(variant));
        let binary = folder.join("libvulkan_radeon.so");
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
        ensure!(self.supported(profile), "this RADV toolchain is unavailable");
        let patch = tree.join("patches/mesa.patch");
        let mut data = Vec::new();
        regular(&patch, model::EXPANDED_LIMIT as u64)?.read_to_end(&mut data)?;
        ensure!(
            model::digest(&data) == self.patches[variant],
            "Mesa patch does not match the plan"
        );
        let key = self.key(variant);
        let folder = cache();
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
            sandbox::radv(&root, &archive, &patch, profile, &key)?,
            &root,
            cancel,
            Duration::from_secs(2400),
            None::<fn(u64)>,
        )
        .await?;
        let built = root.join("libvulkan_radeon.so");
        let digest = checksum(&built)?;
        let stage = tempfile::tempdir_in(&folder)?;
        fs::copy(&built, stage.path().join("libvulkan_radeon.so"))?;
        fs::write(stage.path().join("checksum"), &digest)?;
        let dest = folder.join(&key);
        if dest.exists() {
            fs::remove_dir_all(&dest)?;
        }
        fs::rename(stage.path(), &dest)?;
        Ok(Artifact {
            binary: dest.join("libvulkan_radeon.so"),
            digest,
        })
    }
}

fn cache() -> PathBuf {
    storage::cache().join("radv")
}

pub fn prune(active: &Plan) {
    let protected = (0..active.patches.len())
        .map(|i| active.key(i))
        .collect::<Vec<_>>();
    let mut entries = fs::read_dir(cache())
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
    elf_digest(path, BINARY_LIMIT, "invalid RADV library")
}

pub struct Artifact {
    pub binary: PathBuf,
    pub digest: String,
}
