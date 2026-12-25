use crate::{model, storage};
use anyhow::{Context, Result, ensure};
use std::{fs, io::Write, path::Path};

pub const PROTOCOL: u16 = 2;
pub const ID: &str = "38720bf1d882b115bc4b7c511fb15327c0b893bde5abe998feb5da7d602cde7d";
pub const BYTES: usize = 288598;
const MANIFEST: usize = 62;
const HEADER: usize = 296;
const CONFIRMED: &str = "profile-confirmed-v1";

pub fn profile_confirmed() -> bool {
    storage::root().join(CONFIRMED).is_file()
}

pub fn confirm_profile() -> Result<()> {
    let root = storage::root();
    storage::folder(&root)?;
    if let Err(error) = fs::File::create_new(root.join(CONFIRMED))
        && !profile_confirmed()
    {
        return Err(error).context("Could not save the confirmation");
    }
    Ok(())
}

pub struct Save(Vec<u8>);

impl Save {
    fn read(path: &Path) -> Result<Self> {
        let meta = path.symlink_metadata()?;
        ensure!(
            meta.is_file() && meta.len() == BYTES as u64,
            "invalid benchmark save"
        );
        Self::verified(fs::read(path)?)
    }

    fn verified(bytes: Vec<u8>) -> Result<Self> {
        ensure!(
            bytes.len() == BYTES && model::digest(&bytes) == ID,
            "invalid benchmark save"
        );
        Ok(Self(bytes))
    }

    fn store(&self, folder: &Path) -> Result<()> {
        storage::folder(folder)?;
        let mut file = tempfile::NamedTempFile::new_in(folder)?;
        file.write_all(&self.0)?;
        file.persist(folder.join(ID))?;
        Ok(())
    }

    fn installed() -> Result<Self> {
        Self::read(&storage::root().join("benchmark-save"))
    }

    pub fn stage(blobs: &Path) -> Result<()> {
        if Self::read(&blobs.join(ID)).is_ok() {
            return Ok(());
        }
        Self::installed()
            .context("The benchmark save is missing or damaged.")?
            .store(blobs)
    }

    pub fn local() -> Option<Self> {
        Self::cached().or_else(|| Self::installed().ok())
    }

    pub fn cached() -> Option<Self> {
        Self::read(&storage::cache().join("saves").join(ID)).ok()
    }

    pub fn cache(bytes: Vec<u8>) -> Result<Self> {
        let save = Self::verified(bytes)?;
        save.store(&storage::cache().join("saves"))?;
        Ok(save)
    }

    pub fn blobs(&self) -> (&[u8], &[u8]) {
        let (header, data) = self.0[MANIFEST..].split_at(HEADER);
        (data, header)
    }
}
