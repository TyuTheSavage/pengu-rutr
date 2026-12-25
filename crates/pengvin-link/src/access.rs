use anyhow::{Result, ensure};
use std::{fs, io::Write, path::PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Ask,
    Experiments,
    Blocked,
}

impl Access {
    fn path() -> PathBuf {
        pengvin_core::paths::config_home().join("iroh")
    }

    pub fn current() -> Self {
        match fs::read(Self::path()) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::Ask,
            Ok(value) if value == b"experiments\n" => Self::Experiments,
            _ => Self::Blocked,
        }
    }

    pub fn check() -> Result<()> {
        ensure!(
            Self::current() != Self::Blocked,
            "Iroh connections are blocked in Settings > Privacy."
        );
        Ok(())
    }

    pub fn experiments() -> Result<PathBuf> {
        ensure!(
            Self::current() == Self::Experiments,
            "Open Experiments to allow browsing."
        );
        Ok(Self::path())
    }

    pub fn save(self) -> Result<()> {
        if self == Self::current() {
            return Ok(());
        }
        let path = Self::path();
        if self == Self::Ask {
            return Ok(fs::remove_file(path)?);
        }
        let folder = pengvin_core::paths::config_home();
        fs::create_dir_all(&folder)?;
        let mut file = tempfile::NamedTempFile::new_in(folder)?;
        if self == Self::Blocked {
            writeln!(file, "blocked")?;
            file.persist(path)?;
        } else {
            writeln!(file, "experiments")?;
            file.persist_noclobber(path)?;
        }
        Ok(())
    }
}
