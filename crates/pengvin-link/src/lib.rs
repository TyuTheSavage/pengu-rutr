use anyhow::{Context, Result};
pub use iroh::{self, SecretKey};
use std::{fs, io::Write, os::unix::fs::DirBuilderExt, path::Path};

use iroh::{
    Endpoint,
    address_lookup::{DnsAddressLookup, PkarrResolver},
    endpoint::presets,
};

mod access;
pub mod diagnostics;

pub use access::Access;

pub async fn anonymous() -> Result<Endpoint> {
    Access::check()?;
    Ok(Endpoint::builder(presets::N0)
        .clear_address_lookup()
        .address_lookup(PkarrResolver::n0_dns())
        .address_lookup(DnsAddressLookup::n0_dns())
        .bind()
        .await?)
}

pub fn hosts() -> impl Iterator<Item = iroh::EndpointId> {
    include_str!("../hosts")
        .lines()
        .filter_map(|s| s.split_whitespace().next())
        .map(|s| s.parse().expect("invalid experiment host"))
}
pub fn official() -> Result<iroh::EndpointId> {
    hosts().next().context("no experiments host configured")
}
pub fn key(path: &Path) -> Result<SecretKey> {
    let parent = path.parent().context("missing key directory")?;
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(parent)?;
    match fs::read_to_string(path) {
        Ok(text) => Ok(text.trim().parse()?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let key = SecretKey::generate();
            let mut file = tempfile::Builder::new()
                .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o600))
                .tempfile_in(parent)?;
            write!(
                &mut file,
                "{}",
                key.to_bytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            )?;
            file.as_file().sync_all()?;
            match file.persist_noclobber(path) {
                Ok(_) => Ok(key),
                Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                    Ok(fs::read_to_string(path)?.trim().parse()?)
                }
                Err(e) => Err(e.into()),
            }
        }
        Err(e) => Err(e.into()),
    }
}
