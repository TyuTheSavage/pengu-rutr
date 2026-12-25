use std::path::PathBuf;

use anyhow::{Result, anyhow};
use clap::{Args, Subcommand};
use pengvin_link::iroh::EndpointId;

use super::{Consent, Delivery, Draft, fields, snapshot};

#[cfg(feature = "diagnostics")]
static LOCAL: std::sync::OnceLock<(EndpointId, u16)> = std::sync::OnceLock::new();

pub(super) fn development() -> Option<(EndpointId, u16)> {
    #[cfg(feature = "diagnostics")]
    {
        LOCAL.get().copied()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        None
    }
}

#[derive(Args)]
pub struct Cli {
    #[cfg(feature = "diagnostics")]
    #[arg(long, value_name = "ID@PORT", help = "Use a separate loopback outbox.")]
    local: Option<String>,
    #[command(subcommand)]
    command: Option<Action>,
}

#[derive(Subcommand)]
enum Action {
    Fields,
    #[command(about = "Replace the enabled categories. Omit all flags to turn diagnostics off.")]
    Consent {
        #[arg(long)]
        performance: bool,
        #[arg(long)]
        stability: bool,
        #[arg(long, help = "Name the enabled mods in stability reports.")]
        mods: bool,
        #[arg(
            long,
            help = "Save detailed crash dumps locally. They can contain personal data."
        )]
        dumps: bool,
    },
    Inspect {
        id: String,
    },
    Export {
        id: String,
        file: PathBuf,
    },
    #[command(about = "Remove a report and request deletion of any uploaded copy.")]
    Erase {
        #[arg(required_unless_present = "all", conflicts_with = "all")]
        id: Option<String>,
        #[arg(long)]
        all: bool,
    },
    #[command(about = "Queue this description and only the files you name for delivery.")]
    Report {
        #[arg(long, value_parser = ["graphics", "performance", "controls", "mission", "audio", "mods", "installation", "crash", "other"])]
        category: String,
        #[arg(long)]
        actual: String,
        #[arg(long, default_value = "")]
        expected: String,
        #[arg(long, value_name = "REVIEWED_FILE")]
        attach: Vec<PathBuf>,
    },
    Reply {
        id: String,
        text: String,
    },
    Sync,
    Refresh,
    Retry {
        id: String,
    },
    #[command(hide = true)]
    Deliver,
}

impl Cli {
    pub fn run(self) -> Result<()> {
        #[cfg(feature = "diagnostics")]
        if let Some(address) = self.local {
            let (id, port) = address
                .split_once('@')
                .ok_or_else(|| anyhow!("Expected ID@PORT"))?;
            let port = port.parse::<std::num::NonZeroU16>()?;
            LOCAL
                .set((id.parse()?, port.get()))
                .map_err(|_| anyhow!("Local outbox already selected"))?;
        }
        match self.command {
            None => {
                let data = snapshot()?;
                let status = serde_json::json!({"consent":data.consent,"needs_review":data.changed,"reports":data.entries});
                println!("{}", serde_json::to_string_pretty(&status)?);
            }
            Some(Action::Fields) => {
                for field in fields() {
                    println!(
                        "{}\t{}{}",
                        field.permission,
                        if field.added { "+" } else { "" },
                        field.name
                    );
                }
            }
            Some(Action::Consent {
                performance,
                stability,
                mods,
                dumps,
            }) => super::save(
                Consent {
                    performance,
                    stability,
                    mods,
                    dumps,
                },
                super::storage::preferences()?.epoch,
            )
            .map_err(anyhow::Error::msg)?,
            Some(Action::Inspect { id }) => {
                println!("{}", super::inspect(&id).map_err(anyhow::Error::msg)?)
            }
            Some(Action::Export { id, file }) => {
                super::export(&id, &file).map_err(anyhow::Error::msg)?
            }
            Some(Action::Erase { id, all }) => if all {
                super::erase_all()
            } else {
                super::erase(&id.ok_or_else(|| anyhow!("Choose a report"))?)
            }
            .map_err(anyhow::Error::msg)?,
            Some(Action::Report {
                category,
                actual,
                expected,
                attach,
            }) => {
                let category = serde_json::from_value(category.into())?;
                anyhow::ensure!(attach.len() <= super::MAX_FILES, "Too many attachments");
                let epoch = super::storage::preferences()?.epoch;
                let mut remaining = super::TOTAL_BYTES;
                let mut files = Vec::new();
                for path in attach {
                    let content = super::Selection::open(&path)?.read(remaining)?;
                    remaining -= content.len();
                    files.push(super::Included {
                        name: path
                            .file_name()
                            .ok_or_else(|| anyhow!("Missing file name"))?
                            .to_string_lossy()
                            .into_owned(),
                        content: content.into(),
                    });
                }
                super::submit(Draft {
                    epoch,
                    category,
                    actual,
                    expected,
                    files,
                    context: None,
                })
                .map_err(anyhow::Error::msg)?;
            }
            Some(Action::Reply { id, text }) => {
                super::follow_up(&id, &text).map_err(anyhow::Error::msg)?
            }
            Some(Action::Sync) => return super::transport::drain(Delivery::Sync),
            Some(Action::Refresh) => return super::transport::drain(Delivery::Status),
            Some(Action::Retry { id }) => return super::transport::drain(Delivery::Retry(id)),
            Some(Action::Deliver) => return super::transport::drain(Delivery::Due),
        }
        Ok(())
    }
}
