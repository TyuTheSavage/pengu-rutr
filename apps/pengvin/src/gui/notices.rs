use crate::install::{Channel, Offer};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CheckMode {
    Notify,
    Manual,
    AutoUpdate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Check {
    Idle,
    Checking,
    Current,
    Available(Offer),
    Failed(String),
}

pub struct Notices {
    pub enabled: bool,
    pub channel: Channel,
    /// Where the last check looked; a change checks again.
    pub source: crate::install::UpdateSource,
    pub check_id: u64,
    pub check: Check,
}
