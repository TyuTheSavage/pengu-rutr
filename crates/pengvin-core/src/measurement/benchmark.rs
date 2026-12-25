use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Segment {
    Warmup,
    Measured,
    Cooldown,
}

impl Segment {
    pub const ALL: [Self; 3] = [Self::Warmup, Self::Measured, Self::Cooldown];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkOrigin {
    CommandLine,
    InGame,
    Landing,
}

impl BenchmarkOrigin {
    pub fn actions(self) -> &'static [BenchmarkResultsAction] {
        use BenchmarkResultsAction::{BackToGame, ExitTitle, RunAgain};
        if self.allows_exit() {
            &[BackToGame, RunAgain, ExitTitle]
        } else {
            &[BackToGame, RunAgain]
        }
    }

    pub fn allows_exit(self) -> bool {
        !matches!(self, Self::Landing)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchmarkResultsAction {
    BackToGame,
    RunAgain,
    ExitTitle,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenchmarkAvailability {
    Available,
    Unavailable(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultsExport {
    Saving,
    Saved,
    Failed,
    Unconfirmed,
}

impl ResultsExport {
    pub fn reply(self) -> Option<&'static str> {
        match self {
            Self::Saved => Some("saved"),
            Self::Failed => Some("failed"),
            Self::Saving | Self::Unconfirmed => None,
        }
    }
}

pub fn export_name(run_id: &str) -> String {
    format!("{run_id}.json")
}
