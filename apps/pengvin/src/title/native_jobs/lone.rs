mod batches;
mod ranges;

use super::{body, fan};
use pengvin_loader::replace::ReplaceError;

pub(super) fn install() -> Result<(), ReplaceError> {
    ranges::install()?;
    batches::install()
}
