mod exact;
mod lights;
mod marks;
mod order;
mod rules;
mod twin;

use pengvin_loader::replace::ReplaceError;

pub(super) fn install() -> Result<(), ReplaceError> {
    order::install()?;
    marks::install()?;
    rules::install()?;
    lights::install()
}
