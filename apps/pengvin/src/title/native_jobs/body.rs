mod boxes;
mod conditions;
mod fades;
mod groups;
mod lots;
mod marks;
mod models;
mod pose;
mod roots;
mod trees;
mod view;

pub(super) use lots::{ahead, displaced, lot};
pub(super) use marks::{Span, listed, materials, materials_ahead};

use pengvin_loader::replace::ReplaceError;

pub(super) fn install(fast_simulation: bool) -> Result<(), ReplaceError> {
    fades::install()?;
    pose::install()?;
    roots::install()?;
    trees::install()?;
    marks::install(fast_simulation)?;
    boxes::install()?;
    models::install();
    lots::install();
    conditions::install();
    groups::install()
}
