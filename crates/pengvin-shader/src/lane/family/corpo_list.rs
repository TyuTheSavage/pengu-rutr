use super::corpo_ahead::Ahead;
use super::corpo_counts::Counts;
use super::corpo_echoes::Echoes;
use super::corpo_falls::Falls;
use super::corpo_folds::Folds;
use super::corpo_products::Products;
use super::corpo_range::Range;
use super::corpo_rows::{Rows, Straddles};
use super::corpo_slots::Slots;
use super::corpo_sums::Sums;
use super::corpo_tiles::Tiles;
use super::corpo_trees::{Hollows, Trees, Unread, Waits};
use super::corpo_twice::Twice;
use super::corpo_twins::Twins;
use super::{Family, Idiom};

pub(super) const FAMILIES: &[&dyn Family] = &[&Tiles, &Products, &Folds, &Twice];

pub(super) const IDIOMS: &[&dyn Idiom] = &[&Falls, &Rows, &Straddles, &Range, &Twins, &Echoes, &Slots, &Trees, &Unread, &Sums, &Counts, &Ahead, &Waits, &Hollows];
