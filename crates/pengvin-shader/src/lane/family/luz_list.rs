use super::luz_alike::Alike;
use super::luz_flat::Flat;
use super::luz_gates::Gates;
use super::luz_late::Late;
use super::luz_rolls::Rolls;
use super::luz_scans::Scans;
use super::luz_tables::Tables;
use super::luz_unseen::Unseen;
use super::luz_votes::Votes;
use super::{Family, Idiom};

pub(super) const FAMILIES: &[&dyn Family] = &[];

pub(super) const IDIOMS: &[&dyn Idiom] = &[&Unseen, &Alike, &Votes, &Scans, &Rolls, &Flat, &Tables, &Gates];

pub(super) const LAST: &[&dyn Idiom] = &[&Late];
