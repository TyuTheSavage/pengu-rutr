use super::ceu_ahead::Ahead;
use super::ceu_apart::Apart;
use super::ceu_blur::Blur;
use super::ceu_both::Both;
use super::ceu_early::Early;
use super::ceu_fixed::Fixed;
use super::ceu_fold::Fold;
use super::ceu_hits::Hits;
use super::ceu_level::Level;
use super::ceu_mail::{Mail, Quiet};
use super::ceu_near::Near;
use super::ceu_nothing::Nothing;
use super::ceu_once::Once;
use super::ceu_rounds::Rounds;
use super::ceu_rows::Records;
use super::ceu_same::Same;
use super::ceu_spare::Spare;
use super::ceu_spread::Spread;
use super::ceu_sums::{Climb, Columns};
use super::ceu_words::Words;
use super::{Family, Idiom};

pub(super) const FAMILIES: &[&dyn Family] = &[];

pub(super) const IDIOMS: &[&dyn Idiom] = &[
    &Apart, &Nothing, &Once, &Hits, &Both, &Rounds, &Level, &Fold, &Blur, &Near, &Climb, &Columns, &Spread, &Words, &Ahead, &Spare, &Same, &Early,
    &Fixed, &Mail, &Quiet, &Records,
];
