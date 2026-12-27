//! Merged programs ([`crate::merge`]) translate as one, and some facts the translator works out
//! per instruction follow the code's paths. Where two programs' paths meet, a fact each holds on
//! its own may be lost or changed. A merge is only used when every such fact of every program is
//! the same in the merged program.

use std::collections::HashMap;

use super::{ShaderOptions, SpirvError, cfg::Cfg};
use crate::gfx10;

/// Per instruction offset, the facts that change what it does when lost.
#[derive(Debug, PartialEq)]
struct Facts {
    sampler: Option<super::execflow::Sampler>,
    rounds: Option<super::rounding::Rounds>,
    buffer_modes: Option<super::buffer_modes::KnownModes>,
    table_cbv: (bool, bool),
}

struct Analysis {
    host_rtz: bool,
    quads: bool,
    samplers: HashMap<usize, super::execflow::Sampler>,
    rounds: HashMap<usize, super::rounding::Rounds>,
    buffer_modes: HashMap<usize, super::buffer_modes::KnownModes>,
    table_cbv: super::table_cbv::TableCbvPlan,
}

impl Analysis {
    fn of(cfg: &Cfg, opts: &ShaderOptions) -> Self {
        let (host_rtz, rounds) = super::rounding::execution(cfg, opts.float_mode, opts.target.rounds_halves_toward_zero);
        Self {
            host_rtz,
            quads: super::execflow::derives_from_quads(cfg),
            samplers: super::execflow::samplers::<108>(cfg, opts.wave64),
            rounds,
            buffer_modes: super::buffer_modes::analyze(cfg, opts.wave64),
            table_cbv: super::table_cbv::analyze(cfg, opts, 0),
        }
    }

    fn at(&self, offset: usize) -> Facts {
        Facts {
            sampler: self.samplers.get(&offset).copied(),
            rounds: self.rounds.get(&offset).copied(),
            buffer_modes: self.buffer_modes.get(&offset).copied(),
            table_cbv: (self.table_cbv.desc_loads.contains_key(&offset), self.table_cbv.buffer_loads.contains_key(&offset)),
        }
    }
}

/// Refuses `merged` unless each of `programs`, translated alone with `options`, has the same
/// facts at each of its instructions as the merged program has there.
pub fn keeps_facts(programs: &[&[u8]], merged: &[u8], options: &ShaderOptions) -> Result<(), SpirvError> {
    let variants = options.variants.as_ref().ok_or_else(|| SpirvError::Lowering("missing merged variants".into()))?;
    let alone = ShaderOptions { variants: None, ..options.clone() };
    let whole = Analysis::of(&super::lifted(merged, options)?.0, options);
    let insts = gfx10::decode(merged).map_err(|e| SpirvError::Lowering(format!("{e}")))?;
    for (v, code) in programs.iter().enumerate() {
        let own = Analysis::of(&super::lifted(code, &alone)?.0, &alone);
        if own.host_rtz != whole.host_rtz {
            return Err(SpirvError::Lowering(format!("merged, program {v} would round halves differently")));
        }
        if own.quads != whole.quads {
            return Err(SpirvError::Lowering(format!("merged, program {v} would take derivatives from quads differently")));
        }
        let list = gfx10::decode(code).map_err(|e| SpirvError::Lowering(format!("{e}")))?;
        let mine = insts.iter().filter(|i| variants.mask(i.offset).is_none_or(|m| m & 1 << v != 0));
        for (want, got) in list.iter().zip(mine) {
            let (a, b) = (own.at(want.offset), whole.at(got.offset));
            if a != b {
                return Err(SpirvError::Lowering(format!(
                    "merged, program {v}'s {} would lose what it knows there ({a:?}, merged {b:?})",
                    want.text(false)
                )));
            }
        }
    }
    Ok(())
}
