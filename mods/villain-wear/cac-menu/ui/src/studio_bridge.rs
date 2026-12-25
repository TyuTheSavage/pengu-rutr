use cac_core::{check_gate_info, Availability, Environment, GateInfo, StudioSample};

use crate::environment::EntryRefusal;
use crate::world_status::*;

pub const AVAILABILITY_NOT_ASSESSED: &str = "Availability was not assessed here";

pub fn panel_status(sample: Option<&StudioSample>, selected: Environment) -> WorldStatusView {
    use FacetAvail::{Unsupported, Unverified};
    use FacetName::*;
    let fields = if sample.is_some() { [Pose, Clock, Weather, Entities, Input, Camera] } else { FacetName::ALL };
    let facets = fields.map(|field| {
        let state = match sample {
            None => Unverified(AVAILABILITY_NOT_ASSESSED),
            Some(sample) => match field {
                Weather => Unsupported("No verified 'clear' weather id exists yet (ids are indexes into the title's list)"),
                Camera => Unsupported("No studio camera is configured"),
                Clock if sample.clock_readable => Unverified("Readable; no run-time evidence yet that the title accepts a change"),
                Clock => Unverified("The title could not be asked right now"),
                _ => Unsupported("This build cannot read it"),
            },
        };
        FacetStatusView { facet: field, availability: state }
    });
    WorldStatusView { facets, entry: check_entry(sample.map(|s| &s.gate), selected) }
}

pub fn check_entry(gate: Option<&GateInfo>, env: Environment) -> Result<(), EntryRefusal> {
    if let Availability::Locked(why) = env.availability() {
        return Err(EntryRefusal::Unsafe(why));
    }
    let Some(gate) = gate else { return Err(EntryRefusal::Unverified(Vec::new())) };
    check_gate_info(gate).map_err(|r| {
        if r.blocking.is_empty() { EntryRefusal::Unsafe(r.reason) } else { EntryRefusal::Unverified(r.blocking) }
    })
}
