use std::collections::HashMap;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fact {
    Uniform,
    Between(u64, u64),
    Aligned(u32),
    Immutable,
    LiveUnder(u32),
}

#[derive(Default)]
pub(crate) struct Facts(HashMap<u32, Vec<Fact>>);

#[allow(dead_code)]
impl Facts {
    pub(crate) fn of(&self, id: u32) -> &[Fact] {
        self.0.get(&id).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn tell(&mut self, id: u32, fact: Fact) {
        let known = self.0.entry(id).or_default();
        if !known.contains(&fact) {
            known.push(fact);
        }
    }
}
