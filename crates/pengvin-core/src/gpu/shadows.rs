/// The composite's inputs (`ID3D12Resource`s): the primary tile map `BankedFormat2ATargets[idx]` (R32_UINT, read),
/// the secondary tile map `DenoiseFormat2ATarget` (R32_UINT, overwritten with the composite) and the secondary
/// atlas `RtResolveTarget` (R8_UINT 8-bit linear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Secondary {
    pub product: bool,
    pub primary_map: usize,
    pub secondary_map: usize,
    pub secondary_atlas: usize,
}

/// What the hook asks recorded: the title's open list, the packed atlas, the target (`ID3D12Resource`s), and with
/// the secondary pass on its outputs for the composite.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    pub list: usize,
    pub packed: usize,
    pub target: usize,
    pub secondary: Option<Secondary>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recorded {
    Nothing,
    /// The target holds the unpacked primary atlas; t231 stays the primary tile map.
    Unpacked,
    /// The target holds the composite's texels and the secondary tile map the composite tile map.
    Composited,
}
