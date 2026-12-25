const HALF_BITS: usize = 7;
pub const MULTI_MAX_MIPS: usize = 6;

retile! {
    D1 => uimage1D,
    D2 => uimage2D,
    D3 => uimage3D,
    D1Array => uimage1DArray,
    D2Array => uimage2DArray;
    B1 => 1, B2 => 2, B4 => 4, B8 => 8, B16 => 16
}
