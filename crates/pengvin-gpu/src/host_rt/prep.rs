programs! {
    pub enum PrepKernel in "host_rt";
    pub const REMAP_STAT_RESOLVED: usize = 0;
    pub const REMAP_STAT_MISSES: usize = 1;
    pub const REMAP_STAT_SANITIZED: usize = 2;
    /// Misses whose mask is non-zero: a structure the title names for its rays that is not built (never built, failed, or freed).
    pub const REMAP_STAT_MISSING: usize = 3;
    pub const REMAP_STAT_FIRST_INDEX: usize = 4;
    pub const REMAP_STAT_FIRST_BLAS_LO: usize = 5;
    pub const REMAP_STAT_FIRST_BLAS_HI: usize = 6;
    pub const REMAP_STAT_LEFT_NAMED: usize = 7;
    pub const REMAP_STATS_WORDS: usize = 8;
    /// Bit 0 of a row's host address marks a structure left behind; host addresses are 256-byte aligned and the pass clears it.
    pub const REMAP_ROW_LEFT: u64 = 1;
    pub const REMAP_ROW_RAM: u64 = 2;
    pub const REMAP_ROW_REACH_SHIFT: u32 = 2;
    pub const REMAP_ROW_FLAGS: u64 = 0xff;
    pub const REMAP_PROBES: u32 = 128;
    pub const EXTREMES_THREADS: u32 = 256;
    /// 1e10: a decoded position with a coordinate past it, an infinity or a NaN would stretch its structure over the whole scene.
    pub const LARGEST_COORDINATE: u32 = 0x5015_02f9;
    /// A triangle with such a vertex is inactive.
    pub const QUIET_NAN: u32 = 0x7fc0_0000;

    =>
    DecodeQuant24("geometry", "ray tracing: 24-bit positions decoded", "QUANT24"),
    DecodeMeshletIb("geometry", "ray tracing: meshlet indices decoded", "MESHLET"),
    RemapInstances("remap", "ray tracing: instances remapped", "COUNT_RESOLVED"),
    CopyDwords("geometry", "ray tracing: words copied", "COPY_WORDS"),
    DecodeMeshletIb16("geometry", "ray tracing: 16-bit meshlet indices decoded", "MESHLET", "SHORT_INDEX"),
    RemapForTlas("remap", "ray tracing: instances remapped"),
    Quant24Batch("geometry", "ray tracing: 24-bit positions decoded in batches", "QUANT24", "BATCH"),
    MeshletBatch("geometry", "ray tracing: meshlet indices decoded in batches", "MESHLET", "BATCH"),
    MeshletBatch16("geometry", "ray tracing: 16-bit meshlet indices decoded in batches", "MESHLET", "SHORT_INDEX", "BATCH"),
    CopyDwordsBatch("geometry", "ray tracing: words copied in batches", "COPY_WORDS", "BATCH"),
    VertexExtremes("geometry", "ray tracing: vertex extremes found", "EXTREMES"),
    VertexExtremesBatch("geometry", "ray tracing: vertex extremes found in batches", "EXTREMES", "BATCH"),
}
