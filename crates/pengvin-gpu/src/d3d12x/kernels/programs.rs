programs! {
    pub(crate) enum Kernel in "d3d12x";
    pub const MESH_GROUPS: u32 = mesh::MESH_GROUPS;
    pub const MESH_ROW_COUNT: u32 = mesh::MESH_ROW_COUNT;
    pub const DRAW_RECORD: u64 = 20;

    pub const STREAM_RECORD: u64 = 28;

    /// What [`stat::WANTED`] counts in: 256 draws of the most groups stay far below 32 bits.
    pub const WANTED_UNIT: u64 = 4096;

    /// The most draws one batch places.
    pub const REGION_ROWS: u32 = 256;

    pub const WIDE: usize = 2;
    pub const REFUSED: usize = 3;
    /// Groups of batched mesh draws the stream had no room for.
    pub const DROPPED: usize = 4;
    /// The most stream one batch asked for since the CPU last cleared it, in [`WANTED_UNIT`]s.
    pub const WANTED: usize = 5;
    pub const ODD_AT: usize = 14;
    pub const ODD: usize = 16;

    =>
    DispatchRecords("records", "an indirect dispatch's records read", "DISPATCH"),
    GatherQueries("transfer", "query results gathered", "GATHER"),
    Predicate("transfer", "a predicate read", "PREDICATE"),
    MeshRecords("records", "an indirect mesh draw's records read"),
    DrawRecords("records", "an indirect draw's records read", "DRAW"),
    Pack4("transfer", "texels packed to 4 bits", "PACK4"),
    Unpack4("transfer", "texels unpacked from 4 bits"),
    MeshStreams("records", "mesh stream dispatches and draws", "STREAM"),
    MeshRegions("regions", "batched mesh draws placed in the stream"),
    QueuedRegions("regions", "geometry records and producer dispatches", "PARALLEL", "QUEUED"),
    ParallelRegions("regions", "batched mesh draws placed in the stream", "PARALLEL"),
    StreamTable("records", "mesh stream dispatches and draws, a batch at once", "STREAM", "TABLE"),
    MeshGrid("records", "mesh grid records", "GRID"),
    DispatchTable("records", "an indirect dispatch's records read, a batch at once", "DISPATCH", "TABLE"),
    DrawTable("records", "an indirect draw's records read, a batch at once", "DRAW", "TABLE"),
    MeshTable("records", "an indirect mesh draw's records read, a batch at once", "TABLE"),
    GridTable("records", "mesh grid records", "GRID", "TABLE"),
    DispatchPacked("records", "small dispatch records packed", "DISPATCH", "PACKED"),
    DrawPacked("records", "small draw records packed", "DRAW", "PACKED"),
    MeshPacked("records", "small mesh records packed", "PACKED"),
    GridPacked("records", "mesh grid records", "GRID", "PACKED"),
    MaterialQueue("material_queue", "compact material dispatches"),
    ParallelGrids("mesh_grid", "parallel mesh grid records"),
    Boxes("boxes", "the samples of the title's boxes"),
    TableRows("table_rows", "rows of joined draws summed"),
    Warm("warm", "memory read before the draws that need it"),
    Twin("twin", "a pass compared with itself in another order"),
}
