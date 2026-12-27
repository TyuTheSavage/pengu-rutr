use pengvin_core::switch;

switch!(pub(super) JOIN_BUILDS = "dev.gpu.rt_join_builds", Always, Live, "Builds the ray tracing structures of a frame together.");
switch!(pub(super) UPDATE_IN_PLACE = "dev.gpu.rt_update_in_place", Nvidia, Live, "Updates moving objects' ray tracing structures where they are.");
switch!(pub(super) TOPS_IN_PLACE = "dev.gpu.rt_tops_in_place", Nvidia, Live, "Rebuilds the scene's ray tracing structures where they are.");
switch!(pub(super) WHOLE_DYNAMIC = "dev.gpu.rt_whole_dynamic", Nvidia, Live, "Never compacts the ray tracing structures of moving objects.");
switch!(pub(super) SHARE_COPIES = "dev.gpu.rt_share_copies", Nvidia, Live, "Copies ray tracing structures without work on the card when they would not get smaller.");
switch!(pub(super) COMPACT = "dev.gpu.rt_compact", Nvidia, Live, "Compacts the ray tracing structures of still objects.");
switch!(pub(super) KEEP_INDICES = "dev.gpu.rt_keep_indices", NvidiaAndNvk, Live, "Decodes the triangles of a moving object once.");
switch!(pub(super) CARD_TABLE = "dev.gpu.rt_card_table", NvidiaAndNvk, Live, "Keeps the table of ray tracing structures in the card's memory.");
switch!(pub(super) FAST_TRACE_TOPS = "dev.gpu.rt_fast_trace_tops", NvidiaAndNvk, Live, "Builds the scene's ray tracing structures for faster rays.");
switch!(pub(super) FAST_TRACE_STATICS = "dev.gpu.rt_fast_trace_statics", Nvidia, Live, "Builds still objects' ray tracing structures for faster rays on cards with more than 11 GiB of memory.");
switch!(pub(super) LANE_MASKS = "dev.gpu.rt_lane_masks", Nvidia, Launch, "Lets each lane of a ray tracing shader follow its own flags.");
switch!(pub(super) SCOPED_BARRIERS = "dev.gpu.rt_scoped_barriers", NvidiaAndNvk, Live, "Lets drawing go on while ray tracing structures are built.");
switch!(pub(super) ONLY_TRIANGLES = "dev.gpu.rt_only_triangles", NvidiaAndNvk, Launch, "Tells rays that they can only meet triangles.");
