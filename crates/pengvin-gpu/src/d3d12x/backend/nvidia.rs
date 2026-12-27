use pengvin_core::gpu::nvidia::plan;
use pengvin_core::switch;
use pengvin_shader::Target;

switch!(SHADER_FAMILIES = "dev.gpu.shader_families", NvidiaAndNvk, Launch, "Recognizes what the title's shaders compute and writes it the way the card does it best.");
switch!(WAVE_INDEX = "dev.gpu.wave_index", Nvk, Launch, "Works out what a whole wave shares once instead of once per lane.");
switch!(BOUND_CHECKS = "dev.gpu.bound_checks", Nvk, Launch, "Works out once how much of a buffer is left after an offset, and checks every word there against it.");
switch!(PIXEL_VISIBILITY = "dev.gpu.pixel_visibility", NvidiaAndNvk, Launch, "Rejects hidden pixels before shading them.");
switch!(PIXEL_TEXTURE = "dev.gpu.pixel_texture", NvidiaAndNvk, Launch, "Reuses texture reads within a pixel.");
switch!(pub(in crate::d3d12x) RAY_HITS = "dev.gpu.ray_hits", NvidiaAndNvk, Launch, "Shades ray hits with a few shaders that many materials share, each lane on its own and hits of one material side by side.");
switch!(MATERIAL_FORMATS = "dev.gpu.material_formats", NvidiaAndNvk, Launch, "Writes only the color channels the target and blending use.");
switch!(RESOURCE_FACTS = "dev.gpu.resource_facts", NvidiaAndNvk, Launch, "Uses known buffer and image properties when compiling a material.");
switch!(CONSTANT_ROWS = "dev.gpu.constant_rows", NvidiaAndNvk, Launch, "Reuses values from the same row of constants.");
switch!(MATERIAL_VARIANTS = "dev.gpu.material_variants", NvidiaAndNvk, Launch, "Reuses shaders specialized for recurring material settings.");
switch!(LEAN_MESHES = "dev.gpu.lean_meshes", Nvk, Launch, "Drops the triangles nobody can see inside each mesh and works out attributes only for the vertices that are left.");
switch!(PLIED_MESHES = "dev.gpu.plied_meshes", Nvk, Launch, "Reads the vertices and triangles of a mesh all at once instead of 32 at a time.");
switch!(SLOT_CHECKS = "dev.gpu.slot_checks", NvidiaAndNvk, Launch, "Reads a texture slot that holds no texture as empty.", fix);
switch!(DWORD_VIEWS = "dev.gpu.dword_views", NvidiaAndNvk, Launch, "Preserves each buffer's starting word even between 16-byte rows.", fix);
switch!(CONSTANT_STEPS = "dev.gpu.constant_steps", NvidiaAndNvk, Launch, "Starts every constant buffer on a 16-byte row, so rows are read whole and one handle serves the buffer.");
switch!(RECORD_STEPS = "dev.gpu.record_steps", NvidiaAndNvk, Launch, "Starts structured buffers on the step of their records, so a record is read in wide pieces.");
switch!(TABLE_STEPS = "dev.gpu.table_steps", Nvk, Launch, "Reads each descriptor of a table in one piece instead of word by word.");

pub(super) fn specialize(target: &mut Target) {
    target.nvidia_tuning = u32::from(DWORD_VIEWS.on()) << 21 | u32::from(SLOT_CHECKS.on()) << 24;
    let Some(card) = plan() else { return };
    target.nvidia_sm = card.sm as u8;
    let paths = [
        (0, &SHADER_FAMILIES),
        (6, &PIXEL_VISIBILITY),
        (7, &PIXEL_TEXTURE),
        (8, &WAVE_INDEX),
        (9, &BOUND_CHECKS),
        (17, &MATERIAL_FORMATS),
        (18, &RESOURCE_FACTS),
        (19, &CONSTANT_ROWS),
        (20, &MATERIAL_VARIANTS),
        (25, &CONSTANT_STEPS),
        (26, &RECORD_STEPS),
        (27, &TABLE_STEPS),
        (28, &LEAN_MESHES),
        (29, &PLIED_MESHES),
    ];
    for (i, path) in paths {
        target.nvidia_tuning |= u32::from(path.on()) << i;
    }
    if target.nvk_ir && RAY_HITS.on() {
        target.nvidia_tuning |= 1 << 12 | 1 << 13;
    }
    if target.tunes(7) && card.memory_bound() {
        target.nvidia_tuning |= 1 << 22;
    }
}
