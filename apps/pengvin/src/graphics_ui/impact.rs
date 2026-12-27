//! Shared help for the launcher and pause menu. Costs describe typical effects on play.

use pengvin_core::config::en;

#[derive(Clone, Copy, Debug)]
pub struct Impact {
    pub visual: &'static str,
    pub performance: &'static str,
}

pub fn lookup(key: &str) -> Option<Impact> {
    let (visual, performance) = match key {
        // Output and timing
        "display.fullscreen" => (
            en("Fills the screen or keeps the picture in a window."),
            en("At the same resolution, switching modes usually has little effect on FPS."),
        ),
        "display.aspect_ratio" => (
            en("Filters available resolutions and fits the picture to the selected shape."),
            en("Fitting a different shape can cut the number of pixels the GPU draws."),
        ),
        "display.output" => (
            en("Sets the final picture size, including menus, text and the HUD."),
            en("More pixels usually cost GPU time and video memory, even with upscaling."),
        ),
        "display.monitor" => (
            en("Chooses the screen for full-screen play and its default resolution."),
            en("The screen's resolution and refresh rate affect GPU load and smoothness."),
        ),
        "display.window_system" => (
            en("Auto uses Wayland except under gamescope, where HDR needs an X11 window."),
            en("Wayland and X11 can differ in frame pacing and input lag."),
        ),
        "display.frame_interval" => (
            en("Caps gameplay FPS for steadier motion while menus follow the screen refresh."),
            en("A lower cap frees up the GPU but can make controls feel slower."),
        ),
        "display.menu_frame_rate" => (
            en("Settings and Help draw the world behind them, so without a limit they can use more power than playing."),
            en("The cursor and the map move less smoothly at 30 FPS. Gameplay keeps its own limit."),
        ),
        "display.vsync" => (
            en("Keeps two frames from appearing on screen at once during camera pans."),
            en("Waiting for the next refresh can delay input and limit FPS."),
        ),
        "display.frame_start" => (
            en("Times each frame to show your latest input sooner."),
            en("GPU Wait can lower FPS and needs frame latency set to 1."),
        ),
        "display.frame_warp" => (
            en("Follows the latest mouse movement but can stretch the edges during fast turns."),
            en("Uses extra GPU time to reduce the delay you feel when looking around."),
        ),
        "display.frame_latency" => (
            en("Lets the GPU work on one or two frames at a time without changing detail."),
            en("Two can raise FPS at the cost of an extra frame of input lag."),
        ),

        // Picture, camera and HUD
        "display.gamma" => (
            en("Brightens or darkens midtones, with 15 as the neutral setting."),
            en("Changing brightness this way has negligible impact on FPS."),
        ),
        "display.fov_third_person_foot" => (
            en("Widen the view to see more around your character while walking."),
            en("More scenery on screen can lower FPS on crowded streets."),
        ),
        "display.fov_third_person_vehicle" => (
            en("A wider chase view shows more of the lanes beside your vehicle."),
            en("Wider views can cost CPU and GPU time in traffic."),
        ),
        "display.fov_first_person_foot" => (
            en("A wider view shows more at the edges but makes distant targets look smaller."),
            en("Showing more objects can add work for the CPU and GPU."),
        ),
        "display.fov_first_person_vehicle" => (
            en("Widen the view from the driver's seat to see more of the cabin and side roads."),
            en("A wider angle can lower FPS at busy junctions."),
        ),
        "display.hud_scale" => (
            en("Enlarges or shrinks the HUD and minimap without zooming the scene."),
            en("Resizing these elements has little effect on FPS."),
        ),
        "display.hud_placement" => (
            en("Keeps the HUD near the centre on wide screens or moves it to the edges."),
            en("Moving the HUD has no meaningful rendering cost."),
        ),
        "display.cutscenes" => (
            en("On a wide screen, choose more of the scene at the sides, side bars, or a cropped shot."),
            en("This choice has no meaningful effect on FPS."),
        ),
        "display.minimap_zoom" => (
            en("Go below the default of 5 to see more streets or above it for a closer view."),
            en("Changing the map view has little effect on FPS."),
        ),
        "display.hdr" => (
            en("On an HDR display, bright lights stand out while shadows keep their detail."),
            en("HDR output can use extra bandwidth, usually with little change in FPS."),
        ),
        "display.hdr_peak" => (
            en("Match peak brightness to the screen to keep detail in bright skies and lamps."),
            en("The brightness limit has negligible effect on frame time."),
        ),
        "display.hdr_ui_white" => (
            en("Changes how bright text and HUD elements look against the HDR scene."),
            en("This brightness adjustment has no meaningful FPS cost."),
        ),

        // Upscaling
        "display.upscaler" => (
            en("Rebuilds a full-size picture from fewer pixels but can soften moving detail."),
            en("A lower render resolution often saves more GPU time than upscaling costs."),
        ),
        "display.upscaler_quality" => (
            en("Higher presets start with more detail, so thin wires shimmer less in motion."),
            en("Performance reduces GPU load, while Native AA draws at full resolution."),
        ),
        "display.render_scale" => (
            en("Sets the starting resolution for built-in TAAU in place of its quality preset."),
            en("A scale of 50% draws a quarter as many pixels, easing GPU load."),
        ),
        "display.fsr4_model" => (
            en("Changes how FSR 4 recovers fine detail such as fences during a camera pan."),
            en("On GPUs without fast FP8 support, try INT8 or Lite to raise FPS."),
        ),
        "display.fsr_sharpness" => (
            en("Brings out texture after upscaling but can add bright outlines to dark edges."),
            en("Adjusting the strength usually has little effect on FPS."),
        ),
        "display.dlss_preset" => (
            en("Picks how DLSS handles moving edges unless Ray Reconstruction overrides it."),
            en("Heavier models can cost rendered FPS even at the same resolution."),
        ),
        "display.ray_reconstruction" => (
            en("Uses DLSS to clean up speckles in ray-traced light and reflections."),
            en("Full-resolution reflections can add substantial GPU work with ray tracing on."),
        ),
        "display.ray_regeneration" => (
            en("On Radeon, reduces speckles in reflections, bounced light and distant shadows."),
            en("Cleaning up more ray-traced effects can take extra GPU time."),
        ),
        "display.regeneration_quality" => (
            en("Keeps finer detail in full-resolution reflections, such as in puddles."),
            en("Native AA takes more than twice the GPU time of Performance to clean up those reflections."),
        ),
        "display.anti_aliasing" => (
            en("With upscaling off, TAA smooths jagged edges but can soften moving detail."),
            en("Turning it off saves the GPU a pass over the picture."),
        ),

        // Neural rendering
        "display.neural_rendering" => (
            en("Adds fine detail to surfaces such as fabric and skin after upscaling."),
            en("The extra GPU work can lower rendered FPS, especially at high resolutions."),
        ),
        "display.neural_model" => (
            en("Changes how the model fills in details such as strands of hair and cloth."),
            en("Silver Aardwold needs more GPU time than Small FP8, and the optimized models need less."),
        ),
        "display.neural_layers" => (
            en("Lower levels change fine texture slightly compared with the full model."),
            en("Each step down saves a little GPU time."),
        ),
        "display.neural_style" => (
            en("Changes colors and contrast, most visible in skin tones and shaded areas."),
            en("The model still runs at every style, so expect little change in FPS."),
        ),
        "display.neural_style_grade" => (
            en("Applies the style's color palette as well as its texture treatment."),
            en("The color adjustment adds a small amount of GPU work."),
        ),
        "display.neural_grade_acceleration" => (
            en("Aims to keep the same colors and contrast with a faster grading method."),
            en("Can save GPU time when style grading is on."),
        ),
        "display.neural_intensity" => (
            en("Blends in more or less of the enhanced image, including color and texture."),
            en("Turning the effect off saves more GPU time than lowering its strength."),
        ),
        "display.neural_local_tone" => (
            en("Higher values make nearby highlights and shadows stand out from each other."),
            en("Changing the contrast strength has little effect on frame time."),
        ),
        "display.neural_local_structure" => (
            en("Adds definition to fine patterns such as stitching and cracks in pavement."),
            en("Adjusting detail strength leaves most of the GPU work unchanged."),
        ),
        "display.neural_automatic_mask" => (
            en("Finds areas of skin so faces can stay soft while clothing looks sharp."),
            en("Detecting skin can add a little GPU work."),
        ),
        "display.neural_skin_linked" => (
            en("Makes faces follow the same detail setting as the rest of the scene."),
            en("Linking the controls has negligible impact on FPS."),
        ),
        "display.neural_skin_structure" => (
            en("Higher values bring out pores and lines on faces when skin detail is unlinked."),
            en("Adjusting skin detail alone has little effect on FPS."),
        ),
        "display.neural_seed_fixed" => (
            en("Keeps grain from dancing between frames but can reveal a fixed pattern."),
            en("Reusing the pattern has little effect on GPU time."),
        ),
        "display.neural_pre_history" => (
            en("Combines recent frames to keep fine patterns from flickering during motion."),
            en("Reading earlier images needs memory bandwidth and can cost GPU time."),
        ),
        "display.neural_history_f16" => (
            en("Keeps past frames at lower precision, usually with little visible change."),
            en("Uses less video memory and bandwidth while input history is on."),
        ),
        "display.neural_history_strength" => (
            en("Blends in more of the past image to steady detail, risking trails behind cars."),
            en("Changing the blend has little cost once input history is on."),
        ),

        // Frame generation
        "display.frame_generation" => (
            en("Fills gaps between rendered frames for smoother motion, sometimes with trails."),
            en("Can raise displayed FPS but lower rendered FPS and add input lag."),
        ),
        "display.frame_generation_frames" => (
            en("2x adds one frame between rendered frames and 3x adds two."),
            en("A higher multiplier can raise displayed FPS but also takes more GPU time."),
        ),
        "display.frame_generation_guard" => (
            en("Pauses generation when rendered FPS stays low to avoid distorted motion."),
            en("Saves GPU time below 30 rendered FPS and resumes generation above 40."),
        ),
        "display.xefg_async" => (
            en("Overlaps XeFG with rendering without changing image detail."),
            en("Can improve FPS when the GPU limits performance."),
        ),
        "display.frame_catch_up" => (
            en("Spreads the delay of a late frame over the frames around it."),
            en("Off uses the earlier frame pacing."),
        ),
        "display.fsr_paced" => (
            en("Spaces each extra FSR frame more evenly between the two rendered frames."),
            en("Timing the frames can smooth out judder without raising rendered FPS."),
        ),
        "display.fsr_motion" => (
            en("Reduces trails around lights and moving edges in SDR with FSR 2×."),
            en("Adds GPU work and enables paced frame generation for smoother motion."),
        ),
        "display.fsr_graphics_present" => (
            en("Changes how paced FSR shows frames and can make camera pans less even."),
            en("Can prevent stalls and timeouts on GPUs that struggle with paced FSR."),
        ),
        "display.mfg_lean" => (
            en("At 3x and above, favouring the nearest real frame cuts trails but may add judder."),
            en("Changing how much the frames blend has little effect on FPS."),
        ),
        "display.mfg_decisive" => (
            en("At 3x and above, higher values reduce double outlines on moving objects."),
            en("Changing how edges blend has little effect on generation speed."),
        ),
        "display.refresh_slots" => (
            en("Times generated frames to the screen refresh for steadier motion."),
            en("Frames that would miss a refresh can be skipped, limiting displayed FPS."),
        ),

        // Ray tracing
        "display.ray_tracing" => (
            en("Minimal keeps nearby reflections, while Custom lets you pick individual effects."),
            en("Minimal cuts GPU work by skipping ray-traced lighting and shadows."),
        ),
        "display.ray_traced_reflections" => (
            en("Shows objects outside the camera view in wet roads, windows and car paint."),
            en("Wet streets can cost more GPU time when many surfaces reflect the scene."),
        ),
        "display.ray_traced_lighting" => (
            en("Bounces color from sunlit walls into shade, adding depth to covered areas."),
            en("Turning this off can save substantial GPU time in built-up areas."),
        ),
        "display.ray_traced_shadows" => (
            en("Follows the outlines of objects blocking sunlight and nearby lamps more closely."),
            en("Turning this off helps most when many lights cast ray-traced shadows."),
        ),
        "display.sharp_sun_shadows" => (
            en("Keeps leaves, railings and wires apart in the shadows they cast in sunlight."),
            en("Traces the sun for every pixel, which takes GPU time in daylight."),
        ),
        "display.window_glass" => (
            en("Reflections in windows get the waves, haze and smears of real glass."),
            en("Takes a little GPU time, most where windows fill the picture."),
        ),
        "display.window_glass_strength" => (
            en("Higher values make the glass softer, wavier and more smeared."),
            en("Changing the strength has little effect on FPS."),
        ),
        "display.window_glass_distance" => (
            en("How far away reflected things are when they get the full effect."),
            en("Changing the distance has little effect on FPS."),
        ),
        "display.full_reflections" => (
            en("Renders reflections at full detail so street signs look sharper in glass."),
            en("Tracing more pixels can take substantial GPU time at high resolutions."),
        ),
        "display.smooth_reflection_shadows" => (
            en("Smooths the blocky edges of sun shadows in reflections."),
            en("Reads the shadow map four times instead of once wherever a reflection shows sunlight."),
        ),
        "display.sharp_reflection_shadows" => (
            en("Sharpens sun shadows in reflections and adds those of trees that are missing there."),
            en("Takes a little GPU time in daylight."),
        ),
        "display.radiance_cache" => (
            en("Reuses light in shade and rough reflections, which can lag behind changes."),
            en("Trades video memory for less repeated work on the GPU."),
        ),
        "display.car_paint" => (
            en("Reflections in car paint get the soft, slightly rippled look of real clear coat."),
            en("Takes a little GPU time, most where cars fill the picture."),
        ),
        "display.car_paint_strength" => (
            en("Higher values make reflections in car paint softer and more rippled."),
            en("Changing the strength has little effect on FPS."),
        ),

        // Detail and effects
        "display.texture_detail" => (
            en("Drops the finest texture layers at 50% or 25%, softening signs and roads."),
            en("Lower settings use less video memory and can ease stutters when it runs low."),
        ),
        "display.tree_lod_distance" => (
            en("Higher values keep detailed branches visible farther down the road."),
            en("Longer distances cost more CPU and GPU time on tree-lined roads."),
        ),
        "display.small_objects" => (
            en("Hides small props earlier, so street clutter may pop in as you approach."),
            en("Skipping small objects can ease CPU and GPU load in busy scenes."),
        ),
        "display.vignette" => (
            en("Darkens the corners and adds a color gradient around the edge of the screen."),
            en("The shading around the edges usually costs very little GPU time."),
        ),
        "display.depth_of_field" => (
            en("Blurs scenery outside the focus area to draw attention to the subject."),
            en("Switching off the blur saves GPU time in shots that use it."),
        ),
        "display.heat_haze" => (
            en("Makes distant scenery ripple when viewed through hot air."),
            en("Disabling the distortion can save a little GPU time in hot scenes."),
        ),
        "display.water_filter" => (
            en("Calms the grain in water reflections, most of all in water far away."),
            en("Uses a little more GPU time when water fills the screen."),
        ),
        "display.fog_smoothing" => (
            en("Filter evens out the blocky pattern in fog and smoke. On AMD cards it also keeps them off the edges of what stands in them, and Full renews them in every frame wherever they change, so moving light breaks up less."),
            en("Filter costs very little GPU time. Full uses more, in clear weather too and most of all in fog."),
        ),
        "display.colour_filter" => (
            en("Neutralises the yellow-green cast so whites and greys look less warm."),
            en("Changing the color balance has little effect on FPS."),
        ),
        "display.advanced_graphics" => (
            en("Reveals individual controls for lighting, textures and other effects."),
            en("Showing or hiding these controls leaves rendering speed unchanged."),
        ),

        // Preset and lighting
        "graphics.preset" => (
            en("Replaces individual graphics choices with a console's detail, or less on Handheld."),
            en("Handheld is the fastest, while PS5 Pro adds costly ray-traced shadows."),
        ),
        "graphics.ambient_lighting_quality" => (
            en("Refines the shading under cars and in corners where little light reaches."),
            en("Higher quality adds GPU work across the picture, especially at high resolution."),
        ),
        "graphics.lighting_quality" => (
            en("Refines how surfaces catch direct light from street lamps and headlights."),
            en("Higher settings take more GPU time when many lights are in view."),
        ),
        "graphics.global_illumination_quality" => (
            en("With ray-traced lighting on, improves the color and detail of light in shade."),
            en("Higher quality can cost substantial GPU time indoors and on city streets."),
        ),
        "graphics.reflection_quality" => (
            en("Preserves finer reflected detail on wet streets, windows and polished cars."),
            en("Higher quality takes more GPU time where shiny surfaces fill the view."),
        ),
        "graphics.mirror_quality" => (
            en("Makes small objects and faces in a mirror easier to make out."),
            en("Drawing a more detailed second view costs GPU time when a mirror is visible."),
        ),
        "graphics.subsurface_scatter_quality" => (
            en("Softens light passing through skin so faces look less waxy in close shots."),
            en("Most of the extra GPU work shows up when faces fill the screen."),
        ),
        "graphics.alpha_transmission" => (
            en("Keeps small panes of glass visible from farther away."),
            en("Drawing more layers of glass can cost GPU time around shopfronts."),
        ),
        "graphics.scattering_volume_quality" => (
            en("Refines the spread of sunlight through the sky, especially near the horizon."),
            en("Finer sky lighting can take extra GPU time and video memory."),
        ),
        "graphics.volumetrics_lighting_quality" => (
            en("Brings out shafts of sunlight in haze and the glow of headlights in fog."),
            en("Higher settings can take more GPU time in foggy scenes with many lights."),
        ),
        "graphics.volumetrics_raymarch_quality" => (
            en("Refines the outlines and depth of cloud banks and patches of mist."),
            en("Finer steps through fog and clouds can raise GPU load."),
        ),
        "graphics.volumetrics_raymarch_resolution_unclamped" => (
            en("Removes the detail limit on fog and clouds so their edges can look sharper."),
            en("The extra pixels can be expensive in GPU time and video memory at 4K."),
        ),
        "graphics.timecycle_quality" => (
            en("May refine how the sky and outdoor lighting change at dawn and dusk."),
            en("Higher settings may add GPU work as outdoor lighting changes."),
        ),

        // Shadows
        "graphics.sun_shadow_quality" => (
            en("High keeps fine sun shadows farther away and Ultra gives them sharper edges."),
            en("Raising this can cost GPU time and memory across large outdoor scenes."),
        ),
        "graphics.local_shadow_quality" => (
            en("Adds detail to shadows from nearby lamps and headlights."),
            en("Higher settings take more GPU time at night where many lights overlap."),
        ),
        "graphics.directional_screen_space_shadow_quality" => (
            en("Adds small shadows where feet meet the road so people look grounded."),
            en("Checking more of the screen costs GPU time, especially at high resolution."),
        ),
        "graphics.shadow_alpha_shadow_quality" => (
            en("Refines how light and shade fall through glass, smoke and other thin layers."),
            en("Layered transparent surfaces can add GPU work when casting shadows."),
        ),
        "graphics.shadow_alpha_tinted_shadows" => (
            en("Lets colored glass cast a matching tint on the ground behind it."),
            en("Adding color costs a little GPU time where light passes through glass."),
        ),
        "graphics.shadow_grass_shadows" => (
            en("Gives individual clumps of grass more distinct shadows."),
            en("Lowering this can improve FPS in dense fields and parks."),
        ),
        "graphics.shadow_long_shadows" => (
            en("Keeps small objects casting shadows farther away in sunlight and moonlight."),
            en("Covering more ground takes extra GPU time and video memory."),
        ),
        "graphics.shadow_particle_shadows" => (
            en("Lets smoke and spray darken surfaces as they pass over them."),
            en("Dense smoke and explosions can add GPU work while they last."),
        ),
        "graphics.shadow_soft_shadows" => (
            en("Smooths stepped shadow edges for a softer transition from light to shade."),
            en("More filtering can cost GPU time across large shadowed areas."),
        ),
        "graphics.terrain_shadow_quality" => (
            en("Refines the outlines of shadows cast by hills, banks and ridges."),
            en("More detailed terrain shadows can lower FPS in open country."),
        ),
        "graphics.world_height_shadow_quality" => (
            en("Adds broad shadows across the landscape where higher ground blocks light."),
            en("Higher values can increase GPU time and memory use across wide views."),
        ),

        // Ray tracing quality
        "graphics.bvh_quality" => (
            en("Lets smaller or more distant objects show up in reflections and cast shadows."),
            en("A larger scene uses more video memory and can slow ray tracing."),
        ),
        "graphics.rt_directional_shadows" => (
            en("Traces sunlight around objects for more precise outdoor shadow edges."),
            en("Low skips this ray-tracing pass to save GPU time in daylight."),
        ),
        "graphics.rt_local_shadows" => (
            en("Lets nearby lamps and headlights cast ray-traced shadows on passing objects."),
            en("Low uses cheaper shadow maps, especially helpful in night traffic."),
        ),
        "graphics.rt_lod_light_shadows" => (
            en("Lets distant lights cast shadows, adding depth to the city at night."),
            en("Tracing more lights adds GPU work and can use extra video memory."),
        ),
        "graphics.rt_dynamic_shadows" => (
            en("May help ray-traced shadows follow moving vehicles and characters."),
            en("Updating shadows for moving objects may cost GPU time in traffic."),
        ),

        // Textures
        "graphics.texture_quality" => (
            en("Keeps lettering on signs and patterns on walls crisp at close range."),
            en("Higher quality uses more video memory and can cause stutter if it fills up."),
        ),
        "graphics.texture_streaming_quality" => (
            en("Loads sharp textures farther ahead, reducing blur as you drive towards them."),
            en("Preparing detail sooner uses more video memory and storage bandwidth."),
        ),
        "graphics.max_tex_upgrades_per_frame" => (
            en("Controls how many surfaces can sharpen in each frame as new scenery loads."),
            en("Filling in detail sooner can cause brief hitches during streaming."),
        ),
        "graphics.manual_mip_bias" => (
            en("Negative values bring out fine texture but can make roads shimmer in motion."),
            en("Sharper texture levels use more memory bandwidth on the GPU."),
        ),
        "graphics.vehicle_max_texture_quality" => (
            en("May keep paintwork, badges and lettering sharper on nearby vehicles."),
            en("Higher limits can use more video memory in traffic."),
        ),
        "graphics.weapon_max_texture_quality" => (
            en("May sharpen markings and surface wear on weapons viewed up close."),
            en("Raising this limit can use more video memory when detailed weapons load."),
        ),
        "graphics.pom_quality" => (
            en("Makes flat brickwork and paving look deeper when seen at an angle."),
            en("The depth effect costs more GPU time when a textured wall fills the view."),
        ),
        "graphics.decal_quality" => (
            en("Makes tyre marks, stains and bullet holes look clearer against surfaces."),
            en("Higher detail can use extra GPU time and memory where many marks overlap."),
        ),
        "graphics.tessellation" => (
            en("Adds geometry so uneven ground and water have smoother contours."),
            en("Extra triangles can slow the GPU near rough ground and open water."),
        ),

        // World
        "graphics.lod_scale" => (
            en("Higher values keep scenery detailed farther away, reducing sudden changes."),
            en("Drawing and loading more scenery puts extra load on the CPU and GPU."),
        ),
        "graphics.grass_lod" => (
            en("Extends the distance at which individual blades and tufts stay visible."),
            en("Longer distances can cost GPU time in fields and on grassy slopes."),
        ),
        "graphics.tree_quality" => (
            en("Adds detail to trunks and foliage and keeps it visible farther away."),
            en("Many detailed trees can slow the GPU in parks and forests."),
        ),
        "graphics.tree_tessellation_enabled" => (
            en("Adds shape to tree trunks and branches for smoother outlines up close."),
            en("Extra geometry needs more GPU work and can raise memory use."),
        ),
        "graphics.imposter_quality" => (
            en("Sharpens the flat images that stand in for distant trees and buildings."),
            en("Higher detail uses more video memory, especially across wide views."),
        ),
        "graphics.terrain_quality" => (
            en("Adds shape to slopes, banks and uneven ground so outlines look less angular."),
            en("Drawing more ground detail can cost GPU time in open areas."),
        ),
        "graphics.deepsurface_quality" => (
            en("Makes footprints and tyre ruts look more defined in sand or mud."),
            en("Updating tracks costs more GPU time on ground that changes shape."),
        ),
        "graphics.vehicle_lod_bias" => (
            en("Changes how far away details such as wheels and bodywork come into view."),
            en("Keeping detailed cars farther away costs CPU and GPU time in traffic."),
        ),
        "graphics.vehicle_hd_count" => (
            en("A higher limit may keep more nearby cars at full detail at once."),
            en("Busy traffic can use more GPU time and video memory."),
        ),
        "graphics.decoration_resolution_shift" => (
            en("Higher values may soften tattoos and other small surface designs."),
            en("Lower-resolution designs can save a little video memory."),
        ),

        // Characters and effects
        "graphics.hair_quality" => (
            en("Brings out individual strands and smooths hair outlines in close shots."),
            en("Detailed hair can take extra GPU time when several faces are in view."),
        ),
        "graphics.hair_simulation_quality" => (
            en("Makes hair move in more detail as characters run or turn their heads."),
            en("Simulating more movement can lower FPS around groups of characters."),
        ),
        "graphics.hair_gpu_memory_budget" => (
            en("A larger budget may keep more hairstyles detailed in crowded scenes."),
            en("Lowering this can free video memory for other effects."),
        ),
        "graphics.fur_display_quality" => (
            en("Adds finer strands to animal coats and fur trim on clothing."),
            en("Drawing fine strands costs more GPU time in close-ups."),
        ),
        "graphics.particle_quality" => (
            en("Adds more detail to smoke, sparks and spray as they spread."),
            en("Overlapping particles can cause brief FPS dips during explosions."),
        ),
        "graphics.particle_lighting_quality" => (
            en("Refines the glow of flames through smoke and the way spray catches light."),
            en("Lighting dense particles can cost GPU time in fires and heavy spray."),
        ),
        "graphics.damage_models_enabled" => (
            en("Shows the marks left by hits on characters and objects."),
            en("Updating visible damage can add work during fights and collisions."),
        ),

        // Water
        "graphics.water_lighting_quality" => (
            en("Refines glints on waves and the way light reaches below the surface."),
            en("Higher quality can cost GPU time when water fills much of the view."),
        ),
        "graphics.water_reflection_res_x" => (
            en("More pixels across help separate thin reflected objects such as pier posts."),
            en("Doubling the width doubles the pixels the GPU stores for each reflection."),
        ),
        "graphics.water_reflection_res_y" => (
            en("More pixels vertically sharpen stacked details like reflected windows."),
            en("Raising both height and width can quickly increase GPU and memory use."),
        ),
        "graphics.water_reflection_ssr" => (
            en("Reflects nearby scenery on water but loses details as they leave the screen."),
            en("Searching the picture for reflections adds GPU work near water."),
        ),
        "graphics.water_simulation_quality" => (
            en("Adds finer ripples and more detailed wakes behind boats and swimmers."),
            en("Simulating more water movement can lower FPS around moving boats."),
        ),
        "graphics.water_surface_wave_sim_quality" => (
            en("Refines rolling waves and smaller ripples across open water."),
            en("Detailed waves can cost more GPU time at sea and along the coast."),
        ),
        "graphics.water_tessellation_quality" => (
            en("Adds shape to the water surface so wave crests look less angular."),
            en("Extra triangles can slow the GPU when looking across large waves."),
        ),

        // Image and performance
        "graphics.motion_blur" => (
            en("Streaks fast movement to smooth camera turns at the expense of clarity."),
            en("Disabling the blur can save GPU time, especially at high resolution."),
        ),
        "graphics.motion_blur_limit" => (
            en("May cap how far bright lights streak across the picture in a fast turn."),
            en("Shorter streaks may reduce GPU work while motion blur is on."),
        ),
        "graphics.motion_blur_scale" => (
            en("Higher values smear moving scenery more during turns or fast driving."),
            en("Changing strength usually saves less GPU time than disabling blur."),
        ),
        "graphics.sharpen_enabled" => (
            en("Adds edge contrast on top of upscaler sharpening, which can create halos."),
            en("The extra sharpening pass typically costs a little GPU time."),
        ),
        "graphics.ssro_sample_count" => (
            en("More samples may clean up edges where objects block reflections on screen."),
            en("Taking more samples can cost GPU time on reflective surfaces."),
        ),
        "graphics.coarse_shading" => (
            en("Blurs textures, which can shimmer in motion."),
            en("Saves GPU time on cards with hardware VRS."),
        ),
        "graphics.transfer_queues_enabled" => (
            en("Lets the GPU copy new scenery while drawing, keeping detail the same."),
            en("Loading and drawing together can reduce stutter on some GPUs."),
        ),

        // Overlays
        "display.perf_hud" => (
            en("Press F3 to cycle from a simple FPS reading to detailed graphs and back."),
            en("Gathering and drawing more readings uses a little extra CPU time."),
        ),
        "display.perf_hud_corner" => (
            en("Moves the readings out of the way of the minimap or other HUD elements."),
            en("Changing corners has no meaningful effect on FPS."),
        ),
        "display.perf_hud_scale" => (
            en("Resizes the readings unless unpaced FSR frame generation fixes the panel size."),
            en("A larger panel covers more pixels but usually costs little."),
        ),
        "display.perf_hud_alpha" => (
            en("Fades the whole panel except with unpaced FSR frame generation."),
            en("Lower opacity still draws the panel and saves little work."),
        ),
        "display.perf_hud_background" => (
            en("Fades just the backdrop except with unpaced FSR frame generation."),
            en("Changing just the backdrop has negligible effect on FPS."),
        ),
        "display.hud" => (
            en("Adds a separate MangoHud panel for frame timing and hardware readings."),
            en("Monitoring adds some work and switches FSR generation to paced delivery."),
        ),
        "display.hud_config" => (
            en("Chooses which readings MangoHud shows and how the panel looks."),
            en("Polling many sensors frequently can add CPU work."),
        ),
        "title.achievement_popups" => (
            en("Shows a brief notice when you earn an achievement and keeps unlocks either way."),
            en("The occasional notice has negligible effect on FPS."),
        ),

        // Hardware, camera and shaders
        "driver.gpu" => (
            en("Chooses the graphics card and the effects and upscalers it can run."),
            en("A faster card can raise FPS and more video memory can reduce stutter."),
        ),
        "title.console" => (
            en("Sets the default graphics when no preset is chosen, with less detail on Series S."),
            en("Series S also reduces memory needs on cards with limited video memory."),
        ),
        "title.first_person" => (
            en("Adds a fourth camera view through your character's eyes on foot and in vehicles."),
            en("The option itself costs little, though the new view can change GPU load."),
        ),
        "title.docked_power" => (
            en("Keeps the picture as it is."),
            en("Raises FPS where the graphics are the limit, with more heat and fan noise."),
        ),
        "run.precompile" => (
            en("Prepares effects ahead of time without changing how they look."),
            en("Preparing more at launch can mean a longer wait but fewer hitches later."),
        ),
        "run.shader_cache" => (
            en("Keeps effects ready to reuse across sessions at the same image quality."),
            en("A larger cache takes more disk space and can prevent repeat compilation."),
        ),
        "run.warm_objects" => (
            en("Preloads effects you have already seen without changing their appearance."),
            en("Adds work at startup to avoid pauses the next time those effects appear."),
        ),
        "display.fast_shaders" => (
            en("Uses faster shaders designed to keep the same colors, lighting and effects."),
            en("Auto can speed up selected effects and On tries all compatible shaders."),
        ),
        _ => return None,
    };
    Some(Impact {
        visual,
        performance,
    })
}
