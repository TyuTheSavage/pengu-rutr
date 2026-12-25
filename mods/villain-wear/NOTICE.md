# Villain Wear: credits and notices

## Project Author & Attribution

**Villain Wear** — Copyright (c) 2026 **Villain** (`Villain-GH`, <https://github.com/Villain-GH>).

Licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**, matching PengVIn's workspace license.

---

## Third-Party Credits

All modules of Villain Wear — including `src/section_cam.rs` — are licensed under GPL-3.0-or-later. Catalog TSV data uses item identifiers/names from community catalogs (Kerosene MIT, Menyoo GPL-3.0-or-later).

- Preview copy, section camera (`src/section_cam.rs`), editor camera numbers, body shape sliders (method, routine addresses, store chain):
  **KLVS and Z-ROX** (Modmee, GPL-3.0-or-later). `NOTICE-Z-ROX.md` is shipped beside this file, unchanged.
- Preview copy dressing by outfit collection (`src/coll_dress.rs`): method,
  outfit pool layout, `OUTFIT_REQUEST` routine and collection lock/lookup addresses from **KLVS and Z-ROX** (Modmee,
  GPL-3.0-or-later; `plugin.cpp` `coll_*` / `internal_request` / `apply_request`); native hashes from **VISE** (MIT).
- Body control names and groups: **SixNG** (`bodyshape.rs`, holdmysocks, GPL-3.0).
- Script-thread natives: **VISE** (MIT, Copyright 2026 letilav0): `vise.h` ABI in `src/vise_link.rs`.
- Wardrobe catalog data, model-change method, peds list: **Kerosene** (MIT, Copyright 2026 ACDevkit and the Kerosene
  contributors).
- Wear on the player (`src/player_wear.rs`, `src/player_wear_logic.rs`): inventory
  natives (`GET_INVENTORY_ID`, `GUID_FROM_ITEM`, `GET_ITEM`, `GET_CHILD`, `_INVENTORY_EQUIP_ITEM_WITH_GUID`), the wardrobe tree
  walk, the record layout, the take-off / put-on rule and the body item rule from **Kerosene**
  `src/wardrobe.cpp` (MIT, Copyright 2026 ACDevkit and the Kerosene contributors); the live look by outfit collection
  as in the preview copy dressing (**KLVS and Z-ROX**, Modmee, GPL-3.0-or-later; native hashes **VISE**, MIT).
- Furry aggro (`src/furry_aggro.rs`, `src/furry_aggro_logic.rs`): the nearby-ped
  array layout (`scanManaged`, `src/game.cpp`), the animal charge, combat and clear-tasks call shapes (`src/animals.cpp`,
  `src/engine_vicehook.cpp`) and the rule to avoid `IS_PED_DEAD_OR_DYING` on every-tick scans from **Kerosene** (MIT,
  Copyright 2026 ACDevkit and the Kerosene contributors); no code copied. Native hashes from **VISE** (MIT).
- Fur hostility (`src/fur_hostility.rs`, `src/fur_hostility_logic.rs`): the call
  shapes of `TASK_COMBAT_PED` / `TASK_FLEE_PED` / `TASK_COWER` (`src/npc.cpp`), the population-type rule (`src/game.cpp`,
  `src/world.cpp`) and the COP relationship group from **Kerosene** (MIT,
  Copyright 2026 ACDevkit and the Kerosene contributors); no code copied. Native hashes and argument layouts from **VISE** (MIT).
- Card capture photo session (`src/photo_spot.rs`, `src/photo_spot_logic.rs`): the default photo spot, Southpoint
  Airfield (x -2776.2, y -4421.3), from the **GTA VI Landmarks Data** by gtadb.org and contributors (CC BY 4.0,
  https://creativecommons.org/licenses/by/4.0/), as shipped in Kerosene `data/locations.txt`; the teleport landing
  method (hold heights, ground probe, settle and sink watch) from **Kerosene** `src/teleport.cpp` (MIT, Copyright 2026
  ACDevkit and the Kerosene contributors), re-implemented, no code copied. Native hashes and the weather call shape from
  **VISE** (MIT).
- Outfits category (`src/outfits.rs`, `src/outfits_logic.rs`, `cac-menu/core/src/outfits.rs`): the
  look walk (`DEFAULT_LOOK` by model number and index, the filed-hash end rule) and the composer read of a look's pieces
  (alloc, clear, add_look, lookup, release under the outfit lock), first shipped by the **protagonist-swap mod**
  (Sweet-Victory, GPL-3.0-or-later; `wears.rs` `take`, `look_pieces`), re-derived, no code copied; composer routine
  prologues from **KLVS and Z-ROX** (Modmee, GPL-3.0-or-later; `dressgate.inc`); "Look N" numbering and the story outfit
  read from **Kerosene** (MIT, Copyright 2026 ACDevkit and the Kerosene contributors); story-outfit native hashes from
  **VISE** (MIT, Copyright 2026 letilav0).
- Edit target and Play as NPC (`src/target.rs`, `src/target_logic.rs`, `src/preview_copy.rs`, `src/model_swap.rs`,
  `cac-menu/ui/src/target_select.rs`): `VI_GET_SECONDARY_PLAYER_PED` / perschar natives and the
  story-character test, the nearby-ped array layout (`scanManaged`, `src/game.cpp`), the refusals for taking a person
  over (`npcRefused`: story characters, the dead, animals, vehicles, population types 1 to 5), the spot in front of the
  player (`spawnBeside`) and Play as Nearest NPC with `fresh = FALSE` (`playAsNpc`, woxa99's pull request #20) from
  **Kerosene** (MIT, Copyright 2026 ACDevkit and the Kerosene contributors), re-implemented, no code copied; native hashes from **VISE** (MIT).
- Modmee port from **Modmee Character Editor v0.30.1 by KLVS and
  Z-ROX** (GPL-3.0-or-later, https://github.com/Modmee/modmee-character-editor; their copyright notices kept, each
  porting file says "Ported from Modmee `<file>` (KLVS, Z-ROX), GPL-3.0-or-later"; `NOTICE-Z-ROX.md` applies):
  - Card capture (`src/card_capture_logic.rs`): the black-picture test and the retake twice at most (`thumbcap.cpp`,
    `thumbs.inc`), the readiness floor after the piece shows (`thumbs.inc`).
  - Face sculpt (`cac-menu/body-pure/src/face.rs`, `src/face_sculpt.rs`, `cac-menu/ui/src/face_panel.rs`, `src/hook.rs`
    `after_stub` / `hook_entry_after`): the face bone control table and ranges, the head frame and bone offset maths,
    the pose-slot write on top of the title's values (`sculpt.inc`), the skeleton layout, the five routines and
    their bytes and the post-call pose stub with its unwind data (`posehook.inc`).
  - People & wardrobe data (`cac-menu/core/src/people.rs`, `cac-menu/core/src/people_facts.rs`,
    `cac-menu/core/src/tattoo_places.rs`, `cac-menu/core/src/wardrobe_reset.rs`, `cac-menu/core/src/impex.rs`,
    `src/characters.rs`): ported from Modmee Character Editor v0.30.1 (`people_pieces.inc`, `people_adult.inc`,
    `people_tags.inc`, `wear_ui.inc`, `plugin.cpp`, `zrox_tables.hpp`, `ui1.inc`, `cat_reset.inc`, `impex_fmt.h`,
    `impex.inc`).
- Appearance swap (`src/appearance.rs`, `src/appearance_logic.rs`, `cac-menu/core/src/outfits.rs` `over_body`):
  the whole-look dressing order, routine prologues and timing (`looks.cpp`
  `looks::wearFrom`), the "Wear Their Look" watcher, its more-than-half test, the 3 s spacing and the pause after
  5 put-backs a minute, per-lead persistence and Restore by item (`wearlook.cpp`, `wear_look.ini`), body / head / hair
  category names (`metaped.cpp`, `ped_bodies.inc`) from **Kerosene 0.11.0** (MIT, Copyright 2026 ACDevkit and the Kerosene
  contributors), re-implemented, no code copied. The idea of a lead dressed in another character's whole look, and the
  `LUCIA_BODY` part list, from **Protagonist Swap** (Sweet-Victory, GPL-3.0-or-later): the idea and facts only, no code.
  The outfit collection request routine from **Modmee** (KLVS and Z-ROX, GPL-3.0-or-later); native hashes from
  **VISE** (MIT).
- Custom hair colour (`cac-menu/body-pure/src/haircol.rs`, `src/hair_colour.rs`, `cac-menu/ui/src/hair_colour_panel.rs`):
  strand hair colour set and ramp table layout, 4-ramp x 16-colour HSV/tip/streak baking,
  stock black ramp layout check, per-ped hair handle walk, and colour wheel UI method from **Modmee Character Editor
  v0.31.0 by KLVS and Z-ROX** (GPL-3.0-or-later, https://github.com/Modmee/modmee-character-editor; `haircol.inc`,
  `haircol_game.inc`), re-implemented from verified binary facts, credit "KLVS and Z-ROX".
- In-memory mesh patch (`src/mesh_patch.rs`, `src/mesh_patch_logic.rs`):
  ped draw handler -> appearance -> element array walk (`cm_walk`), resource allocation
  range search (`fm_res_range`), 0x4042 vertex block header/stream-table parsing (`fm_parse`), and in-place vertex
  block patching rules from **Modmee Character Editor v0.31.0 by KLVS and Z-ROX** (GPL-3.0-or-later,
  https://github.com/Modmee/modmee-character-editor; `clothmesh.inc`, `facemesh.inc`), re-implemented from verified
  facts, credit "KLVS and Z-ROX".
- Per-axis pose base (`cac-menu/body-pure/src/face.rs` `pose_base` / `pose_apply`, `cac-menu/body-pure/src/jiggle.rs` `pose_bone`):
  **KLVS and Z-ROX** (Modmee Character Editor v0.31.4, GPL-3.0-or-later; `NOTICE-Z-ROX.md` applies). Ported from
  `sculpt.inc` `pose_base()` and `fs_adjust()`, and the same per-axis update in `jiggle.inc` `jg_pose`.
- Cutscene guard (`src/player_wear.rs` `blocked()`): `IS_CUTSCENE_PLAYING` usage cross-checked against Modmee v0.31.4
  `dressgate.inc` (**KLVS and Z-ROX**) and Kerosene.

Suggested credits line (body sliders): "Body shape sliders: method and routines by KLVS and Z-ROX (Modmee); control names by SixNG."

Suggested credits line (face, capture): "Face sliders and card capture readiness ported from Modmee by KLVS and Z-ROX."
