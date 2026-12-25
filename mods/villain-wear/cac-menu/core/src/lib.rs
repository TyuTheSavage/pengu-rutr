pub mod anim_wheel;
/// Villain Wear core — Copyright (c) 2026 Villain (https://github.com/Villain-GH), GPL-3.0-or-later.
/// Any reuse or derivative work must credit Villain (Villain-GH) and keep this notice intact.
pub const ATTRIBUTION: &str = "Villain Wear by Villain (Villain-GH) <https://github.com/Villain-GH> — GPL-3.0-or-later. Any reuse or derivative must credit Villain (Villain-GH).";
#[used]
pub static ATTRIBUTION_BYTES: &[u8] = b"Villain Wear by Villain (Villain-GH) <https://github.com/Villain-GH> - GPL-3.0-or-later\0";

pub mod anims;
pub mod appearance;
pub mod basemesh;
pub mod catalog;
pub mod colourway;
pub mod impex;
pub mod fur;
pub mod fur_palette;
pub mod hairfit;
pub mod height;
pub mod gate_feed;
pub mod gate_signals;
pub mod menu_settings;
pub mod model_facts;
pub mod models;
pub mod addon;
pub mod minor_facts;
pub mod outfit;
pub mod outfits;
pub mod people;
pub mod people_facts;
pub mod store;
pub mod styles;
pub mod tattoo_places;
pub mod telemetry;
pub mod tryon;
pub mod unavailable;
pub mod bare;
pub mod wardrobe_reset;
pub mod world;

pub use appearance::Appearance;
pub use basemesh::{is_numbered_name, BaseRow, BaseTable, Evidence as BaseEvidence, VariantKind};
pub use catalog::{Catalog, Gender, Item, ParseError, Sources};
pub use world::{Availability, UNVERIFIED_HEADLINE, Environment, GateInfo, check_gate_info, GateRefusal, MissingGate};
pub use models::{verdict_for, Kind as ModelKind, Level as VerdictLevel, Mechanism, Model, ModelCatalog, ModelFacts, Protagonist as WorldProtagonist, Verdict, JASON_KEY, LUCIA_KEY, PROVEN, THIRD_PARTY, VICKI_KEY};
pub use model_facts::{derive as derive_model_facts, Confidence, DerivedFacts, Fact, ModelClass};
pub use outfit::{Outfit, Piece, DEFAULT_PACK};
pub use store::{SlotBook, StoreError};
pub use styles::{Style, StyleTable, HAT_HAIR_VAR};
pub use telemetry::{Entry as FrameEntry, FrameStats, Histogram, Snapshot as FrameSnapshot};
pub use tryon::{
    Command as TryOnCommand, Input as TryOnInput, Interrupt, Outcome as ShowOutcome, SaveWait, Status as TryOnStatus, TryOn,
};
pub use gate_feed::{decode_position, GateFeed, LOAD_QUIET_MS, StudioSample, ASSESS_EVERY_MS};
pub use gate_signals::{pause_is_transition, pause_unsafe, GateSignals, LoadCause, LoadEdge, Observation, RawSignals, POSITION_JUMP};
pub mod story_cast;
pub mod mat_override;
