//! The studio interface: state, input, layout and hit testing. Drawing is in `draw.rs` and `viewport.rs`.
//!
//! One frame: read the backend's view, lay everything out (`Geo`, in design units), find what is under the
//! pointer or the focus, turn input into backend inputs and look edits, ease animations by real time (never by
//! frame count), then draw. The interface never touches the title: it sends `TryOnInput`s and reads a `View`.
//!
//! Try-on: the piece under the pointer (or the focused card) is sent as `Hover`, leaving sends `HoverEnd`;
//! the session debounces and cancels stale requests. A or a click keeps it (`Commit`), B or a right click
//! discards, holding X compares. A click on a card whose preview is still loading waits for it, then commits.

use std::cell::{Ref, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cac_core::models::{Kind, Level, Mechanism, ModelCatalog, Protagonist as ModelProtagonist};
use cac_core::{Appearance, Environment, Gender, Piece, TryOnInput, TryOnStatus};

use crate::backend::{Backend, Controls, HookState, View, WardrobeMode};
use crate::model_confirm::{self, ConfirmButton};
use crate::model_browser::{AppearanceStateView, BrowserAction, BrowserKey, BrowserLayout, ModelBrowser, ModelBrowserView, PendingOp, Target as BrowserTarget};
use crate::nav::Spots;
use crate::studio_panel::{PanelAction, PanelKey, PanelLayout, StudioPanel, Target};
use crate::target_select::{self as ts, Choice, Confirm, TargetAsk, TargetView};
use crate::world_status::WorldStatusView;
use crate::canvas::{Canvas, Color, Rect};
use crate::gfx::Gfx;
use crate::page::{Env, Page, Pages, Pointer};
use crate::icons::Icon;
use crate::models::{self, Area, Model};
use crate::text::{Text, Weight};
use crate::theme::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Character,
    Body,
    /// Skin tone swatches and sliders (owner 12-17: its own tab after Body; on the rail while `skin_tone = on`).
    Skin,
    Face,
    /// The eye colour and the eye sliders (owner 12-13: its own tab under Face).
    Eyes,
    Hair,
    /// Dedicated Makeup & Nails tab (combinable Lipstick/Eyeshadow/Eyeliner/Blush/Brows/Lashes/Makeup + Fingernails/Toenails).
    Makeup,
    Clothing,
    Headwear,
    Accessories,
    Tattoos,
    Looks,
    /// Animations on the preview copy (anims_panel; findings/CN-animations-and-wheel.md).
    Animations,
    /// External add-on tab (`cac_core::addon`): shown on the rail only when an add-on is loaded and passes its gate.
    Addon,
    /// Furry and mascot items (owner 12-11): exactly the items of villain-wear-furry.tsv (a group by id, the items keep
    /// their categories); on the rail once the host gave the list (`set_fur`).
    Fur,
    /// Options (settings_panel; cac_core::menu_settings, owner 12-11): last on the rail.
    Settings,
}

/// Height kept under the tabs for the controller note (LB / RB).
pub const RAIL_NOTE_H: f32 = 96.0;

pub const TABS: [(Tab, &str, Icon); 16] = [
    (Tab::Character, "Character", Icon::Character),
    (Tab::Body, "Body", Icon::Body),
    (Tab::Skin, "Skin", Icon::Skin),
    (Tab::Face, "Face", Icon::Face),
    (Tab::Eyes, "Eyes", Icon::Eye),
    (Tab::Hair, "Hair", Icon::Hair),
    (Tab::Makeup, "Makeup & Nails", Icon::Makeup),
    (Tab::Clothing, "Clothing", Icon::Clothing),
    (Tab::Headwear, "Headwear", Icon::Hat),
    (Tab::Accessories, "Accessories", Icon::Watch),
    (Tab::Tattoos, "Tattoos", Icon::Tattoo),
    (Tab::Fur, "Fur", Icon::Mask),
    (Tab::Looks, "Saved outfits", Icon::Looks),
    (Tab::Animations, "Animations", Icon::Dance),
    (Tab::Addon, "Add-on", Icon::Body),
    (Tab::Settings, "Settings", Icon::Gear),
];

/// Which names the controller's buttons are shown with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PadStyle {
    #[default]
    Xbox,
    PlayStation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadButton {
    A,
    B,
    X,
    Y,
    Lb,
    Rb,
    Lt,
    Rt,
    View,
    /// Start (Xbox Menu, PlayStation Options).
    Menu,
    Ls,
    Rs,
    Up,
    Down,
    Left,
    Right,
}

/// The printed name of a controller button for the pad in use.
pub fn pad_label(style: PadStyle, b: PadButton) -> &'static str {
    let (xbox, playstation) = match b {
        PadButton::A => ("A", "Cross"),
        PadButton::B => ("B", "Circle"),
        PadButton::X => ("X", "Square"),
        PadButton::Y => ("Y", "Triangle"),
        PadButton::Lb => ("LB", "L1"),
        PadButton::Rb => ("RB", "R1"),
        PadButton::Lt => ("LT", "L2"),
        PadButton::Rt => ("RT", "R2"),
        PadButton::View => ("View", "Create"),
        PadButton::Menu => ("Menu", "Options"),
        PadButton::Ls => ("LS", "L3"),
        PadButton::Rs => ("RS", "R3"),
        PadButton::Up => ("Up", "Up"),
        PadButton::Down => ("Down", "Down"),
        PadButton::Left => ("Left", "Left"),
        PadButton::Right => ("Right", "Right"),
    };
    if style == PadStyle::Xbox { xbox } else { playstation }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Mouse,
    Pad,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    /// A / Enter.
    Accept,
    /// B / Esc.
    Back,
    Search,
    TabNext,
    TabPrev,
    CatPrev,
    CatNext,
    VarPrev,
    VarNext,
    Undo,
    Redo,
    Save,
    Backspace,
    Reset,
    /// Toggle "Fits my body" (the filter row's toggle).
    Fits,
    /// Jump to the category chips from anywhere in the grid, and back (Y): no scrolling up to change category.
    Categories,
    /// Moves the keyboard / pad focus between the studio panel (when open), the camera buttons (when live) and
    /// the wardrobe browser. The host maps a key (and a pad button) to it.
    StudioFocus,
    /// Wear the look on the player (held Start, Shift + backslash): opens the confirm card first, never acts at once.
    Wear,
    /// Del: the chosen chip's None card (everything of that kind off; Modmee ui2). Home (`Reset`) is its Default card.
    ClearKind,
}

/// Where keyboard and pad navigation goes while the studio is open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusTarget {
    Browser,
    Panel,
}

#[derive(Clone, Debug, Default)]
pub struct Input {
    /// Pointer in canvas pixels; `None` when the pointer is away or not ours.
    pub mouse: Option<(f32, f32)>,
    pub click: bool,
    pub right_click: bool,
    /// Wheel notches, positive = down.
    pub wheel: f32,
    pub keys: Vec<Key>,
    pub typed: String,
    /// X (or C on the keyboard) is held: compare with the look from before.
    pub compare_held: bool,
    pub dt_ms: u32,
    /// True when this frame's input came from a controller or the keyboard.
    pub pad: bool,
    /// The primary button is held (not an edge). Needed for drag-orbit and held zoom buttons.
    pub mouse_down: bool,
    /// The secondary and middle buttons are held (levels, not edges). Not used for the camera yet.
    pub right_down: bool,
    pub middle_down: bool,
    /// Middle click (edge): resets the camera when the pointer is over the stage.
    pub middle_click: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Btn {
    Undo,
    Redo,
    Reset,
    Clean,
    Save,
    /// Wear the look on the player (after the confirm card). The menu only asks; the host does it (`take_wear`).
    Wear,
    /// A random hairstyle, hair colour, top, bottom and shoes (`App::random_look`).
    RandomLook,
    /// A random character in its own look (`App::random_character`).
    RandomCharacter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookAct {
    Apply,
    Overwrite,
    Delete,
    New,
    /// The card capture's photo spot = where the player stands now (the host saves it, `take_photo_spot`).
    PhotoSpot,
    /// Export the chosen saved look (or the current look) as one shared character file (the host writes it,
    /// `take_export`; cac_core::impex, ported from Modmee).
    Export,
    /// List the shared character files as look cards (the host reads them, `take_import` then `add_shared`).
    Import,
}

static VERSION: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// The release the host ships (its Cargo version), drawn under the title in the top bar; set once at load.
pub fn set_version(v: &'static str) {
    let _ = VERSION.set(v);
}

/// The release set by the host, if any.
pub fn version() -> Option<&'static str> {
    VERSION.get().copied()
}

/// The look controls of the Character and Looks screens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctl {
    ModToggle,
    LookPick(usize),
    Wardrobe(WardrobeMode),
    SaveOutfit,
    PutOn,
    ClearOutfit,
    /// Opens the model browser (Character screen).
    Models,
    /// Opens the studio panel (Character screen; only while the host enabled the entry, `set_studio_entry_enabled`).
    Studio,
    /// Who the menu edits (Character screen, owner 12-11): Me / Nearest NPC / Create NPC.
    Target(Choice),
    /// The button under the selector: Edit Jason / Lucia, Keep NPC, Play as NPC, Back to the lead.
    TargetAction(ts::Action),
    /// Saved-look action buttons (Apply / Update / Delete / New / PhotoSpot / Export / Import) on Tab::Looks.
    LookBtn(LookAct),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    None,
    Tab(Tab),
    Btn(Btn),
    Search,
    GarmentDyeBtn,
    Chip(usize),
    Toggle(usize),
    Wear(Piece),
    /// "+N more" / "Show less" under Wearing now.
    WearMore,
    ClearSearch,
    Card(usize),
    /// A variation chip on a card: (result index, variation index).
    CardChip(usize, usize),
    /// The "Zones" colourway picker button on a Fur tab card (result index).
    CardZones(usize),
    Swatch(usize),
    /// A wear style in the open strip's Style row (findings/CS-wear-styles.md): the style's index for the shown item.
    Style(usize),
    /// The "Zones" colour picker button inside the open Variations/Styles strip (gamepad + mouse).
    StripZones,
    Strip,
    Ctl(Ctl),
    Look(usize),
    Panel,
    Studio(Target),
    /// Anywhere inside the open studio panel: it wins over the camera widget, the stage drag and everything else.
    StudioPanel,
    Browser(BrowserTarget),
    /// Anywhere inside the open model browser (it covers the same dock as the studio panel and wins over everything behind).
    ModelBrowser,
    Confirm(ConfirmButton),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Neutral,
    Active,
    Good,
    Warn,
    Bad,
}

/// What the static base layer depends on: canvas size, scale, overlay mode, and the rail, panel and centre rects.
pub(crate) type BaseKey = (u32, u32, u32, bool, Rect, Rect, Rect);

#[derive(Clone, Debug, Default)]
pub struct Geo {
    pub w: f32,
    pub h: f32,
    pub rail: Rect,
    pub panel: Rect,
    pub centre: Rect,
    pub tabs: Vec<Rect>,
    pub btns: Vec<(Btn, Rect)>,
    pub search: Rect,
    pub garment_dye_btn: Option<Rect>,
    pub chips_clip: Rect,
    pub chips: Vec<(usize, Rect)>,
    pub toggles: Vec<Rect>,
    pub count: Rect,
    pub wear_label: Option<Rect>,
    pub wear: Vec<(Piece, Rect)>,
    pub grid: Rect,
    pub cards: Vec<(usize, Rect)>,
    pub cols: usize,
    pub card_h: f32,
    pub content_h: f32,
    pub strip: Option<Rect>,
    pub swatches: Vec<(usize, Rect)>,
    pub looks: Vec<Rect>,
    pub look_btns: Vec<(LookAct, Rect)>,
    pub wear_more: Option<(usize, Rect)>,
    pub empty_btns: Vec<Rect>,
    /// The model the strip was laid out for (the strip may change model after layout, before drawing).
    pub strip_model: Option<usize>,
    /// The grid row the open strip sits under, and the height it adds below that row (strip and gap).
    pub strip_row: Option<usize>,
    pub strip_extra: f32,
    /// The strip's section headings: (patterns?, where the heading goes).
    pub strip_heads: Vec<(bool, Rect)>,
    /// The strip's Style row: the item it is for, its heading and one pill per style (style index, rect).
    pub style_item: Option<u32>,
    pub style_head: Option<Rect>,
    pub styles: Vec<(usize, Rect)>,
    /// The "Zones" button inside the open strip (next to Styles/Variations) for gamepad + mouse access.
    pub strip_zones: Option<Rect>,
    /// The variation chips on visible cards: (result index, variation index, chip rect; the chip is the inscribed circle).
    pub card_chips: Vec<(usize, usize, Rect)>,
    /// Variations not shown on a visible card's chip row: (result index, how many, where the "+N" goes).
    pub card_more: Vec<(usize, usize, Rect)>,
    /// Zone colourway picker buttons on visible Fur tab cards: (result index, button rect).
    pub card_zones: Vec<(usize, Rect)>,
    pub spots: Spots<Hit>,
}

pub struct App {
    pub(crate) backend: Box<dyn Backend>,
    pub(crate) tx: Option<Text>,
    pub(crate) models: Vec<Model>,
    /// Item imagery baked by `tools/thumbs/bake.py` (local, never shipped); `None` = glyphs and procedural chips.
    pub(crate) thumbs: Option<Arc<crate::thumbs::Atlas>>,
    pub tab: Tab,
    pub(crate) category: Option<String>,
    pub(crate) search: String,
    pub(crate) search_focus: bool,
    /// The rail's highlighted tab (keyboard and pad, owner 12-17): Tab / LB / RB move it, Enter / A opens it.
    pub(crate) rail_pick: Option<Tab>,
    pub(crate) fits_body: bool,
    /// Items the title itself refuses for the loaded body (its fit lookup, from the DLL): hidden by "Fits my body".
    refused: std::collections::HashSet<u32>,
    pub(crate) in_look: bool,
    pub(crate) show_unnamed: bool,
    host_worn: Option<HashSet<u32>>,
    /// Live worn `(item, pack)` pairs from the host (set via `set_host_worn_pairs`).
    host_pairs: Option<Vec<Piece>>,
    /// `equipped_items` result, built on first use after any change to its inputs (host_worn, the view's committed
    /// look, wear_pending): every write to those calls `drop_equipped_cache`.
    equipped_cache: RefCell<Option<Arc<HashSet<u32>>>>,
    /// Outfit cards whose look is the host's current base (shown as worn; never a piece).
    host_outfits: HashSet<u32>,
    /// A model other than a player rig is played (a story or ambient character swapped in): it takes none of the player
    /// catalog's clothing (run 38, Raul: jacket, hair and colour came back missing after every apply), only its own looks.
    foreign_model: bool,
    /// The own outfits a Random character tried on its new character, latest last (`random_own_outfit`).
    random_outfit_tried: Vec<u32>,
    /// See `set_random_pool`.
    random_pool: Vec<u64>,
    /// A Random character press that came while a character change ran: it goes again once that change ends (owner
    /// 12-17: the press was dropped and had to be made twice).
    random_queued: bool,
    /// Random character changed the model and no Wear kept it since: closing without Wear switches back
    /// (`take_model_revert`).
    model_tried: bool,
    model_revert: bool,
    /// Random look: worn pieces still to be dyed a random colour once the preview copy wears them, and until when.
    random_dyes: (Vec<u32>, u64),
    /// The top bar button pressed last and when (`now`): drawn pressed in, then lit for a second (owner 12-17).
    pub(crate) btn_flash: Option<(Btn, u64)>,
    /// Items the title dropped from every look they were tried in (host: `set_hidden_items`): their cards are hidden
    /// unless unnamed items are shown too (owner 12-10 run 11: "a lot of broken masks").
    hidden: std::collections::HashSet<u32>,
    pub(crate) results: Vec<usize>,
    pub(crate) cats: Vec<(String, usize)>,
    dirty: bool,
    pub(crate) scroll: f32,
    scroll_target: f32,
    /// The grid's scrollbar is being dragged: where in the thumb it was taken (canvas units from its top).
    sb_drag: Option<f32>,
    /// The tab was just opened and has not been given its first chip yet (applied by `rebuild` once the chips exist).
    default_chip: bool,
    /// What the page screens last scrolled to follow: (focused control, selected look, tab).
    page_follow: (Hit, usize, Tab),
    pub(crate) focus: usize,
    cursor: Hit,
    /// True once the user has moved pad focus in the current grid (prevents auto-previewing Card 0 on Wear open / tab switch).
    pad_grid_armed: bool,
    pub(crate) device: Device,
    /// R3 on a selected colour wheel: the sticks turn the camera instead of the wheel.
    pub(crate) wheel_cam: bool,
    pub(crate) pad_style: PadStyle,
    pub(crate) toggle_key: Option<String>,
    pub(crate) toggle_pad: Vec<PadButton>,
    pub(crate) hit: Hit,
    pub(crate) strip_for: Option<usize>,
    variant_sel: HashMap<usize, usize>,
    /// Cards with hidden variations taken out (`prune_hidden_variations`): their whole models, by index, to put back.
    pruned: HashMap<usize, models::Model>,
    /// The wear style chosen per card (model index -> variant), for every variation that offers it
    /// (findings/CS-wear-styles.md). Cleared with the chosen variations.
    style_sel: HashMap<usize, u32>,
    /// Where the pointer was when the strip opened, closed or switched: until it moves, what lies under it is not tried
    /// on (the cards under a still pointer may have moved). Canvas pixels.
    hover_hold: Option<(f32, f32)>,
    /// The pointer position of the previous update: a real move (not a still pointer) hands input to the mouse.
    last_pointer: Option<(f32, f32)>,
    /// How far above its top the grid may rest (0 or less): a strip closing above a card at the top of the grid is
    /// absorbed here so the card stays put; the next wheel scroll or list change glides it back to 0.
    scroll_floor: f32,
    pub(crate) pages: Pages,
    /// `capture_cache::state_key` the grid was last decided with (clothing without a capture is hidden).
    capture_seen: (usize, u64, u64),
    last_clothing_item: Option<u32>,
    /// The scroll the last drawn frame was laid out with (a glide moves `scroll` after layout, before the next input).
    scroll_drawn: f32,
    /// A card to keep where it is on screen across the next layout: (result index, its top before, design units).
    anchor: Option<(usize, f32)>,
    sent: Option<Piece>,
    pending_click: Option<(Piece, u64)>,
    pending_clean: bool,
    /// Pieces just kept and not yet confirmed by the host: (item, deadline ms). Cards show them worn at once.
    wear_pending: Vec<(u32, u64)>,
    /// Pieces the title would not wear: (item, note until ms). The card says so for a moment.
    wear_failed: Vec<(u32, u64)>,
    /// The last Random card pick and when waiting for it ends: the next Random waits until the preview copy draws it,
    /// the host refuses it, or the time is up (owner 12-17: fast Random clicks left pieces undrawn or combined).
    random_wait: Option<(u32, u64)>,
    /// A Random card press made while the last pick was still going on: run as soon as it is done (never dropped).
    random_card_queued: Option<String>,
    /// What the host's preview copy draws now (`set_copy_drawn`).
    copy_drawn: HashSet<u32>,
    /// The last keep names the character label ("WEARING <name>" for a moment): (name, until ms).
    wearing_name: Option<(String, u64)>,
    /// Something was kept and nothing took it off since: the character label reads WEARING when not previewing.
    wearing: bool,
    /// Wearing now shows every chip (owner 12-12: "+N more" turned on the per-tab "In this look" filter instead).
    pub(crate) wear_all: bool,
    /// Items the title now carries a twin of for the other body (add_items, owner 12-12: Beachy Waves on Jason).
    cross_fit: HashSet<u32>,
    /// Wear was answered and nothing changed since: the top pill reads Worn.
    worn_mark: bool,
    pub lead: LeadState,
    last_committed: Appearance,
    /// The committed look the result list was last built against: any change (a keep, take-off, undo, redo, reset,
    /// or the title's own) rebuilds the list (the "In this look" filter and the worn markers follow it).
    rebuilt_for: Appearance,
    /// The search text the variation preselection last ran for: a variation is preselected only when the search
    /// changes, never over a choice made since.
    preselected_for: String,
    start: Appearance,
    saved_dirty: Option<Gender>,
    applied_look: Option<Appearance>,
    pub(crate) note: Option<(String, Tone, u64)>,
    pub(crate) now: u64,
    anim: HashMap<u64, f32>,
    pub(crate) body: Gender,
    pub closed: bool,
    pub(crate) geo: Geo,
    pub(crate) view: View,
    pub scale: f32,
    last_page: Vec<Piece>,
    pub(crate) tooltip: Option<(String, f32, f32)>,
    peeking: bool,
    pub(crate) confirm_delete: Option<usize>,
    pub ui_scale: f32,
    /// `ui_scale = auto` (the DLL's default): the scale follows the backbuffer (theme::auto_ui_scale), `ui_scale` unused.
    pub ui_scale_auto: bool,
    pub(crate) controls: Controls,
    confirm_clear_until: u64,
    /// Drawing over the title: the centre stays transparent, no stand-in figure, and our own pointer is drawn.
    pub overlay: bool,
    /// The system cursor is shown over the title (owner 2026-12-10): no pointer of our own is drawn.
    pub system_cursor: bool,
    look_actions: Vec<Btn>,
    /// Pieces the player chose to keep (A, click, Enter on a fitting piece not yet worn), for the host to put on its
    /// preview character whatever the try-on backend made of the click (owner 2026-12-10: nothing kept in the title).
    kept: Vec<(u32, Option<u32>)>,
    /// None / Default changes for the host's copy, each one base change (pieces off, pieces on): `take_kind_changes`.
    kind_changes: Vec<(Vec<u32>, Vec<(u32, u32)>)>,
    /// The Fur tab's items (`set_fur`).
    fur: HashSet<u32>,
    /// Fur items the title did not show on the edited body (host `set_unshown_items`): marked, never hidden.
    unshown: HashSet<u32>,
    /// Items the title does not load by default (villain-wear-unavailable.tsv, `set_unavailable`): their cards are hidden
    /// unless `show_unavailable`, and never previewed.
    unavailable: HashSet<u32>,
    /// Pack-only items whose owner pack the host is loading / could not load (`set_pack_state`, findings/DW).
    pack_loading: HashSet<u32>,
    pack_failed: HashSet<u32>,
    /// The "Show unavailable" toggle (shown on a tab only while it holds such a card).
    pub(crate) show_unavailable: bool,
    /// The title's tint palettes for the Fur tab's zone colours (`set_fur_palettes`).
    fur_palettes: cac_core::fur_palette::PaletteTable,
    /// Per-lead zone colourways of Fur cards (findings/DX-colour-zones-live.md): the book, the lead the picker edits
    /// (None: an NPC target, no colourway), and whether the host has to take the book again.
    colourways: cac_core::colourway::ColourwayBook,
    colourway_lead: Option<cac_core::colourway::Lead>,
    colourways_dirty: bool,
    /// Per-part full-RGB material overrides (`c69879c5` Fox, `f253ef95` Cat) synced to `dll/src/mat_override.rs`.
    mat_overrides: cac_core::mat_override::MatOverrideBook,
    mat_overrides_dirty: bool,
    /// The title's default outfit of the edited lead (Default cards), when the host knows it; else their own start.
    default_outfit: Option<Vec<Piece>>,
    /// Pieces the player took off (click / A on a worn piece), for the host's character.
    removed: Vec<u32>,
    /// The worn chip hovered (its piece previewed off on the copy) and whether that changed since the host read it.
    wear_hover: (Option<u32>, bool),
    /// The piece a mouse rests on and since when (`HOVER_DWELL_MS`), and the dwell in use (0 = none: tests, pad).
    hover_dwell: Option<(Piece, u64)>,
    hover_dwell_ms: u64,
    /// General names the host gives worn pieces no catalog names ("Mandy's top"; `set_worn_labels`).
    worn_labels: std::collections::HashMap<u32, (String, String)>,
    pub(crate) mouse_px: Option<(f32, f32)>,
    // ---- camera (see the `impl App` block at the end of this file)
    section_cam: bool,
    /// Section camera input waiting for the host.
    section_out: SectionCamInput,
    drag_from: Option<(f32, f32)>,
    prev_down: bool,
    // ---- studio panel (see the studio panel block at the end of this file)
    panel: RefCell<StudioPanel>,
    panel_layout: RefCell<Option<PanelLayout>>,
    /// The static base layer (clear, stage backdrop, panel and rail with their shadows) as drawn last, and what it was drawn for.
    pub(crate) base: RefCell<Option<(BaseKey, Vec<u8>)>>,
    world: WorldStatusView,
    panel_open: bool,
    focus_target: FocusTarget,
    panel_actions: Vec<PanelAction>,
    studio_input: Option<cac_core::StudioSample>,
    // ---- model browser (see the model browser block at the end of this file)
    mbrowser: RefCell<ModelBrowser>,
    mb_layout: RefCell<Option<BrowserLayout>>,
    mb_open: bool,
    mb_actions: Vec<BrowserAction>,
    prompts: Vec<(Prompt, ConfirmButton)>,
    /// The last Wear asked for had outfit changes (`unworn`) to put on.
    wear_outfit: bool,
    /// A confirmed Wear the host has not taken yet.
    wear_asked: bool,
    /// The close request was answered: the host closes once it has taken any Wear ([`App::take_close`]).
    close_ready: bool,
    /// The look changed since the menu opened or since the last Wear (what a close asks about).
    unworn: bool,
    photo_spot_asked: bool,
    /// Export asked (name, look): `take_export`.
    export_asked: Option<(String, Appearance)>,
    /// Import asked: `take_import`.
    import_asked: bool,
    mb_state: AppearanceStateView,
    /// Who is played, AS THE HOST READ IT (never guessed; `Unknown` until the host says).
    read_protagonist: ModelProtagonist,
    /// External add-on toggle, edited character's model key (None = unknown, tab stays hidden), body, and name.
    addon_on: bool,
    addon_model: Option<u64>,
    addon_body: Option<Gender>,
    addon_name: String,
    /// The host enabled the Character screen's entry to the studio panel.
    studio_entry: bool,
    /// The Outfits chip's state as the host last gave it (None: the host lists no outfits, the chip is not shown).
    outfits: Option<cac_core::outfits::View>,
    // ---- who the menu edits (owner 12-11; see the target block at the end of this file)
    target_view: TargetView,
    /// The choice last asked (lit in the selector until the host says otherwise).
    target_asked: Choice,
    target_asks: Vec<TargetAsk>,
    /// Each lead's own menu state (undo, redo, saved looks), kept while the other is edited.
    lead_book: HashMap<Gender, LeadState>,
}

/// One lead's menu state while the other lead is edited (`App::set_edited_lead`).
#[derive(Clone, Default)]
pub struct LeadState {
    pub(crate) undo: Vec<Appearance>,
    pub(crate) redo: Vec<Appearance>,
    committed: Option<Appearance>,
    pub saved: Vec<(String, Appearance)>,
    pub(crate) look_sel: usize,
    pub(crate) look_name: String,
    pub(crate) baseline: Option<Appearance>,
    pub wore_this_session: bool,
    host_baseline: Option<HashSet<Piece>>,
}

impl LeadState {
    fn fit_looks(&mut self) {
        self.look_sel = self.look_sel.min(self.saved.len().min(LOOKS_SHOWN).saturating_sub(1));
        if self.look_name.trim().is_empty() || (self.baseline.is_none() && self.saved.iter().any(|(n, _)| *n == self.look_name)) {
            self.look_name = next_look_name(&self.saved);
        }
    }
}

/// The card's plate: the garment's picture area across the top of the card (design units, inset `CARD_PLATE_INSET`).
pub const CARD_PLATE_H: f32 = 140.0;
pub const CARD_PLATE_INSET: f32 = 8.0;
/// How far the text and chips sit below where they were before the plate (the plate replaced a 58-unit glyph row).
/// Rows of "Wearing now" chips before the rest folds into "+N" (owner 12-12: every worn piece listed, was 2).
const WEAR_ROWS: usize = 4;
/// Rows when "+N more" is open.
const WEAR_ROWS_ALL: usize = 12;
const CARD_SHIFT: f32 = CARD_PLATE_H + 2.0 * CARD_PLATE_INSET - 58.0;
/// Width of a top bar button shrunk to its icon on a narrow screen (its tooltip names it).
pub(crate) const ICON_BTN_W: f32 = 56.0;
/// Clothing card height (design units) and its variation chip row (UI-SPEC 4).
pub const CARD_H: f32 = 196.0 + CARD_SHIFT;
pub const CARD_CHIP_D: f32 = 24.0;
/// The band under the grid that holds the note about generated garment previews (only when the atlas has renders).
pub const RENDER_NOTE_H: f32 = 24.0;
/// The card picture (a baked item thumbnail): a square centred in the plate.
pub const THUMB_D: f32 = CARD_PLATE_H - 16.0;
/// Category art (a grey game icon for the whole category), centred on the plate's medallion.
pub const CAT_ART_D: f32 = 48.0;
/// The plate's medallion: a disc in the shown variation's colour or pattern.
pub const CARD_MEDALLION_R: f32 = 40.0;
pub const CARD_CHIP_STEP: f32 = 30.0;
pub const CARD_CHIP_X: f32 = 16.0;
pub const CARD_CHIP_Y: f32 = 150.0 + CARD_SHIFT;
/// Where a card's lines of text start (design units from the card's top): name, summary, variation name.
pub const CARD_NAME_Y: f32 = 58.0 + CARD_SHIFT;
pub const CARD_META_Y: f32 = 112.0 + CARD_SHIFT;
pub const CARD_LABEL_Y: f32 = 170.0 + CARD_SHIFT;

/// A card's plate (design units) for the card rect `r`.
pub fn card_plate(r: Rect) -> Rect {
    Rect::new(r.x + CARD_PLATE_INSET, r.y + CARD_PLATE_INSET, r.w - 2.0 * CARD_PLATE_INSET, CARD_PLATE_H)
}
const CARD_CHIP_MORE_W: f32 = 44.0;
/// The browser's search box height and a category chip's text inset (compact UI, owner 12-11: 56 and 18 before).
pub const SEARCH_H: f32 = 48.0;
/// The narrowest a clothing card gets before the grid keeps one column fewer.
pub const MIN_CARD_W: f32 = 196.0;
/// Maximum saved look slots per character model (Lucia / Jason).
pub const MAX_LOOKS_PER_LEAD: usize = 16;
/// Most saved looks the Looks screen lists (scrolled with `page_scrollbar`).
pub const LOOKS_SHOWN: usize = MAX_LOOKS_PER_LEAD;
pub const CHIP_PAD_X: f32 = 15.0;
/// The browser's toggles, in order; the fourth is laid out only on a tab holding an unavailable card.
pub const TOGGLE_LABELS: [&str; 4] = ["Fits my body", "In this look", "Show unnamed", "Show unavailable"];
/// The variation strip: colour swatch pitch (56-unit swatches), pattern tile pitch (104-unit tiles: patterns read at a
/// larger size), the heading above each section and the header row.
pub const SWATCH_STEP: f32 = 62.0;
pub const PATTERN_STEP: f32 = 120.0;
/// The header: the count and the shown variation's name (owner 2026-12-10: no item id / catalog line under it).
const STRIP_HEAD_H: f32 = 50.0;
const STRIP_SECTION_H: f32 = 28.0;

/// Colour swatches and pattern tiles per row of a strip `w` wide.
fn strip_cols(w: f32) -> (usize, usize) {
    let inner = w - 40.0;
    ((((inner + 6.0) / SWATCH_STEP).floor() as usize).max(1), (((inner + 8.0) / PATTERN_STEP).floor() as usize).max(1))
}

/// The strip for `m`, `w` wide: the header, a Colours section and a Patterns section (each only when it has
/// variations; the section headings only when both are there, owner 2026-12-10).
fn strip_height(solids: usize, pats: usize, w: f32) -> f32 {
    let (cc, pc) = strip_cols(w);
    let heads = if solids > 0 && pats > 0 { STRIP_SECTION_H } else { 0.0 };
    let mut h = STRIP_HEAD_H;
    if solids > 0 {
        h += heads + solids.div_ceil(cc) as f32 * SWATCH_STEP;
    }
    if pats > 0 {
        h += heads + pats.div_ceil(pc) as f32 * PATTERN_STEP;
    }
    h + 14.0
}

/// The strip's Style row (findings/CS-wear-styles.md): pill height, row pitch, gap between pills, text padding.
pub const STYLE_PILL_H: f32 = 40.0;
const STYLE_ROW_STEP: f32 = 48.0;
const STYLE_PILL_GAP: f32 = 8.0;
const STYLE_PILL_PAD: f32 = 32.0;

/// The Style row's pills for `labels` in a strip `w` wide: rects relative to the row's top left (inside the strip's
/// 20-unit margins), wrapped to as many rows as needed, and the row's height.
fn style_pills(tx: &Text, labels: &[String], w: f32) -> (Vec<Rect>, f32) {
    let inner = (w - 40.0).max(60.0);
    let (mut x, mut y) = (0.0f32, 0.0f32);
    let mut out = Vec::with_capacity(labels.len());
    for l in labels {
        let pw = (tx.measure(l, Weight::Semibold, T_CAPTION) + STYLE_PILL_PAD).clamp(72.0, inner);
        if x > 0.0 && x + pw > inner {
            x = 0.0;
            y += STYLE_ROW_STEP;
        }
        out.push(Rect::new(x, y, pw, STYLE_PILL_H));
        x += pw + STYLE_PILL_GAP;
    }
    let h = if out.is_empty() { 0.0 } else { y + STYLE_ROW_STEP };
    (out, h)
}

/// How far the pointer must move (canvas pixels) before what lies under it is tried on again after the grid moved
/// under it (a strip opened, closed or switched, or the wheel scrolled).
const HOVER_HOLD_PX: f32 = 4.0;
/// A mouse hover rests this long on a piece before its preview starts (owner 12-13).
pub const HOVER_DWELL_MS: u64 = 300;

#[derive(Clone, Debug)]
pub(crate) struct CharLayout {
    pub banner: Option<Rect>,
    pub mod_row: Rect,
    pub look_label: f32,
    pub looks: Vec<Rect>,
    pub ward_label: f32,
    pub ward: Vec<Rect>,
    pub ward_desc: Rect,
    pub commit: Rect,
    pub models: Rect,
    /// Present only while the host enabled the studio entry.
    pub studio: Option<Rect>,
    /// Who the menu edits: the label's baseline, the three choices, the two action slots and the status line.
    pub target_label: f32,
    pub target: Vec<Rect>,
    pub target_actions: [Rect; 2],
    pub target_note: Rect,
    /// Height of everything below the page view's top edge, scroll not included (the page scrolls by `content_h - view.h`).
    pub content_h: f32,
}

/// The narrowest a Models / Wardrobe Studio button may be before the two stack instead of sharing a row.
const ENTRY_MIN_W: f32 = 300.0;
/// Rows on the locked Body and Face screens.
pub(crate) const LOCKED_ROWS: usize = 8;

impl App {
    pub fn new(backend: Box<dyn Backend>, tx: Text, body: Gender) -> App {
        let view = backend.view();
        let backend_controls = backend.controls();
        let mut models = models::build(backend.catalog());
        // the None / Default cards of every chip (Modmee ui2, cac_core::wardrobe_reset)
        let resets = models::reset_cards(&models, backend.catalog(), "Your character", false);
        models.extend(resets);
        let start = view.committed.clone();
        let panel = StudioPanel::default();
        let world = crate::studio_bridge::panel_status(None, panel.selected());
        App {
            backend,
            tx: Some(tx),
            models,
            thumbs: None,
            tab: Tab::Clothing,
            category: None,
            search: String::new(),
            search_focus: false,
            rail_pick: None,
            fits_body: true,
            refused: std::collections::HashSet::new(),
            in_look: false,
            show_unnamed: false,
            host_worn: None,
            host_pairs: None,
            equipped_cache: RefCell::new(None),
            host_outfits: HashSet::new(),
            foreign_model: false,
            random_outfit_tried: Vec::new(),
            random_pool: Vec::new(),
            random_queued: false,
            model_tried: false,
            model_revert: false,
            random_dyes: (Vec::new(), 0),
            btn_flash: None,
            hidden: std::collections::HashSet::new(),
            results: vec![],
            cats: vec![],
            dirty: true,
            scroll: 0.0,
            scroll_target: 0.0,
            sb_drag: None,
            default_chip: true,
            page_follow: (Hit::None, 0, Tab::Character),
            focus: 0,
            cursor: Hit::Card(0),
            pad_grid_armed: false,
            device: Device::Mouse,
            wheel_cam: false,
            pad_style: PadStyle::Xbox,
            toggle_key: None,
            toggle_pad: Vec::new(),
            hit: Hit::None,
            strip_for: None,
            variant_sel: HashMap::new(),
            pruned: HashMap::new(),
            style_sel: HashMap::new(),
            hover_hold: Some((-1.0, -1.0)),
            last_pointer: None,
            scroll_floor: 0.0,
            pages: Pages::new(),
            capture_seen: (0, 0, 0),
            last_clothing_item: None,
            scroll_drawn: 0.0,
            anchor: None,
            sent: None,
            pending_click: None,
            pending_clean: false,
            wear_pending: Vec::new(),
            wear_failed: Vec::new(),
            random_wait: None,
            random_card_queued: None,
            copy_drawn: HashSet::new(),
            wearing_name: None,
            wearing: false,
            wear_all: false,
            cross_fit: HashSet::new(),
            worn_mark: false,
            lead: LeadState { look_name: "Look 01".into(), ..LeadState::default() },
            last_committed: start.clone(),
            rebuilt_for: start.clone(),
            preselected_for: String::new(),
            start,
            saved_dirty: None,
            applied_look: None,
            note: None,
            now: 0,
            anim: HashMap::new(),
            body,
            closed: false,
            geo: Geo::default(),
            view,
            scale: 1.0,
            last_page: vec![],
            tooltip: None,
            peeking: false,
            confirm_delete: None,
            ui_scale: 1.0,
            ui_scale_auto: false,
            controls: backend_controls,
            confirm_clear_until: 0,
            overlay: false,
            system_cursor: false,
            look_actions: Vec::new(),
            kept: Vec::new(),
            kind_changes: Vec::new(),
            fur: HashSet::new(),
            unshown: HashSet::new(),
            unavailable: HashSet::new(),
            pack_loading: HashSet::new(),
            pack_failed: HashSet::new(),
            show_unavailable: false,
            fur_palettes: Default::default(),
            colourways: Default::default(),
            colourway_lead: None,
            colourways_dirty: false,
            mat_overrides: Default::default(),
            mat_overrides_dirty: false,
            default_outfit: None,
            removed: Vec::new(),
            wear_hover: (None, false),
            hover_dwell: None,
            hover_dwell_ms: 0,
            worn_labels: std::collections::HashMap::new(),
            mouse_px: None,
            section_cam: false,
            section_out: SectionCamInput::default(),
            drag_from: None,
            prev_down: false,
            panel: RefCell::new(panel),
            panel_layout: RefCell::new(None),
            base: RefCell::new(None),
            world,
            panel_open: false,
            focus_target: FocusTarget::Browser,
            panel_actions: vec![],
            studio_input: None,
            mbrowser: RefCell::new(ModelBrowser::new(&ModelCatalog::new())),
            mb_layout: RefCell::new(None),
            mb_open: false,
            mb_actions: vec![],
            prompts: Vec::new(),
            wear_outfit: false,
            wear_asked: false,
            close_ready: false,
            unworn: false,
            photo_spot_asked: false,
            export_asked: None,
            import_asked: false,
            mb_state: AppearanceStateView::default(),
            read_protagonist: ModelProtagonist::Unknown,
            addon_on: false,
            addon_model: None,
            addon_body: None,
            addon_name: String::new(),
            studio_entry: false,
            outfits: None,
            target_view: TargetView::default(),
            target_asked: Choice::Me,
            target_asks: Vec::new(),
            lead_book: HashMap::new(),
        }
    }

    /// The Outfits chip of the Clothing tab (owner 12-10, findings/CR-outfits.md): whole outfits for the edited body,
    /// as the host read them. The cards are listed under their own chip only (and in a search), not under All.
    pub fn set_outfits(&mut self, v: cac_core::outfits::View) {
        if self.outfits.as_ref() == Some(&v) {
            return;
        }
        // outfit cards are always the last models: those of the old view go, the new ones are added
        // (keep synthetic Fur suit presets which share the "Outfits" chip name on the Fur tab)
        self.restore_pruned();
        self.models.retain(|m| !models::is_outfit_category(&m.category) || m.items.iter().any(|&i| cac_core::mat_override::preset_of(i).is_some()));
        let first = self.models.len();
        // the grid may still list cards of the old view until it rebuilds: a shorter new view left those numbers past
        // the end (owner 12-16: the menu thread panicked and the title took the pad)
        self.results.retain(|&m| m < first);
        self.focus = self.focus.min(self.results.len().saturating_sub(1));
        self.variant_sel.retain(|m, _| *m < first);
        self.style_sel.retain(|m, _| *m < first);
        if self.strip_for.is_some_and(|m| m >= first) {
            self.strip_for = None;
        }
        self.models.extend(models::outfit_models(&v));
        self.outfits = Some(v);
        self.invalidate();
    }

    /// The Outfits chip's state (tests).
    pub fn outfits_view(&self) -> Option<&cac_core::outfits::View> {
        self.outfits.as_ref()
    }

    pub fn area(&self) -> Option<Area> {
        match self.tab {
            Tab::Clothing => Some(Area::Clothing),
            Tab::Hair => Some(Area::Hair),
            Tab::Makeup => Some(Area::Makeup),
            Tab::Headwear => Some(Area::Headwear),
            Tab::Accessories => Some(Area::Accessories),
            Tab::Tattoos => Some(Area::Tattoos),
            Tab::Addon => Some(Area::Addon),
            Tab::Fur => Some(Area::Fur),
            _ => None,
        }
    }

    fn px(&self, r: Rect) -> (f32, f32) {
        ((r.x + r.w / 2.0) * self.scale, (r.y + r.h / 2.0) * self.scale)
    }

    fn to_design(&self, p: Option<(f32, f32)>) -> Option<(f32, f32)> {
        p.map(|(x, y)| (x / self.scale, y / self.scale))
    }

    pub fn pos(&self, h: Hit) -> Option<(f32, f32)> {
        let rect = match h {
            Hit::Browser(t) if self.mb_open && self.model_confirm_focus().is_none() => self.browser_spots().rect(t),
            Hit::Studio(t) if self.panel_open => self.studio_spots().rect(t),
            _ => self.geo.spots.rect(h),
        };
        rect.map(|r| self.px(r))
    }

    pub fn chip_named(&self, name: &str) -> Hit {
        let i = if name == "All" { Some(self.cats.len()) } else { self.cats.iter().position(|c| c.0 == name) };
        i.map_or(Hit::None, Hit::Chip)
    }

    pub fn cursor(&self) -> Hit {
        match self.cursor {
            Hit::Card(_) => Hit::Card(self.focus),
            c => c,
        }
    }

    /// The result index of the card whose variations are open.
    pub fn strip_card(&self) -> Option<usize> {
        self.strip_for.and_then(|m| self.results.iter().position(|&x| x == m))
    }

    pub fn geo_has_strip(&self) -> bool {
        self.geo.strip.is_some()
    }

    pub fn visible_card_count(&self) -> usize {
        self.geo.cards.len()
    }

    /// Test hook: the layout last computed (design units).
    /// What the pointer is over now, and where (design units), for the host's click log (owner 12-10 run 12: mouse
    /// clicks on a chip and drags on the scrollbar did nothing in the title while the harness works).
    pub fn hit_debug(&self) -> String {
        let m = self.to_design(self.mouse_px);
        format!("{:?} at {:?} scale {:.3} sb_drag {:?}", self.hit, m, self.scale, self.sb_drag)
    }

    pub fn geo(&self) -> &Geo {
        &self.geo
    }
    /// Test hook: the studio panel's layout as last drawn.
    pub fn studio_panel_layout(&self) -> Option<PanelLayout> {
        self.panel_layout.borrow().clone()
    }
    pub fn controls_inside_panel(&self) -> bool {
        self.geo.spots.0.iter().filter(|(h, _)| matches!(h, Hit::Ctl(_))).all(|(_, r)| r.x >= self.geo.panel.x && r.right() <= self.geo.panel.right() && r.y >= self.geo.panel.y && r.bottom() <= self.geo.panel.bottom())
    }
    /// The tab highlighted on the rail and not opened yet.
    pub fn rail_pick(&self) -> Option<Tab> {
        self.rail_pick
    }
    /// The body the "Fits my body" filter uses: the DLL sets it from the protagonist that loaded (Jason or Lucia).
    /// The controller in use names its buttons this way (the host reads the pad's maker).
    /// The loaded protagonist's name and pronouns (subject, object) for the Character screen's wording.
    pub(crate) fn who(&self) -> (&'static str, &'static str, &'static str) {
        if self.body == Gender::Male { ("Jason", "he", "him") } else { ("Lucia", "she", "her") }
    }

    pub fn set_pad_style(&mut self, style: PadStyle) {
        self.pad_style = style;
    }

    pub fn set_toggle_binding(&mut self, key: Option<String>, pad: Vec<PadButton>) {
        self.toggle_key = key;
        self.toggle_pad = pad;
    }

    pub fn set_body(&mut self, body: Gender) {
        if self.body != body {
            self.body = body;
            self.rebuild();
        }
    }

    pub fn fits_body_on(&self) -> bool {
        self.fits_body
    }
    pub fn look_selected(&self) -> usize {
        self.lead.look_sel
    }
    /// Swatches laid out in the open strip, and the strip's variations (all of them are laid out: it never pages).
    pub fn strip_counts(&self) -> (usize, usize) {
        (self.geo.swatches.len(), self.geo.strip_model.map_or(0, |m| self.models[m].items.len()))
    }
    pub fn wear_item(&self, i: usize) -> Option<u32> {
        self.geo.wear.get(i).map(|(p, _)| p.item)
    }
    pub fn wear_counts(&self) -> (usize, usize) {
        (self.geo.wear.len(), self.geo.wear_more.map_or(0, |m| m.0))
    }
    pub fn strip_inside_panel(&self) -> bool {
        self.geo.swatches.iter().all(|(_, r)| r.right() <= self.geo.panel.right())
    }

    pub fn note_text(&self) -> Option<&str> {
        self.note.as_ref().map(|n| n.0.as_str())
    }

    pub fn focus_index(&self) -> usize {
        self.focus
    }

    pub fn result_count(&self) -> usize {
        self.results.len()
    }

    pub fn result_name(&self, idx: usize) -> Option<&str> {
        self.results.get(idx).map(|&m| self.models[m].name.as_str())
    }

    /// The studio closed (or lost input): any trial is dropped, the session restores the committed look.
    pub fn on_close(&mut self) {
        self.backend.send(TryOnInput::Interrupt(cac_core::Interrupt::MenuClosed));
        self.model_revert |= std::mem::take(&mut self.model_tried);
        self.unworn = false;
        self.close_ready = false;
        self.sent = None;
        self.pending_click = None;
        self.peeking = false;
        self.search_focus = false;
        self.rail_pick = None;
        self.pad_grid_armed = false;
        self.hover_hold = Some((-1.0, -1.0));
        // Never reopen Wear stuck on the Add-on tab (which may alter preview outfit state on entry).
        if self.tab == Tab::Addon {
            self.set_tab(Tab::Clothing);
        }
        self.hit = Hit::None;
        self.mouse_px = None;
        if self.target_confirm_open().is_some() {
            self.note("Nothing created or switched: the menu closed.", Tone::Neutral);
        }
        self.prompts.retain(|(p, _)| matches!(p, Prompt::Model(_)));
        self.target_asked = Choice::Me;
        self.release_pages();
        cac_body_pure::haircol::ui_drop_trial();
        // the preview copy stops animating (the DLL also stops it when the copy goes)
        crate::anims_panel::apply(crate::anims_panel::Act::Stop);
    }

    pub fn status_view(&self) -> &View {
        &self.view
    }

    // ---- model and piece helpers

    fn drop_equipped_cache(&self) {
        *self.equipped_cache.borrow_mut() = None;
    }

    fn equipped_items(&self) -> Arc<HashSet<u32>> {
        if let Some(c) = self.equipped_cache.borrow().as_ref() {
            return c.clone();
        }
        let set = Arc::new(self.build_equipped_items());
        *self.equipped_cache.borrow_mut() = Some(set.clone());
        set
    }

    fn build_equipped_items(&self) -> HashSet<u32> {
        let mut set: HashSet<u32> = match &self.host_worn {
            Some(w) => w.clone(),
            None => self.view.committed.outfit.pieces().iter().map(|p| p.item).collect(),
        };
        // a keep shows worn at once, before the host confirms it
        set.extend(self.wear_pending.iter().map(|w| w.0));
        // a fur piece is worn as its twin for the body's rig (owner 12-12: a second click did not take fur off, the
        // clicked card's id was not the worn twin's): either piece of a worn pair reads worn
        let twins: Vec<u32> = set.iter().filter_map(|&i| cac_core::fur::twin(i)).collect();
        set.extend(twins);
        set
    }

    /// The host says the title would not wear `item` (takeover_skip / takeover_misfit / takeover_preview_missing):
    /// the card goes back to not worn and says so.
    pub fn report_wear_refused(&mut self, item: u32) {
        if self.random_wait.is_some_and(|w| w.0 == item) {
            self.random_wait = None;
        }
        if self.wear_pending.iter().any(|w| w.0 == item) {
            self.fail_wear(item);
        }
    }

    fn fail_wear(&mut self, item: u32) {
        // a random outfit the character refused: another of its own, up to 3 tries
        let reroll = self.random_outfit_tried.last() == Some(&item) && self.random_outfit_tried.len() < 3;
        self.wear_pending.retain(|w| w.0 != item);
        self.drop_equipped_cache();
        if self.wear_failed.len() < 16 {
            self.wear_failed.push((item, self.now + 4000));
        }
        if self.wear_pending.is_empty() {
            self.wearing = false;
            self.wearing_name = None;
        }
        self.dirty = true;
        if reroll {
            self.random_own_outfit();
        }
    }

    /// Confirms or times out the pending keeps. Called every frame.
    fn resolve_wear(&mut self) {
        // a Random press held back by the last pick goes ahead once that one is done
        if let Some(chip) = self.random_card_queued.take() {
            self.random_card(&chip);
        }
        self.wear_failed.retain(|f| f.1 > self.now);
        if self.wear_pending.is_empty() {
            return;
        }
        let now = self.now;
        let hosted = self.host_worn.is_some();
        self.drop_equipped_cache();
        let pending = std::mem::take(&mut self.wear_pending);
        for (item, deadline) in pending {
            let confirmed = if hosted {
                let preset_worn = cac_core::mat_override::preset_of(item).is_some_and(|p| {
                    self.host_worn.as_ref().is_some_and(|w| w.contains(&p.mask) || p.zone_items.iter().any(|z| w.contains(z)))
                });
                preset_worn || self.host_worn.as_ref().is_some_and(|w| w.contains(&item)) || self.host_outfits.contains(&item)
            } else {
                self.view.committed.outfit.pieces().iter().any(|p| p.item == item)
            };
            let tried = matches!(&self.view.status, TryOnStatus::Failed(q) if q.item == item);
            if confirmed {
                self.dirty = true;
            } else if tried || now >= deadline {
                // no host (or a look the menu cannot see) never counts a timeout as a refusal
                if tried || hosted {
                    self.wear_pending.push((item, deadline));
                    self.fail_wear(item);
                } else {
                    self.dirty = true;
                }
            } else {
                self.wear_pending.push((item, deadline));
            }
        }
        self.drop_equipped_cache();
    }

    /// Any change that takes the look off the "just worn" states (undo, redo, reset, None / Default, take off).
    fn wear_state_reset(&mut self) {
        self.unworn = true;
        self.wear_pending.clear();
        self.drop_equipped_cache();
        self.wearing = false;
        self.wearing_name = None;
        self.worn_mark = false;
    }

    pub(crate) fn equipped_items_has(&self, item: u32) -> bool {
        self.equipped_items().contains(&item)
    }

    /// The label state is on and `item` is worn (a previewed worn piece reads WEARING, not TRYING ON).
    pub(crate) fn wearing_item(&self, item: u32) -> bool {
        self.wearing && self.equipped_items().contains(&item)
    }

    /// The title shows a try-on of a piece that is not worn (a worn piece under the pointer is not a trial).
    pub(crate) fn trying_other(&self) -> bool {
        match &self.view.status {
            TryOnStatus::Previewing(p) | TryOnStatus::Loading(p) => !self.equipped_items().contains(&p.item),
            _ => false,
        }
    }

    /// The text under the character's name for the keep state: None when nothing was kept (or it is previewing).
    pub fn character_wear_label(&self) -> Option<String> {
        if !self.wearing || self.trying_other() {
            return None;
        }
        Some(match &self.wearing_name {
            Some((n, until)) if *until > self.now => format!("WEARING {n}"),
            _ => "WEARING".to_string(),
        })
    }

    /// The state pill beside the look name: Draft, Changed, Saved or Worn.
    pub fn look_chip(&self) -> (&'static str, Tone) {
        if self.worn_mark {
            ("Worn", Tone::Good)
        } else if self.lead.baseline.is_none() && !self.changed() {
            ("Draft", Tone::Neutral)
        } else if self.changed() {
            ("Changed", Tone::Active)
        } else {
            ("Saved", Tone::Good)
        }
    }

    /// Result card `idx` shows the worn state (tests and the host).
    pub fn card_worn(&self, idx: usize) -> bool {
        self.results.get(idx).is_some_and(|&m| self.equipped_variant(m).is_some())
    }

    /// The short note of result card `idx` after the title would not wear it.
    pub fn card_wear_note(&self, idx: usize) -> Option<&'static str> {
        self.results.get(idx).and_then(|&m| self.wear_fail_note(m))
    }

    pub(crate) fn wear_fail_note(&self, m: usize) -> Option<&'static str> {
        self.wear_failed.iter().any(|f| self.models[m].items.contains(&f.0)).then_some("Couldn't wear this")
    }

    /// The host's own record of what the edited character wears (the takeover's base look: the player's outfit plus
    /// every keep). Cards show those as worn (owner 12-10 run 12: a kept mask "didn't stay highlighted").
    /// True when a catalog names `item` (the host names the rest with `set_worn_labels`).
    pub fn names_item(&self, item: u32) -> bool {
        self.backend.catalog().get(item).is_some_and(|i| !i.name.is_empty())
    }

    /// General names for uncatalogued worn pieces (item, name, the catalog category of their slot), replacing the
    /// last set. Only these uncatalogued pieces get a chip.
    pub fn set_worn_labels(&mut self, labels: Vec<(u32, String, String)>) {
        self.dirty |= set_if_changed(&mut self.worn_labels, labels.into_iter().map(|(i, n, c)| (i, (n, c))).collect());
    }

    /// A worn chip's name: the catalog's, the host's general one, or the item id.
    pub(crate) fn worn_label(&self, item: u32) -> String {
        match self.backend.catalog().get(item).map(|i| i.name.clone()).filter(|n| !n.is_empty()) {
            Some(n) => n,
            None => self.worn_labels.get(&item).map(|l| l.0.clone()).unwrap_or_else(|| worn_name(self.backend.catalog(), item)),
        }
    }

    /// What the host's preview copy draws now: a Random card pick waits for its piece here.
    pub fn set_copy_drawn(&mut self, items: impl IntoIterator<Item = u32>) {
        self.copy_drawn = items.into_iter().collect();
    }

    pub fn set_host_worn(&mut self, items: Option<Vec<u32>>) {
        let set = items.map(|v| v.into_iter().collect::<HashSet<u32>>());
        if set.is_none() {
            self.host_pairs = None;
        }
        if set != self.host_worn {
            self.host_worn = set;
            self.drop_equipped_cache();
            self.dirty = true;
        }
    }

    /// Live worn `(item, pack)` pairs from the host: updates both `host_worn` and `host_pairs`.
    pub fn set_host_worn_pairs(&mut self, pairs: Option<Vec<Piece>>) {
        let items = pairs.as_ref().map(|v| v.iter().map(|p| p.item).collect());
        self.set_host_worn(items);
        if self.host_pairs != pairs {
            self.host_pairs = pairs;
            self.dirty = true;
        }
    }

    /// Populates saved looks for `lead` (either the active lead or its stored `LeadState` slot) without marking dirty.
    pub fn set_saved_looks(&mut self, lead: Gender, looks: Vec<(String, Appearance)>) {
        let current = lead == self.body;
        let st = if current { &mut self.lead } else { self.lead_book.entry(lead).or_default() };
        st.saved = looks;
        st.fit_looks();
        if current {
            self.confirm_delete = None;
            self.dirty = true;
        }
    }

    /// Returns the lead and full saved-looks list once after a save, delete or import so the host can persist it.
    pub fn take_saved_dirty(&mut self) -> Option<(Gender, Vec<(String, Appearance)>)> {
        let lead = self.saved_dirty.take()?;
        let st = if lead == self.body { Some(&self.lead) } else { self.lead_book.get(&lead) };
        Some((lead, st.map_or_else(Vec::new, |st| st.saved.clone())))
    }

    /// Returns a saved look applied from the Looks tab once so the host can dress it on the preview character.
    pub fn take_applied_look(&mut self) -> Option<Appearance> {
        self.applied_look.take()
    }

    /// The played model is not a player rig: wardrobe cards are greyed with a note (`foreign_note`).
    pub fn set_foreign_model(&mut self, on: bool) {
        self.dirty |= set_if_changed(&mut self.foreign_model, on);
    }

    /// A random hair colour on the copy (kept with Keep like any hair colour).
    fn random_hair_colour(&mut self) {
        let seed = time_seed();
        let rnd = |k: u64, n: u64| cac_core::wardrobe_reset::random_index(n as usize, seed ^ k).unwrap_or(0) as i32;
        // one of the title's hair colours (the hair panel's deck); a free colour only when the palette is not loaded
        let deck: Vec<[u8; 3]> = self.fur_palettes.hair_deck().into_iter().flat_map(|(_, v)| v).map(|s| s.mid).collect();
        let hair = match deck.get(rnd(10, deck.len().max(1) as u64) as usize) {
            Some(c) => {
                let (h, s, v) = cac_body_pure::haircol::hsv(c[0], c[1], c[2]);
                cac_body_pure::haircol::HairCol { h, s, v, ..Default::default() }
            }
            None => cac_body_pure::haircol::HairCol { h: rnd(11, 360), s: 25 + rnd(12, 70), v: 20 + rnd(13, 75), ..Default::default() },
        };
        let _ = cac_body_pure::haircol::ui_try(0, hair);
    }

    /// One of the character's own outfits at random (never a fur suit preset, never one the title refused this time).
    fn random_own_outfit(&mut self) {
        let pool: Vec<usize> = (0..self.models.len())
            .filter(|&m| {
                let x = &self.models[m];
                models::is_outfit_category(&x.category)
                    && x.items.first().is_some_and(|&i| i != cac_core::outfits::PLACEHOLDER && cac_core::mat_override::preset_of(i).is_none())
                    && !self.random_outfit_tried.contains(&x.items[0])
            })
            .collect();
        match cac_core::wardrobe_reset::random_index(pool.len(), time_seed()).map(|i| pool[i]) {
            Some(m) => {
                let p = self.piece_for(m, None);
                self.random_outfit_tried.push(p.item);
                self.request_commit(p, m, false);
            }
            None if self.random_outfit_tried.is_empty() => self.note("This character can't wear player clothing", Tone::Neutral),
            None => self.note("This character refused its outfits", Tone::Neutral),
        }
    }

    /// The note of a wardrobe card the played (non-player) model cannot wear; None for outfit cards (the model's own
    /// looks), model cards and every card while a player rig is played.
    pub fn foreign_note(&self, m: usize) -> Option<&'static str> {
        let model = &self.models[m];
        (self.foreign_model && model.note.is_none() && !models::is_outfit_category(&model.category) && !models::is_reset_card(model)).then_some("This character can't wear player clothing")
    }

    /// The outfit cards (ids) whose look is the host's base now: they show as worn like item cards.
    pub fn set_host_outfits(&mut self, ids: Vec<u32>) {
        self.dirty |= set_if_changed(&mut self.host_outfits, ids.into_iter().collect());
    }

    pub(crate) fn equipped_variant(&self, m: usize) -> Option<usize> {
        let set = self.equipped_items();
        self.models[m].items.iter().position(|i| set.contains(i) || self.host_outfits.contains(i))
    }

    /// The card's selected variation: the one chosen (chip, keys, a search that matched it), else the worn one, else the
    /// first. Hover, try-on and keep all use the exact item id of this variation.
    pub(crate) fn variant_of(&self, m: usize) -> usize {
        let items = &self.models[m].items;
        // with nothing chosen, the first variation the title loads (a card whose first one is hidden, owner 12-17)
        let first = || if self.show_unavailable { 0 } else { items.iter().position(|i| !self.unavailable.contains(i)).unwrap_or(0) };
        self.variant_sel.get(&m).copied().or_else(|| self.equipped_variant(m)).unwrap_or_else(first).min(items.len() - 1)
    }

    /// The selected variation of result card `idx` (tests and the host).
    pub fn selected_variant(&self, idx: usize) -> Option<(usize, u32, String)> {
        let &m = self.results.get(idx)?;
        let v = self.variant_of(m);
        Some((v, self.models[m].items[v], self.models[m].variants[v].clone()))
    }

    /// The item ids of result card `idx`, one per variation, in order.
    pub fn card_items(&self, idx: usize) -> Option<&[u32]> {
        self.results.get(idx).map(|&m| self.models[m].items.as_slice())
    }

    /// The small note of result card `idx` ("Not loaded in this title", "Won\'t show on this body", ...), as `fur_note`.
    pub fn card_note(&self, idx: usize) -> Option<&'static str> {
        self.results.get(idx).and_then(|&m| self.fur_note(m))
    }

    /// Switch the chip row to All, the last chip (tests and scripted drivers: a tab opens on its first chip).
    pub fn choose_all_chip(&mut self) {
        self.set_category(None);
    }

    /// The chips in display order: the categories, then "All" last (tests).
    pub fn chip_names(&self) -> Vec<String> {
        self.cats.iter().map(|c| c.0.clone()).chain(std::iter::once("All".to_string())).collect()
    }

    /// Canvas-pixel centre of variation chip `v` on result card `idx`, when it is laid out.
    /// The category filter in force (`None` = all).
    pub fn current_category(&self) -> Option<&str> {
        self.category.as_deref()
    }

    /// A visible card's rectangle in canvas pixels (tests: where its picture and chips are drawn).
    /// The rail shows icons only (see `compute_geo`).
    pub fn rail_compact(&self) -> bool {
        self.geo.rail.w < RAIL_W - 0.5
    }

    pub fn card_rect(&self, idx: usize) -> Option<Rect> {
        self.geo.cards.iter().find(|(i, _)| *i == idx).map(|(_, r)| Rect::new(r.x * self.scale, r.y * self.scale, r.w * self.scale, r.h * self.scale))
    }

    /// The square a card's picture fills, in canvas pixels (the centre of the plate).
    pub fn card_picture_rect(&self, idx: usize) -> Option<Rect> {
        self.geo.cards.iter().find(|(i, _)| *i == idx).map(|(_, r)| {
            let p = card_plate(*r);
            let s = self.scale;
            Rect::new((p.x + (p.w - THUMB_D) / 2.0) * s, (p.y + (p.h - THUMB_D) / 2.0) * s, THUMB_D * s, THUMB_D * s)
        })
    }

    /// Current canvas pixels per design unit (tests and scripted drivers).
    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn search_focused(&self) -> bool {
        self.search_focus
    }

    pub(crate) fn piece_for(&self, m: usize, variant: Option<usize>) -> Piece {
        let v = variant.unwrap_or_else(|| self.variant_of(m));
        let item = self.models[m].items[v.min(self.models[m].items.len() - 1)];
        Piece { item, pack: self.style_var_of(m, item) }
    }

    // ---- wear styles (findings/CS-wear-styles.md)

    /// The wear styles of an item (two or more, else empty): `villain-wear-styles.tsv` through the catalog.
    pub fn styles_of(&self, item: u32) -> Vec<cac_core::Style> {
        self.backend.catalog().styles().styles(item).to_vec()
    }

    fn has_styles(&self, item: u32) -> bool {
        !self.backend.catalog().styles().styles(item).is_empty()
    }

    /// A card opens a strip: it has variations, wear styles, or (on the Fur tab) colour zones.
    pub(crate) fn opens_strip(&self, m: usize) -> bool {
        let model = &self.models[m];
        model.items.len() > 1
            || model.items.iter().any(|&i| self.has_styles(i))
            || (self.tab == Tab::Fur && self.results.iter().position(|&x| x == m).and_then(|i| self.card_zone_item(i)).is_some())
    }

    /// The style chosen on card `m` for `item`, when the item offers it.
    pub fn chosen_style(&self, m: usize, item: u32) -> Option<u32> {
        self.style_sel.get(&m).copied().filter(|&v| self.backend.catalog().styles().offers(item, v))
    }

    /// The style chosen for an item on its card (the host passes it to the title with the pick).
    pub fn chosen_style_of_item(&self, item: u32) -> Option<u32> {
        let m = self.models.iter().position(|x| x.items.contains(&item))?;
        self.chosen_style(m, item)
    }

    /// The variant `item` is tried on and kept with: the style chosen on its card, else the one the look wears it in,
    /// else the default.
    pub(crate) fn style_var_of(&self, m: usize, item: u32) -> u32 {
        self.chosen_style(m, item)
            .or_else(|| self.view.committed.outfit.pieces().iter().find(|p| p.item == item).map(|p| p.pack).filter(|&v| v != 0))
            .unwrap_or(cac_core::DEFAULT_PACK)
    }

    /// The item the open strip's Style row is for: the card's selected variation (the pad's walk selects as it goes;
    /// a hovered swatch does not move the row under the pointer), only when it has styles.
    pub(crate) fn style_row_item(&self, m: usize) -> Option<u32> {
        let model = &self.models[m];
        let item = model.items[self.variant_of(m).min(model.items.len() - 1)];
        self.has_styles(item).then_some(item)
    }

    /// The style index shown as current in the Style row for `item` on card `m` (chosen, else worn, else the first).
    pub fn current_style(&self, m: usize, item: u32) -> Option<usize> {
        self.backend.catalog().styles().style_index(item, self.style_var_of(m, item)).or(Some(0)).filter(|_| self.has_styles(item))
    }

    /// The strip's Style row of result card `idx` (tests and the host): (item, labels, current style index).
    pub fn style_row(&self, idx: usize) -> Option<(u32, Vec<String>, usize)> {
        let &m = self.results.get(idx)?;
        if self.strip_for != Some(m) {
            return None;
        }
        let item = self.style_row_item(m)?;
        let labels = self.styles_of(item).into_iter().map(|s| s.label).collect();
        Some((item, labels, self.current_style(m, item).unwrap_or(0)))
    }

    /// The piece of card `m`'s shown style-row item in style `k`.
    fn style_piece(&self, m: usize, k: usize) -> Option<Piece> {
        let item = self.style_row_item(m)?;
        let st = self.styles_of(item);
        st.get(k).map(|s| Piece { item, pack: s.var })
    }

    /// A Style pill was clicked or A was pressed on it: the style is chosen for the card and the piece kept in it.
    fn commit_style(&mut self, m: usize, k: usize) {
        let Some(p) = self.style_piece(m, k) else { return };
        self.style_sel.insert(m, p.pack);
        if let Some(v) = self.models[m].items.iter().position(|&i| i == p.item) {
            self.variant_sel.insert(m, v);
        }
        self.request_commit(p, m, true);
    }

    pub(crate) fn fits(&self, m: usize) -> bool {
        let model = &self.models[m];
        // fur items are unisex (owner 12-11): on both bodies, whatever the title's fit answer (the takeover uses the
        // other rig's twin or puts the piece on anyway)
        if model.items.iter().any(|i| self.fur.contains(i) || self.cross_fit.contains(i)) {
            return true;
        }
        // External add-on presets are synthetic ids, not game items: they fit both bodies.
        if model.items.iter().all(|i| cac_core::addon::is_preset(*i)) {
            return true;
        }
        model.gender.fits(self.body) && !model.items.iter().all(|i| self.refused.contains(i))
    }

    /// The items the title refused for the loaded body (replaces the previous set; the grid rebuilds).
    pub fn set_refused(&mut self, items: impl IntoIterator<Item = u32>) {
        self.refused = items.into_iter().collect();
        self.dirty = true;
    }

    pub(crate) fn model_of_piece(&self, p: Piece) -> Option<usize> {
        self.models.iter().position(|m| m.items.contains(&p.item))
    }

    /// Puts every card's taken-out variations back (`prune_hidden_variations`).
    fn restore_pruned(&mut self) {
        for (i, m) in std::mem::take(&mut self.pruned) {
            if i < self.models.len() {
                self.models[i] = m;
                self.variant_sel.remove(&i);
            }
        }
    }

    /// Variations the host hides on this body (not drawn per the card capture, dropped, left off) leave their cards
    /// entirely: no swatch, no hover, no strip, no Random (owner 12-17: "they should be ENTIRELY hidden"). A worn one
    /// stays so it can be taken off; "Show unnamed" puts them all back. A card with every variation hidden is hidden
    /// whole (`is_hidden`).
    fn prune_hidden_variations(&mut self) {
        self.restore_pruned();
        if self.show_unnamed || self.hidden.is_empty() {
            return;
        }
        let worn = self.equipped_items();
        for i in 0..self.models.len() {
            let m = &self.models[i];
            if models::is_reset_card(m) || !m.items.iter().any(|x| self.hidden.contains(x)) {
                continue;
            }
            let keep: Vec<usize> = (0..m.items.len()).filter(|&v| !self.hidden.contains(&m.items[v]) || worn.contains(&m.items[v])).collect();
            if keep.is_empty() || keep.len() == m.items.len() {
                continue;
            }
            let mut n = m.clone();
            n.items = keep.iter().map(|&v| m.items[v]).collect();
            n.variants = keep.iter().map(|&v| m.variants[v].clone()).collect();
            n.kinds = keep.iter().map(|&v| m.kinds[v]).collect();
            n.hay = keep.iter().map(|&v| m.hay[v].clone()).collect();
            let old = std::mem::replace(&mut self.models[i], n);
            self.pruned.insert(i, old);
            self.variant_sel.remove(&i);
        }
    }

    fn rebuild(&mut self) {
        self.prune_hidden_variations();
        let Some(area) = self.area() else {
            self.results.clear();
            self.dirty = false;
            return;
        };
        let words: Vec<String> = self.search.split_whitespace().map(|w| w.to_lowercase()).collect();
        let exact_id = exact_item_id(&self.search);
        self.rebuilt_for = self.view.committed.clone();
        let fresh_search = self.search != self.preselected_for;
        self.preselected_for = self.search.clone();
        let set = self.equipped_items();
        // chips (owner 2026-12-10): counted on the tab as filtered (body, unnamed), before the look and search filters
        // so they hold still while typing; one with fewer than MIN_CHIP_CARDS cards is listed under "Other"
        let listed = |i: usize, m: &models::Model| {
            self.in_area(m, area) && !(self.fits_body && !self.fits(i)) && !(m.unnamed && !self.show_unnamed) && !self.is_hidden(m) && !self.unavailable_hidden(m)
        };
        let mut chip_n: HashMap<String, usize> = HashMap::new();
        for (i, m) in self.models.iter().enumerate() {
            if listed(i, m) && !models::is_reset_card(m) {
                *chip_n.entry(models::area_chip(area, &m.category, &m.name)).or_default() += 1;
            }
        }
        let chip = |m: &models::Model| -> String {
            let c = models::area_chip(area, &m.category, &m.name);
            if area != Area::Addon && area != Area::Makeup && !models::is_outfit_category(&c) && chip_n.get(&c).copied().unwrap_or(0) < models::MIN_CHIP_CARDS { models::OTHER_CHIP.to_string() } else { c }
        };
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut per_cat: Vec<(usize, bool)> = Vec::new();
        let mut preselect: Vec<(usize, usize)> = Vec::new();
        for (i, m) in self.models.iter().enumerate() {
            if !listed(i, m) {
                continue;
            }
            // None / Default (Modmee ui2): the first two cards of their own chip, never under All, in a search or the look
            if models::is_reset_card(m) {
                if words.is_empty() && !self.in_look && self.category.as_deref() == Some(models::chip_of(&m.category, &m.name).as_str()) {
                    per_cat.push((i, true));
                }
                continue;
            }
            // Add-on tab: only the edited body's own items (or unisex items), when the add-on gate allows it.
            if area == Area::Addon && ((m.gender != self.addon_body.unwrap_or(self.body) && m.gender != Gender::Any) || !self.addon_visible()) {
                continue;
            }
            if self.in_look && !m.items.iter().any(|x| set.contains(x) || self.host_outfits.contains(x)) {
                continue;
            }
            if let Some(id) = exact_id {
                // Modmee 0.31.16 (wear_ui.inc WdSearch, GPL-3.0-or-later): a full eight-digit item ID ("9d40f390",
                // "0x9d40f390") finds that item itself, its variation preselected; shorter text stays a name search
                let Some(v) = m.items.iter().position(|x| *x == id) else { continue };
                if fresh_search && v != 0 {
                    preselect.push((i, v));
                }
            } else if !words.is_empty() {
                // a card matches when every word is in its name, category or any of its variations' labels ("red
                // blue" finds a card with a Red and a Blue variation); when one variation holds every word, it is
                // preselected ("leopard" shows the Leopard Print variation)
                if !words.iter().all(|w| m.hay.iter().any(|h| h.contains(w.as_str()))) {
                    continue;
                }
                if let Some(v) = m.variant_matching(&words).filter(|_| fresh_search) {
                    let cur = self.variant_sel.get(&i).copied().or_else(|| m.items.iter().position(|x| set.contains(x))).unwrap_or(0);
                    if !m.hay.get(cur).is_some_and(|h| words.iter().all(|w| h.contains(w.as_str()))) {
                        preselect.push((i, v));
                    }
                }
            }
            let c = chip(m);
            // outfit cards: under their own chip, or in a search; All lists pieces
            let all_ok = !models::is_outfit_category(&m.category) || !words.is_empty();
            per_cat.push((i, self.category.as_deref().map_or(all_ok, |sel| sel == c)));
            *counts.entry(c).or_default() += 1;
        }
        // a selected category with nothing left falls back to All, so the grid is never empty for a stale chip
        // Hair: the "Any colour" chip (a colour wheel instead of cards; Modmee, KLVS and Z-ROX)
        if area == Area::Hair && words.is_empty() && crate::hair_colour_panel::enabled() {
            counts.entry(crate::hair_colour_panel::CHIP.to_string()).or_insert(0);
        }
        // Add-on tab: customizer panels registered by loaded add-ons
        if area == Area::Addon && words.is_empty() {
            for st in cac_body_pure::addon_panel::lock().iter() {
                if st.visible && st.enabled && st.character.is_some() {
                    counts.entry(st.spec.chip.clone()).or_insert(0);
                }
            }
        }
        // (this pass only: the chosen category stays, so clearing the search brings its cards back)
        if self.category.as_deref().is_some_and(|c| !counts.contains_key(c)) && !counts.is_empty() {
            for p in per_cat.iter_mut() {
                let m = &self.models[p.0];
                p.1 = !models::is_reset_card(m) && (!models::is_outfit_category(&m.category) || !words.is_empty());
            }
        }
        // searching "leopard" shows the card with its Leopard Print variation selected
        for (m, v) in preselect {
            self.variant_sel.insert(m, v);
        }
        let res_unsorted: Vec<usize> = per_cat.iter().filter(|p| p.1).map(|p| p.0).collect();
        let mut res = res_unsorted;
        // one lower-cased name per card, not two per comparison (thousands of cards on All)
        res.sort_by_cached_key(|&i| self.models[i].name.to_lowercase());
        // colour categories by palette (owner 12-10: "organize them by palette"): family, then light to dark
        if res.iter().all(|&i| models::is_swatch_category(&self.models[i].category)) {
            res.sort_by_key(|&i| models::palette_key(&self.models[i].name));
        }
        // tattoos stood together by place-group id, which read as no order at all (owner 12-12): alphabetical now,
        // the place chips still filter by place; other tabs keep their groups. None and Default lead
        if area != Area::Tattoos {
            res.sort_by_key(|&i| self.models[i].group.as_ref().map_or(u32::MAX, |g| g.0));
        }
        // the Bras & Bikinis page (owner 12-13): tops first, the bikini bottoms after them
        if !res.is_empty() && res.iter().all(|&i| models::chip_of(&self.models[i].category, &self.models[i].name) == models::BRAS_BIKINIS) {
            res.sort_by_key(|&i| self.models[i].category.starts_with("Bikini Bottoms"));
        }
        // Random first, then None and Default, then the pieces
        res.sort_by_key(|&i| {
            use cac_core::wardrobe_reset::{decode, Card};
            decode(self.models[i].items[0]).map_or(3, |(_, c)| match c {
                Card::Random => 0,
                Card::None => 1,
                Card::Default => 2,
            })
        });
        // outfits first, in the title's order (their ids follow it: looks, then the story outfit)
        res.sort_by_key(|&i| {
            let m = &self.models[i];
            if models::is_outfit_category(&m.category) { (0, m.items[0]) } else { (1, 0) }
        });
        // Add-on tab: order cards and chips in the add-on's registered category order
        let addon_cats = cac_core::addon::categories();
        let addon_rank = |c: &str| addon_cats.iter().position(|(cat, chip)| cat == c || chip == c).unwrap_or(99);
        if area == Area::Addon {
            res.sort_by_key(|&i| addon_rank(&self.models[i].category));
        }
        let mut cats: Vec<(String, usize)> = counts.into_iter().collect();
        // Group like-items together logically (head-to-toe / tops -> full-body -> bottoms -> intimates -> footwear)
        // rather than sorting purely by item count; "Other" always last.
        let group_rank = |c: &str| -> usize {
            if c == models::OTHER_CHIP {
                return usize::MAX;
            }
            let list: &[&str] = match area {
                Area::Clothing => &[
                    "Outfits",
                    "T-Shirts & Tops",
                    "Shirts",
                    "Hoodies",
                    "Sweatshirts",
                    "Sweaters",
                    "Jackets & Coats",
                    "Dresses & Jumpsuits",
                    "Bodysuits & Swimsuits",
                    "Coveralls & Unitards",
                    "Pants",
                    "Shorts",
                    "Skirts",
                    "Leggings",
                    "Bras & Bikinis",
                    "Bras & Bikini Tops",
                    "Underwear",
                    "Shoes",
                    "Socks",
                ],
                Area::Makeup => &[
                    "Makeup",
                    "Blush",
                    "Brows",
                    "Eyebrows",
                    "Lashes",
                    "Eyeliner",
                    "Eyeshadow",
                    "Lipstick",
                    "Fingernails",
                    "Nails",
                    "Toenails",
                ],
                Area::Accessories => &[
                    "Glasses",
                    "Masks",
                    "Headphones & Earbuds",
                    "Grills",
                    "Piercings & Earrings",
                    "Necklaces & Chains",
                    "Watches",
                    "Bracelets",
                    "Rings",
                    "Gloves",
                    "Bags & Backpacks",
                    "Belts",
                ],
                Area::Hair => &[
                    "Hairstyles",
                    "Facial Hair",
                ],
                Area::Tattoos => &[
                    "Face",
                    "Head",
                    "Neck",
                    "Chest",
                    "Back",
                    "Torso",
                    "Left Arm",
                    "Right Arm",
                    "Arms",
                    "Left Leg",
                    "Right Leg",
                    "Legs",
                ],
                _ => &[],
            };
            list.iter().position(|&k| k == c).unwrap_or(1000)
        };
        cats.sort_by(|a, b| {
            group_rank(&a.0)
                .cmp(&group_rank(&b.0))
                .then(b.1.cmp(&a.1))
                .then(a.0.cmp(&b.0))
        });
        if area == Area::Addon {
            cats.sort_by_key(|c| addon_rank(&c.0));
        }
        // the Outfits chip leads its tab
        cats.sort_by_key(|c| !models::is_outfit_category(&c.0));
        self.cats = cats;
        self.results = res;
        self.focus = self.focus.min(self.results.len().saturating_sub(1));
        self.dirty = false;
        // a freshly opened tab starts on its first chip, not All (owner 12-11); Hair on Hairstyles
        if self.default_chip && !self.cats.is_empty() {
            self.default_chip = false;
            if self.category.is_none() {
                let pick = if area == Area::Hair { self.cats.iter().find(|c| c.0 == "Hairstyles") } else { None }.unwrap_or(&self.cats[0]);
                self.category = Some(pick.0.clone());
                self.focus = 0;
                self.rebuild();
            }
        }
    }

    /// Fur items the title did not show on the edited body: their cards say so (never hidden).
    pub fn set_unshown_items(&mut self, items: Vec<u32>) {
        self.unshown = items.into_iter().collect();
    }

    /// Items the title does not load by default (villain-wear-unavailable.tsv): hidden unless "Show unavailable" is on,
    /// never previewed (owner 12-11).
    pub fn set_unavailable(&mut self, items: impl IntoIterator<Item = u32>) {
        self.dirty |= set_if_changed(&mut self.unavailable, items.into_iter().collect());
    }

    /// Pack hold (findings/DW-pack-hold-build.md): items whose owner model's pack is loading (card reads "Loading...")
    /// and items whose owner pack was refused (card reads "Not loaded in this title").
    pub fn set_pack_state(&mut self, loading: impl IntoIterator<Item = u32>, failed: impl IntoIterator<Item = u32>) {
        self.dirty |= set_if_changed(&mut self.pack_loading, loading.into_iter().collect()) | set_if_changed(&mut self.pack_failed, failed.into_iter().collect());
    }

    /// Every variation of the card is unavailable.
    fn unavailable_card(&self, m: &models::Model) -> bool {
        !self.unavailable.is_empty() && !m.items.is_empty() && m.items.iter().all(|x| self.unavailable.contains(x))
    }

    fn unavailable_hidden(&self, m: &models::Model) -> bool {
        !self.show_unavailable && self.unavailable_card(m)
    }

    /// The tab of `area` lists a card of unavailable items (the "Show unavailable" toggle is shown then).
    pub fn area_has_unavailable(&self, area: Area) -> bool {
        !self.unavailable.is_empty() && self.models.iter().any(|m| self.unavailable_card(m) && self.in_area(m, area))
    }

    /// The small note a fur card carries: "Not loaded in this title" (an unavailable card, any tab), "Won't show on this
    /// body" (the title did not show it). A male-rig piece on a female body carries no note: the fur remesh fits it (owner 12-17).
    /// None for every other card.
    pub fn fur_note(&self, m: usize) -> Option<&'static str> {
        let model = &self.models[m];
        if self.unavailable_card(model) {
            return Some(cac_core::unavailable::NOTE);
        }
        if model.items.iter().any(|i| self.pack_loading.contains(i)) {
            return Some("Loading...");
        }
        if !model.items.is_empty() && model.items.iter().all(|i| self.pack_failed.contains(i)) {
            return Some(cac_core::unavailable::NOTE);
        }
        if !model.items.iter().any(|i| self.fur.contains(i)) {
            return None;
        }
        if model.items.iter().any(|i| self.unshown.contains(i)) {
            Some("Won't show on this body")
        } else {
            None
        }
    }

    /// The host's dropped items; cards whose every variation is dropped are hidden (shown with the unnamed toggle).
    pub fn set_hidden_items(&mut self, items: Vec<u32>) {
        self.dirty |= set_if_changed(&mut self.hidden, items.into_iter().collect());
    }

    /// Variations the strip lays out, solids then patterns: a variation the title does not draw on this body, or
    /// does not load, is left out unless it is worn or its toggle shows it.
    fn strip_variants(&self, m: usize) -> (Vec<usize>, Vec<usize>) {
        let model = &self.models[m];
        let worn = self.equipped_variant(m);
        // a variation the title does not load (villain-wear-unavailable.tsv) stays off the strip too, unless shown
        let shown = |v: &usize| {
            let item = model.items[*v];
            Some(*v) == worn || ((self.show_unnamed || !self.hidden.contains(&item)) && (self.show_unavailable || !self.unavailable.contains(&item)))
        };
        let solids = model.solid_count();
        ((0..solids).filter(shown).collect(), (solids..model.items.len()).filter(shown).collect())
    }

    fn is_hidden(&self, m: &models::Model) -> bool {
        if self.show_unnamed {
            return false;
        }
        // owner 12-13: clothing without a title capture (the blank white mesh renders) mostly does not draw on the
        // character; hidden until retested. "Show unnamed" shows them again.
        if self.tab == Tab::Clothing && !models::is_reset_card(m) && !models::is_outfit_category(&m.category) && crate::capture_cache::has_capture(&m.items) == Some(false) {
            return true;
        }
        !self.hidden.is_empty() && m.items.iter().all(|x| self.hidden.contains(x))
    }

    fn invalidate(&mut self) {
        self.dirty = true;
        self.scroll = 0.0;
        self.scroll_target = 0.0;
        self.scroll_floor = 0.0;
        self.strip_for = None;
        if self.in_strip() {
            self.cursor = Hit::Card(0);
        }
    }

    /// A short message in the status line for the host ("Not available: ..."). Shown for a moment, like the app's own.
    pub fn show_notice(&mut self, s: &str, tone: Tone) {
        self.note(s, tone);
    }

    pub(crate) fn note(&mut self, s: &str, tone: Tone) {
        self.note = Some((s.to_string(), tone, self.now + 2600));
    }

    // ---- layout

    pub(crate) fn btn_label(b: Btn) -> &'static str {
        match b {
            Btn::Wear => "Wear",
            Btn::Save => "Save custom outfit",
            Btn::Reset => "Reset",
            Btn::Clean => "Clean",
            Btn::Redo => "Redo",
            Btn::Undo => "Undo",
            Btn::RandomCharacter => "Random character",
            Btn::RandomLook => "Random look",
        }
    }

    fn compute_geo(&mut self, tx: &Text, w: f32, h: f32) {
        let mut g = Geo { w, h, ..Geo::default() };
        let body_h = h - TOP_BAR_H - STATUS_H;
        let (sx, sw) = crate::theme::shell_bounds(w, h);
        // small windows and large ui scales: the rail keeps its icons only, so the stage (the character) stays large
        let rail_w = if sw - RAIL_W - PANEL_W < RAIL_COMPACT_BELOW { RAIL_W_COMPACT } else { RAIL_W };
        let panel_w = crate::theme::panel_w(sw, rail_w);
        g.rail = Rect::new(sx, TOP_BAR_H, rail_w, body_h);
        g.panel = Rect::new(sx + sw - panel_w, TOP_BAR_H, panel_w, body_h);
        g.centre = Rect::new(sx + rail_w, TOP_BAR_H, sw - rail_w - panel_w, body_h);
        // the tabs share the rail's height (room kept under them for the LB / RB note); 80 apart when it fits
        // a hidden tab (e.g. add-on not loaded or gated) keeps its index with an empty rect: never drawn, never hit
        let shown: Vec<bool> = TABS.iter().map(|t| self.tab_shown(t.0)).collect();
        // compact (owner 12-11): rows at most 64 apart (was 80), 16 from the top (was 24)
        let step = ((body_h - 16.0 - RAIL_NOTE_H) / shown.iter().filter(|x| **x).count().max(1) as f32).clamp(48.0, 64.0);
        let mut row = 0;
        for &on in &shown {
            if on {
                g.tabs.push(Rect::new(sx + 14.0, TOP_BAR_H + 16.0 + row as f32 * step, rail_w - 28.0, step - 10.0));
                row += 1;
            } else {
                g.tabs.push(Rect::new(0.0, 0.0, 0.0, 0.0));
            }
        }
        // top bar buttons, right to left
        let btns = [Btn::Wear, Btn::Save, Btn::Reset, Btn::Clean, Btn::Redo, Btn::Undo, Btn::RandomCharacter, Btn::RandomLook];
        let mut widths: Vec<f32> = btns.iter().map(|&b| tx.measure(Self::btn_label(b), Weight::Semibold, T_BODY) + 28.0 + 24.0 + 24.0).collect();
        // a narrow screen: the buttons that do not fit before the title block shrink to their icon, the random ones
        // first and Wear never (the tooltip names them)
        let avail = sw - PAD - RAIL_W;
        let fits = |w: &[f32]| w.iter().sum::<f32>() + 10.0 * (w.len() as f32 - 1.0) <= avail;
        for idx in [6, 7, 3, 2, 4, 5, 1] {
            if fits(&widths) {
                break;
            }
            widths[idx] = ICON_BTN_W;
        }
        let mut x = sx + sw - PAD;
        for (b, bw) in btns.into_iter().zip(widths) {
            x -= bw;
            g.btns.push((b, Rect::new(x, (TOP_BAR_H - 52.0) / 2.0, bw, 52.0)));
            x -= 10.0;
        }
        if self.area().is_some() {
            self.geo_browser(tx, &mut g);
        } else {
            g.grid = Self::page_view_of(g.panel);
            g.content_h = self.page_content_h(g.panel);
            self.geo_page(&mut g);
        }
        self.lay_spots(&mut g);
        self.geo = g;
    }

    fn lay_spots(&self, g: &mut Geo) {
        let page = std::mem::take(&mut g.spots);
        let s = &mut g.spots;
        let dock = Self::dock_of(g.centre, g.panel);
        if self.prompt_covers_all() {
            s.0.extend(Self::confirm_layout(g.w, g.h).spots().0.into_iter().map(|(b, r)| (Hit::Confirm(b), r)));
            return;
        }
        if self.mb_open {
            if self.model_confirm_focus().is_some() {
                s.0.extend(model_confirm::layout(dock).spots().0.into_iter().map(|(b, r)| (Hit::Confirm(b), r)));
            }
            s.push(Hit::ModelBrowser, dock);
        } else if self.panel_open {
            s.push(Hit::StudioPanel, dock);
        }
        s.0.extend(g.btns.iter().rev().map(|&(b, r)| (Hit::Btn(b), r)));
        s.0.extend(TABS.iter().zip(&g.tabs).map(|(t, &r)| (Hit::Tab(t.0), r)));
        if self.area().is_some() {
            let tall = |r: Rect| Rect::new(r.x, r.y - (56.0 - r.h).max(0.0) / 2.0, r.w, r.h.max(56.0));
            if let Some(r) = g.garment_dye_btn {
                s.push(Hit::GarmentDyeBtn, r);
            }
            s.push(Hit::Search, g.search);
            let clip = tall(g.chips_clip);
            s.0.extend(g.chips.iter().map(|&(i, r)| (Hit::Chip(i), Rect::new(r.x, r.y - 5.0, r.w, r.h + 10.0).intersect(&clip))));
            s.0.extend(g.toggles.iter().enumerate().map(|(i, &r)| (Hit::Toggle(i), tall(r))));
            s.0.extend(g.wear.iter().map(|&(p, r)| (Hit::Wear(p), r)));
            if let Some((_, r)) = g.wear_more {
                s.push(Hit::WearMore, r);
            }
            s.0.extend(g.empty_btns.iter().map(|&r| (Hit::ClearSearch, r)));
            if self.page().is_some() {
                s.push(Hit::Panel, g.grid);
            } else {
                s.0.extend(g.swatches.iter().map(|&(v, r)| (Hit::Swatch(v), r)));
                s.0.extend(g.styles.iter().map(|&(k, r)| (Hit::Style(k), r)));
                if let Some(r) = g.strip_zones {
                    s.push(Hit::StripZones, r);
                }
                if let Some(r) = g.strip {
                    s.push(Hit::Strip, r);
                }
                s.0.extend(g.card_zones.iter().map(|&(i, r)| (Hit::CardZones(i), r)));
                s.0.extend(g.card_chips.iter().map(|&(i, v, r)| {
                    let pad = (CARD_CHIP_STEP - r.w) / 2.0;
                    (Hit::CardChip(i, v), Rect::new(r.x - pad, r.y - 8.0, r.w + 2.0 * pad, r.h + 16.0))
                }));
                s.0.extend(g.cards.iter().map(|&(i, r)| (Hit::Card(i), r)));
            }
        }
        s.0.extend(page.0);
        s.0.extend(g.looks.iter().enumerate().map(|(i, &r)| (Hit::Look(i), r)));
        s.push(Hit::Panel, g.panel);
    }

    fn geo_page(&self, g: &mut Geo) {
        if self.tab == Tab::Character {
            let l = self.char_layout(g.panel);
            // the target block sits right under Models: first in the list, so the first pad press lands under Models
            // and Up reaches it
            let mut c: Vec<(Ctl, Rect)> = ts::CHOICES.iter().zip(l.target.iter()).map(|((c, _), r)| (Ctl::Target(*c), *r)).collect();
            c.extend(ts::actions(self.target_asked, &self.target_view).iter().zip(l.target_actions.iter()).filter_map(|(a, r)| Some((Ctl::TargetAction((*a)?), *r))));
            c.push((Ctl::ModToggle, l.mod_row));
            c.extend(l.looks.iter().enumerate().map(|(i, r)| (Ctl::LookPick(i), *r)));
            c.extend([WardrobeMode::Off, WardrobeMode::Auto, WardrobeMode::On].into_iter().zip(l.ward.iter()).map(|(m, r)| (Ctl::Wardrobe(m), *r)));
            c.push((Ctl::Models, l.models));
            c.extend(l.studio.map(|r| (Ctl::Studio, r)));
            g.spots.0.extend(c.into_iter().map(|(c, r)| (Hit::Ctl(c), r)));
        } else if self.tab == Tab::Looks {
            let sp = self.page_panel();
            let (_, b) = self.outfit_layout(sp);
            g.spots.0.extend([Ctl::SaveOutfit, Ctl::PutOn, Ctl::ClearOutfit].into_iter().zip(b).map(|(c, r)| (Hit::Ctl(c), r)));
            let (looks, btns, _) = self.looks_layout(sp);
            g.looks = looks;
            if self.lead.saved.is_empty() {
                g.look_btns.push((LookAct::New, btns[0]));
            } else {
                g.look_btns.push((LookAct::Apply, btns[0]));
                g.look_btns.push((LookAct::Overwrite, btns[1]));
                g.look_btns.push((LookAct::Delete, btns[2]));
                g.look_btns.push((LookAct::New, btns[3]));
            }
            g.look_btns.push((LookAct::PhotoSpot, btns[4]));
            // Export / Import on the photo spot's row (shared character files, cac_core::impex)
            let iw = sp.w - 2.0 * PAD;
            let gap = 10.0;
            let ex_w = ((iw - btns[4].w - 2.0 * gap) / 2.0).max(110.0);
            g.look_btns.push((LookAct::Export, Rect::new(btns[4].right() + gap, btns[4].y, ex_w, 56.0)));
            g.look_btns.push((LookAct::Import, Rect::new(btns[4].right() + gap + ex_w + gap, btns[4].y, ex_w, 56.0)));
            g.spots.0.extend(g.look_btns.iter().map(|&(a, r)| (Hit::Ctl(Ctl::LookBtn(a)), r)));
        }
    }

    fn geo_browser(&self, tx: &Text, g: &mut Geo) {
        let x0 = g.panel.x + PAD;
        let iw = g.panel.w - 2.0 * PAD;
        let mut y = g.panel.y + PAD;
        g.search = Rect::new(x0, y, iw, SEARCH_H);
        g.garment_dye_btn = None;
        y += SEARCH_H + 12.0;
        // chips: All + categories, every one in view: they wrap onto as many rows as they need (owner 2026-12-10:
        // "display all categories at once, I don't like the left/right scroll")
        // chip index i < cats.len() is cats[i]; index cats.len() is All, the last chip (owner 12-11)
        let mut labels: Vec<(usize, String)> = Vec::new();
        for (i, (c, n)) in self.cats.iter().enumerate() {
            labels.push((i, format!("{c}  {n}")));
        }
        labels.push((self.cats.len(), "All".to_string()));
        const CHIP_H: f32 = 40.0;
        const CHIP_GAP: f32 = 8.0;
        let (mut cx, mut cy) = (x0, y);
        for (i, label) in labels {
            let cw = (tx.measure(&label, Weight::Semibold, T_BODY - 2.0) + 2.0 * CHIP_PAD_X).min(iw);
            if cx > x0 && cx + cw > x0 + iw + 0.5 {
                cx = x0;
                cy += CHIP_H + CHIP_GAP;
            }
            g.chips.push((i, Rect::new(cx, cy, cw, CHIP_H)));
            cx += cw + CHIP_GAP;
        }
        // every full row is stretched to the panel's right edge (owner 12-11: "a lot of empty space on the right side");
        // the last row keeps its natural widths
        let last_y = g.chips.last().map_or(cy, |c| c.1.y);
        let mut i = 0;
        while i < g.chips.len() {
            let ry = g.chips[i].1.y;
            let j = g.chips[i..].iter().position(|c| c.1.y != ry).map_or(g.chips.len(), |k| i + k);
            if ry < last_y {
                let spare = (x0 + iw - g.chips[j - 1].1.right()).max(0.0) / (j - i) as f32;
                for (k, c) in g.chips[i..j].iter_mut().enumerate() {
                    c.1.x += spare * k as f32;
                    c.1.w += spare;
                }
            }
            i = j;
        }
        g.chips_clip = Rect::new(x0, y, iw, cy + CHIP_H - y);
        y = cy + CHIP_H + 10.0;
        // toggles and count
        let mut tx0 = x0;
        if Self::dye_tab(self.tab) && crate::tint_panel::dye_enabled() {
            let label = if self.garment_dye_shown() { "< Back" } else { "Garment Dye" };
            let bw = (tx.measure(label, Weight::Semibold, T_CAPTION + 2.0) + if self.garment_dye_shown() { 36.0 } else { 54.0 }).max(116.0);
            g.garment_dye_btn = Some(Rect::new(tx0, y, bw, 38.0));
            tx0 += bw + 8.0;
        }
        // the fourth, "Show unavailable", only on a tab that holds a card the title does not load (owner 12-11)
        let n_toggles = if self.area().is_some_and(|a| self.area_has_unavailable(a)) { 4 } else { 3 };
        for label in &TOGGLE_LABELS[..n_toggles] {
            let tw = tx.measure(label, Weight::Regular, T_CAPTION + 2.0) + 64.0;
            g.toggles.push(Rect::new(tx0, y, tw, 38.0));
            tx0 += tw + 8.0;
        }
        g.count = Rect::new(tx0, y, x0 + iw - tx0, 38.0);
        y += 38.0 + 10.0;
        // wearing now
        let area = self.area().unwrap();
        // the edited character's own pieces: the host's record when it has one (owner 12-12: after Edit Jason the
        // chips still showed Lucia's Ribbon Tie Bikini Top, read from the menu's committed outfit)
        let mut worn = self.worn_with_host();
        if let Some(h) = &self.host_worn {
            worn.retain(|p| h.contains(&p.item));
        }
        // the edited character's pieces of this tab only (owner 12-12: tattoos showed on the Hair tab); fur on Fur
        // owner 12-13: every worn item is a removable chip; one no catalog lists (a story or Protagonist Swap look's
        // piece, read back from the host's copy) goes to Clothing under its id, never a head or body part (taking that
        // off leaves a hole). Without the host's record unlisted pieces are the body's base pieces: never shown.
        let hosted = self.host_worn.is_some();
        // owner 12-13: a chip shows under the open category chip too (Pants: only pants); Outfits, All, and
        // Accessories show every worn piece of the tab so worn accessories stay 1-click removable from any sub-chip.
        let tab_chip = if area == models::Area::Accessories {
            None
        } else {
            self.category.as_deref().filter(|c| {
                *c != "All"
                    && *c != models::FUR_OUTFITS_CHIP
                    && *c != crate::hair_colour_panel::CHIP
                    && !(self.tab == Tab::Addon && cac_body_pure::addon_panel::find_by_chip(c).is_some())
            })
        };
        // a category with too few cards for its own chip is folded into "Other" (MIN_CHIP_CARDS): its worn pieces show there
        let in_tab = |category: &str, name: &str| {
            tab_chip.is_none_or(|c| {
                let own = models::chip_of(category, name);
                own == c || (c == models::OTHER_CHIP && !self.cats.iter().any(|k| k.0 == own) && self.models.iter().any(|m| self.in_area(m, area) && models::chip_of(&m.category, &m.name) == own))
            })
        };
        worn.retain(|p| {
            let fur = self.fur.contains(&p.item);
            match self.backend.catalog().get(p.item) {
                Some(it) => if area == models::Area::Fur { fur } else { !fur && models::area_of(&it.category) == area && in_tab(&it.category, &it.name) },
                // an uncatalogued piece is a chip only when the host named it as clothing, accessory, or headwear
                // (owner 12-13: hair, teeth, head and body pieces were chips, and taking one off stripped the look)
                None => {
                    hosted && matches!(area, models::Area::Clothing | models::Area::Accessories | models::Area::Headwear) && !fur && !is_body_part(p.item)
                        && self.worn_labels.get(&p.item).is_some_and(|(_, c)| models::area_of(c) == area && in_tab(c, ""))
                }
            }
        });
        // hair, facial hair and headwear first, then the rest (stable: catalog order kept within each)
        let rank = |p: &Piece| match self.backend.catalog().get(p.item).map(|it| models::area_of(&it.category)) {
            Some(models::Area::Hair) => 0,
            Some(models::Area::Headwear) => 1,
            _ => 2,
        };
        worn.sort_by_key(rank);
        if !worn.is_empty() {
            g.wear_label = Some(Rect::new(x0, y, iw, 22.0));
            y += 28.0;
            let (mut wx, mut row, mut shown) = (x0, 0usize, 0usize);
            let rows = if self.wear_all { WEAR_ROWS_ALL } else { WEAR_ROWS };
            for p in &worn {
                let name = self.worn_label(p.item);
                let cw = tx.measure(&name, Weight::Regular, T_CAPTION + 2.0).min(190.0) + 24.0 + 56.0;
                if wx + cw > x0 + iw {
                    row += 1;
                    wx = x0;
                    if row == rows {
                        break;
                    }
                }
                g.wear.push((*p, Rect::new(wx, y + row as f32 * 58.0, cw, 48.0)));
                wx += cw + 10.0;
                shown += 1;
            }
            if shown < worn.len() || self.wear_all {
                // not everything fits: the rest is one tap away through the "In this look" filter
                let last = y + (row.min(rows - 1)) as f32 * 58.0;
                let r = Rect::new(x0 + iw - 150.0, last, 150.0, 48.0);
                // only when something is cut off: a fully shown list keeps every chip (the button then reads "Show less")
                if shown < worn.len() {
                    g.wear.retain(|(_, rr)| !(rr.y > last - 8.0 && rr.right() > r.x - 10.0));
                }
                g.wear_more = Some((worn.len() - g.wear.len(), r));
                row = row.min(rows - 1);
            }
            y += 58.0 * (row.min(rows - 1) + 1) as f32 + 6.0;
        }
        // grid and the variation strip; with garment renders the note about them sits under the grid, in its own band
        let swatch_mode = self.category.as_deref().is_some_and(models::is_swatch_category);
        let note_band = if !swatch_mode && self.thumbs.as_deref().is_some_and(|a| a.has_renders()) { RENDER_NOTE_H } else { 0.0 };
        let bottom = g.panel.bottom() - PAD - note_band;
        let gap = 12.0;
        // a 4th card column when the (grown) panel has room for cards at least MIN_CARD_W wide (owner 12-11)
        let wide = iw >= 4.0 * MIN_CARD_W + 3.0 * gap;
        let (cols, card_h) = if swatch_mode { (if wide { 5 } else { 4 }, 150.0) } else { (if wide { 4 } else { 3 }, CARD_H) };
        // the open card's variations, inline under the card's row (opened by click or A, see `open_strip`)
        let strip_m = self.strip_for.filter(|&m| m < self.models.len() && self.opens_strip(m));
        let strip_idx = strip_m.and_then(|m| self.results.iter().position(|&x| x == m));
        g.grid = Rect::new(x0, y, iw, (bottom - y).max(0.0));
        g.cols = cols;
        g.card_h = card_h;
        let card_w = (iw - gap * (cols as f32 - 1.0)) / cols as f32;
        let rows = self.results.len().div_ceil(cols);
        // the Style row of the shown variation (findings/CS-wear-styles.md), under the colours and patterns
        let style_item = strip_m.and_then(|m| self.style_row_item(m));
        let style_labels: Vec<String> = style_item.map(|i| self.styles_of(i).into_iter().map(|s| s.label).collect()).unwrap_or_default();
        let (pills, pills_h) = style_pills(tx, &style_labels, iw);
        let style_h = if pills.is_empty() { 0.0 } else { STRIP_SECTION_H + pills_h };
        let strip_has_zones = strip_idx.and_then(|i| self.card_zone_item(i)).is_some();
        let zones_h = if strip_has_zones { 44.0 } else { 0.0 };
        let strip_h = match (strip_m, strip_idx) {
            (Some(m), Some(_)) => {
                let (solids, pats) = self.strip_variants(m);
                strip_height(solids.len(), pats.len(), iw) + style_h + zones_h
            }
            _ => 0.0,
        };
        let srow = strip_idx.map(|i| i / cols);
        let sextra = if srow.is_some() { strip_h + gap } else { 0.0 };
        g.strip_row = srow;
        g.strip_extra = sextra;
        g.content_h = (rows as f32 * (card_h + gap) - gap).max(0.0) + sextra;
        let row_top = |r: usize| r as f32 * (card_h + gap) + if srow.is_some_and(|s| r > s) { sextra } else { 0.0 };
        for row in 0..rows {
            let top = g.grid.y + row_top(row) - self.scroll;
            if top + card_h < g.grid.y - card_h {
                continue;
            }
            if top > g.grid.bottom() + card_h {
                break;
            }
            for col in 0..cols {
                let idx = row * cols + col;
                if idx >= self.results.len() {
                    break;
                }
                let r = Rect::new(x0 + col as f32 * (card_w + gap), top, card_w, card_h);
                g.cards.push((idx, r));
                if !swatch_mode {
                    self.lay_card_chips(idx, r, g);
                }
            }
        }
        if self.results.is_empty() && self.area().is_some() && self.page().is_none() {
            let gy = g.grid.y + 150.0;
            g.empty_btns.push(Rect::new(x0 + iw / 2.0 - 170.0, gy, 340.0, 56.0));
        }
        if let (Some(m), Some(row)) = (strip_m, srow) {
            let r = Rect::new(x0, g.grid.y + row_top(row) + card_h + gap - self.scroll, iw, strip_h);
            g.strip = Some(r);
            g.strip_model = Some(m);
            let (cc, pc) = strip_cols(iw);
            let (solids, pats) = self.strip_variants(m);
            let mut sy = r.y + STRIP_HEAD_H;
            let both = !solids.is_empty() && !pats.is_empty();
            for (pattern, range, per_row, step, size) in [(false, solids, cc, SWATCH_STEP, 56.0), (true, pats, pc, PATTERN_STEP, PATTERN_STEP - 8.0)] {
                if range.is_empty() {
                    continue;
                }
                if both {
                    g.strip_heads.push((pattern, Rect::new(r.x + 20.0, sy, r.w - 40.0, STRIP_SECTION_H - 4.0)));
                    sy += STRIP_SECTION_H;
                }
                let n = range.len();
                for (k, v) in range.into_iter().enumerate() {
                    let (row, col) = (k / per_row, k % per_row);
                    g.swatches.push((v, Rect::new(r.x + 20.0 + col as f32 * step, sy + row as f32 * step, size, size)));
                }
                sy += n.div_ceil(per_row) as f32 * step;
            }
            if !pills.is_empty() {
                g.style_item = style_item;
                g.style_head = Some(Rect::new(r.x + 20.0, sy, r.w - 40.0, STRIP_SECTION_H - 4.0));
                sy += STRIP_SECTION_H;
                for (k, p) in pills.iter().enumerate() {
                    g.styles.push((k, Rect::new(r.x + 20.0 + p.x, sy + p.y, p.w, p.h)));
                }
                sy += pills_h;
            }
            if strip_has_zones {
                let beside = pills.is_empty().then(|| g.swatches.last().map(|(_, sr)| *sr)).flatten().filter(|sr| sr.right() + 14.0 + 148.0 <= r.right() - 20.0);
                g.strip_zones = Some(match beside {
                    Some(sr) => Rect::new(sr.right() + 14.0, sr.y + (sr.h - 34.0) / 2.0, 148.0, 34.0),
                    None => Rect::new(r.x + 20.0, sy + 6.0, 148.0, 34.0),
                });
            }
        }
    }

    /// The chip row of a card: as many chips as fit, the selected (or hovered) variation always among them, "+N" for the rest.
    fn lay_card_chips(&self, idx: usize, r: Rect, g: &mut Geo) {
        let m = self.results[idx];
        if self.models[m].note.is_some() {
            return;
        }
        let n = self.models[m].items.len();
        let has_zones = self.card_zone_item(idx).is_some();
        let has_single_chip = n < 2 && !self.models[m].variants[0].is_empty();
        let zone_w = if !has_zones {
            0.0
        } else if has_single_chip {
            (r.w - CARD_CHIP_X - CARD_CHIP_D - 20.0).clamp(96.0, 124.0)
        } else if n < 2 {
            (r.w - 24.0).max(100.0)
        } else {
            110.0
        };
        if has_zones {
            let h = if n < 2 && !has_single_chip { 34.0 } else { 30.0 };
            let zr = Rect::new(r.right() - 12.0 - zone_w, r.y + CARD_CHIP_Y - h / 2.0, zone_w, h);
            g.card_zones.push((idx, zr));
        }
        if n < 2 {
            return;
        }
        let reserve = if has_zones { zone_w + 8.0 } else { 0.0 };
        let avail = (r.w - 2.0 * CARD_CHIP_X - reserve).max(CARD_CHIP_D);
        let all_fit = ((avail + CARD_CHIP_STEP - CARD_CHIP_D) / CARD_CHIP_STEP).floor() as usize;
        let fit = if n <= all_fit { n } else { ((avail - CARD_CHIP_MORE_W + CARD_CHIP_STEP - CARD_CHIP_D) / CARD_CHIP_STEP).floor().max(1.0) as usize };
        let want = match self.hit {
            Hit::CardChip(i, v) if i == idx => v,
            _ => self.variant_of(m),
        };
        let start = if want >= fit { want + 1 - fit } else { 0 };
        let cy = r.y + CARD_CHIP_Y;
        for (k, v) in (start..(start + fit).min(n)).enumerate() {
            g.card_chips.push((idx, v, Rect::new(r.x + CARD_CHIP_X + k as f32 * CARD_CHIP_STEP, cy - CARD_CHIP_D / 2.0, CARD_CHIP_D, CARD_CHIP_D)));
        }
        if fit < n {
            let x = r.x + CARD_CHIP_X + fit as f32 * CARD_CHIP_STEP + 2.0;
            let mw = (r.right() - x - 8.0 - reserve).max(24.0);
            g.card_more.push((idx, n - fit, Rect::new(x, cy - 12.0, mw, 24.0)));
        }
    }

    /// The Character screen's controls and their places (design units).
    pub(crate) fn char_layout(&self, panel: Rect) -> CharLayout {
        let (x0, iw) = (panel.x + PAD, panel.w - 2.0 * PAD);
        // the page scrolls: everything below the header is laid out `scroll` higher than its resting place
        let mut y = panel.y + PAD + 90.0 - self.scroll;
        // the entry to the model browser sits first, under the header, so it is always on screen and nothing below
        // it (the look controls, whose keyboard order is unchanged) moves relative to each other. With the studio
        // entry it shares one row (two buttons side by side) so the look controls lose 88 units, not 176; a panel
        // too narrow for two readable buttons stacks them instead.
        let gap = 16.0;
        let side_by_side = self.studio_entry && (iw - gap) / 2.0 >= ENTRY_MIN_W;
        let (models, studio) = if side_by_side {
            let bw = (iw - gap) / 2.0;
            (Rect::new(x0, y, bw, 72.0), Some(Rect::new(x0 + bw + gap, y, bw, 72.0)))
        } else {
            (Rect::new(x0, y, iw, 72.0), self.studio_entry.then(|| Rect::new(x0, y + 72.0 + gap, iw, 72.0)))
        };
        y += 72.0 + gap;
        if !side_by_side && studio.is_some() {
            y += 72.0 + gap;
        }
        // who the menu edits (owner 12-11): Me / Nearest NPC / Create NPC, the action buttons, one status line
        let target_label = y + 6.0;
        y += 40.0;
        let tg = 12.0;
        let tw = (iw - 2.0 * tg) / 3.0;
        let target: Vec<Rect> = (0..3).map(|i| Rect::new(x0 + i as f32 * (tw + tg), y, tw, 60.0)).collect();
        y += 60.0 + tg;
        let aw = (iw - tg) / 2.0;
        // one action (the lead swap, Back): the whole row, so Up / Down from it reach the controls above and below
        let target_actions = match ts::actions(self.target_asked, &self.target_view) {
            [Some(_), None] => [Rect::new(x0, y, iw, 56.0), Rect::new(x0 + aw + tg, y, aw, 56.0)],
            [None, Some(_)] => [Rect::new(x0, y, aw, 56.0), Rect::new(x0, y, iw, 56.0)],
            _ => [Rect::new(x0, y, aw, 56.0), Rect::new(x0 + aw + tg, y, aw, 56.0)],
        };
        y += 56.0 + 8.0;
        let target_note = Rect::new(x0, y, iw, 56.0);
        y += 56.0 + 16.0;
        let banner = (!matches!(self.controls.hooks, HookState::Placed) || self.controls.frame_work == crate::backend::FrameWork::Faulted).then(|| {
            let r = Rect::new(x0, y, iw, 108.0);
            y += 124.0;
            r
        });
        let mod_row = Rect::new(x0, y, iw, 88.0);
        y += 88.0 + 30.0;
        let look_label = y;
        y += 34.0;
        let gap = 12.0;
        let cw = (iw - 4.0 * gap) / 5.0;
        let n_looks = self.controls.look_count;
        let looks: Vec<Rect> = (0..n_looks).map(|i| Rect::new(x0 + (i % 5) as f32 * (cw + gap), y + (i / 5) as f32 * 68.0, cw, 56.0)).collect();
        let look_rows = n_looks.div_ceil(5).max(1) as f32;
        y += look_rows * 68.0 + 12.0;
        let ward_label = y;
        y += 34.0;
        let bw = (iw - 2.0 * gap) / 3.0;
        let ward: Vec<Rect> = (0..3).map(|i| Rect::new(x0 + i as f32 * (bw + gap), y, bw, 60.0)).collect();
        y += 60.0 + 12.0;
        let ward_desc = Rect::new(x0, y, iw, 64.0);
        y += 64.0 + 16.0;
        let commit = Rect::new(x0, y, iw, 96.0);
        let content_h = commit.bottom() + self.scroll + PAD - Self::page_top(panel);
        CharLayout { banner, mod_row, look_label, looks, ward_label, ward, ward_desc, commit, models, studio, target_label, target, target_actions, target_note, content_h }
    }

    /// Where the scrolling part of a page screen starts: just above the first block, under the fixed header.
    pub(crate) fn page_top(panel: Rect) -> f32 {
        panel.y + PAD + 90.0 - 8.0
    }

    /// The scrolling viewport of a page screen (Character, Body, Face, Looks): the panel under its header.
    pub(crate) fn page_view_of(panel: Rect) -> Rect {
        let top = Self::page_top(panel);
        Rect::new(panel.x, top, panel.w, panel.bottom() - top)
    }

    /// The panel moved up by the page scroll: layouts written against the panel's top (Looks, Body, Face) follow it.
    pub(crate) fn page_panel(&self) -> Rect {
        Rect::new(self.geo.panel.x, self.geo.panel.y - self.scroll, self.geo.panel.w, self.geo.panel.h)
    }

    /// The Looks screen's rows below the outfit card, against the scrolled panel `sp`: the saved looks, the
    /// Apply / Overwrite / Delete / Save new row (or Save new when empty), the PhotoSpot anchor, and the unscrolled
    /// bottom of the content (relative to the panel top).
    pub(crate) fn looks_layout(&self, sp: Rect) -> (Vec<Rect>, [Rect; 5], f32) {
        let x0 = sp.x + PAD;
        let iw = sp.w - 2.0 * PAD;
        let n = self.lead.saved.len().min(LOOKS_SHOWN);
        let looks: Vec<Rect> = (0..n).map(|i| Rect::new(x0, sp.y + 392.0 + i as f32 * 92.0, iw, 80.0)).collect();
        let gap = 10.0;
        let photo_w = (iw * 0.46).clamp(180.0, 300.0);
        if self.lead.saved.is_empty() {
            let new_y = sp.y + 392.0 + 160.0 + 16.0;
            let photo_y = new_y + 68.0;
            let new_r = Rect::new(x0, new_y, iw, 56.0);
            let photo_r = Rect::new(x0, photo_y, photo_w, 56.0);
            let bottom = 392.0 + 160.0 + 16.0 + 68.0 + 56.0;
            let empty = Rect::new(0.0, 0.0, 0.0, 0.0);
            return (looks, [new_r, empty, empty, empty, photo_r], bottom);
        }
        // the buttons sit at the bottom of the panel when there is room, and follow the last look when there is not
        let rel = (sp.h - PAD - 56.0 - 68.0).max(392.0 + n as f32 * 92.0);
        let by = sp.y + rel;
        let bw = (iw - 3.0 * gap) / 4.0;
        let b = |i: usize| Rect::new(x0 + i as f32 * (bw + gap), by, bw, 56.0);
        let photo_y = by + 68.0;
        let btns = [b(0), b(1), b(2), b(3), Rect::new(x0, photo_y, photo_w, 56.0)];
        let bottom = rel + 68.0 + 56.0;
        (looks, btns, bottom)
    }

    /// Face: the one notice (there are no controls).
    pub(crate) fn face_notice_rect(&self, sp: Rect) -> Rect {
        Rect::new(sp.x + PAD, sp.y + PAD + 90.0, sp.w - 2.0 * PAD, 92.0)
    }

    /// Body and Face: the banner and the eight locked rows, against the scrolled panel `sp`.
    pub(crate) fn locked_layout(&self, sp: Rect) -> (Rect, Vec<Rect>, f32) {
        let banner = Rect::new(sp.x + PAD, sp.y + PAD + 90.0, sp.w - 2.0 * PAD, 92.0);
        let mut y = banner.bottom() + 20.0;
        let mut rows = vec![];
        for _ in 0..LOCKED_ROWS {
            rows.push(Rect::new(sp.x + PAD, y, sp.w - 2.0 * PAD, 64.0));
            y += 68.0;
        }
        (banner, rows, y - sp.y - 4.0)
    }

    /// How tall the current page screen's content is, from the top of its view (0 when the screen does not scroll).
    fn page_content_h(&self, panel: Rect) -> f32 {
        let top = Self::page_top(panel);
        match self.tab {
            Tab::Character => self.char_layout(panel).content_h,
            Tab::Looks => self.looks_layout(self.page_panel()).2 + panel.y + PAD - top,
            // the Body sliders scroll inside their own widget
            Tab::Body if crate::body_panel::enabled() => 0.0,
            Tab::Body => self.locked_layout(self.page_panel()).2 + panel.y + PAD - top,
            _ => 0.0,
        }
    }

    /// The saved-outfit card at the top of the Looks screen and its three buttons.
    pub(crate) fn outfit_layout(&self, panel: Rect) -> (Rect, [Rect; 3]) {
        let (x0, iw) = (panel.x + PAD, panel.w - 2.0 * PAD);
        let card = Rect::new(x0, panel.y + 118.0, iw, 232.0);
        let bw = (iw - 32.0 - 2.0 * 10.0) / 3.0;
        let by = card.y + card.h - 76.0;
        let b = |i: usize| Rect::new(card.x + 16.0 + i as f32 * (bw + 10.0), by, bw, 56.0);
        (card, [b(0), b(1), b(2)])
    }

    fn hit_test(&self, p: (f32, f32), scale: f32) -> Hit {
        let (x, y) = (p.0 / scale, p.1 / scale);
        let g = &self.geo;
        let seen = |h: Hit| match h {
            Hit::Swatch(_) | Hit::Style(_) | Hit::StripZones | Hit::Strip | Hit::CardZones(_) | Hit::CardChip(..) | Hit::Card(_) | Hit::Ctl(_) | Hit::Look(_) => g.grid.contains(x, y),
            _ => true,
        };
        match g.spots.0.iter().find(|&&(h, r)| r.contains(x, y) && seen(h)).map_or(Hit::None, |s| s.0) {
            Hit::ModelBrowser if self.model_confirm_focus().is_none() => self.browser_spots().at(x, y).map_or(Hit::ModelBrowser, Hit::Browser),
            Hit::StudioPanel => self.studio_spots().at(x, y).map_or(Hit::StudioPanel, Hit::Studio),
            h => h,
        }
    }

    fn browser_spots(&self) -> Spots<BrowserTarget> {
        let mut spots = self.mb_layout_now().spots(self.mbrowser.borrow().cursor());
        spots.0.retain(|(t, _)| *t != BrowserTarget::Row);
        spots
    }

    fn studio_spots(&self) -> Spots<Target> {
        let dock = self.studio_panel_area();
        match self.panel_layout.borrow().as_ref().filter(|l| l.area == dock) {
            Some(l) => l.spots(),
            None => self.panel.borrow().layout(None, &self.world, dock).spots(),
        }
    }

    // ---- frame

    /// Pixels per design unit and the design size for a canvas (theme::fit with this app's ui_scale or the auto one).
    pub fn fit(&self, px_w: u32, px_h: u32) -> (f32, f32, f32) {
        crate::theme::fit(px_w, px_h, if self.ui_scale_auto { crate::theme::auto_ui_scale(px_h) } else { self.ui_scale })
    }

    pub fn frame(&mut self, input: &Input, cv: &mut Canvas) {
        let (scale, w, h) = self.fit(cv.w, cv.h);
        self.scale = scale;
        self.update(input, w, h, scale);
        let mut tx = self.tx.take().expect("text engine");
        {
            let mut g = Gfx { cv, tx: &mut tx, s: scale };
            self.draw(&mut g);
        }
        self.tx = Some(tx);
    }

    /// Draws something other than the studio (the animation wheel) into `cv` with the studio's text engine and scale;
    /// `f` gets the screen's size in design units. Nothing of the studio's state changes.
    pub fn paint_overlay(&mut self, cv: &mut Canvas, f: impl FnOnce(&mut Gfx, f32, f32)) {
        let (scale, w, h) = self.fit(cv.w, cv.h);
        let Some(mut tx) = self.tx.take() else { return };
        {
            let mut g = Gfx { cv, tx: &mut tx, s: scale };
            f(&mut g, w, h);
        }
        self.tx = Some(tx);
    }

    /// Everything except drawing, so tests can drive the interface without a canvas.
    pub fn update(&mut self, input: &Input, w: f32, h: f32, scale: f32) {
        self.scale = scale;
        let dt = input.dt_ms.min(250);
        self.now += dt as u64;
        self.random_dye_step();
        if self.random_queued && !self.mbrowser.borrow().pending(PendingOp::Apply) && !self.mbrowser.borrow().swap_busy() {
            self.random_character();
        }
        // captures installed or the body changed since the grid was built: the no-capture clothing filter is stale
        let ck = crate::capture_cache::state_key();
        if ck != self.capture_seen {
            self.capture_seen = ck;
            self.dirty = true;
        }
        self.backend.advance(dt);
        let prev_committed = self.view.committed.clone();
        self.view = self.backend.view();
        if self.view.committed != prev_committed {
            self.drop_equipped_cache();
        }
        self.controls = self.backend.controls();
        let nav = |k: &Key| matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept | Key::Back | Key::CatNext | Key::CatPrev | Key::VarNext | Key::VarPrev);
        if input.pad || input.keys.iter().any(nav) {
            self.device = Device::Pad;
        }
        // the pointer reports a position every frame even when it is still: only a real move, click or wheel turn
        // hands the interface back to the mouse (otherwise the still pointer's hover steals the pad focus each frame)
        let pointer_used = input.click
            || input.right_click
            || input.wheel != 0.0
            || match (input.mouse, self.last_pointer) {
                (Some(m), Some(l)) => (m.0 - l.0).hypot(m.1 - l.1) >= 1.0,
                (Some(_), None) => true,
                _ => false,
            };
        self.last_pointer = input.mouse;
        if pointer_used && !input.pad {
            self.device = Device::Mouse;
        }
        // undo bookkeeping: a committed look the interface did not set itself is a new undo step
        if self.view.committed != self.last_committed {
            self.lead.undo.push(std::mem::replace(&mut self.last_committed, self.view.committed.clone()));
            self.lead.redo.clear();
            self.dirty = true;
        }
        if self.view.committed != self.rebuilt_for {
            self.dirty = true;
        }
        if self.note.as_ref().is_some_and(|n| n.2 <= self.now) {
            self.note = None;
        }
        if self.dirty {
            self.rebuild();
        }
        self.relayout(w, h);
        self.clamp_scroll();
        self.mouse_px = input.mouse;
        // the hold ends with a real move (4 px), not a wobble, or when the pointer leaves
        if let Some(h) = self.hover_hold {
            if h == (-1.0, -1.0) {
                if let Some(m) = input.mouse {
                    self.hover_hold = Some(m);
                }
            } else if input.mouse.is_none_or(|m| (m.0 - h.0).hypot(m.1 - h.1) >= HOVER_HOLD_PX) {
                self.hover_hold = None;
            }
        }
        self.hit = input.mouse.map_or(Hit::None, |p| self.hit_test(p, scale));
        let hovered = match self.hit {
            Hit::Wear(p) => Some(p.item),
            _ => None,
        };
        if hovered != self.wear_hover.0 {
            self.wear_hover = (hovered, true);
        }
        self.tooltip = None;
        match self.hit {
            Hit::Ctl(Ctl::PutOn) if self.controls.frame_work != crate::backend::FrameWork::On => {
                self.tooltip = Some(("Needs the in-title thread test first".to_string(), (self.mouse_px.map_or(0.0, |p| p.0) / scale - 150.0).max(8.0), self.mouse_px.map_or(0.0, |p| p.1) / scale + 24.0));
            }
            // the compact rail has no labels: name the tab beside it
            Hit::Tab(t) if self.rail_compact() => {
                let i = TABS.iter().position(|x| x.0 == t).unwrap_or(0);
                let r = self.geo.tabs[i];
                self.tooltip = Some((Self::tab_label(TABS[i].0, TABS[i].1), r.right() + 12.0, r.y + (r.h - 36.0) / 2.0));
            }
            Hit::Btn(b) => self.btn_tooltip(b),
            _ => {}
        }
        self.handle_input(input);
        // layout may have changed (scroll, category): lay out again so what is drawn matches what was hit
        if self.dirty {
            self.rebuild();
        }
        self.relayout(w, h);
        self.clamp_scroll();
        self.apply_anchor(w, h);
        self.scroll_drawn = self.scroll;
        self.follow_page_focus();
        self.step_try_on();
        self.animate(dt);
        self.camera_tick(input, scale);
    }

    fn relayout(&mut self, w: f32, h: f32) {
        let tx = self.tx.take().expect("text engine");
        self.compute_geo(&tx, w, h);
        self.tx = Some(tx);
    }

    fn btn_tooltip(&mut self, b: Btn) {
        let why = match b {
            Btn::Undo if !self.can_undo() => Some("Nothing to undo"),
            Btn::Redo if !self.can_redo() => Some("Nothing to redo"),
            Btn::Reset if !self.can_reset() => Some("Nothing to reset"),
            Btn::Save if !self.can_save() => Some(if self.host_worn.is_some() {
                "Nothing worn to save"
            } else {
                match self.view.status {
                    TryOnStatus::Faulted => "Saving is off after an error",
                    TryOnStatus::Idle => "Checking your character against your look",
                    _ => "Finish or revert the try-on first",
                }
            }),
            _ => None,
        };
        if let Some(r) = self.geo.btns.iter().find(|(x, _)| *x == b).map(|x| x.1) {
            // an icon-only button on a narrow screen is named by its tooltip
            let t = why.or((r.w <= ICON_BTN_W + 0.5).then(|| Self::btn_label(b)));
            if let Some(t) = t {
                self.tooltip = Some((t.to_string(), (r.right() - 300.0).max(8.0), r.bottom() + 8.0));
            }
        }
    }

    /// Keyboard / pad focus on a page screen (Character, Looks) scrolls the focused control, or the selected saved
    /// look, into view. Only a change of focus scrolls, so the wheel is never fought.
    fn follow_page_focus(&mut self) {
        if !matches!(self.tab, Tab::Character | Tab::Looks) {
            return;
        }
        let key = (self.cursor, self.lead.look_sel, self.tab);
        if key == self.page_follow {
            return;
        }
        self.page_follow = key;
        let g = &self.geo;
        let rect = match self.cursor {
            Hit::Ctl(_) | Hit::Look(_) => g.spots.rect(self.cursor),
            _ if self.tab == Tab::Looks => g.looks.get(self.lead.look_sel).copied(),
            _ => None,
        };
        let Some(r) = rect else { return };
        // the rect in content coordinates (the scroll it was laid out with removed)
        let top = r.y + self.scroll - g.grid.y;
        self.scroll_into_view(top - 8.0, top + r.h + 8.0, 0.0);
    }

    fn animate(&mut self, dt: u32) {
        let k = 1.0 - (-(dt as f32) / 90.0).exp();
        let hovered: Option<u64> = match self.hit {
            Hit::Card(i) | Hit::CardChip(i, _) | Hit::CardZones(i) => Some(i as u64),
            _ => None,
        };
        let focused = self.cursor_card().filter(|_| self.device == Device::Pad && self.area().is_some()).map(|i| i as u64);
        let want = hovered.or(focused);
        if let Some(id) = want {
            self.anim.entry(id).or_insert(0.0);
        }
        self.anim.retain(|&id, v| {
            let target = if Some(id) == want { 1.0 } else { 0.0 };
            *v += (target - *v) * k;
            !(target == 0.0 && *v < 0.01)
        });
        // smooth scroll
        self.scroll += (self.scroll_target - self.scroll) * (1.0 - (-(dt as f32) / 70.0).exp());
        if (self.scroll - self.scroll_target).abs() < 0.3 {
            self.scroll = self.scroll_target;
        }
    }

    pub(crate) fn hover_t(&self, idx: usize) -> f32 {
        self.anim.get(&(idx as u64)).copied().unwrap_or(0.0)
    }

    /// A grid that shrank under a host-driven rebuild must not leave the scroll past its end.
    fn clamp_scroll(&mut self) {
        let max = self.max_scroll().max(self.scroll_floor);
        if self.scroll > max {
            self.scroll = max;
        }
        if self.scroll_target > max {
            self.scroll_target = max;
        }
    }

    fn max_scroll(&self) -> f32 {
        (self.geo.content_h - self.geo.grid.h).max(0.0)
    }

    fn scroll_to_focus(&mut self) {
        let g = &self.geo;
        if g.cols == 0 {
            return;
        }
        let row = self.focus / g.cols;
        let strip_r = if self.in_strip() { g.spots.rect(self.cursor) } else { None };
        let (top, bottom) = match strip_r {
            // a focused swatch (or style) in the strip: its own rect, in content coordinates
            Some(r) => {
                let t = r.y + self.scroll - g.grid.y;
                (t - 8.0, t + r.h + 8.0)
            }
            None => {
                let t = row as f32 * (g.card_h + 16.0) + if g.strip_row.is_some_and(|s| row > s) { g.strip_extra } else { 0.0 };
                (t, t + g.card_h)
            }
        };
        self.scroll_into_view(top, bottom, self.scroll_floor);
    }

    fn scroll_into_view(&mut self, top: f32, bottom: f32, floor: f32) {
        if top < self.scroll_target {
            self.scroll_target = top;
        } else if bottom > self.scroll_target + self.geo.grid.h {
            self.scroll_target = bottom - self.geo.grid.h;
        }
        self.scroll_target = self.scroll_target.clamp(floor, self.max_scroll());
    }

    fn set_look(&mut self, look: Appearance, push_undo: bool) {
        if push_undo {
            self.lead.undo.push(self.view.committed.clone());
            self.lead.redo.clear();
        }
        self.last_committed = look.clone();
        self.backend.set_committed(look);
        self.variant_sel.clear();
        self.style_sel.clear();
        self.dirty = true;
        // the look changed under the pointer: whatever it rests on is tried on again (a click there keeps it)
        self.sent = None;
    }

    /// Undo / Redo / Reset that went through (button, key, pad), for the host to mirror on the title's copy.
    /// The pieces chosen to keep since the last call (item ids, in order).
    pub fn take_kept(&mut self) -> Vec<u32> {
        self.take_kept_styled().into_iter().map(|k| k.0).collect()
    }

    /// As `take_kept`, with the wear style chosen for each (Some(variant): chosen in the Style row, the default
    /// variant included; None: the piece keeps its own).
    pub fn take_kept_styled(&mut self) -> Vec<(u32, Option<u32>)> {
        std::mem::take(&mut self.kept)
    }

    /// If `pos` (canvas pixels) is over a clothing/item target that supports hold-left-click to
    /// combine (a wearable item card, variation chip, strip swatch, or style pill), returns that
    /// `Hit`; returns `None` for every other control (tabs, buttons, sliders, colour wheels,
    /// scrollbars, stage, confirm dialogs, reset cards) so those respond immediately on press.
    pub fn combinable_hit_at(&self, pos: Option<(f32, f32)>) -> Option<Hit> {
        if !self.prompts.is_empty()
            || self.panel_open
            || self.mb_open
            || self.scale <= 0.0
        {
            return None;
        }
        let p = pos?;
        let hit = self.hit_test(p, self.scale);
        match hit {
            Hit::Card(i) => {
                let &m = self.results.get(i)?;
                let item = self.piece_for(m, Some(self.variant_of(m))).item;
                if cac_core::wardrobe_reset::is_card(item)
                    || cac_core::outfits::is_placeholder(item)
                    || models::is_unwearable_card(&self.models[m])
                {
                    return None;
                }
                Some(hit)
            }
            Hit::CardChip(i, _) if self.results.get(i).is_some() => Some(hit),
            Hit::Swatch(_) | Hit::Style(_) if self.strip_for.is_some() => Some(hit),
            _ => None,
        }
    }

    /// Commits the item targeted by a held left-click (for Combine). Works on single-variant
    /// cards, multi-variant cards (commits the displayed variation without toggling the strip),
    /// card variation chips, strip swatches, and strip style pills. Returns true when a commit
    /// was queued (`take_kept_styled` will carry the item).
    pub fn combine_hit(&mut self, hit: Hit) -> bool {
        let before = self.kept.len();
        self.device = Device::Mouse;
        self.search_focus = false;
        self.keep_hit(hit);
        self.kept.len() > before
    }

    fn keep_card(&mut self, i: usize) {
        if let Some(&m) = self.results.get(i) {
            self.focus = i;
            let p = self.piece_for(m, None);
            self.request_commit(p, m, false);
        }
    }

    fn keep_hit(&mut self, hit: Hit) {
        let (m, v) = match hit {
            Hit::Card(i) => return self.keep_card(i),
            Hit::Swatch(v) => (self.strip_for, v),
            Hit::CardChip(i, v) => {
                let m = self.results.get(i).copied();
                if m.is_some() {
                    self.focus = i;
                }
                (m, v)
            }
            Hit::Style(k) => {
                if let Some(m) = self.strip_for {
                    self.commit_style(m, k);
                }
                return;
            }
            _ => return,
        };
        if let Some(m) = m {
            let p = self.piece_for(m, Some(v));
            self.variant_sel.insert(m, v);
            self.request_commit(p, m, false);
        }
    }

    fn flip_toggle(&mut self, i: usize) {
        let t = match i {
            0 => &mut self.fits_body,
            1 => &mut self.in_look,
            3 => &mut self.show_unavailable,
            _ => &mut self.show_unnamed,
        };
        *t = !*t;
        self.invalidate();
    }

    /// None / Default changes since the last call, each (items off, (item, variant) on): one base change on the host's
    /// copy each, so that one Undo steps back over it as in the menu.
    pub fn take_kind_changes(&mut self) -> Vec<(Vec<u32>, Vec<(u32, u32)>)> {
        std::mem::take(&mut self.kind_changes)
    }

    /// The title's default outfit of the edited lead for the Default cards (None: not known, Default = their own start).
    pub fn set_default_outfit(&mut self, pieces: Option<Vec<Piece>>) {
        self.default_outfit = pieces;
    }

    /// Presses the None or Default card of the chosen chip (Del / Home); false when no chip with such a card is chosen.
    fn press_reset_card(&mut self, card: cac_core::wardrobe_reset::Card) -> bool {
        let Some(chip) = self.category.clone().filter(|_| self.area().is_some()) else { return false };
        let m = self.models.iter().position(|m| {
            models::is_reset_card(m) && models::chip_of(&m.category, &m.name) == chip && cac_core::wardrobe_reset::decode(m.items[0]).is_some_and(|(_, c)| c == card)
        });
        match m {
            Some(m) => {
                self.reset_card(m);
                true
            }
            None if card == cac_core::wardrobe_reset::Card::None && self.models.iter().any(|m| models::is_reset_card(m) && models::chip_of(&m.category, &m.name) == chip) => {
                self.note(&format!("{chip}: a body always has one, there is no None"), Tone::Neutral);
                true
            }
            None => false,
        }
    }

    /// A None or Default card (Modmee cat_reset.inc): the kind's pieces off, or back to the default (the title's default
    /// outfit when the host knows it, else how the character started); one Undo step, mirrored on the host's copy.
    /// Random card: one of the cards the menu shows for `chip` that this body can wear and does not wear yet takes the
    /// place of the worn pieces of that kind (as Default does). One Undo step.
    fn random_card(&mut self, chip: &str) {
        // one pick at a time: the last one draws, is refused, or times out first (no host: nothing to wait for)
        if let Some((item, until)) = self.random_wait {
            let done = self.host_worn.is_none() || self.now >= until || self.copy_drawn.contains(&item) || self.wear_failed.iter().any(|f| f.0 == item);
            if !done {
                self.random_card_queued = Some(chip.to_string());
                return;
            }
            self.random_wait = None;
        }
        let worn_ids = self.equipped_items();
        let pool: Vec<usize> = self
            .results
            .iter()
            .copied()
            .filter(|&m| models::chip_of(&self.models[m].category, &self.models[m].name) == chip && self.random_pick_ok(m, &worn_ids))
            .collect();
        let seed = time_seed();
        let Some(m) = cac_core::wardrobe_reset::random_index(pool.len(), seed).map(|i| pool[i]) else {
            self.note(&format!("{chip}: nothing else to pick from"), Tone::Neutral);
            return;
        };
        let v = self.random_variant(m, seed.rotate_left(17));
        let p = self.piece_for(m, Some(v));
        let remove: Vec<Piece> = self
            .worn_with_host()
            .into_iter()
            .filter(|w| self.chip_of_item(w.item).is_some_and(|c| c == chip))
            .collect();
        let name = self.models[m].name.clone();
        self.random_wait = Some((p.item, self.now + RANDOM_WAIT_MS));
        self.apply_kind_change(cac_core::wardrobe_reset::Change { remove, add: vec![p] });
        self.note(&format!("{chip}: {name}. Undo brings the old one back."), Tone::Good);
    }

    /// Random look's garment dyes: one piece per frame once the preview copy wears it (the host takes one dye at a time).
    fn random_dye_step(&mut self) {
        use cac_body_pure::garment_rgb as gd;
        if self.random_dyes.0.is_empty() {
            return;
        }
        if self.now > self.random_dyes.1 {
            self.random_dyes.0.clear();
            return;
        }
        let mut g = gd::lock();
        if !g.enabled || g.pending.is_some() {
            return;
        }
        let Some(i) = g.pieces.iter().position(|p| self.random_dyes.0.contains(&p.item)) else { return };
        let seed = self.now.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ g.pieces[i].item as u64;
        let pick = |k: u64, n: usize| cac_core::wardrobe_reset::random_index(n, seed.rotate_left(k as u32)).unwrap_or(0) as f32;
        // a hue at a readable strength and brightness: uniform RGB came out near black often (owner 12-16: random
        // looks with all-black garments)
        let rgb = crate::spectrum_wheel::hsv_to_rgb(pick(7, 360), 0.20 + pick(23, 61) / 100.0, 0.45 + pick(41, 51) / 100.0);
        let item = g.pieces[i].item;
        g.selected = i;
        g.pieces[i].dyed_rgb = Some(rgb);
        g.pending = Some(gd::DyeAction::Try { slot: g.pieces[i].slot, item, rgb });
        g.rev += 1;
        drop(g);
        self.random_dyes.0.retain(|&x| x != item);
        self.pages.dye.reset_sync();
    }

    /// A None / Default / Random change: the look changes at once, the host's copy gets it as one change, one Undo step.
    fn apply_kind_change(&mut self, change: cac_core::wardrobe_reset::Change) {
        self.wear_state_reset();
        if self.kind_changes.len() < 16 {
            self.kind_changes.push((change.remove.iter().map(|p| p.item).collect(), change.add.iter().map(|p| (p.item, p.pack)).collect()));
        }
        let look = change.apply(&self.view.committed);
        self.set_look(look, true);
    }

    /// The worn pieces: the look's, plus on the host's preview copy the takeover's base (`set_host_worn`), which holds
    /// pieces the menu's own look never had (r18g: None / Default found nothing to change); the look's piece keeps its
    /// variant.
    fn worn_with_host(&self) -> Vec<Piece> {
        let mut worn = self.view.committed.outfit.pieces().to_vec();
        if let Some(h) = &self.host_worn {
            let mut extra: Vec<u32> = h.iter().copied().filter(|i| !worn.iter().any(|p| p.item == *i)).collect();
            extra.sort_unstable();
            worn.extend(extra.into_iter().map(Piece::new));
        }
        worn
    }

    fn card_of_item(&self, item: u32) -> Option<&Model> {
        self.models.iter().find(|x| !models::is_reset_card(x) && x.items.contains(&item))
    }

    fn chip_of_item(&self, item: u32) -> Option<String> {
        self.card_of_item(item).map(|x| models::chip_of(&x.category, &x.name))
    }

    /// A random variation of card `m` the title draws on this body (the lead when the card shows none).
    fn random_variant(&self, m: usize, seed: u64) -> usize {
        let items = &self.models[m].items;
        // never a variation the title does not draw or load (the gold-finish ones, owner 12-17)
        let drawn: Vec<usize> = (0..items.len()).filter(|&v| !self.hidden.contains(&items[v]) && !self.unavailable.contains(&items[v])).collect();
        cac_core::wardrobe_reset::random_index(drawn.len(), seed).map_or(0, |i| drawn[i])
    }

    /// Whether Random may pick card `m`: a piece this body can wear, listed by the menu, and not worn already.
    fn random_pick_ok(&self, m: usize, worn: &HashSet<u32>) -> bool {
        let x = &self.models[m];
        !models::is_reset_card(x)
            && !models::is_unwearable_card(x)
            && x.note.is_none()
            && !x.unnamed
            && !models::auto_named(&x.name)
            && !self.is_hidden(x)
            && !self.unavailable_hidden(x)
            && !x.items.iter().any(|i| cac_core::outfits::is_placeholder(*i) || worn.contains(i))
            // a card with a hidden variation stays in play: only that variation is skipped (`random_variant`, owner 12-17)
            && x.items.iter().any(|i| !self.unavailable.contains(i) && !self.hidden.contains(i))
            // never a piece the card pictures caught showing nudity (owner 12-17), unless NSFWear is installed
            && (cac_core::addon::is_loaded() || !x.items.iter().any(|i| cac_core::bare::shows_nudity(*i)))
            && self.fits(m)
    }

    /// Random look: one random hairstyle, hair colour, top, bottom and shoes; whatever covers them (jackets, dresses,
    /// suits, hats, masks) comes off. The rest stays. One Undo step, dressed like a None / Default card.
    fn random_look(&mut self) {
        use cac_core::wardrobe_reset::{random_index, Change};
        if self.foreign_model {
            // a character that can't wear player clothing: one of its own outfits and a hair colour (owner 12-16)
            self.random_outfit_tried.clear();
            self.random_own_outfit();
            self.random_hair_colour();
            return;
        }
        const GROUPS: [&[&str]; 4] = [
            &["Hairstyles"],
            &["T-Shirts & Tops", "Shirts", "Sweatshirts", "Hoodies"],
            &["Pants", "Shorts", "Skirts"],
            &["Shoes"],
        ];
        const COVERING: [&str; 10] = [
            "Jackets & Coats",
            "Dresses & Jumpsuits",
            "Outfits & Uniforms",
            "Full Suits",
            "Coveralls & Unitards",
            "Bodysuits & Swimsuits",
            "Animal Suits",
            "Hats & Caps",
            "Helmets",
            "Masks",
        ];
        let worn_ids = self.equipped_items();
        let seed = time_seed();
        let mut add = Vec::new();
        let mut picked: Vec<&str> = Vec::new();
        for (g, cats) in GROUPS.iter().enumerate() {
            let pool: Vec<usize> =
                (0..self.models.len()).filter(|&m| cats.contains(&self.models[m].category.as_str()) && self.random_pick_ok(m, &worn_ids)).collect();
            let s = seed.wrapping_add((g as u64 + 1).wrapping_mul(0x9e37_79b9));
            if let Some(m) = random_index(pool.len(), s).map(|i| pool[i]) {
                let v = self.random_variant(m, s.rotate_left(17));
                add.push(self.piece_for(m, Some(v)));
                picked.extend_from_slice(cats);
            }
        }
        if add.is_empty() {
            self.note("Nothing to pick a random look from", Tone::Neutral);
            return;
        }
        let replaced = |c: &str| COVERING.contains(&c) || picked.contains(&c);
        let remove: Vec<Piece> = self
            .worn_with_host()
            .into_iter()
            .filter(|p| self.card_of_item(p.item).is_some_and(|x| replaced(&x.category)))
            .collect();
        let dyed: Vec<u32> = add.iter().filter(|p| !self.models.iter().any(|x| x.items.contains(&p.item) && models::area_of(&x.category) == Area::Hair)).map(|p| p.item).collect();
        let change = Change { remove, add };
        self.apply_kind_change(change);
        // colours: a random hair dye on the copy (kept with Keep like any hair colour) and random garment dyes
        self.random_hair_colour();
        self.random_dyes = (dyed, self.now + 10_000);
        self.note("Random look. Undo brings the old one back.", Tone::Good);
    }

    /// Random character: becomes a random model the browser allows without a confirm; once the change is done the new
    /// character gets a random look (`set_foreign_model` runs it), unless it cannot wear player clothing.
    /// A random character; `look`: a random look on it once it stands there.
    fn random_character(&mut self) {
        if self.mbrowser.borrow().pending(PendingOp::Apply) || self.mbrowser.borrow().swap_busy() {
            self.random_queued = true;
            self.note("Still changing character... the next one follows.", Tone::Neutral);
            return;
        }
        self.random_queued = false;
        let Some(apply) = self.mbrowser.borrow_mut().select_random(time_seed()) else {
            self.note("No other character to pick", Tone::Neutral);
            return;
        };
        self.model_tried = true;
        self.mb_push(apply);
        self.note("Changing character...", Tone::Neutral);
    }

    fn reset_card(&mut self, m: usize) {
        use cac_core::wardrobe_reset::{self as wr, Card};
        let Some((_, card)) = wr::decode(self.models[m].items[0]) else { return };
        let chip = models::chip_of(&self.models[m].category, &self.models[m].name);
        let worn = self.worn_with_host();
        let change = match card {
            Card::Random => {
                self.random_card(&chip);
                return;
            }
            Card::None => wr::none(&worn, |i| self.chip_of_item(i), &chip),
            Card::Default => {
                let source = self.default_outfit.clone().unwrap_or_else(|| self.start.outfit.pieces().to_vec());
                wr::default(&worn, &source, |i| self.chip_of_item(i), &chip)
            }
        };
        if change.is_empty() {
            self.note(&format!("{chip}: {} already", if card == Card::None { "none" } else { "the default" }), Tone::Neutral);
            return;
        }
        self.apply_kind_change(change);
        self.note(&format!("{chip}: {}. Undo brings it back.", if card == Card::None { "all off" } else { "back to the default" }), Tone::Neutral);
    }

    /// The worn chip hover when it changed since the last call: Some(Some(item)) previews the look without `item`,
    /// Some(None) ends that preview; None: unchanged.
    /// The host's hover dwell before a preview starts (the title: `HOVER_DWELL_MS`; 0 = at once).
    pub fn set_hover_dwell_ms(&mut self, ms: u64) {
        self.hover_dwell_ms = ms;
    }

    pub fn take_wear_hover(&mut self) -> Option<Option<u32>> {
        let (item, changed) = self.wear_hover;
        self.wear_hover.1 = false;
        changed.then_some(item)
    }

    pub fn take_removed(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.removed)
    }

    pub fn take_look_actions(&mut self) -> Vec<Btn> {
        std::mem::take(&mut self.look_actions)
    }

    /// True once per confirmed Wear (the card's Wear button, A or Enter on it). The host wears the look on the player.
    pub fn take_wear(&mut self) -> bool {
        std::mem::take(&mut self.wear_asked)
    }

    /// True once per Clean button press. The host washes blood, dirt, grime, and wetness off the player and preview copy.
    pub fn take_clean_request(&mut self) -> bool {
        std::mem::take(&mut self.pending_clean)
    }

    /// The Wear just taken changes the outfit (a kept card). `false`: only eyes, face, body or bounce changed, which Wear
    /// saves without dressing the player again (owner 12-13: an eye-colour-only Wear re-dressed the player and the
    /// title then rebuilt them from their inventory, nearly nude).
    pub fn wear_changes_outfit(&self) -> bool {
        self.wear_outfit
    }

    /// True once per Set photo spot press (Looks tab). The host saves the player's place as the photo spot.
    /// The edited body (the character file's `sex` line).
    pub fn edited_body(&self) -> Gender {
        self.body
    }

    /// The look to export as a shared character file, once per press of Export (name, look).
    pub fn take_export(&mut self) -> Option<(String, Appearance)> {
        self.export_asked.take()
    }

    /// True once per press of Import: the host lists the shared character files (`add_shared`).
    pub fn take_import(&mut self) -> bool {
        std::mem::take(&mut self.import_asked)
    }

    /// The shared characters the host read, as saved looks ("Shared: <name>"; a name already listed is not added
    /// twice). Returns how many were added.
    pub fn add_shared(&mut self, looks: Vec<(String, Appearance)>) -> usize {
        let mut n = 0;
        for (name, look) in looks {
            let name = format!("Shared: {name}");
            if self.lead.saved.len() >= MAX_LOOKS_PER_LEAD || self.lead.saved.iter().any(|(s, l)| *s == name || *l == look) {
                continue;
            }
            self.lead.saved.push((name, look));
            n += 1;
        }
        if n > 0 {
            self.saved_dirty = Some(self.body);
            self.dirty = true;
        }
        n
    }

    pub fn take_photo_spot(&mut self) -> bool {
        std::mem::take(&mut self.photo_spot_asked)
    }

    /// The Wear confirm card is shown (the host takes the preview off the copy while it is, so the copy wears the base).
    pub fn wear_confirm_open(&self) -> bool {
        self.wear_confirm_focus().is_some()
    }

    /// The confirm card's focused button while shown (`Apply` = Wear).
    pub fn wear_confirm_focus(&self) -> Option<ConfirmButton> {
        self.prompt_focus(|p| matches!(p, Prompt::Wear { .. }))
    }

    fn ask(&mut self, prompt: Prompt) {
        let focus = if matches!(prompt, Prompt::Wear { .. }) { ConfirmButton::Apply } else { ConfirmButton::Keep };
        let layer = prompt.layer();
        let card = (prompt, focus);
        match self.prompts.binary_search_by_key(&layer, |(p, _)| p.layer()) {
            Ok(i) => self.prompts[i] = card,
            Err(i) => self.prompts.insert(i, card),
        }
    }

    fn prompt_focus(&self, which: fn(&Prompt) -> bool) -> Option<ConfirmButton> {
        self.prompts.iter().find(|(p, _)| which(p)).map(|p| p.1)
    }

    fn prompt_covers_all(&self) -> bool {
        matches!(self.prompts.last(), Some((Prompt::Wear { .. } | Prompt::Target(_), _)))
    }

    /// Where the Wear confirm card lies (the middle of the canvas).
    pub(crate) fn wear_confirm_layout(&self) -> model_confirm::ConfirmLayout {
        Self::confirm_layout(self.geo.w, self.geo.h)
    }

    fn confirm_layout(w: f32, h: f32) -> model_confirm::ConfirmLayout {
        let (w, h) = (w.max(1.0), h.max(1.0));
        let cw = (w - 48.0).clamp(40.0, 668.0);
        model_confirm::layout(Rect::new((w - cw) / 2.0, h * 0.22, cw, (h * 0.5).clamp(88.0, 368.0)))
    }

    pub(crate) fn garment_dye_shown(&self) -> bool {
        Self::dye_tab(self.tab) && self.pages.dye.is_open() && crate::tint_panel::dye_enabled()
    }

    /// Tabs whose cards can be dyed: clothing and headwear (owner 12-17).
    fn dye_tab(t: Tab) -> bool {
        matches!(t, Tab::Clothing | Tab::Headwear)
    }

    /// Locks Garment Dye to the card the user is on: its worn item, or else the piece last put on from
    /// this tab. Nothing else is ever dyed from the panel (owner 12-17).
    fn select_garment_dye_for_context(&mut self) {
        let worn = self.equipped_items();
        let focused = self.results.get(self.focus).and_then(|&m| self.models.get(m)).and_then(|m| m.items.iter().copied().find(|i| worn.contains(i)));
        let target = focused.or(self.last_clothing_item.filter(|i| worn.contains(i)));
        {
            let mut g = cac_body_pure::garment_rgb::lock();
            for p in &mut g.pieces {
                if p.label.starts_with("Piece #") {
                    if let Some(m) = self.models.iter().find(|m| m.items.contains(&p.item)) {
                        p.label = m.name.clone();
                    }
                }
            }
        }
        self.pages.dye.set_target(target);
    }

    pub fn addon_panel_shown(&self) -> Option<usize> {
        if self.tab != Tab::Addon {
            return None;
        }
        let chip = self.category.as_deref()?;
        cac_body_pure::addon_panel::find_by_chip(chip)
    }

    pub(crate) fn tab_label(tab: Tab, fallback: &str) -> String {
        if tab == Tab::Addon {
            cac_core::addon::tab_label().unwrap_or_else(|| fallback.to_string())
        } else {
            fallback.to_string()
        }
    }

    /// True while the Fur tab's zone colourway picker panel is open over the card grid.
    pub fn fur_colour_shown(&self) -> bool {
        self.tab == Tab::Fur && self.pages.fur.open_item().is_some()
    }

    /// The item id open in the Fur zone colourway picker, if any.
    pub fn fur_colour_open_item(&self) -> Option<u32> {
        self.fur_colour_shown().then(|| self.pages.fur.open_item()).flatten()
    }

    pub fn fur_colour_panel(&self) -> &crate::fur_colour_panel::FurColourPanel {
        &self.pages.fur
    }

    /// True when the full-suit colour picker is toggled into Mask-only mode (signals overlay to frame the Face camera).
    pub fn fur_colour_mask_only(&self) -> bool {
        self.fur_colour_shown() && self.pages.fur.suit_mask_only()
    }

    /// The Fur item id whose zone colourway picker can open for result card `idx`.
    /// Returns Some for 3-zone palette items, per-part RGB material masks (`c69879c5`/`f253ef95`),
    /// and Fox/Cat whole-suit presets (`PRESET_FOX`/`PRESET_CAT`).
    pub(crate) fn card_zone_item(&self, idx: usize) -> Option<u32> {
        let &m = self.results.get(idx)?;
        let model = &self.models[m];
        if model.note.is_some() {
            return None;
        }
        if self.tab == Tab::Accessories {
            const RECOLORABLE_GRILLZ: [u32; 4] = [0x3B36_7C8F, 0x9CB0_EAB2, 0x5E8B_3D38, 0x11E6_C54D];
            return (model.category == "Grills"
                && crate::tint_panel::grillz_enabled()
                && RECOLORABLE_GRILLZ.contains(&model.items[0]))
                .then(|| model.items[0]);
        }
        if self.tab != Tab::Fur {
            return None;
        }
        let item = model.items[self.variant_of(m).min(model.items.len() - 1)];
        if !self.fur.contains(&item) {
            return None;
        }
        if cac_core::mat_override::editable(item) || cac_core::mat_override::preset_of(item).is_some() {
            return Some(item);
        }
        if self.fur_palettes.is_empty() {
            return None;
        }
        // only items a palette really lists (baked 0xfcef23e3 items have none: bug C1, no Zones pill)
        self.fur_palettes.palette_owned_by_item(item)?;
        Some(item)
    }

    /// Opens the Fur zone colourway picker for result card `idx`.
    pub fn open_fur_colour_picker(&mut self, idx: usize) -> bool {
        let Some(item) = self.card_zone_item(idx) else { return false };
        let m = self.results[idx];
        let name = self.models[m].name.clone();
        let initial_rgb = self.picker_start_rgb(item, false);
        self.pages.fur.open(m, item, name, initial_rgb);
        self.focus = idx;
        self.strip_for = None;
        self.search_focus = false;
        self.dirty = true;
        true
    }

    /// Closes the Fur zone colourway picker, returning to the Fur card grid.
    pub fn close_fur_colour_picker(&mut self) {
        if self.pages.fur.open_item().is_some() {
            self.pages.fur.close();
            self.dirty = true;
        }
    }

    fn picker_start_rgb(&self, item: u32, mask_only: bool) -> [u8; 3] {
        crate::fur_colour_panel::picker_view(&self.fur_palettes, &self.colourways, &self.mat_overrides, self.colourway_lead, item, mask_only)
            .and_then(|pv| pv.zones.first().map(|z| z.rgb))
            .unwrap_or([214, 96, 19])
    }

    fn apply_fur_colour_action(&mut self, act: crate::fur_colour_panel::Action) {
        use crate::fur_colour_panel::Action;
        use cac_core::mat_override::{editable, preset_of};
        let mask_only = self.pages.fur.suit_mask_only();
        match act {
            Action::None => {}
            Action::Close => self.close_fur_colour_picker(),
            Action::ToggleMaskOnly => {
                if let Some(item) = self.fur_colour_open_item() {
                    let rgb = self.picker_start_rgb(item, !mask_only);
                    self.pages.fur.toggle_suit_mask_only(rgb);
                    self.dirty = true;
                }
            }
            Action::CycleEyeStyle { item } => {
                let target = cac_core::mat_override::preset_of(item).map_or(item, |p| p.mask);
                if cac_core::mat_override::supports_eye_style(target) {
                    let cur = self.mat_overrides.eye_style(target);
                    let next = if cur >= 3 { 1 } else { cur + 1 };
                    if self.mat_overrides.set_eye_style(target, next) {
                        self.mat_overrides_dirty = true;
                        let name = match next {
                            2 => "Heart",
                            3 => "Round",
                            _ => "Star",
                        };
                        self.note(&format!("Mask eyes: {name}"), Tone::Neutral);
                    }
                }
            }
            Action::PickRow { item, zone, palette, row } => {
                let target = preset_of(item).filter(|_| mask_only).map_or(item, |p| p.mask);
                self.pick_zone_swatch(target, zone, palette, row);
            }
            Action::PickColour { item, zone, rgb } => {
                let preset = preset_of(item).filter(|_| !editable(item));
                let target = preset.filter(|_| mask_only).map_or(item, |p| p.mask);
                if let Some(preset) = preset.filter(|_| !mask_only) {
                    if let Some(lead) = self.colourway_lead {
                        if cac_core::mat_override::apply_suit_zone_rgb(
                            &self.fur_palettes,
                            &mut self.colourways,
                            &mut self.mat_overrides,
                            lead,
                            preset,
                            zone as usize,
                            rgb,
                        ) {
                            self.colourways_dirty = true;
                            self.mat_overrides_dirty = true;
                            self.note(&format!("{} zone {} synced", preset.name, zone + 1), Tone::Neutral);
                        }
                    } else {
                        self.no_colourway_lead();
                    }
                } else if editable(target) {
                    if self.mat_overrides.set(target, zone, Some(rgb)) {
                        self.mat_overrides_dirty = true;
                        self.note("Mask RGB updated (painted eyes kept intact)", Tone::Neutral);
                    }
                } else {
                    self.pick_zone_colour(target, zone, rgb);
                }
            }
            Action::Reset { item } => {
                let preset = preset_of(item).filter(|_| !editable(item));
                let target = preset.filter(|_| mask_only).map_or(item, |p| p.mask);
                if let Some(preset) = preset.filter(|_| !mask_only) {
                    let mut changed = self.mat_overrides.clear_item(preset.mask);
                    if let Some(lead) = self.colourway_lead {
                        if self.colourways.set(lead, preset.mask, None) {
                            self.colourways_dirty = true;
                            changed = true;
                        }
                        for &zi in preset.zone_items {
                            // Cat preset gloves (d33c31b3) default to blue vanilla; restore tan + black pads/claws (matching Cat paws a839d1ac) on Reset.
                            let def = (preset.id == cac_core::mat_override::PRESET_CAT && zi == 0xd33c_31b3)
                                .then_some(cac_core::colourway::Colourway { palette: 0x1a5e_6fbf, rows: [0xe9, 0x00, 0x00] });
                            if self.colourways.set(lead, zi, def) {
                                self.colourways_dirty = true;
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        self.mat_overrides_dirty = true;
                        self.note(&format!("{} reset to default", preset.name), Tone::Neutral);
                    }
                } else if editable(target) {
                    if self.mat_overrides.clear_item(target) {
                        self.mat_overrides_dirty = true;
                        self.note("Mask RGB reset to default", Tone::Neutral);
                    }
                } else if self.clear_colourway(target) {
                    if target != item {
                        self.note("Mask zone colours reset", Tone::Neutral);
                    } else if let Some(lead) = self.colourway_lead {
                        self.note(&format!("Zone colours reset for {}", lead_name(lead)), Tone::Neutral);
                    }
                }
            }
        }
    }

    /// Wear: asks first (the player's outfit changes). The card opens with Wear focused, so A wears and B cancels.
    fn do_wear(&mut self, closing: bool) {
        if !self.wear_confirm_open() {
            self.ask(Prompt::Wear { closing });
            self.search_focus = false;
        }
    }

    fn answer_wear(&mut self, b: ConfirmButton) {
        if b == ConfirmButton::Apply {
            self.model_tried = false;
            self.wear_asked = true;
            self.wear_outfit = self.unworn;
            self.unworn = false;
            // what is worn now is where Reset goes back to (owner 12-17)
            self.start = self.view.committed.clone();
            // the kept hair colour goes on the lead's own ped (a colour tried and not kept yet is kept first)
            let lead = cac_body_pure::haircol::lock().edit_lead;
            if let Some(l) = lead {
                cac_body_pure::haircol::ui_keep();
                cac_body_pure::haircol::commit_wear(l);
            }
            cac_body_pure::garment_rgb::lock().trials = Some(true);
            self.worn_mark = true;
            self.note("Wearing this look on your character...", Tone::Active);
        } else {
            cac_body_pure::haircol::ui_drop_trial();
            cac_body_pure::garment_rgb::lock().trials = Some(false);
            self.note("Not worn. Your character is unchanged.", Tone::Neutral);
        }
    }

    /// This frame's input while the Wear or the target card is shown: only the card hears it (A / Enter answer the
    /// focused button, B / Esc / right click cancel, arrows and LB / RB move the focus, a click on a button answers it).
    fn handle_card_input(&mut self, input: &Input) {
        for k in &input.keys {
            let Some((_, f)) = self.prompts.last_mut() else { return };
            match k {
                Key::Left | Key::Right | Key::Up | Key::Down | Key::TabNext | Key::TabPrev => {
                    *f = flip(*f);
                    self.device = Device::Pad;
                }
                Key::Accept => {
                    let f = *f;
                    return self.answer_card(Some(f));
                }
                Key::Back => return self.answer_card(None),
                _ => {}
            }
        }
        if self.prompts.is_empty() {
            return;
        }
        if input.right_click {
            self.answer_card(None);
        } else if let (true, Hit::Confirm(b)) = (input.click, self.hit) {
            self.answer_card(Some(b));
        }
    }

    fn answer_card(&mut self, button: Option<ConfirmButton>) {
        let answer = button.unwrap_or(ConfirmButton::Keep);
        match self.prompts.pop() {
            Some((Prompt::Wear { closing }, _)) => {
                if closing && button.is_none() {
                    return;
                }
                self.close_ready |= closing;
                self.answer_wear(answer);
            }
            Some((Prompt::Target(target), _)) => self.answer_target(target, answer),
            _ => unreachable!(),
        }
    }

    /// The host's close key: true when the menu may close now. With unworn changes it opens the Wear card in its
    /// close form (Wear / Just exit) and returns false; the host then closes on [`App::take_close`]. A second press
    /// while that card is up closes without wearing.
    pub fn request_close(&mut self) -> bool {
        if self.wear_card_for_close() {
            self.prompts.pop();
            return true;
        }
        if self.model_confirm_focus().is_some() {
            return false;
        }
        if !self.unworn && !body_face_unworn() {
            return true;
        }
        if self.wear_confirm_open() {
            return false;
        }
        self.do_wear(true);
        self.dirty = true;
        false
    }

    /// True once after the menu closed with a Random character model never worn: the host puts back the model the
    /// menu was opened with.
    pub fn take_model_revert(&mut self) -> bool {
        std::mem::take(&mut self.model_revert)
    }

    /// Reset: a Random character not worn is dropped here; the host puts back the character of the last Wear.
    pub fn drop_model_trial(&mut self) -> bool {
        std::mem::take(&mut self.model_tried) | std::mem::take(&mut self.model_revert)
    }

    /// True once after the close card was answered and any Wear it asked for was taken by the host.
    pub fn take_close(&mut self) -> bool {
        if self.close_ready && !self.wear_asked {
            self.close_ready = false;
            return true;
        }
        false
    }

    /// Whether the open Wear card is the one a close asked for (its buttons read Wear / Just exit).
    pub fn wear_card_for_close(&self) -> bool {
        matches!(self.prompts.last(), Some((Prompt::Wear { closing: true }, _)))
    }

    fn history(&mut self, redo: bool) {
        let Some(look) = (if redo { self.lead.redo.pop() } else { self.lead.undo.pop() }) else {
            return self.note(if redo { "Nothing to redo" } else { "Nothing to undo" }, Tone::Neutral);
        };
        self.look_actions.push(if redo { Btn::Redo } else { Btn::Undo });
        self.wear_state_reset();
        let now = self.view.committed.clone();
        if redo { self.lead.undo.push(now) } else { self.lead.redo.push(now) }
        self.set_look(look, false);
    }

    fn capture_live_appearance(&self) -> Option<Appearance> {
        Some(crate::backend::capture_appearance(
            self.host_pairs.as_deref()?.iter().copied(),
            cac_body_pure::haircol::HairShared::shown,
            self.colourway_lead.or_else(|| cac_core::colourway::Lead::of_body(self.body)),
            &self.colourways,
            &self.mat_overrides,
        ))
    }

    fn capture_save_target(&mut self) -> Option<Appearance> {
        if let Some(look) = self.capture_live_appearance() {
            if look.outfit.is_empty() {
                self.note("Nothing worn to save", Tone::Warn);
                return None;
            }
            return Some(look);
        }
        match self.backend.try_save() {
            Ok(look) => Some(look),
            Err(w) => {
                let why = match w {
                    cac_core::SaveWait::NotReady => "Not yet: your character is being put back to your look",
                    cac_core::SaveWait::Mismatch => "Not yet: checking your character against your look",
                    cac_core::SaveWait::Faulted => "Saving is off after an error",
                };
                self.note(why, Tone::Warn);
                None
            }
        }
    }

    fn save_into_new_slot(&mut self, look: Appearance, force_new: bool) {
        if !force_new {
            if let Some(i) = self.lead.saved.iter().position(|(n, l)| *n == self.lead.look_name && *l == look) {
                let name = self.lead.saved[i].0.clone();
                self.lead.look_sel = i;
                self.mark_saved(look);
                self.note(&format!("Already saved as {name}"), Tone::Neutral);
                return;
            }
        }
        if self.lead.saved.len() >= MAX_LOOKS_PER_LEAD {
            self.note(&format!("All {MAX_LOOKS_PER_LEAD} look slots are full — overwrite or delete one in Looks"), Tone::Warn);
            return;
        }
        let name = if self.lead.look_name.trim().is_empty() || self.lead.saved.iter().any(|(n, _)| *n == self.lead.look_name) {
            next_look_name(&self.lead.saved)
        } else {
            self.lead.look_name.clone()
        };
        self.lead.saved.push((name.clone(), look.clone()));
        self.lead.look_name = name.clone();
        self.lead.look_sel = self.lead.saved.len() - 1;
        self.mark_saved(look);
        self.saved_dirty = Some(self.body);
        self.note(&format!("Saved as {name} ({}/{MAX_LOOKS_PER_LEAD})", self.lead.saved.len()), Tone::Good);
    }

    fn mark_saved(&mut self, look: Appearance) {
        if let Some(pairs) = &self.host_pairs {
            self.lead.host_baseline = Some(pairs.iter().copied().collect());
        }
        self.lead.baseline = Some(look);
        self.dirty = true;
    }

    fn do_save(&mut self) {
        if let Some(look) = self.capture_save_target() {
            self.save_into_new_slot(look, false);
        }
    }

    fn do_reset(&mut self) {
        let start = self.start.clone();
        // the copy goes back to the outfit it started with whatever happened (owner 2026-12-10)
        self.look_actions.push(Btn::Reset);
        self.wear_state_reset();
        // the hair colour and garment dyes tried since (Random's) go too (owner 12-17: the hair stayed after Reset)
        cac_body_pure::haircol::ui_drop_trial();
        cac_body_pure::garment_rgb::lock().trials = Some(false);
        if self.view.committed != start {
            self.set_look(start, true);
        }
        self.note("Back to how you started", Tone::Neutral);
    }

    fn take_off(&mut self, p: Piece) {
        self.wear_state_reset();
        // the host's character (the preview copy) takes it off too (owner 12-10 run 12: "why isn't there a remove")
        if self.host_worn.is_some() && self.removed.len() < 64 {
            self.removed.push(p.item);
        }
        let mut look = self.view.committed.clone();
        look.outfit.take_off(p.item);
        // the piece worn may be the fur twin of the card clicked
        if let Some(t) = cac_core::fur::twin(p.item) {
            if self.host_worn.as_ref().is_some_and(|w| w.contains(&t)) && self.removed.len() < 64 {
                self.removed.push(t);
            }
            look.outfit.take_off(t);
        }
        self.set_look(look, true);
    }

    fn handle_input(&mut self, input: &Input) {
        // the Wear and the Create NPC / Play as NPC confirm cards own all input while shown (drawn over everything)
        if self.prompt_covers_all() {
            self.handle_card_input(input);
            return;
        }
        // the open model browser owns the keys, text, wheel and pointer of this frame (the wardrobe behind it gets none)
        if self.mb_open {
            self.handle_model_browser_input(input);
            return;
        }
        // typed text goes to the search box
        if self.search_focus {
            let before = self.search.clone();
            for ch in input.typed.chars().filter(|c| !c.is_control()) {
                if self.search.chars().count() < 40 {
                    self.search.push(ch);
                }
            }
            if input.keys.contains(&Key::Backspace) {
                self.search.pop();
            }
            if self.search != before {
                self.invalidate();
                self.focus = 0;
            }
        }
        for k in &input.keys {
            if self.route_studio_key(*k) {
                continue;
            }
            // the search box is typing: the editing keys (Home, Delete, [ ] \ |, Tab) are not wardrobe commands now
            if self.search_focus && !matches!(k, Key::Accept | Key::Back | Key::Backspace | Key::Down | Key::Search | Key::Categories) {
                continue;
            }
            // The rail (owner 12-17, as in Menyoo): Tab / LB / RB and then Up / Down move a highlight along the tabs;
            // Enter / A opens it, B / Esc drops it, any other key drops it and goes on to the open tab.
            if matches!(k, Key::TabNext | Key::TabPrev) {
                self.device = Device::Pad;
                self.rail_pick = Some(self.step_tab(self.rail_pick.unwrap_or(self.tab), if *k == Key::TabNext { 1 } else { -1 }));
                self.dirty = true;
                continue;
            }
            if let Some(t) = self.rail_pick.take() {
                self.dirty = true;
                if matches!(k, Key::Up | Key::Down | Key::Accept | Key::Back) {
                    match k {
                        Key::Accept => self.set_tab(t),
                        Key::Back => {}
                        _ => self.rail_pick = Some(self.step_tab(t, if *k == Key::Down { 1 } else { -1 })),
                    }
                    continue;
                }
            }
            // Body sliders (pad / keyboard): the widget takes the direction keys and A on its screen
            // slider tabs (Body, Face, Eyes, Settings, Character): Up from the first row reaches the top bar (owner 12-16)
            if self.area().is_none() {
                if matches!(self.cursor, Hit::Btn(_)) && matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Accept | Key::Back) {
                    self.device = Device::Pad;
                    match k {
                        Key::Accept => self.press(self.cursor, true),
                        Key::Back => self.cursor = Hit::None,
                        _ => self.nav(*k),
                    }
                    self.dirty = true;
                    continue;
                }
                let top = match self.tab {
                    Tab::Character => matches!(self.cursor, Hit::None | Hit::Ctl(Ctl::Models | Ctl::Studio)),
                    _ => self.tab_page().is_some_and(|p| self.pages.get(p).at_top()),
                };
                if *k == Key::Up && top {
                    self.device = Device::Pad;
                    self.cursor = Hit::Btn(Btn::Wear);
                    self.dirty = true;
                    continue;
                }
            }
            if let Some(p) = self.page().filter(|p| !self.search_focus && self.pages.get(*p).takes(*k)) {
                if self.pages.get(p).marks_pad(*k) {
                    self.device = Device::Pad;
                }
                let view = self.geo.grid;
                if self.with_page(p, |page, env| page.key(view, env, *k)) {
                    self.dirty = true;
                    continue;
                }
            }
            match k {
                Key::Search if self.area().is_some() => self.search_focus = true,
                Key::Undo => self.history(false),
                Key::Redo => self.history(true),
                Key::Save => self.do_save(),
                Key::Wear => self.do_wear(false),
                Key::CatNext => self.step_category(1),
                Key::CatPrev => self.step_category(-1),
                Key::Back => self.back(),
                Key::Reset if self.press_reset_card(cac_core::wardrobe_reset::Card::Default) => {}
                Key::Reset => self.do_reset(),
                Key::ClearKind => {
                    if !self.press_reset_card(cac_core::wardrobe_reset::Card::None) {
                        self.note("Choose a category first: Del takes everything of it off", Tone::Neutral);
                    }
                }
                Key::Categories if self.area().is_some() => {
                    self.search_focus = false;
                    self.cursor = if matches!(self.cursor, Hit::Chip(_)) { Hit::Card(0) } else { Hit::Chip(self.chip_index()) };
                }
                Key::Fits if self.area().is_some() => self.flip_toggle(0),
                Key::Accept => {
                    if self.search_focus {
                        self.search_focus = false;
                    } else {
                        let at = match self.cursor() {
                            Hit::None if self.tab == Tab::Character => Hit::Ctl(Ctl::ModToggle),
                            c => c,
                        };
                        self.press(at, true);
                    }
                }
                Key::Down if self.search_focus => {
                    self.search_focus = false;
                    self.cursor = Hit::Chip(self.chip_index());
                }
                Key::Up | Key::Down | Key::Left | Key::Right if !self.search_focus => self.nav(*k),
                Key::VarNext | Key::VarPrev => self.step_variant(if *k == Key::VarNext { 1 } else { -1 }),
                _ => {}
            }
        }
        // compare
        let held = input.compare_held && !self.search_focus;
        if held != self.peeking {
            self.backend.send(if held { TryOnInput::PeekDown } else { TryOnInput::PeekUp });
            self.peeking = held;
        }
        // the grid's scrollbar: press on it and drag (owner 2026-12-10); a press on the track jumps there
        if !input.mouse_down {
            self.sb_drag = None;
        }
        if let (Some((_, py)), false) = (self.to_design(input.mouse), self.panel_open) {
            let max = self.max_scroll();
            let g = &self.geo;
            let track = Rect::new(g.grid.right() + 6.0, g.grid.y, 12.0, g.grid.h);
            let th = (g.grid.h / g.content_h.max(1.0) * track.h).max(36.0);
            let ty = track.y + (self.scroll / max.max(1.0)).clamp(0.0, 1.0) * (track.h - th);
            if self.sb_drag.is_none() && input.click && max > 0.0 {
                let px = input.mouse.map_or(-1.0, |p| p.0 / self.scale);
                // the whole gutter between the cards and the panel's edge (owner 12-12: "I STILL can't grab and drag
                // the scroll bar"; the clicks logged never reached the old 6-unit bar at the canvas edge)
                if px >= g.grid.right() && px <= g.panel.right() + 20.0 && py >= track.y && py <= track.bottom() {
                    self.sb_drag = Some(if py >= ty && py <= ty + th { py - ty } else { th / 2.0 });
                }
            }
            if let Some(grab) = self.sb_drag {
                let span = (track.h - th).max(1.0);
                let s = ((py - grab - track.y) / span).clamp(0.0, 1.0) * max;
                self.scroll_floor = 0.0;
                self.scroll_target = s;
                self.scroll = s;
                if self.area().is_some() && self.hover_hold.is_none() {
                    self.hold_hover();
                }
            }
        }
        // a page widget takes the pointer on its screen, drag and wheel included
        let page = self.page().filter(|_| !self.panel_open);
        let (view, ptr) = (self.geo.grid, Pointer { mouse: self.to_design(input.mouse), down: input.mouse_down, click: input.click, wheel: input.wheel });
        let (body_used, redraw) = page.map_or((false, false), |p| self.with_page(p, |page, env| page.pointer(view, env, ptr)));
        self.dirty |= redraw;
        if page != Some(Page::Eyes) {
            // off the Eyes page no swatch is hovered, and the pad's preview there is over
            self.pages.eyes.release_preview();
        }
        // wheel
        let over_chips = matches!(self.hit, Hit::Chip(_)) || self.geo.chips_clip.contains(input.mouse.map_or(-1.0, |p| p.0 / self.scale), input.mouse.map_or(-1.0, |p| p.1 / self.scale));
        if body_used {
            // used by the Body sliders
        } else if input.wheel != 0.0 && self.panel_open && matches!(self.hit, Hit::StudioPanel | Hit::Studio(_)) {
            self.panel.borrow_mut().scroll_by(input.wheel * 120.0);
        } else if input.wheel != 0.0 && !self.panel_open && !self.over_live_stage(input.mouse) && !over_chips {
            // (while the studio panel is open the wardrobe grid is hidden behind the dock and takes no wheel)
            // the user scrolls: any slack above the top glides away
            self.scroll_floor = 0.0;
            self.scroll_target = (self.scroll_target + input.wheel * 120.0).clamp(0.0, self.max_scroll());
            // cards slide under the still pointer: none of them is tried on until the pointer moves
            if self.area().is_some() && self.hover_hold.is_none() {
                self.hold_hover();
            }
        }
        if input.right_click {
            if self.panel_open {
                // the wardrobe behind the dock is hidden: a right click is the panel's Back, never `back()`, which
                // would discard a try-on preview
                self.set_focus_target(FocusTarget::Panel);
                self.panel_key(PanelKey::Back);
            } else {
                self.back();
            }
        }
        if input.click && !body_used {
            if !matches!(self.hit, Hit::StudioPanel | Hit::Studio(_)) && self.focus_target == FocusTarget::Panel {
                self.set_focus_target(FocusTarget::Browser);
            }
            self.press(self.hit, false);
        }
    }

    pub(crate) fn page(&self) -> Option<Page> {
        if let Some(p) = self.tab_page() {
            return self.pages.get(p).live().then_some(p);
        }
        match self.tab {
            Tab::Hair if self.category.as_deref() == Some(crate::hair_colour_panel::CHIP) => Some(Page::HairColour),
            Tab::Accessories if self.pages.grillz.is_open() => Some(Page::Grillz),
            _ if self.garment_dye_shown() => Some(Page::GarmentDye),
            _ => self.addon_panel_shown().map(Page::Addon).or_else(|| self.fur_colour_open_item().map(Page::Fur)),
        }
    }

    pub(crate) fn tab_page(&self) -> Option<Page> {
        Some(match self.tab {
            Tab::Body => Page::Body,
            Tab::Skin => Page::Skin,
            Tab::Face => Page::Face,
            Tab::Eyes => Page::Eyes,
            Tab::Settings => Page::Settings,
            Tab::Animations => Page::Anims,
            _ => return None,
        })
    }

    pub(crate) fn page_env(&self, p: Page) -> Env<'_> {
        Env::new(p, &self.fur_palettes, &self.colourways, &self.mat_overrides, self.colourway_lead, self.pages.fur.suit_mask_only())
    }

    fn with_page<R>(&mut self, p: Page, f: impl FnOnce(&mut dyn crate::page::Panel, &Env<'_>) -> R) -> R {
        let r = {
            let env = Env::new(p, &self.fur_palettes, &self.colourways, &self.mat_overrides, self.colourway_lead, self.pages.fur.suit_mask_only());
            f(self.pages.get_mut(p), &env)
        };
        if let Some(a) = self.pages.fur.take_action() {
            self.apply_fur_colour_action(a);
        }
        r
    }

    fn back(&mut self) {
        // B / Esc on the search box clears its text first (owner 2026-12-10: with no working Backspace a search
        // could not be undone from the pad), then leaves it
        if (self.search_focus || (self.cursor == Hit::Search && self.area().is_some())) && !self.search.is_empty() {
            self.search.clear();
            self.invalidate();
            return;
        }
        if self.search_focus {
            self.search_focus = false;
            return;
        }
        // Back never lets a keep that is still waiting for its piece to load land later
        self.pending_click = None;
        // an open Fur zone colourway picker closes first
        if self.fur_colour_shown() {
            self.close_fur_colour_picker();
            return;
        }
        // an open strip closes first (the trial stays: closing is not reverting)
        // owner 2026-12-10: B steps out one level at a time: the variation swatches, then up to the category bar
        // ("All", "Shirts" ...), then up to the top bar's Save look
        if self.strip_for.is_some() && self.area().is_some() && (self.in_strip() || matches!(self.cursor, Hit::Card(_))) {
            self.close_strip();
            return;
        }
        if self.area().is_some() && !matches!(self.cursor, Hit::Btn(_)) {
            self.cursor = if matches!(self.cursor, Hit::Chip(_)) { Hit::Btn(Btn::Wear) } else { Hit::Chip(self.chip_index()) };
            return;
        }
        if self.tab == Tab::Looks && matches!(self.cursor, Hit::Ctl(_)) {
            self.cursor = Hit::None;
            return;
        }
        if self.view.preview.is_some() || !matches!(self.view.status, TryOnStatus::Idle) {
            self.backend.send(TryOnInput::Discard);
        }
    }

    /// The shown tab `d` steps from `from` on the rail (hidden tabs are stepped over, the ends wrap).
    fn step_tab(&self, from: Tab, d: i32) -> Tab {
        let i = TABS.iter().position(|t| t.0 == from).unwrap() as i32;
        let n = TABS.len() as i32;
        (1..=n).map(|k| TABS[((i + d.signum() * k).rem_euclid(n)) as usize].0).find(|t| self.tab_shown(*t)).unwrap_or(from)
    }

    /// Whether a tab is on the rail: every tab, except Addon unless an add-on is loaded, enabled, and passes its gate.
    pub fn tab_shown(&self, t: Tab) -> bool {
        match t {
            Tab::Addon => self.addon_visible(),
            Tab::Skin => crate::body_panel::skin_enabled() || self.tab == Tab::Skin,
            Tab::Fur => !self.fur.is_empty() && cac_core::menu_settings::snapshot().0.on(cac_core::menu_settings::SHOW_FUR_TAB),
            _ => true,
        }
    }

    /// The Fur tab's items (villain-wear-furry.tsv, sorted or not); empty = no Fur tab.
    /// Items wearable on both bodies through a live twin (`add_items`); the grid rebuilds when the set changes.
    pub fn set_cross_fit(&mut self, items: &[u32]) {
        self.dirty |= set_if_changed(&mut self.cross_fit, items.iter().copied().collect());
    }

    pub fn set_fur(&mut self, items: Vec<u32>) {
        let mut set: HashSet<u32> = items.into_iter().collect();
        if !set.is_empty() {
            for p in cac_core::mat_override::SUIT_PRESETS {
                set.insert(p.id);
                if !self.models.iter().any(|m| m.items.first() == Some(&p.id)) {
                    let hay = format!("{} full suits fur preset", p.name.to_lowercase());
                    self.models.push(models::Model {
                        name: p.name.to_string(),
                        category: models::FUR_OUTFITS_CHIP.to_string(),
                        gender: Gender::Any,
                        items: vec![p.id],
                        variants: vec!["5-piece synced set".to_string()],
                        kinds: vec![None],
                        hay: vec![hay],
                        base: None,
                        unnamed: false,
                        note: None,
                        group: None,
                    });
                }
            }
        }
        self.dirty |= set_if_changed(&mut self.fur, set);
    }

    /// The Fur tab's items.
    pub fn fur_items(&self) -> &HashSet<u32> {
        &self.fur
    }

    /// Whether a card is listed on the tab of `area`: by its category, and on Fur when one of its items is a fur item.
    fn in_area(&self, m: &models::Model, area: Area) -> bool {
        // the Hair tab's colours are the colour panel's (RGB and every hair swatch, beards and brows too), and Lucia
        // gets no NPC beards: no colour cards, no beard cards (owner 12-17)
        if area == Area::Hair && (models::is_swatch_category(&m.category) || (m.category == "Facial Hair" && self.body == Gender::Female)) {
            return false;
        }
        if area == Area::Fur {
            !models::is_reset_card(m) && m.items.iter().any(|i| self.fur.contains(i))
        } else {
            // fur items and Fur suit presets show ONLY on the Fur tab (owner 12-11 run 37; 12-14: presets share
            // FUR_OUTFITS_CHIP == "Outfits" and must never appear in Clothing -> Outfits); real game outfits keep Clothing
            let is_fur_preset = m.items.iter().any(|&i| cac_core::mat_override::preset_of(i).is_some());
            models::area_of(&m.category) == area && !is_fur_preset && (m.note.is_some() || models::is_outfit_category(&m.category) || !m.items.iter().any(|i| self.fur.contains(i)))
        }
    }

    /// The title's tint palettes (villain-wear-fur-palette.tsv) for the zone colour picker: rows grouped by colour
    /// family, plus snapping of a wheel colour to the nearest row. Empty when the file is absent.
    pub fn fur_palettes(&self) -> &cac_core::fur_palette::PaletteTable {
        &self.fur_palettes
    }

    pub fn set_fur_palettes(&mut self, t: cac_core::fur_palette::PaletteTable) {
        self.fur_palettes = t;
        self.dirty = true;
    }

    /// The saved colourways (host, at start). Not marked for the host.
    pub fn set_colourways(&mut self, b: cac_core::colourway::ColourwayBook) {
        self.colourways = b;
        self.dirty = true;
    }

    /// The lead the Fur tab's zone picker edits: the edited target when it is Jason or Lucia (the preview copy shows
    /// that lead), None for an NPC target.
    pub fn set_colourway_lead(&mut self, lead: Option<cac_core::colourway::Lead>) {
        if self.colourway_lead != lead {
            self.colourway_lead = lead;
            if self.tab == Tab::Fur || self.fur_colour_shown() {
                self.dirty = true;
            }
        }
    }

    /// The zone picker of one Fur card: the colourway it starts from for the current lead and the swatch deck
    /// (`PaletteTable::deck`: garment palettes first, then `ped_tint_hair` by family). None for an item no palette
    /// lists or with no lead to colour.
    pub fn zone_picker(&self, item: u32) -> Option<(cac_core::colourway::Colourway, Vec<(String, Vec<&cac_core::fur_palette::Swatch>)>)> {
        let lead = self.colourway_lead?;
        let start = cac_core::colourway::start_for(&self.fur_palettes, &self.colourways, lead, item)?;
        Some((start, self.fur_palettes.deck()))
    }

    /// A deck swatch for zone `zone`: a row of the colourway's own palette is taken as is; a row of another palette
    /// is snapped to the nearest row of the item's palette by its colour (the record route writes rows of the
    /// parent's palette only: dll add_items refuses `palette_differs_from_parent`).
    pub fn pick_zone_swatch(&mut self, item: u32, zone: u8, palette: u32, row: u8) -> bool {
        let Some((start, _)) = self.zone_picker(item) else { return self.no_colourway_lead() };
        if palette == start.palette {
            return self.pick_zone_row(item, zone, row);
        }
        let Some(rgb) = self.fur_palettes.row(palette, row).map(|r| r.mid) else {
            return false;
        };
        self.pick_zone_colour(item, zone, rgb)
    }

    /// The current lead's colourway of a card, if any.
    pub fn colourway_of(&self, item: u32) -> Option<cac_core::colourway::Colourway> {
        self.colourways.get(self.colourway_lead?, item)
    }

    /// A swatch (row) picked for zone `zone` of a card: the current lead only.
    pub fn pick_zone_row(&mut self, item: u32, zone: u8, row: u8) -> bool {
        let Some((start, _)) = self.zone_picker(item) else { return self.no_colourway_lead() };
        let next = cac_core::colourway::pick_row(start, zone, row);
        self.put_colourway(item, next)
    }

    /// A wheel colour for zone `zone`: snapped to the nearest row of the card's palette.
    pub fn pick_zone_colour(&mut self, item: u32, zone: u8, rgb: [u8; 3]) -> bool {
        let Some((start, _)) = self.zone_picker(item) else { return self.no_colourway_lead() };
        let next = cac_core::colourway::pick_colour(&self.fur_palettes, start, zone, rgb);
        self.put_colourway(item, next)
    }

    /// Back to the item's own colours for the current lead.
    pub fn clear_colourway(&mut self, item: u32) -> bool {
        let Some(lead) = self.colourway_lead else { return self.no_colourway_lead() };
        let changed = self.colourways.set(lead, item, None);
        self.colourways_dirty |= changed;
        changed
    }

    fn put_colourway(&mut self, item: u32, cw: Option<cac_core::colourway::Colourway>) -> bool {
        let (Some(lead), Some(cw)) = (self.colourway_lead, cw) else { return false };
        let changed = self.colourways.set(lead, item, Some(cw));
        if changed {
            self.colourways_dirty = true;
            self.note(&format!("Zone colours set for {}", lead_name(lead)), Tone::Neutral);
        }
        changed
    }

    fn no_colourway_lead(&mut self) -> bool {
        if self.colourway_lead.is_none() {
            self.note("Zone colours are per lead: pick Jason or Lucia", Tone::Neutral);
        }
        false
    }

    /// The book when it changed since the last take (the host saves it and hands it to the dress paths).
    pub fn take_colourways(&mut self) -> Option<cac_core::colourway::ColourwayBook> {
        std::mem::take(&mut self.colourways_dirty).then(|| self.colourways.clone())
    }

    /// Saved per-part RGB material overrides (host, at start). Not marked dirty.
    pub fn set_mat_overrides(&mut self, b: cac_core::mat_override::MatOverrideBook) {
        self.mat_overrides = b;
        self.dirty = true;
    }

    /// Per-part RGB material overrides when changed since the last take.
    pub fn take_mat_overrides(&mut self) -> Option<cac_core::mat_override::MatOverrideBook> {
        std::mem::take(&mut self.mat_overrides_dirty).then(|| self.mat_overrides.clone())
    }

    /// Preview dots for a Fur card's "Zones" pill when custom colours are active.
    pub(crate) fn card_zone_dots(&self, item: u32) -> Option<[[u8; 3]; 3]> {
        if cac_core::mat_override::editable(item) {
            if !self.mat_overrides.has_any(item) {
                return None;
            }
            let parts: Vec<u8> = cac_core::mat_override::edit_parts(item).map(|p| p.part).collect();
            let c0 = self.mat_overrides.effective_rgb(item, parts[0]).unwrap_or([128, 128, 128]);
            let c1 = parts.get(1).and_then(|&p| self.mat_overrides.effective_rgb(item, p)).unwrap_or(c0);
            let c2 = parts.get(2).and_then(|&p| self.mat_overrides.effective_rgb(item, p)).unwrap_or(c1);
            return Some([c0, c1, c2]);
        }
        if let Some(preset) = cac_core::mat_override::preset_of(item) {
            let has_mat = self.mat_overrides.has_any(preset.mask);
            let has_cw = self.colourway_lead.is_some_and(|l| preset.zone_items.iter().any(|&zi| self.colourways.get(l, zi).is_some()));
            if !has_mat && !has_cw {
                return None;
            }
            let z0 = preset.mask_z0_parts.first().and_then(|&p| self.mat_overrides.effective_rgb(preset.mask, p)).unwrap_or([188, 74, 0]);
            let z1 = preset.mask_z1_parts.first().and_then(|&p| self.mat_overrides.effective_rgb(preset.mask, p)).unwrap_or([172, 168, 124]);
            let z2 = preset.mask_z2_parts.first().and_then(|&p| self.mat_overrides.effective_rgb(preset.mask, p)).unwrap_or([34, 26, 21]);
            return Some([z0, z1, z2]);
        }
        let cw = self.colourway_of(item)?;
        let rgb = |z: usize| self.fur_palettes.row(cw.palette, cw.rows[z]).map_or([128, 128, 128], |s| s.mid);
        Some([rgb(0), rgb(1), rgb(2)])
    }

    /// Enables or disables the external add-on tab (default off: the tab never shows).
    pub fn set_addon(&mut self, on: bool) {
        if set_if_changed(&mut self.addon_on, on) {
            self.addon_changed();
        }
    }

    /// The edited character's model name for the add-on gate. Empty = not known.
    pub fn set_addon_name(&mut self, name: &str) {
        if self.addon_name != name {
            self.addon_name = name.to_string();
            self.addon_changed();
        }
    }

    /// The edited character's body for filtering add-on tab items; None = the edited lead's body.
    pub fn set_addon_body(&mut self, body: Option<Gender>) {
        if set_if_changed(&mut self.addon_body, body) {
            self.invalidate();
        }
    }

    /// The edited character's model key as the host read it (None = unknown: add-on tab stays hidden).
    pub fn set_addon_model(&mut self, model: Option<u64>) {
        if set_if_changed(&mut self.addon_model, model) {
            self.addon_changed();
        }
    }

    /// The external add-on tab may show: switched on, an add-on is registered, and the edited character passes its gate.
    pub fn addon_visible(&self) -> bool {
        self.addon_on
            && cac_core::addon::is_loaded()
            && self.addon_model.is_some_and(|m| {
                m != 0
                    && cac_core::addon::gate(
                        m,
                        &self.addon_name,
                        &self.equipped_items().iter().copied().collect::<Vec<_>>(),
                    )
                    .is_ok()
            })
    }

    fn addon_changed(&mut self) {
        let v = self.addon_visible();
        if !v && self.tab == Tab::Addon {
            self.set_tab(Tab::Character);
        }
        self.invalidate();
    }

    fn set_tab(&mut self, t: Tab) {
        self.rail_pick = None;
        if t == Tab::Addon && !self.addon_visible() {
            return;
        }
        if t != self.tab {
            if self.tab == Tab::Animations {
                crate::anims_panel::apply(crate::anims_panel::Act::Stop); // leaving the tab stops the animation
            }
            self.release_pages();
            self.pages.dye.set_open(false);
            self.pending_click = None;
            self.backend.send(TryOnInput::HoverEnd);
            self.sent = None;
            self.tab = t;
            self.category = None;
            self.default_chip = true;
            self.search.clear();
            self.search_focus = false;
            self.focus = 0;
            self.pad_grid_armed = false;
            self.hover_hold = self.mouse_px.or(Some((-1.0, -1.0)));
            self.cursor = if self.area().is_some() { Hit::Card(0) } else { Hit::None };
            self.wear_all = false;
            self.invalidate();
        }
    }

    fn release_pages(&mut self) {
        self.set_model_browser_open(false);
        self.pages.leave();
    }

    fn step_category(&mut self, d: i32) {
        if self.area().is_none() {
            return;
        }
        let n = self.cats.len() as i32 + 1;
        let cur = self.chip_index() as i32;
        let next = (cur + d).rem_euclid(n);
        self.set_category(self.cats.get(next as usize).map(|c| c.0.clone()));
    }

    pub fn set_category(&mut self, c: Option<String>) {
        self.default_chip = false;
        if self.category != c {
            self.pages.fur.close();
            self.category = c;
            self.focus = 0;
            self.pad_grid_armed = false;
            self.hover_hold = self.mouse_px.or(Some((-1.0, -1.0)));
            self.invalidate();
        }
    }

    fn move_focus(&mut self, k: Key) {
        let cols = self.geo.cols.max(1);
        let n = self.results.len();
        if n == 0 {
            return;
        }
        let f = self.focus;
        self.focus = match k {
            Key::Left => f.saturating_sub(1),
            Key::Right => (f + 1).min(n - 1),
            Key::Up => f.saturating_sub(cols),
            Key::Down => (f + cols).min(n - 1),
            _ => f,
        };
        self.pad_grid_armed = true;
        self.scroll_to_focus();
    }

    fn step_variant(&mut self, d: i32) {
        // only on the card the focus shows: the grid or its strip (never a card hidden behind search, chips, filters)
        if self.area().is_none() || self.search_focus || self.cursor_card().is_none() {
            return;
        }
        let Some(&m) = self.results.get(self.focus) else { return };
        let n = self.models[m].items.len() as i32;
        if n < 2 {
            if self.card_zone_item(self.focus).is_some() {
                self.open_fur_colour_picker(self.focus);
            }
            return;
        }
        let cur = self.variant_of(m) as i32;
        let v = (cur + d).rem_euclid(n) as usize;
        self.variant_sel.insert(m, v);
        if matches!(self.cursor, Hit::Swatch(_)) {
            self.cursor = Hit::Swatch(v);
        }
        if self.strip_for != Some(m) {
            // opening (or switching to) this card's strip: the same anchoring and pointer hold as a click
            self.open_strip(self.focus);
        }
    }

    /// Opens the strip of result `i` under its row (switching from another card's).
    /// The card stays where it is on screen, and nothing under the still pointer is tried on until it moves.
    fn open_strip(&mut self, i: usize) {
        let Some(&m) = self.results.get(i) else { return };
        if !self.opens_strip(m) {
            return;
        }
        self.anchor_card(i);
        self.strip_for = Some(m);
        self.hold_hover();
    }

    /// Closes the open strip (Back, Escape, right click), keeping whatever is being tried on.
    fn close_strip(&mut self) {
        if let Some(m) = self.strip_for.take() {
            // the variation being tried on becomes the card's selection, so the card (which keeps the focus) goes on
            // showing it: closing is not reverting
            if let Some(v) = self.sent.and_then(|p| self.models[m].items.iter().position(|&it| it == p.item)) {
                self.variant_sel.insert(m, v);
                self.pad_grid_armed = true;
            }
            if let Some(i) = self.results.iter().position(|&x| x == m) {
                self.anchor_card(i);
            }
            if self.in_strip() {
                self.cursor = Hit::Card(0);
            }
            self.hold_hover();
        }
    }

    fn anchor_card(&mut self, i: usize) {
        // where the card was DRAWN when it was clicked (a glide may have moved the grid since that frame's layout)
        let top = self.geo.cards.iter().find(|(x, _)| *x == i).map(|(_, r)| r.y + (self.scroll - self.scroll_drawn));
        // a glide in progress stops: the clicked card stays where it was clicked
        self.scroll_target = self.scroll;
        self.anchor = top.map(|y| (i, y));
        self.focus = i;
    }

    fn hold_hover(&mut self) {
        if self.device == Device::Mouse {
            self.hover_hold = self.mouse_px;
        }
    }

    /// After a layout change asked for by `open_strip` / `close_strip`: put the anchored card back where it was, then
    /// bring the open strip into view without pushing its card off the top.
    fn apply_anchor(&mut self, w: f32, h: f32) {
        let Some((i, y0)) = self.anchor.take() else { return };
        if let Some(r) = self.geo.cards.iter().find(|(x, _)| *x == i).map(|x| x.1) {
            let d = r.y - y0;
            if d.abs() > 0.01 {
                let max = self.max_scroll();
                // at the top of the grid the card can only stay put by resting above the top: allow exactly that
                self.scroll_floor = self.scroll_floor.min(self.scroll + d).min(0.0);
                self.scroll = (self.scroll + d).clamp(self.scroll_floor, max.max(self.scroll_floor));
                self.scroll_target = (self.scroll_target + d).clamp(self.scroll_floor, max.max(self.scroll_floor));
                self.relayout(w, h);
            }
        }
        if let (Some(s), Some(r)) = (self.geo.strip, self.geo.cards.iter().find(|(x, _)| *x == i).map(|x| x.1)) {
            // the whole strip when there is room for it, never pushing its card out of view (at most to the grid's top)
            let over = s.bottom() - self.geo.grid.bottom();
            let room = r.y - self.geo.grid.y;
            if over > 0.0 && room > 0.0 {
                self.scroll_target = (self.scroll_target + over.min(room)).clamp(self.scroll_floor, self.max_scroll().max(self.scroll_floor));
            }
        }
    }

    pub(crate) fn in_strip(&self) -> bool {
        matches!(self.cursor, Hit::Swatch(_) | Hit::Style(_) | Hit::StripZones)
    }

    fn cursor_card(&self) -> Option<usize> {
        match self.cursor {
            Hit::Card(_) => Some(self.focus),
            Hit::Swatch(_) | Hit::Style(_) | Hit::StripZones => self.strip_card(),
            _ => None,
        }
    }

    pub(crate) fn ring(&self, h: Hit) -> bool {
        self.device == Device::Pad && self.cursor() == h
    }

    fn confirm_hover(&self) -> Option<ConfirmButton> {
        match self.hit {
            Hit::Confirm(b) => Some(b),
            _ => None,
        }
    }

    fn line(h: Hit) -> u8 {
        match h {
            Hit::Btn(_) => 1,
            Hit::Chip(_) => 2,
            Hit::Toggle(_) | Hit::GarmentDyeBtn => 3,
            Hit::Wear(_) | Hit::WearMore => 4,
            Hit::Swatch(_) => 5,
            Hit::Style(_) => 6,
            Hit::Ctl(Ctl::SaveOutfit | Ctl::PutOn | Ctl::ClearOutfit) => 11,
            Hit::Ctl(Ctl::LookBtn(_)) => 12,
            _ => 0,
        }
    }

    fn pad_spots(&self) -> Spots<Hit> {
        self.geo.spots.only(|h| {
            matches!(
                h,
                Hit::Btn(_) | Hit::Search | Hit::GarmentDyeBtn | Hit::Chip(_) | Hit::Toggle(_) | Hit::Wear(_) | Hit::WearMore | Hit::ClearSearch | Hit::Card(_) | Hit::Swatch(_) | Hit::Style(_) | Hit::StripZones | Hit::Ctl(_) | Hit::Look(_)
            )
        })
    }

    fn enter(&self, h: Hit, from: Hit, k: Key) -> Hit {
        let from_strip = matches!(from, Hit::Swatch(_) | Hit::Style(_) | Hit::StripZones);
        match h {
            Hit::Btn(_) if !matches!(from, Hit::Btn(_)) => Hit::Btn(Btn::Wear),
            Hit::Chip(_) if !matches!(from, Hit::Chip(_)) => Hit::Chip(self.chip_index()),
            Hit::Card(_) if from_strip && k == Key::Up => Hit::Card(self.strip_card().unwrap_or(self.focus)),
            Hit::Card(_) if !from_strip => Hit::Card(self.focus),
            Hit::Swatch(_) if !from_strip => self.strip_for.map(|m| Hit::Swatch(self.variant_of(m))).filter(|s| self.geo.spots.has(*s)).unwrap_or(h),
            Hit::Style(_) if !matches!(from, Hit::Style(_)) => {
                let k = self.strip_for.and_then(|m| Some(self.current_style(m, self.style_row_item(m)?).unwrap_or(0)));
                k.map(Hit::Style).filter(|s| self.geo.spots.has(*s)).unwrap_or(h)
            }
            _ => h,
        }
    }

    fn move_to(&mut self, h: Hit) {
        let walked = matches!(self.cursor, Hit::Swatch(_));
        match h {
            Hit::Card(i) => {
                self.focus = i;
                self.pad_grid_armed = true;
            }
            Hit::Swatch(v) => {
                if let (Some(i), Some(m)) = (self.strip_card(), self.strip_for) {
                    self.focus = i;
                    if walked {
                        self.variant_sel.insert(m, v);
                    }
                }
            }
            Hit::Style(_) | Hit::StripZones => {
                if let Some(i) = self.strip_card() {
                    self.focus = i;
                }
            }
            Hit::Look(i) => {
                self.lead.look_sel = i;
                self.confirm_delete = None;
            }
            _ => {}
        }
        self.cursor = h;
        if matches!(h, Hit::Card(_)) || self.in_strip() {
            self.scroll_to_focus();
        }
    }

    /// Arrow keys and the D-pad: the nearest control in that direction on the screen, along a row of like controls
    /// for Left / Right; cards step through the grid by its columns.
    fn nav(&mut self, k: Key) {
        self.device = Device::Pad;
        let from = self.cursor();
        if self.tab == Tab::Character && !matches!(from, Hit::Btn(_)) {
            let controls = self.geo.spots.only(|h| matches!(h, Hit::Ctl(_)));
            if let Some(next) = if controls.has(from) { controls.toward(from, k, false, 2.0) } else { controls.first() } {
                self.move_to(next);
            }
            return;
        }
        let spots = self.pad_spots();
        if let Hit::Card(i) = from {
            let cols = self.geo.cols.max(1);
            let row = i / cols;
            let strip = self.geo.strip_row.filter(|_| self.strip_card().is_some()).is_some_and(|sr| (k == Key::Down && row == sr) || (k == Key::Up && row == sr + 1));
            if strip || (k == Key::Up && i < cols) {
                if let Some(h) = spots.only(|h| h == from || !matches!(h, Hit::Card(_))).toward(from, k, false, 2.0) {
                    self.move_to(self.enter(h, from, k));
                }
            } else {
                self.move_focus(k);
            }
            return;
        }
        if !spots.has(from) {
            let start = if self.area().is_some() { Some(Hit::Card(self.focus)) } else { spots.only(|h| !matches!(h, Hit::Btn(_))).first() };
            if let Some(h) = start {
                self.move_to(h);
            }
            return;
        }
        let line = Self::line(from);
        let row = spots.only(|h| line != 0 && Self::line(h) == line);
        let next = match k {
            Key::Left | Key::Right if row.0.len() > 1 => row.step(from, if k == Key::Right { 1 } else { -1 }),
            Key::Left | Key::Right => spots.toward(from, k, true, 2.0),
            _ => row.row(from, k == Key::Down).or_else(|| spots.only(|h| h == from || line == 0 || Self::line(h) != line).toward(from, k, false, 2.0).map(|h| self.enter(h, from, k))),
        };
        match next {
            Some(h) => self.move_to(h),
            None if k == Key::Down && matches!(from, Hit::Btn(_)) && self.area().is_none() => self.cursor = Hit::None,
            None => {}
        }
    }

    fn chip_index(&self) -> usize {
        self.category.as_ref().and_then(|c| self.cats.iter().position(|x| &x.0 == c)).unwrap_or(self.cats.len())
    }

    /// A top bar button pressed (click or pad): it flashes, then does its action.
    fn press_btn(&mut self, b: Btn) {
        self.btn_flash = Some((b, self.now));
        match b {
            Btn::Undo => self.history(false),
            Btn::Redo => self.history(true),
            Btn::Reset => self.do_reset(),
            Btn::Clean => {
                self.pending_clean = true;
                self.note("Cleaned character", Tone::Good);
            }
            Btn::Save => self.do_save(),
            Btn::Wear => self.do_wear(false),
            Btn::RandomLook => self.random_look(),
            Btn::RandomCharacter => self.random_character(),
        }
    }

    /// A click or A on a piece: keep it. If it is not yet shown the commit waits for it (a short while). `restyle`: a
    /// Style pill was chosen, so a piece already worn is kept in the new style instead of taken off.
    fn request_commit(&mut self, p: Piece, m: usize, restyle: bool) {
        if cac_core::wardrobe_reset::is_card(p.item) {
            self.reset_card(m);
            return;
        }
        if cac_core::outfits::is_placeholder(p.item) || models::is_unwearable_card(&self.models[m]) {
            let why = self.models[m].note.clone().unwrap_or_default();
            self.note(&format!("{}: {why}", self.models[m].name), Tone::Warn);
            return;
        }
        if self.unavailable.contains(&p.item) {
            self.note(cac_core::unavailable::NOTE, Tone::Warn);
            return;
        }
        if !self.fits(m) {
            self.note("Not compatible with this body", Tone::Warn);
            return;
        }
        if self.equipped_items().contains(&p.item) && !restyle {
            // keeping a piece you already wear takes it off (the way to remove what the strip has no room for)
            self.take_off(p);
            self.note("Taken off. Undo brings it back.", Tone::Neutral);
            return;
        }
        if Self::dye_tab(self.tab) {
            self.last_clothing_item = Some(p.item);
        }
        if self.kept.len() < 64 {
            self.kept.push((p.item, self.chosen_style(m, p.item)));
        }
        // worn at once on the card and the character; the host's base confirms it, a refusal reverts it
        self.wear_failed.retain(|f| f.0 != p.item);
        self.wear_pending.retain(|w| w.0 != p.item);
        self.wear_pending.push((p.item, self.now + 12000));
        self.drop_equipped_cache();
        self.wearing = true;
        self.worn_mark = false;
        self.unworn = true;
        self.wearing_name = Some((self.models[m].name.clone(), self.now + 2000));
        self.dirty = true;
        match &self.view.status {
            TryOnStatus::Previewing(q) if *q == p => {
                self.backend.send(TryOnInput::Commit);
            }
            _ => self.pending_click = Some((p, self.now + 8000)),
        }
    }

    /// A look control was used (click, or A on the focused one).
    fn ctl_activate(&mut self, c: Ctl) {
        let on_now = self.controls.frame_work == crate::backend::FrameWork::On;
        if !matches!(c, Ctl::ClearOutfit) {
            self.confirm_clear_until = 0;
        }
        match c {
            Ctl::ModToggle => {
                let on = !self.controls.mod_on;
                self.backend.controls_mut().set_mod_on(on);
                let when = if on_now { "now" } else { "at the next load" };
                self.note(if on { format!("Wearing the chosen look, {when}") } else { format!("{} as the title has {}, {when}", self.who().0, self.who().2) }.as_str(), Tone::Good);
            }
            Ctl::LookPick(i) => {
                // a look shown on the menu's copy only is an unworn change: close asks Wear, and Wear puts it on
                if self.backend.controls_mut().set_look(i) {
                    self.unworn = true;
                    self.worn_mark = false;
                }
                self.note(&format!("Look {i} chosen{}", if on_now { "" } else { ", shown at the next load" }), Tone::Good);
            }
            Ctl::Wardrobe(m) => {
                self.backend.controls_mut().set_wardrobe(m);
                let text = match m {
                    WardrobeMode::Off => "Wardrobe: always the chosen look".to_string(),
                    WardrobeMode::Auto => format!("Wardrobe: the title's wardrobe wins unless the look has {}'s own body", self.who().0),
                    WardrobeMode::On => "Wardrobe: the title's wardrobe, barber and shops always win".to_string(),
                };
                self.note(&text, Tone::Good);
            }
            Ctl::SaveOutfit => match self.backend.controls_mut().save_outfit() {
                Ok(n) => self.note(&format!("Outfit saved ({n} pieces)"), Tone::Good),
                Err(e) => self.note(&e, Tone::Warn),
            },
            Ctl::PutOn => match self.backend.controls_mut().put_on_now() {
                Ok(()) => self.note("Putting your saved outfit on", Tone::Good),
                Err(e) => self.note(&e, Tone::Warn),
            },
            Ctl::Models => {
                self.set_model_browser_open(true);
            }
            Ctl::Studio => {
                self.set_studio_panel_open(true);
            }
            Ctl::LookBtn(a) => {
                self.look_action(a);
            }
            Ctl::Target(c) => self.target_choose(c),
            Ctl::TargetAction(a) => self.target_action(a),
            Ctl::ClearOutfit => {
                if self.controls.saved_pieces == 0 {
                    self.note("No outfit is saved", Tone::Neutral);
                } else if self.now >= self.confirm_clear_until {
                    self.confirm_clear_until = self.now + 4000;
                    self.note("Press Clear outfit again to remove the saved outfit", Tone::Warn);
                } else {
                    self.confirm_clear_until = 0;
                    self.backend.controls_mut().clear_outfit();
                    self.note("Saved outfit cleared", Tone::Neutral);
                }
            }
        }
        self.controls = self.backend.controls();
    }

    pub(crate) fn confirming_clear(&self) -> bool {
        self.now < self.confirm_clear_until
    }

    fn look_action(&mut self, a: LookAct) {
        match a {
            LookAct::PhotoSpot => {
                self.photo_spot_asked = true;
                self.note("Saving this spot as the photo spot", Tone::Neutral);
            }
            LookAct::Export => {
                // the chosen saved look, else what is worn now
                let pick = self.lead.saved.get(self.lead.look_sel).cloned().unwrap_or_else(|| {
                    let name = if self.lead.look_name.trim().is_empty() { next_look_name(&self.lead.saved) } else { self.lead.look_name.clone() };
                    let look = self.capture_live_appearance().unwrap_or_else(|| self.view.committed.clone());
                    (name, look)
                });
                self.note(&format!("Exporting {}", pick.0), Tone::Neutral);
                self.export_asked = Some(pick);
            }
            LookAct::Import => {
                self.import_asked = true;
                self.note("Reading the shared characters", Tone::Neutral);
            }
            LookAct::New => {
                self.confirm_delete = None;
                if self.lead.saved.len() >= MAX_LOOKS_PER_LEAD {
                    self.note(&format!("All {MAX_LOOKS_PER_LEAD} look slots are full — overwrite or delete one first"), Tone::Warn);
                } else if let Some(look) = self.capture_save_target() {
                    self.save_into_new_slot(look, true);
                }
            }
            LookAct::Overwrite => {
                self.confirm_delete = None;
                let Some((name, _)) = self.lead.saved.get(self.lead.look_sel).cloned() else { return };
                if let Some(look) = self.capture_save_target() {
                    self.lead.saved[self.lead.look_sel].1 = look.clone();
                    self.lead.look_name = name.clone();
                    self.mark_saved(look);
                    self.saved_dirty = Some(self.body);
                    self.note(&format!("Updated {name}"), Tone::Good);
                }
            }
            LookAct::Apply => {
                let Some((name, look)) = self.lead.saved.get(self.lead.look_sel).cloned() else { return };
                self.set_look(look.clone(), true);
                self.wear_state_reset();
                self.unworn = true;
                self.wearing = true;
                self.worn_mark = false;
                self.applied_look = Some(look.clone());
                self.lead.host_baseline = Some(look.outfit.pieces().iter().copied().collect());
                self.lead.baseline = Some(look);
                self.lead.look_name = name;
                self.note("Look applied", Tone::Good);
            }
            LookAct::Delete => {
                if self.lead.look_sel >= self.lead.saved.len() {
                    return;
                }
                if self.confirm_delete != Some(self.lead.look_sel) {
                    self.confirm_delete = Some(self.lead.look_sel);
                    self.note("Press Delete again to remove this look", Tone::Warn);
                } else {
                    self.confirm_delete = None;
                    let (gone, _) = self.lead.saved.remove(self.lead.look_sel);
                    if gone == self.lead.look_name {
                        // the worn look no longer has a saved copy: the "Saved" chip must not say it has
                        self.lead.baseline = None;
                        self.lead.host_baseline = None;
                    }
                    self.lead.look_sel = self.lead.look_sel.min(self.lead.saved.len().saturating_sub(1));
                    self.saved_dirty = Some(self.body);
                    self.dirty = true;
                    self.note("Look deleted", Tone::Neutral);
                }
            }
        }
    }

    /// A click, or A on the control the pad is on.
    fn press(&mut self, hit: Hit, pad: bool) {
        if hit != Hit::Search {
            self.search_focus = false;
        }
        match hit {
            Hit::Tab(t) => self.set_tab(t),
            Hit::Btn(b) => self.press_btn(b),
            Hit::Search => self.search_focus = true,
            Hit::Chip(i) => {
                self.set_category(self.cats.get(i).map(|c| c.0.clone()));
                self.cursor = Hit::Card(0);
                if pad || i < self.cats.len() {
                    self.focus = 0;
                    self.scroll_target = 0.0;
                }
                if self.pages.dye.is_open() {
                    self.select_garment_dye_for_context();
                }
            }
            Hit::Toggle(i) => self.flip_toggle(i),
            Hit::Wear(p) => {
                let worn = self.geo.spots.only(|h| matches!(h, Hit::Wear(_)));
                let near = worn.step(hit, -1).filter(|h| *h != hit).or_else(|| worn.step(hit, 1).filter(|h| *h != hit));
                self.take_off(p);
                if pad {
                    self.cursor = near.unwrap_or(hit);
                }
            }
            Hit::WearMore => {
                // only the chip rows change: the scroll and the open strip stay
                self.wear_all = !self.wear_all;
            }
            Hit::Card(i) => {
                let Some(&m) = self.results.get(i) else { return };
                if pad && self.opens_strip(m) {
                    let v = self.variant_of(m);
                    self.open_strip(i);
                    let bare = self.models[m].items.len() <= 1 && self.style_row_item(m).map_or(0, |it| self.styles_of(it).len()) == 0;
                    self.cursor = if bare && self.card_zone_item(i).is_some() { Hit::StripZones } else { Hit::Swatch(v) };
                } else if pad && self.card_zone_item(i).is_some() && self.equipped_variant(m).is_some() {
                    self.open_fur_colour_picker(i);
                } else if !pad && self.opens_strip(m) && self.strip_for != Some(m) {
                    // First click on a card with variations (or wear styles) opens its strip without forcing
                    // wear so users can pick or Combine any variation without replacing worn pieces.
                    // A second click while the strip is already open wears the currently displayed variation.
                    self.open_strip(i);
                } else {
                    self.keep_card(i);
                }
            }
            Hit::Swatch(v) if pad => {
                let (Some(m), Some(i)) = (self.strip_for, self.strip_card()) else { return };
                self.variant_sel.insert(m, v);
                self.cursor = Hit::Card(0);
                // A on the variation already worn opens its colour zones: the pad's way to the card's Zones
                // button when the piece has several variations (owner 12-12: "Can't click zones with gamepad")
                if self.equipped_variant(m) == Some(v) && self.card_zone_item(i).is_some() {
                    self.open_fur_colour_picker(i);
                } else {
                    self.keep_hit(hit);
                }
            }
            Hit::Style(_) if pad => {
                self.cursor = Hit::Card(0);
                self.keep_hit(hit);
            }
            Hit::Swatch(_) | Hit::CardChip(..) | Hit::Style(_) => self.keep_hit(hit),
            Hit::CardZones(i) => {
                if self.tab == Tab::Accessories {
                    if let Some(&m) = self.results.get(i) {
                        let p = self.piece_for(m, None);
                        if !self.equipped_items().contains(&p.item) {
                            self.request_commit(p, m, false);
                        }
                        let title = self.models[m].name.clone();
                        self.pages.grillz.open_for(m, &title);
                        self.dirty = true;
                    }
                } else {
                    self.open_fur_colour_picker(i);
                }
            }
            Hit::StripZones => {
                if pad {
                    self.cursor = Hit::Card(0);
                }
                if let Some(idx) = self.strip_card() {
                    self.open_fur_colour_picker(idx);
                }
            }
            Hit::Look(i) => {
                self.lead.look_sel = i.min(self.lead.saved.len().min(LOOKS_SHOWN).saturating_sub(1));
                self.confirm_delete = None;
                if pad {
                    self.look_action(LookAct::Apply);
                }
            }
            Hit::Ctl(c) => self.ctl_activate(c),
            Hit::GarmentDyeBtn => {
                let open = !self.pages.dye.is_open();
                self.pages.dye.set_open(open);
                self.search_focus = false;
                if open {
                    self.select_garment_dye_for_context();
                }
                self.dirty = true;
            }
            Hit::ClearSearch => {
                self.search.clear();
                self.in_look = false;
                self.category = None;
                // the filter toggles too, or the empty state would not clear
                self.fits_body = false;
                self.show_unnamed = false; // back to its default (unnamed pieces stay a choice)
                self.show_unavailable = true;
                self.invalidate();
            }
            Hit::Studio(t) => {
                self.set_focus_target(FocusTarget::Panel);
                let a = self.panel.borrow_mut().press(&self.world, t);
                self.after_panel(a);
            }
            Hit::StudioPanel => self.set_focus_target(FocusTarget::Panel),
            Hit::Browser(t) => {
                self.mbrowser.borrow_mut().press(t);
                self.process_browser_actions();
            }
            Hit::Confirm(b) if self.prompt_covers_all() => self.answer_card(Some(b)),
            Hit::Confirm(b) => self.answer_confirm(b),
            Hit::None | Hit::Panel | Hit::Strip | Hit::ModelBrowser => {}
        }
    }

    /// The piece the pointer or focus is on, as the session should see it.
    fn target_piece(&self) -> Option<Piece> {
        if let Some(m) = self.page().and_then(|p| self.pages.get(p).card()) {
            return (m < self.models.len()).then(|| self.piece_for(m, None));
        }
        if self.device == Device::Mouse && self.hover_hold.is_some() {
            // the layout moved under a still pointer: keep the current trial until the pointer moves
            return self.sent;
        }
        match (self.device, self.hit) {
            (Device::Mouse, Hit::Card(i)) | (Device::Mouse, Hit::CardZones(i)) => self.results.get(i).map(|&m| self.piece_for(m, None)),
            (Device::Mouse, Hit::CardChip(i, v)) => self.results.get(i).map(|&m| self.piece_for(m, Some(v))),
            (Device::Mouse, Hit::Swatch(v)) => self.strip_for.map(|m| self.piece_for(m, Some(v))),
            (Device::Mouse, Hit::Style(k)) => self.strip_for.and_then(|m| self.style_piece(m, k)),
            (Device::Pad, _) if self.area().is_some() && !self.search_focus => {
                let m = *self.results.get(self.focus)?;
                match self.cursor {
                    Hit::Style(k) => self.style_piece(m, k),
                    Hit::Swatch(v) => Some(self.piece_for(m, Some(v))),
                    Hit::StripZones => Some(self.piece_for(m, Some(self.variant_of(m)))),
                    Hit::Card(_) if self.pad_grid_armed => Some(self.piece_for(m, None)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn step_try_on(&mut self) {
        // while the model browser covers the dock the wardrobe is frozen: nothing is started, ended or discarded
        if self.mb_open {
            return;
        }
        // the strip stays open (click or A opened it) until it is closed, another card's opens, or its card leaves the
        // results
        if self.strip_for.is_some_and(|m| !self.opens_strip(m) || !self.results.contains(&m)) {
            self.strip_for = None;
            if self.in_strip() {
                self.cursor = Hit::Card(0);
            }
        }
        // an item the title does not load is never previewed (villain-wear-unavailable.tsv): its card says why instead
        let aimed = self.target_piece();
        let unloaded = aimed.is_some_and(|p| self.unavailable.contains(&p.item));
        let unwearable_note = aimed.and_then(|p| self.model_of_piece(p)).filter(|&m| models::is_unwearable_card(&self.models[m])).and_then(|m| self.models[m].note.clone());
        let wearable = aimed.filter(|p| !cac_core::outfits::is_placeholder(p.item) && !cac_core::wardrobe_reset::is_card(p.item));
        let target = wearable.filter(|p| !self.unavailable.contains(&p.item) && self.model_of_piece(*p).is_some_and(|m| !models::is_unwearable_card(&self.models[m]) && self.fits(m)));
        let why = if let Some(n) = unwearable_note.as_deref() { n } else if unloaded { cac_core::unavailable::NOTE } else { "Not compatible with this body" };
        if wearable.is_some() && target.is_none() && self.note.as_ref().is_none_or(|n| n.0 != why) {
            self.note(why, Tone::Warn);
        }
        // owner 12-13: a mouse hover previews only after resting HOVER_DWELL_MS on the same piece (sweeping across
        // cards starts nothing); a click, the pad and leaving go at once
        if self.hover_dwell_ms > 0 && self.device == Device::Mouse && target.is_some() && target != self.sent && self.pending_click.is_none_or(|(p, _)| Some(p) != target) {
            match self.hover_dwell {
                Some((p, since)) if Some(p) == target => {
                    if self.now < since + self.hover_dwell_ms {
                        return;
                    }
                }
                _ => {
                    self.hover_dwell = target.map(|p| (p, self.now));
                    return;
                }
            }
        } else {
            // no rest is under way (on the previewed piece, off every card, the pad): a later arrival starts a new one
            self.hover_dwell = None;
        }
        if target != self.sent {
            match target {
                Some(p) => {
                    // the wear style chosen for it goes first (the host hands it to the title with the pick)
                    let chosen = match self.hit {
                        Hit::Style(_) if self.device == Device::Mouse => Some(p.pack),
                        _ if self.device == Device::Pad && matches!(self.cursor, Hit::Style(_)) => Some(p.pack),
                        _ => self.chosen_style_of_item(p.item),
                    };
                    self.backend.style_hint(p.item, chosen);
                    self.backend.send(TryOnInput::Hover(p))
                }
                None => {
                    // leaving a card for the colour strip or empty panel space keeps the trial; leaving the browser ends it
                    if !matches!(self.hit, Hit::Swatch(_) | Hit::Style(_) | Hit::Strip) || self.sent.is_none() {
                        self.backend.send(TryOnInput::HoverEnd);
                    } else {
                        return;
                    }
                }
            }
            self.sent = target;
        }
        self.resolve_wear();
        // a click that arrived before its preview was ready commits as soon as it is
        if let Some((p, deadline)) = self.pending_click {
            match &self.view.status {
                TryOnStatus::Previewing(q) | TryOnStatus::Loading(q) if *q == p => {
                    self.backend.send(TryOnInput::Commit);
                    self.pending_click = None;
                }
                TryOnStatus::Failed(q) if *q == p => self.pending_click = None,
                _ if self.now >= deadline => self.pending_click = None,
                _ => {}
            }
        }
        // the visible page is what the session may load ahead
        let page: Vec<Piece> = self.geo.cards.iter().filter_map(|(i, _)| self.results.get(*i)).map(|&m| self.piece_for(m, None)).collect();
        if page != self.last_page {
            self.backend.send(TryOnInput::Page(page.clone()));
            self.last_page = page;
        }
    }

    /// Whether the save button should look available.
    pub(crate) fn can_save(&self) -> bool {
        if let Some(worn) = &self.host_worn {
            return !worn.is_empty();
        }
        self.view.safe_to_save && !matches!(self.view.status, TryOnStatus::Faulted)
    }

    pub(crate) fn can_reset(&self) -> bool {
        self.host_worn.is_some() || self.lead.wore_this_session || self.changed()
    }

    pub(crate) fn is_current_look(&self, look: &Appearance) -> bool {
        if let Some(pairs) = &self.host_pairs {
            let live: HashSet<Piece> = pairs.iter().copied().collect();
            let saved: HashSet<Piece> = look.outfit.pieces().iter().copied().collect();
            if live.is_empty() || live != saved {
                return false;
            }
            if let Some(base) = &self.lead.baseline {
                return base == look && !self.changed();
            }
            return true;
        }
        self.lead.baseline.as_ref() == Some(look) && !self.changed()
    }

    pub(crate) fn changed(&self) -> bool {
        if let Some(pairs) = &self.host_pairs {
            if let Some(saved) = &self.lead.host_baseline {
                return *saved != pairs.iter().copied().collect();
            }
            return self.unworn || self.lead.wore_this_session;
        }
        // the host's character (keeps on the preview copy, a Wear on the player) can differ from the start while the
        // interface's own look does not: Reset always works then (owner 12-10 run 12: "should always work")
        if self.host_worn.is_some() || self.lead.wore_this_session {
            return true;
        }
        match &self.lead.baseline {
            Some(b) => *b != self.view.committed,
            None => self.view.committed != self.start,
        }
    }

    pub fn can_undo(&self) -> bool {
        !self.lead.undo.is_empty()
    }
    pub(crate) fn can_redo(&self) -> bool {
        !self.lead.redo.is_empty()
    }
}

impl App {
    /// Where the camera widget sits (bottom of the centre, over the title's character).
    pub(crate) fn camera_area(&self) -> Rect {
        let c = self.geo.centre;
        Rect::new(c.x, c.bottom() - 220.0, c.w, 220.0)
    }

    /// A point on the stage that is not a camera button (for scripted drivers and tests).
    pub fn stage_point(&self) -> (f32, f32) {
        let c = self.geo.centre;
        ((c.x + c.w / 2.0) * self.scale, (c.y + c.h * 0.4) * self.scale)
    }

    /// Where the studio panel is docked: the right-hand browser panel plus the right third of the centre stage. The
    /// left two thirds of the centre stay clear, so the character (the title's own, in the overlay) and its middle
    /// column stay visible while the panel is open.
    pub fn studio_panel_area(&self) -> Rect {
        Self::dock_of(self.geo.centre, self.geo.panel)
    }

    fn dock_of(c: Rect, p: Rect) -> Rect {
        // no room left for a centre stage (portrait, or a window narrower than the rail plus the panel): the dock is
        // the panel alone, kept inside the window, so its width is never negative or beyond the screen
        if c.w <= 0.0 {
            let x = p.x.max(0.0);
            return Rect::new(x, p.y, (p.right() - x).max(0.0), p.h);
        }
        let x = (c.x + c.w * (2.0 / 3.0)).clamp(0.0, p.right().max(0.0));
        Rect::new(x, p.y, (p.right() - x).max(0.0), p.h)
    }

    /// Draws the studio panel docked to the right (nothing while it is closed). Called by `draw` AFTER the browser panel
    /// so it covers that panel, and only the right third of the stage.
    pub(crate) fn studio_panel_slot(&self, g: &mut Gfx) {
        if !self.panel_open {
            return;
        }
        let area = self.studio_panel_area();
        g.rrect(area, 0.0, GRAPHITE.with_alpha(246));
        let hover = match self.hit {
            Hit::Studio(t) => Some(t),
            _ => None,
        };
        let l = self.panel.borrow_mut().draw(g, &self.world, area, hover, self.device == Device::Pad && self.focus_target == FocusTarget::Panel);
        *self.panel_layout.borrow_mut() = Some(l);
    }

    fn over_live_stage(&self, mouse: Option<(f32, f32)>) -> bool {
        self.section_cam
            && !self.mb_open
            && mouse.is_some_and(|(x, y)| {
                let (x, y) = (x / self.scale, y / self.scale);
                self.geo.centre.contains(x, y) && !(self.panel_open && self.studio_panel_area().contains(x, y))
            })
    }

    fn camera_tick(&mut self, input: &Input, scale: f32) {
        if !self.section_cam {
            self.drag_from = None;
            self.prev_down = input.mouse_down;
            return;
        }
        let over = self.over_live_stage(input.mouse);
        if let Some((dx, dy)) = self.stage_drag(input, over) {
            let s = scale.max(0.01);
            self.section_out.dyaw -= dx / s * SECTION_DRAG;
            self.section_out.dpitch += dy / s * SECTION_DRAG;
        }
        if input.wheel != 0.0 && over {
            self.section_out.zoom *= (input.wheel * SECTION_WHEEL).exp();
        }
        if input.middle_click && over {
            self.section_out = SectionCamInput { reset: true, ..SectionCamInput::default() };
        }
    }

    fn stage_drag(&mut self, input: &Input, over: bool) -> Option<(f32, f32)> {
        // a drag ends when the model browser opens over it or the pointer becomes unavailable (the studio panel only
        // blocks a drag that STARTS in its dock: `over` is false there)
        if self.mb_open || input.mouse.is_none() || !input.mouse_down {
            self.drag_from = None;
        }
        let mut moved = None;
        if let (true, Some(p)) = (input.mouse_down, input.mouse) {
            match self.drag_from {
                Some(prev) => {
                    moved = Some((p.0 - prev.0, p.1 - prev.1));
                    self.drag_from = Some(p);
                }
                None if !self.prev_down && over && self.hit == Hit::None => self.drag_from = Some(p),
                None => {}
            }
        }
        self.prev_down = input.mouse_down;
        moved
    }
}

/// What the camera widget asked of the host's section camera since the last `take_section_cam_input`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionCamInput {
    /// Turn around the target (radians, positive = the camera moves left) and tilt (radians, positive = from above).
    pub dyaw: f32,
    pub dpitch: f32,
    /// Distance factor (above 1 farther).
    pub zoom: f32,
    /// Reset: back to the section's own framing, no turn, no zoom.
    pub reset: bool,
}

impl Default for SectionCamInput {
    fn default() -> Self {
        SectionCamInput { dyaw: 0.0, dpitch: 0.0, zoom: 1.0, reset: false }
    }
}

impl SectionCamInput {
    pub fn is_empty(&self) -> bool {
        *self == SectionCamInput::default()
    }
}

const SECTION_DRAG: f32 = 0.008;
const SECTION_WHEEL: f32 = 0.12;

impl App {
    /// The pad's selector is on a colour wheel (Hair "Any colour" or a fur zone's picker).
    pub fn wheel_selected(&self) -> bool {
        matches!(self.device, Device::Pad)
            && !self.panel_open
            && !self.search_focus
            && self.prompts.is_empty()
            && !self.mb_open
            && self.page().is_some_and(|p| self.pages.get(p).wheel_focused())
    }

    /// The sticks drive the selected wheel (else the camera): R3 swaps (`toggle_wheel_cam`, owner 12-12).
    pub fn wheel_sticks_on(&self) -> bool {
        self.wheel_selected() && !self.wheel_cam
    }

    pub fn toggle_wheel_cam(&mut self) {
        self.wheel_cam = !self.wheel_cam;
        self.dirty = true;
    }

    /// The sticks on the selected wheel: left the hue ring, right the inner square. True: the colour changed.
    pub fn wheel_stick(&mut self, left: (f32, f32), right: (f32, f32), dt_s: f32) -> bool {
        if !self.wheel_sticks_on() {
            return false;
        }
        let changed = self.page().is_some_and(|p| self.with_page(p, |page, env| page.stick(env, left, right, dt_s)));
        self.dirty |= changed;
        changed
    }

    pub fn set_section_cam(&mut self, on: bool) {
        if on == self.section_cam {
            return;
        }
        self.section_cam = on;
        self.drag_from = None;
        if !on {
            self.section_out = SectionCamInput::default();
        }
    }

    pub fn section_cam(&self) -> bool {
        self.section_cam
    }

    /// What the widget asked of the section camera since the last call (then nothing).
    pub fn take_section_cam_input(&mut self) -> SectionCamInput {
        std::mem::take(&mut self.section_out)
    }
}

// ---- studio panel -----------------------------------------------------------------------------------------------
//
// The App owns a `StudioPanel` and the `WorldStatusView` the host sets. It never acts on the world: every thing the
// player asks for (select an environment, Enter, Leave, Retry, Discard) is queued as a `PanelAction` and the host
// drains `take_panel_actions`. The panel is shown only while `set_studio_panel_open(true)`.
impl App {
    /// Shows or hides the studio panel. Opening gives it the keyboard / pad focus; closing returns it to the browser.
    pub fn set_studio_panel_open(&mut self, on: bool) {
        if on == self.panel_open {
            return;
        }
        if on {
            // the panel and the model browser share the dock: opening one closes the other (pure view state)
            self.set_model_browser_open(false);
            self.pages.fur.close();
            // typed text and `/` must not reach the hidden wardrobe search while the panel owns the keys
            self.search_focus = false;
        }
        self.panel_open = on;
        *self.panel_layout.borrow_mut() = None;
        self.drag_from = None;
        self.set_focus_target(if on { FocusTarget::Panel } else { FocusTarget::Browser });
    }

    pub fn studio_panel_open(&self) -> bool {
        self.panel_open
    }

    pub(crate) fn sync_studio(&mut self, sample: Option<&cac_core::StudioSample>) {
        if self.studio_input.as_ref() != sample {
            self.world = crate::studio_bridge::panel_status(sample, self.selected_environment());
            self.studio_input = sample.cloned();
        }
    }

    pub fn world_status(&self) -> &WorldStatusView {
        &self.world
    }

    pub fn selected_environment(&self) -> Environment {
        self.panel.borrow().selected()
    }

    /// Everything the panel asked for since the last call, oldest first. The host decides what to do with each.
    pub fn take_panel_actions(&mut self) -> Vec<PanelAction> {
        std::mem::take(&mut self.panel_actions)
    }

    pub fn focus_target(&self) -> FocusTarget {
        self.focus_target
    }

    /// How far the panel is scrolled (design units).
    pub fn panel_scroll(&self) -> f32 {
        self.panel.borrow().scroll
    }

    /// The panel's keyboard / pad focus.
    pub fn panel_focus(&self) -> Target {
        self.panel.borrow().focus()
    }

    fn set_focus_target(&mut self, t: FocusTarget) {
        self.focus_target = t;
    }

    fn after_panel(&mut self, action: Option<PanelAction>) {
        let Some(action) = action else { return };
        if let PanelAction::SelectEnvironment(env) = action {
            self.world = crate::studio_bridge::panel_status(self.studio_input.as_ref(), env);
        }
        if self.panel_actions.len() < 64 {
            self.panel_actions.push(action);
        }
    }

    fn panel_key(&mut self, pk: PanelKey) {
        let at_top = pk == PanelKey::Back && self.panel.borrow().at_top();
        let a = self.panel.borrow_mut().key(&self.world, pk);
        self.after_panel(a);
        if at_top {
            self.set_studio_panel_open(false);
        }
    }

    /// Keyboard / pad routing for the studio focus targets. True when the key was consumed.
    fn route_studio_key(&mut self, k: Key) -> bool {
        if self.search_focus {
            return false;
        }
        if k == Key::StudioFocus {
            let focus = if self.panel_open && self.focus_target != FocusTarget::Panel { FocusTarget::Panel } else { FocusTarget::Browser };
            self.set_focus_target(focus);
            return true;
        }
        if !self.panel_open {
            return false;
        }
        if self.focus_target == FocusTarget::Browser {
            // the panel is open but the focus was moved off it (a click on the rail or the top bar): the covered
            // wardrobe still gets no key; Back only returns the focus to the panel, V cycles as usual
            if k == Key::Back {
                self.set_focus_target(FocusTarget::Panel);
            }
            return true;
        }
        let pk = match k {
            Key::Up => PanelKey::Up,
            Key::Down => PanelKey::Down,
            Key::Accept => PanelKey::Accept,
            // Back never falls through to the browser (it would discard a try-on preview): it steps back
            // inside the panel, and closes the panel once there is nowhere left to step back to.
            Key::Back => PanelKey::Back,
            // every other key is consumed: the wardrobe is hidden behind the dock and must not act (Save, Undo,
            // Redo, Reset, tabs, categories, variants, Fits, Left/Right ...)
            _ => return true,
        };
        self.panel_key(pk);
        true
    }
}

// ---- model browser ----------------------------------------------------------------------------------------------
//
// The `ModelBrowser` (UI-SPEC 9) is wired here as an overlay in the SAME dock as the studio panel (the right-hand panel
// plus the right third of the stage), reached from the Character screen ("Models") or by the host
// (`set_model_browser_open`). The panel and the browser are never open together: opening one closes the other (view
// state only). While it is open it owns this frame's keys, typed text, wheel and pointer; the wardrobe behind it is
// frozen (no try-on is started, ended or discarded) and Back never reaches `App::back`. The App never calls the world:
// what the player asks for is queued as a `BrowserAction` and the host drains `take_browser_actions`. `Close` is the
// App's own business (it closes the overlay) and is never queued. An Experimental `Apply` first shows a small confirm
// card whose default is "Keep my current model"; Works and Likely `Apply` go straight to the host queue, which is
// where the host's own confirm lives. Blocked and gated applies are never queued (the browser refuses them, and the
// App re-checks the gate when the confirm is accepted).

/// An Experimental Apply waiting for the player's answer.
#[derive(Clone, Debug)]
struct ModelConfirm {
    key: u64,
    mechanism: Mechanism,
    protagonist: ModelProtagonist,
    name: String,
    reason: String,
}

#[derive(Clone, Debug)]
enum Prompt {
    Wear { closing: bool },
    Target(Confirm),
    Model(ModelConfirm),
}

impl Prompt {
    fn layer(&self) -> u8 {
        match self {
            Self::Model(_) => 0,
            Self::Target(_) => 1,
            Self::Wear { .. } => 2,
        }
    }
}

const MB_QUEUE_MAX: usize = 64;

impl App {
    /// Replaces the catalog the browser lists (Lucia and Jason are always present). Drops a pending confirm. Facts come
    /// from local static data only, so unmeasured models are Experimental or lower, never Works or Likely.
    /// Gives the clothing browser its item imagery (a card picture and a swatch per exact item id), or takes it away.
    /// Grouping, ids and hit areas do not change; only what cards and chips draw.
    pub fn set_thumbs(&mut self, atlas: Option<Arc<crate::thumbs::Atlas>>) {
        self.thumbs = atlas.filter(|a| !a.is_empty());
    }

    /// The keys Random character picks from (the host's same-body people); empty = any. Kept across catalog loads.
    pub fn set_random_pool(&mut self, keys: Vec<u64>) {
        self.random_pool = keys.clone();
        self.mbrowser.borrow_mut().set_random_pool(keys);
    }

    pub fn set_model_catalog(&mut self, c: &ModelCatalog) {
        let mut b = ModelBrowser::new(c);
        b.set_view(ModelBrowserView { protagonist: self.read_protagonist, state: self.mb_state });
        b.set_random_pool(self.random_pool.clone());
        *self.mbrowser.borrow_mut() = b;
        *self.mb_layout.borrow_mut() = None;
        self.prompts.retain(|(p, _)| !matches!(p, Prompt::Model(_)));
    }

    /// Who is played, as the host READ it. `Unknown` is allowed and is never guessed from anything else; it makes every
    /// verdict at most Experimental. (`set_protagonist` and `set_character` call this with the known lead.)
    pub fn set_read_protagonist(&mut self, p: ModelProtagonist) {
        self.read_protagonist = p;
        self.mbrowser.borrow_mut().set_view(ModelBrowserView { protagonist: p, state: self.mb_state });
    }

    /// Starred models for the Model tab (the host reads its file once at start).
    pub fn set_model_favourites(&self, keys: Vec<u64>) {
        self.mbrowser.borrow_mut().set_favourites(keys);
    }

    /// The starred models when they changed (the host writes its file).
    pub fn take_model_favourites(&self) -> Option<Vec<u64>> {
        self.mbrowser.borrow_mut().take_favourites()
    }

    pub fn read_protagonist(&self) -> ModelProtagonist {
        self.read_protagonist
    }

    /// The three SEPARATE appearance states (Committed, Displayed, Actual), each from its own source. The App copies
    /// nothing between them; `actual` stays `None` ("not read back") until the host supplies a read-back.
    pub fn set_appearance_state(&mut self, s: AppearanceStateView) {
        self.mb_state = s;
        self.mbrowser.borrow_mut().set_view(ModelBrowserView { protagonist: self.read_protagonist, state: s });
    }

    pub fn appearance_state(&self) -> AppearanceStateView {
        self.mb_state
    }

    /// Opens or closes the model browser. Opening closes the studio panel (they share the dock) and drops any drag.
    /// Closing drops a pending confirm. Neither touches a try-on.
    /// The host's choice of how Apply changes the model (the DLL picks "Become this model" when model_swap is on).
    pub fn set_model_mechanism(&mut self, m: cac_core::models::Mechanism) {
        let mut b = self.mbrowser.borrow_mut();
        b.set_mechanism(m);
        b.drain_actions();
    }

    pub fn set_model_browser_open(&mut self, on: bool) {
        if on == self.mb_open {
            return;
        }
        self.mb_open = on;
        if on {
            self.set_studio_panel_open(false);
            self.search_focus = false;
            self.drag_from = None;
        } else {
            self.prompts.retain(|(p, _)| !matches!(p, Prompt::Model(_)));
            *self.mb_layout.borrow_mut() = None;
        }
    }

    /// Shows or hides the Character screen's "Wardrobe Studio" entry to the studio panel. Default off: without a host that
    /// feeds the world status the entry is not offered. Turning it off does not close an open panel.
    pub fn set_studio_entry_enabled(&mut self, on: bool) {
        self.studio_entry = on;
    }

    pub fn studio_entry_enabled(&self) -> bool {
        self.studio_entry
    }

    pub fn model_browser_open(&self) -> bool {
        self.mb_open
    }

    /// Read access to the widget (filters, selection, verdicts, the three state texts), for the host and tests.
    pub fn model_browser(&self) -> Ref<'_, ModelBrowser> {
        self.mbrowser.borrow()
    }

    /// The host answered the last `Apply` / `SwitchBack` (done, or refused with "Not available"): the Apply and Switch
    /// back buttons are usable again. Until then they stay disabled, so the host sees ONE `Apply` per (model, mechanism)
    /// while one is in flight: Apply is idempotent from the host's side, a repeat is never queued behind it.
    pub fn set_action_result(&mut self, op: PendingOp) {
        self.mbrowser.borrow_mut().set_pending(op, false);
    }

    /// The host's model change is running (model_swap BUSY): see `ModelBrowser::set_swap_busy`.
    pub fn set_model_swap_busy(&mut self, on: bool) {
        let was = self.mbrowser.borrow().swap_busy();
        if was != on {
            self.mbrowser.borrow_mut().set_swap_busy(on);
            self.dirty = true;
        }
    }

    /// Clears every in-flight marker (for example when the host lost its world).
    pub fn clear_pending(&mut self) {
        self.mbrowser.borrow_mut().clear_pending();
    }

    /// Everything the browser asked for since the last call, oldest first (`Select`, `SetMechanism`,
    /// `ToggleExperimental`, `Apply`, `SwitchBack`). The host decides; the App never acts on the world. After an `Apply`
    /// or `SwitchBack` the host must answer with `set_action_result` (it is idempotent while one is in flight).
    pub fn take_browser_actions(&mut self) -> Vec<BrowserAction> {
        std::mem::take(&mut self.mb_actions)
    }

    pub fn browser_selection(&self) -> Option<(u64, Option<Kind>)> {
        let b = self.mbrowser.borrow();
        let k = b.selected()?;
        Some((k, b.entry(k).and_then(|e| e.facts.kind.value)))
    }

    /// Where the model browser is docked (the same rect as the studio panel).
    pub fn model_browser_area(&self) -> Rect {
        self.studio_panel_area()
    }

    /// The confirm card's focused button, while it is shown.
    pub fn model_confirm_focus(&self) -> Option<ConfirmButton> {
        self.prompt_focus(|p| matches!(p, Prompt::Model(_)))
    }

    /// The last drawn browser layout (visible rows and control rects), for containment checks.
    pub fn model_browser_layout(&self) -> Option<BrowserLayout> {
        self.mb_layout.borrow().clone()
    }

    /// Draws the browser (and the confirm card) in the dock. Nothing while closed. Called by `draw` after the panel.
    pub(crate) fn model_browser_slot(&self, g: &mut Gfx) {
        if !self.mb_open {
            return;
        }
        let area = self.model_browser_area();
        g.rrect(area, 0.0, GRAPHITE.with_alpha(246));
        let hover = match self.hit {
            Hit::Browser(t) => Some(t),
            _ => None,
        };
        let l = self.mbrowser.borrow_mut().draw(g, area, hover, self.device == Device::Pad);
        *self.mb_layout.borrow_mut() = Some(l);
        if let Some((Prompt::Model(c), focus)) = self.prompts.first() {
            g.rrect(area, 0.0, Color::rgba(0, 120));
            let body = model_confirm::body_text(&c.name, &c.reason);
            model_confirm::draw(g, &model_confirm::layout(area), (model_confirm::TITLE, &body), WARNING, 5, model_confirm::model_buttons(), *focus, self.confirm_hover());
        }
    }

    fn mb_push(&mut self, a: BrowserAction) {
        let dup = matches!(a, BrowserAction::Apply { .. } | BrowserAction::SwitchBack) && self.mb_actions.contains(&a);
        if self.mb_actions.len() < MB_QUEUE_MAX && !dup {
            // an Apply / Switch back handed to the host is in flight until the host answers (`set_action_result`): its
            // button stays disabled, so a second click across the host's drain queues nothing
            match a {
                BrowserAction::Apply { .. } => self.mbrowser.borrow_mut().set_pending(PendingOp::Apply, true),
                BrowserAction::SwitchBack => self.mbrowser.borrow_mut().set_pending(PendingOp::SwitchBack, true),
                _ => {}
            }
            self.mb_actions.push(a);
        }
    }

    /// True while the browser would still let this exact Apply through (verdict, toggle, selection, protagonist).
    fn mb_apply_allowed(&self, key: u64, mechanism: Mechanism, who: ModelProtagonist) -> bool {
        let b = self.mbrowser.borrow();
        b.view().protagonist == who && b.apply_state().is_ok_and(|(k, m)| k == key && m == mechanism)
    }

    /// Moves what the widget queued to the host queue. `Close` closes the overlay; an Experimental `Apply` waits for the
    /// confirm card; everything else goes to the host as it is.
    fn process_browser_actions(&mut self) {
        let acts = self.mbrowser.borrow_mut().drain_actions();
        for a in acts {
            match a {
                BrowserAction::Close => self.set_model_browser_open(false),
                BrowserAction::Apply { key, mechanism, protagonist } => {
                    if !self.mb_apply_allowed(key, mechanism, protagonist) {
                        continue;
                    }
                    let (name, v) = {
                        let b = self.mbrowser.borrow();
                        match b.entry(key) {
                            Some(e) => (e.name.clone(), b.verdict_of(e)),
                            None => continue,
                        }
                    };
                    if v.level == Level::Experimental {
                        self.ask(Prompt::Model(ModelConfirm { key, mechanism, protagonist, name, reason: v.reason.to_string() }));
                    } else {
                        self.mb_push(a);
                    }
                }
                other => self.mb_push(other),
            }
        }
    }

    /// The answer to the confirm card. `Apply` re-checks the gate first: if the verdict, the toggle or the protagonist
    /// changed meanwhile nothing is queued.
    fn answer_confirm(&mut self, b: ConfirmButton) {
        if !matches!(self.prompts.last(), Some((Prompt::Model(_), _))) { return; }
        let Some((Prompt::Model(c), _)) = self.prompts.pop() else { unreachable!() };
        if b == ConfirmButton::Apply && self.mb_apply_allowed(c.key, c.mechanism, c.protagonist) {
            self.mb_push(BrowserAction::Apply { key: c.key, mechanism: c.mechanism, protagonist: c.protagonist });
        } else if b == ConfirmButton::Apply {
            self.note("That model change is no longer allowed. Nothing was applied.", Tone::Warn);
        }
    }

    fn model_browser_key(&mut self, k: Key) {
        self.device = Device::Pad;
        if let Some((Prompt::Model(_), f)) = self.prompts.last_mut() {
            match k {
                Key::Left | Key::Right | Key::Up | Key::Down | Key::TabNext | Key::TabPrev => *f = flip(*f),
                Key::Accept => {
                    let f = *f;
                    self.answer_confirm(f);
                }
                // Back keeps the current model: it never applies and never reaches a try-on
                Key::Back => self.answer_confirm(ConfirmButton::Keep),
                _ => {}
            }
            return;
        }
        let bk = match k {
            Key::Up => BrowserKey::Up,
            Key::Down => BrowserKey::Down,
            Key::Left => BrowserKey::Left,
            Key::Right => BrowserKey::Right,
            Key::TabNext => BrowserKey::Next,
            Key::TabPrev => BrowserKey::Prev,
            Key::CatNext => BrowserKey::PageDown,
            Key::CatPrev => BrowserKey::PageUp,
            Key::Accept => BrowserKey::Accept,
            Key::Back => BrowserKey::Back,
            Key::Search => {
                self.mbrowser.borrow_mut().focus_search();
                return;
            }
            Key::Backspace => {
                self.mbrowser.borrow_mut().backspace();
                return;
            }
            // V / L3 only cycles the focus between the panel, the camera and the wardrobe; none of them is reachable
            // while the browser covers the dock, so it is consumed (typed text reaches the search box separately)
            Key::Redo => BrowserKey::Favourite,
            Key::StudioFocus | Key::Undo | Key::Save | Key::Wear | Key::Reset | Key::ClearKind | Key::Fits | Key::Categories | Key::VarNext | Key::VarPrev => return,
        };
        let l = self.mb_layout_now();
        self.mbrowser.borrow_mut().key_spatial(bk, &l);
    }

    fn mb_layout_now(&self) -> BrowserLayout {
        let area = self.model_browser_area();
        let cached = self.mb_layout.borrow().as_ref().filter(|l| l.area == area).cloned();
        cached.unwrap_or_else(|| self.mbrowser.borrow().layout(None, area))
    }

    /// This frame's input while the model browser is open. The wardrobe behind it gets nothing.
    fn handle_model_browser_input(&mut self, input: &Input) {
        self.search_focus = false;
        let area = self.model_browser_area();
        let p = self.to_design(input.mouse);
        // typed text first, so a key pressed with it (V while typing) cannot be both a command and a letter
        if self.model_confirm_focus().is_none() && !input.typed.is_empty() {
            self.mbrowser.borrow_mut().type_text(&input.typed);
        }
        for k in &input.keys {
            if self.mb_open {
                self.model_browser_key(*k);
                self.process_browser_actions();
            }
        }
        if !self.mb_open {
            return;
        }
        let over = p.filter(|&(x, y)| area.contains(x, y));
        if let Some((x, y)) = over.filter(|_| input.wheel != 0.0 && self.model_confirm_focus().is_none()) {
            let l = self.mb_layout_now();
            self.mbrowser.borrow_mut().scroll_by(&l, x, y, input.wheel * 120.0);
        }
        if input.right_click {
            // right click is Back; it never discards a try-on
            self.model_browser_key(Key::Back);
            self.process_browser_actions();
        }
        if input.click {
            self.press(self.hit, false);
        }
    }
}

// ---- who the menu edits (owner 12-11, `target_select`)
impl App {
    /// What the host reports about the target (each tick). The selector follows the host when it says otherwise
    /// (a refused target falls back to Me).
    pub fn set_target_view(&mut self, v: TargetView) {
        if v == self.target_view {
            return;
        }
        if let (Some(now), Some(before)) = (v.choice(), self.target_view.choice()) {
            if now != before && !v.busy {
                self.target_asked = now;
            }
        }
        self.target_view = v;
    }

    pub fn target_view(&self) -> &TargetView {
        &self.target_view
    }

    /// The selector's lit choice.
    pub fn target_choice(&self) -> Choice {
        self.target_asked
    }

    /// The asks since the last call, oldest first (at most 16 are held).
    pub fn take_target_asks(&mut self) -> Vec<TargetAsk> {
        std::mem::take(&mut self.target_asks)
    }

    fn push_target_ask(&mut self, a: TargetAsk) {
        if self.target_asks.len() < 16 {
            self.target_asks.push(a);
        }
    }

    /// The Create NPC / Play as NPC confirm card is shown (its focused button).
    pub fn target_confirm_focus(&self) -> Option<ConfirmButton> {
        self.prompt_focus(|p| matches!(p, Prompt::Target(_)))
    }

    pub fn target_confirm_open(&self) -> Option<&Confirm> {
        self.prompts.iter().find_map(|(p, _)| match p {
            Prompt::Target(c) => Some(c),
            _ => None,
        })
    }

    /// The display name of a model key from the model list (else its key).
    pub(crate) fn model_name(&self, key: u64) -> String {
        self.mbrowser.borrow().entry(key).map_or_else(|| format!("Model {key:#x}"), |e| e.name.clone())
    }

    /// The name the status line gives the edited person.
    pub(crate) fn npc_name(&self) -> String {
        if self.target_view.npc_model == 0 { "this person".into() } else { self.model_name(self.target_view.npc_model) }
    }

    fn target_choose(&mut self, c: Choice) {
        if !self.target_view.available {
            self.note("Changing who you edit needs the preview copy (preview_copy = on).", Tone::Warn);
            return;
        }
        match c {
            Choice::Me | Choice::Nearest => {
                self.target_asked = c;
                self.push_target_ask(TargetAsk::Select(c));
                self.note(if c == Choice::Me { "Editing your own character." } else { "Looking for the nearest person..." }, Tone::Active);
            }
            Choice::Create => {
                // the person's model: the one selected in Models (the existing model list)
                let pick = self.browser_selection().filter(|(_, k)| !matches!(k, Some(Kind::Vehicle)));
                match pick {
                    Some((key, _)) => {
                        let name = self.model_name(key);
                        self.ask(Prompt::Target(Confirm::Create { key, name }));
                        self.search_focus = false;
                    }
                    None => {
                        self.set_model_browser_open(true);
                        self.note("Choose the person's model in the list, close it (B), then press Create NPC again.", Tone::Neutral);
                    }
                }
            }
        }
    }

    fn target_action(&mut self, a: ts::Action) {
        match a {
            ts::Action::SwapLead => {
                if !self.target_view.available {
                    self.note("Editing the other lead needs the preview copy (preview_copy = on).", Tone::Warn);
                    return;
                }
                self.target_asked = Choice::Me;
                self.push_target_ask(TargetAsk::SwapLead);
                self.note(&format!("Switching to {}...", if self.body == Gender::Male { "Lucia" } else { "Jason" }), Tone::Active);
            }
            ts::Action::KeepNpc => {
                self.push_target_ask(TargetAsk::KeepNpc);
            }
            ts::Action::PlayNpc => {
                if self.target_view.current.is_none_or(|c| matches!(c, ts::Current::Lead { .. })) {
                    self.note("Play as NPC: wait until the person stands in front of you.", Tone::Warn);
                    return;
                }
                let name = self.npc_name();
                self.ask(Prompt::Target(Confirm::PlayAs { name }));
                self.search_focus = false;
            }
            ts::Action::PlayBack => {
                self.push_target_ask(TargetAsk::SwitchBack);
                self.note("Switching back...", Tone::Active);
            }
            ts::Action::RestoreLook => {
                self.push_target_ask(TargetAsk::RestoreLook);
                self.note("Restoring the original look...", Tone::Active);
            }
            ts::Action::WearLook => {
                self.push_target_ask(TargetAsk::WearLook);
                self.note("Putting the look on...", Tone::Active);
            }
        }
    }

    fn answer_target(&mut self, c: Confirm, b: ConfirmButton) {
        if b == ConfirmButton::Apply {
            if let Confirm::Create { .. } = c {
                self.target_asked = Choice::Create;
            }
            self.push_target_ask(c.ask());
            self.note(if matches!(c, Confirm::Create { .. }) { "Creating the person..." } else { "Switching to this person..." }, Tone::Active);
        } else {
            self.note("Nothing changed.", Tone::Neutral);
        }
    }

    /// The lead the menu edits (the host: the played lead when the menu opens, the other lead after the swap). Each
    /// lead keeps its own Undo / Redo, saved looks and look in this menu: switching stores one and brings the other
    /// back (owner 12-11: "edit both of them at once and save looks for each").
    pub fn set_edited_lead(&mut self, lead: Gender) {
        if lead == self.body {
            return;
        }
        self.lead.committed = Some(self.view.committed.clone());
        let incoming = self.lead_book.remove(&lead).unwrap_or_default();
        self.lead_book.insert(self.body, std::mem::replace(&mut self.lead, incoming));
        self.lead.look_sel = self.lead.look_sel.min(self.lead.saved.len().min(LOOKS_SHOWN).saturating_sub(1));
        if self.lead.look_name.trim().is_empty() {
            self.lead.look_name = next_look_name(&self.lead.saved);
        }
        self.confirm_delete = None;
        if let Some(c) = self.lead.committed.take() {
            self.last_committed = c.clone();
            self.backend.set_committed(c);
        }
        self.sent = None;
        self.pending_click = None;
        self.set_body(lead);
        self.dirty = true;
    }
}

/// Body, face or bounce sliders moved since their last save (owner 12-12: body and face changes go on the character
/// only through Wear too). The title side saves them on Wear and sets `loaded_rev` to the saved revision; Just exit
/// leaves the file as it was and the next preview copy loads it.
fn body_face_unworn() -> bool {
    let b = cac_body_pure::shared::lock();
    let body = b.rev != b.loaded_rev;
    drop(b);
    let f = cac_body_pure::face::lock();
    let face = f.rev != f.loaded_rev;
    drop(f);
    let j = cac_body_pure::jiggle::lock();
    let jiggle = j.rev != j.loaded_rev;
    drop(j);
    let e = cac_body_pure::eyes::lock();
    let eyes = e.rev != e.loaded_rev;
    drop(e);
    let addon = cac_body_pure::addon_panel::any_dirty();
    let fit = cac_body_pure::fitness::lock();
    let physique = fit.rev != fit.loaded_rev;
    drop(fit);
    let hc = cac_body_pure::haircol::lock();
    let hair = hc.edit_lead.is_some_and(|l| hc.has_trial() || hc.leads[l].kept != hc.leads[l].worn);
    body || face || jiggle || eyes || addon || physique || hair
}

/// A worn chip's name: the catalog's, else `Item XXXXXXXX` (also for items no catalog lists).
pub(crate) fn worn_name(cat: &cac_core::catalog::Catalog, item: u32) -> String {
    cat.get(item).map(|i| i.name.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| format!("Item {item:08X}"))
}

/// A head or body part (people data, or Lucia's own body list): never offered for taking off.
pub(crate) fn is_body_part(item: u32) -> bool {
    cac_core::people::is_head_or_body(item) || cac_core::outfits::LUCIA_BODY.contains(&item)
}

fn set_if_changed<T: PartialEq>(slot: &mut T, v: T) -> bool {
    let changed = *slot != v;
    if changed {
        *slot = v;
    }
    changed
}

pub(crate) fn lead_name(lead: cac_core::colourway::Lead) -> &'static str {
    if lead == cac_core::colourway::Lead::Jason { "Jason" } else { "Lucia" }
}

fn time_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

fn flip(b: ConfirmButton) -> ConfirmButton {
    if b == ConfirmButton::Apply { ConfirmButton::Keep } else { ConfirmButton::Apply }
}

fn next_look_name(saved: &[(String, Appearance)]) -> String {
    (1..).map(|i| format!("Look {i:02}")).find(|n| !saved.iter().any(|(s, _)| s == n)).unwrap()
}

/// A search for one item by its ID (Modmee 0.31.16 wear_ui.inc `WdSearch`): exactly eight hex digits, `0x` allowed.
pub fn exact_item_id(search: &str) -> Option<u32> {
    let t = search.trim();
    let h = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    (h.len() == 8 && h.bytes().all(|b| b.is_ascii_hexdigit())).then(|| u32::from_str_radix(h, 16).ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use cac_core::colourway::{Colourway, ColourwayBook, Lead};
    use cac_core::mat_override::MatOverrideBook;
    use cac_core::{Catalog, Outfit};

    struct TestBackend {
        inner: crate::mock::MockBackend,
        hovers: Arc<Mutex<Vec<Piece>>>,
        force_unsafe: bool,
    }

    impl Backend for TestBackend {
        fn catalog(&self) -> &Arc<Catalog> {
            self.inner.catalog()
        }
        fn send(&mut self, input: TryOnInput) {
            if let TryOnInput::Hover(p) = input {
                self.hovers.lock().unwrap().push(p);
            }
            self.inner.send(input);
        }
        fn advance(&mut self, dt_ms: u32) {
            self.inner.advance(dt_ms);
        }
        fn view(&self) -> View {
            let mut v = self.inner.view();
            if self.force_unsafe {
                v.safe_to_save = false;
            }
            v
        }
        fn set_committed(&mut self, look: Appearance) {
            self.inner.set_committed(look);
        }
        fn try_save(&mut self) -> Result<Appearance, cac_core::SaveWait> {
            if self.force_unsafe {
                Err(cac_core::SaveWait::NotReady)
            } else {
                self.inner.try_save()
            }
        }
        fn controls(&self) -> Controls {
            self.inner.controls()
        }
        fn controls_mut(&mut self) -> &mut dyn crate::backend::ControlsApi {
            self.inner.controls_mut()
        }
    }

    fn make_app(force_unsafe: bool) -> App {
        let tsv = "\
11110001\tF\tJackets & Coats\tLeather Jacket\tBlack\tkerosene
11110002\tF\tJackets & Coats\tDenim Jacket\tBlue\tkerosene
22220001\tU\tHats\tCap\tRed\tkerosene
";
        let cat = Arc::new(Catalog::from_tsv(tsv).expect("tsv"));
        let b = TestBackend { inner: crate::mock::MockBackend::new(cat, &[], Gender::Female), hovers: Arc::default(), force_unsafe };
        let mut app = App::new(Box::new(b), Text::embedded().expect("font"), Gender::Female);
        app.update(&Input { dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        app
    }

    #[test]
    fn hosted_save_captures_host_pairs_extended_fields_and_marks_dirty() {
        let mut app = make_app(true);
        // Mock backend has safe_to_save = false, so without host_worn can_save is false.
        assert!(!app.can_save());

        let pairs = vec![
            Piece { item: 0x1111_0001, pack: 0x44e2_1c90 },
            Piece { item: 0x2222_0001, pack: 0x1234_5678 },
        ];
        app.set_host_worn_pairs(Some(pairs.clone()));
        assert!(app.can_save(), "hosted mode with non-empty host_worn is saveable even when mock safe_to_save=false");
        assert!(app.can_reset(), "Btn::Reset remains enabled when host_worn.is_some()");

        // Populate live body/face/eye/hair/colourway/mat state.
        let _body_guard = crate::GLOBAL_BODY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut b = cac_body_pure::shared::lock();
            b.enabled = true;
            b.ready = true;
            b.ov.size = Some(1.06);
            b.ov.ctl = vec![(0x5a50_2ae2, 0.35)];
        }
        {
            let mut f = cac_body_pure::face::lock();
            f.enabled = true;
            f.values = cac_body_pure::face::Values::default();
            f.values.0[0] = 0.05; // head_w
        }
        {
            let mut e = cac_body_pure::eyes::lock();
            e.enabled = true;
            e.rgb = Some([0x2e, 0x6c, 0xc8]);
        }
        {
            let mut hc = cac_body_pure::haircol::lock();
            hc.enabled = true;
            hc.edit_lead = Some(1);
            hc.leads[1].kept[0].on = true;
            hc.leads[1].kept[0].h = 210;
            hc.trial = None;
        }
        let mut cw_book = ColourwayBook::new();
        let cw = Colourway { palette: 0x1a5e_6fbf, rows: [0x39, 0x06, 0x00] };
        cw_book.set(Lead::Lucia, 0x6df7_e091, Some(cw));
        app.set_colourways(cw_book);
        let mut mat_book = MatOverrideBook::default();
        mat_book.set(0xc698_79c5, 0, Some([0xaa, 0xbb, 0xcc]));
        app.set_mat_overrides(mat_book);

        app.update(&Input { keys: vec![Key::Save], dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);

        // Reset global cac_body_pure mutexes immediately so no other test sees them.
        {
            let mut b = cac_body_pure::shared::lock();
            b.enabled = false;
            b.ready = false;
            b.ov = cac_body_pure::Overrides::new();
        }
        {
            let mut f = cac_body_pure::face::lock();
            f.enabled = false;
            f.values = cac_body_pure::face::Values::default();
        }
        {
            let mut e = cac_body_pure::eyes::lock();
            e.enabled = false;
            e.rgb = None;
        }
        {
            let mut hc = cac_body_pure::haircol::lock();
            hc.enabled = false;
            hc.edit_lead = None;
            hc.leads = Default::default();
            hc.trial = None;
        }

        assert_eq!(app.lead.saved.len(), 1);
        let (name, saved_look) = &app.lead.saved[0];
        assert_eq!(name, "Look 01");
        assert_eq!(saved_look.outfit.pieces(), pairs.as_slice());
        assert_eq!(saved_look.body_size, Some(1.06));
        assert_eq!(saved_look.sliders(), &[(0x5a50_2ae2, 0.35)]);
        assert_eq!(saved_look.face_sliders, vec![("head_w".to_string(), 0.05)]);
        assert_eq!(saved_look.eye_rgb, Some([0x2e, 0x6c, 0xc8]));
        assert_eq!(saved_look.hair_col.len(), 1);
        assert_eq!(saved_look.colourways, vec![(0x6df7_e091, cw)]);
        assert_eq!(saved_look.mat_overrides, vec![(0xc698_79c5, 0, [0xaa, 0xbb, 0xcc])]);

        // Current badge and Saved chip match right after save; Reset stays enabled.
        assert!(app.is_current_look(saved_look));
        assert_eq!(app.look_chip().0, "Saved");
        assert!(app.can_reset());

        // Changing worn pairs clears Current badge and flips chip to Changed.
        app.set_host_worn_pairs(Some(vec![Piece::new(0x1111_0002)]));
        assert!(!app.is_current_look(&app.lead.saved[0].1));
        assert_eq!(app.look_chip().0, "Changed");

        let (lead, dirty_looks) = app.take_saved_dirty().expect("saved_dirty set on save");
        assert_eq!(lead, Gender::Female);
        assert_eq!(dirty_looks.len(), 1);
        assert!(app.take_saved_dirty().is_none(), "take_saved_dirty drains once");
    }

    #[test]
    fn sixteen_looks_per_character_independent_with_overwrite_and_startup_no_clobber() {
        let mut app = make_app(true);
        let mut a1 = Appearance::new();
        a1.outfit = Outfit::from_pieces([Piece::new(0x1111_0001)]);
        // Simulate startup load of Look 01 for Lucia: next Save look must create Look 02, never clobber Look 01.
        app.set_saved_looks(Gender::Female, vec![("Look 01".into(), a1)]);
        assert_eq!(app.lead.look_name, "Look 02");

        // Fill Lucia up to 16 distinct looks via Key::Save.
        for i in 2..=MAX_LOOKS_PER_LEAD {
            app.set_host_worn_pairs(Some(vec![Piece::new(0x1111_0000 + i as u32)]));
            app.update(&Input { keys: vec![Key::Save], dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        }
        assert_eq!(app.lead.saved.len(), MAX_LOOKS_PER_LEAD);
        assert_eq!(app.lead.saved.last().unwrap().0, "Look 16");

        // 17th look on Lucia is refused without clobbering.
        app.set_host_worn_pairs(Some(vec![Piece::new(0x1111_0099)]));
        app.update(&Input { keys: vec![Key::Save], dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        assert_eq!(app.lead.saved.len(), MAX_LOOKS_PER_LEAD);

        // Overwrite selected slot (Look 16) updates it in place (scroll to reach action bar below 16 looks).
        app.set_tab(Tab::Looks);
        app.update(&Input { dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        let p = app.geo().panel;
        let mid = (p.x + p.w * 0.5, p.y + p.h * 0.5);
        for _ in 0..8 {
            app.update(&Input { mouse: Some(mid), wheel: 40.0, dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        }
        for _ in 0..30 {
            app.update(&Input { dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        }
        let ov = app.pos(Hit::Ctl(Ctl::LookBtn(LookAct::Overwrite))).expect("Overwrite button laid out");
        app.update(&Input { mouse: Some(ov), dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        app.update(&Input { mouse: Some(ov), click: true, dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        assert_eq!(app.lead.saved[15].1.outfit.pieces(), &[Piece::new(0x1111_0099)]);

        // Switch to Jason: Jason starts at 0 and gets his own independent 16 slots.
        app.set_edited_lead(Gender::Male);
        assert!(app.lead.saved.is_empty());
        for i in 1..=MAX_LOOKS_PER_LEAD {
            app.set_host_worn_pairs(Some(vec![Piece::new(0x2222_0000 + i as u32)]));
            app.update(&Input { keys: vec![Key::Save], dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        }
        assert_eq!(app.lead.saved.len(), MAX_LOOKS_PER_LEAD);
        app.set_host_worn_pairs(Some(vec![Piece::new(0x2222_0099)]));
        app.update(&Input { keys: vec![Key::Save], dt_ms: 16, ..Input::default() }, 1920.0, 1080.0, 1.0);
        assert_eq!(app.lead.saved.len(), MAX_LOOKS_PER_LEAD);

        // Switch back to Lucia: all 16 Lucia looks intact.
        app.set_edited_lead(Gender::Female);
        assert_eq!(app.lead.saved.len(), MAX_LOOKS_PER_LEAD);
        assert_eq!(app.lead.saved[0].0, "Look 01");
        assert_eq!(app.lead.saved[15].1.outfit.pieces(), &[Piece::new(0x1111_0099)]);
    }
}

/// How long a Random card pick may take to draw on the preview copy before the next Random goes ahead anyway (ms).
const RANDOM_WAIT_MS: u64 = 2500;
