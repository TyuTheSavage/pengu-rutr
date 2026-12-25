//! The display's luminance, as the title is told it and as the swapchain's HDR metadata says it.
//!
//! HDR10 passes through: the title's PQ picture reaches the compositor as the title encoded it, so the title's own
//! settings decide how bright it is. What PengVIn owes the title is the truth about the display, which the
//! compositor gives (`wp_color_manager_v1`); `display.hdr_peak` overrides the peak where the display reports none
//! or a wrong one.

use std::sync::OnceLock;

use pengvin_win32::wayland::Luminance;

/// BT.2408's reference white: what PengVIn's own menus and HUD are drawn at when nothing says otherwise.
pub const REFERENCE_WHITE_NITS: f32 = 203.0;
const MIN_LUMINANCE_NITS: f32 = 0.01;
const PEAK_NITS: f32 = 1000.0;
const FULL_FRAME_NITS: f32 = 250.0;
const PQ_MAX_NITS: f32 = 10000.0;

/// Where a value came from, for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Display,
    Config,
    Default,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrSettings {
    pub min: f32,
    pub peak: f32,
    pub full_frame: f32,
    /// PengVIn's own menus and HUD over an HDR10 picture.
    pub ui_white: f32,
    pub peak_from: Source,
}

impl Default for HdrSettings {
    fn default() -> Self {
        resolve(None, None, None)
    }
}

pengvin_core::bounded!(
    pub struct PeakNits(f32) = PEAK_NITS,
    nits if (100.0..=PQ_MAX_NITS).contains(&nits),
    "nits from 100 to 10000"
);

pengvin_core::bounded!(
    pub struct WhiteNits(f32) = REFERENCE_WHITE_NITS,
    nits if (80.0..=1000.0).contains(&nits),
    "nits from 80 to 1000"
);

static SETTINGS: OnceLock<HdrSettings> = OnceLock::new();

/// Asks the compositor once, the first time HDR needs it, when HDR is on.
pub fn settings() -> &'static HdrSettings {
    SETTINGS.get_or_init(|| {
        let hdr = &crate::settings::settings().hdr;
        // With HDR off nothing is shown in HDR10, so the compositor is not asked (tools and tests run so).
        let asked = if hdr.on { pengvin_win32::window::display_luminances() } else { Err("HDR is off".into()) };
        let (detected, output) = match asked.as_deref().map(|outputs| (outputs, shown(outputs))) {
            Ok((_, Some((luminance, output)))) => (Some(*luminance), Some(output.clone())),
            Ok((outputs, None)) => {
                tracing::warn!(
                    ?outputs,
                    "HDR: the window is on no output yet and the ones it may open on are no one HDR display beside \
                     outputs known to be SDR; none is used (display.monitor with display.fullscreen names the output)"
                );
                (None, None)
            }
            Err(reason) => {
                tracing::info!(%reason, "HDR: the display's luminance is unknown");
                (None, None)
            }
        };
        if detected.as_ref().is_some_and(|l| peak_of(l).is_none()) {
            tracing::warn!(
                ?output,
                ?detected,
                "HDR: the output describes itself as SDR (is HDR on in the desktop's display settings?); its values are not used"
            );
        }
        let resolved = resolve(
            detected.as_ref(),
            hdr.peak.map(PeakNits::get),
            hdr.ui_white.map(WhiteNits::get),
        );
        tracing::info!(
            ?output,
            ?detected,
            peak_nits = resolved.peak,
            peak_from = ?resolved.peak_from,
            min_nits = resolved.min,
            full_frame_nits = resolved.full_frame,
            ui_white_nits = resolved.ui_white,
            "HDR: display luminance"
        );
        if let (Some(set), Some(shown)) = (hdr.peak, detected.as_ref().and_then(peak_of))
            && (set.get() - shown).abs() >= 1.0
        {
            tracing::warn!(
                display_hdr_peak = set.get(),
                display_reports = shown,
                "HDR: display.hdr_peak overrides the peak the display reports"
            );
        }
        resolved
    })
}

/// The output whose description is the display's, of the outputs the title's window may be shown on. The only one;
/// or, the window being on none yet, the one HDR display among them: on an SDR output the compositor maps the
/// picture down whatever the title was told, so only an HDR one has values to be right about. HDR displays that
/// differ leave it unknown: the title is told once, and a 400-nit panel's values would cap what it shows on a
/// 1400-nit one. So does an output that sends no luminance, which may be another HDR display as well as an SDR one.
fn shown(outputs: &[(Luminance, String)]) -> Option<&(Luminance, String)> {
    if let [only] = outputs {
        return Some(only);
    }
    let mut hdr = outputs.iter().filter(|(l, _)| peak_of(l).is_some());
    let first = hdr.next()?;
    (outputs.iter().all(|(l, _)| sends_luminance(l)) && hdr.all(|(l, _)| l == &first.0)).then_some(first)
}

/// Whether a description says how bright its output is. A parametric one must send `luminances` and
/// `target_luminance`; one that holds only an ICC profile sends neither, so it is not known to be SDR.
fn sends_luminance(l: &Luminance) -> bool {
    l.max.is_some() || l.target_max.is_some() || l.max_cll.is_some()
}

/// wp_color_manager_v1.transfer_function: BT.1886, whose reference white where the description sends none is
/// BT.2035's 100 nits (any other SDR one has sRGB's 80), and the two HDR ones.
const TF_BT1886: u32 = 1;
const TF_ST2084_PQ: u32 = 11;
const TF_HLG: u32 = 13;

/// The display's peak: the top of the description's target range (`target_luminance`, the display's own volume),
/// else its max CLL, which color-management-v1 defines for content but a compositor may fill from the display. A
/// value no HDR display has (under 100) is none.
///
/// Nor is the top of an SDR description, which 100 nits can be (BT.1886's default). A description is an HDR
/// display's where its transfer function is PQ or HLG, or where its top stands above its reference white: KWin
/// describes an HDR output with gamma 2.2, its peak at 1400 over a white at 360, while an SDR description tops out
/// at its white (BT.1886: 100 over 100; sRGB: 80 over 80).
fn peak_of(l: &Luminance) -> Option<f32> {
    let usable = |nits: &f32| (100.0..=PQ_MAX_NITS).contains(nits);
    let top = l.target_max.filter(usable).or(l.max_cll.filter(usable))?;
    let white = || {
        let default = if l.transfer == Some(TF_BT1886) { 100.0 } else { 80.0 };
        l.reference.filter(|&nits| nits > 0.0).unwrap_or(default)
    };
    (matches!(l.transfer, Some(TF_ST2084_PQ | TF_HLG)) || top > white()).then_some(top)
}

/// An SDR description (no peak above its reference white: a desktop without HDR on, or a compositor's default) says
/// nothing about what the display does in HDR, so none of its values are taken.
fn resolve(detected: Option<&Luminance>, peak: Option<f32>, ui_white: Option<f32>) -> HdrSettings {
    let detected = detected.filter(|l| peak_of(l).is_some());
    let (peak, peak_from) = match (peak, detected.and_then(peak_of)) {
        (Some(set), _) => (set, Source::Config),
        (None, Some(shown)) => (shown, Source::Display),
        (None, None) => (PEAK_NITS, Source::Default),
    };
    let min = detected
        .and_then(|l| l.target_min.or(l.min))
        .filter(|&nits| nits < peak)
        .unwrap_or(MIN_LUMINANCE_NITS);
    // `target_max_fall` is the protocol's only frame-average figure. The protocol defines it for content; on an
    // output's description the only content it can describe is what the display shows, so it is taken as the
    // full-frame luminance the title is told. Unsent, the old 250 nits stand.
    let full_frame = detected
        .and_then(|l| l.max_fall)
        .unwrap_or(FULL_FRAME_NITS)
        .min(peak);
    let ui_white = ui_white
        .or_else(|| detected.and_then(|l| l.reference).filter(|nits| (80.0..=1000.0).contains(nits)))
        .unwrap_or(REFERENCE_WHITE_NITS)
        .min(peak);
    HdrSettings { min, peak, full_frame, ui_white, peak_from }
}
