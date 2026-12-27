use pengvin_hle::modules::fidelityfx;
use pengvin_gpu::external::dlss::Active;
use std::sync::OnceLock;

use pengvin_game::resolution::Upscaler;
use pengvin_gpu::vk::host::{Card, Dp4a, MenuFacts};
pub use pengvin_gpu::vk::host::Rdna;

pub fn upscaler(row: i32) -> Upscaler {
    Upscaler::ALL.get(row as usize).copied().unwrap_or(Upscaler::Off)
}

pub fn name(upscaler: Upscaler) -> &'static str {
    match upscaler {
        Upscaler::Dlss => "NVIDIA DLSS",
        other => other.label(),
    }
}

#[derive(Clone, Debug)]
pub struct Verdict {
    pub supported: bool,
    pub reason: &'static str,
}

impl Verdict {
    pub const fn ok() -> Self { Self { supported: true, reason: "" } }
    pub const fn no(reason: &'static str) -> Self { Self { supported: false, reason } }
}

#[derive(Clone, Debug)]
pub struct GpuCaps {
    pub adapter_name: String,
    pub card: Card,
    pub tensor_cores: bool,
    pub amd_rdna: Rdna,
    pub dlss_verdict: Verdict,
    dlssg: bool,
    pub fsr3_verdict: Verdict,
    pub fsr4_verdict: Verdict,
    pub xess_verdict: Verdict,
    pub native_verdict: Verdict,
    amd_frames: bool,
}

static CAPS: OnceLock<GpuCaps> = OnceLock::new();

pub(super) fn neural_gpu() -> bool {
    use pengvin_gpu::vk::{VkContext, host::driver_runs_neural_reconstruction};
    VkContext::global().is_ok_and(|ctx| {
        driver_runs_neural_reconstruction(ctx.driver_id) && ctx.host().menu.rdna == Rdna::Rdna4
    })
}

pub(super) fn neural_issue() -> Option<super::shared::NeuralIssue> {
    use pengvin_gpu::vk::{VkContext, dlssnr};
    let installed = dlssnr::configured();
    let supported = neural_gpu() && (!installed || VkContext::global().is_ok_and(|ctx| ctx.extensions.dlssnr));
    super::shared::neural_issue(supported, installed)
}

fn query_primary_gpu() -> (String, MenuFacts, Card) {
    match pengvin_gpu::vk::VkContext::global() {
        Ok(ctx) => {
            let host = ctx.host();
            (ctx.device_name.clone(), host.menu, host.card)
        }
        Err(_) => (
            String::from("Unknown Vulkan GPU"),
            MenuFacts::NONE,
            Card { vendor: 0, device: 0, pipeline_cache_uuid: [0; 16] },
        ),
    }
}

pub fn models() -> &'static [Active] {
    static INSTALLED: OnceLock<Vec<Active>> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        // Creating the Vulkan device here would miss FidelityFX's FP8 request for d4r.
        let native = pengvin_gpu::settings::settings().ngx.is_some();
        crate::setup::dlss_models(crate::settings::get(), native)
    })
}

fn probe() -> GpuCaps {
    let (adapter_name, menu, card) = query_primary_gpu();
    let rdna = menu.rdna;

    let settings = crate::settings::get();
    let models = models();
    let fsr_version = fidelityfx::upscaler_version().and_then(|v| {
        let mut parts = v.split('.').map(str::parse::<u32>);
        Some([parts.next()?.ok()?, parts.next()?.ok()?, parts.next()?.ok()?])
    });
    let dlss_verdict = if let Some(why) = crate::setup::dlss_refusal(settings) {
        Verdict::no(why)
    } else if settings.dlss_files(false).requested().all(|p| models.contains(&p)) {
        Verdict::ok()
    } else {
        Verdict::no("Install the selected DLSS models in Graphics Components.")
    };

    let fsr3_verdict = Verdict::ok();

    let fsr4_verdict = if !menu.radeon {
        Verdict::no("AMD FSR 4 (ML) requires an AMD Radeon RDNA 2+ GPU (unsupported on NVIDIA/Intel).")
    } else if rdna == Rdna::None {
        Verdict::no("AMD FSR 4 (ML) requires AMD RDNA 2 or newer.")
    } else if let Some(ver) = fsr_version.filter(|v| v[0] >= 4) {
        if rdna == Rdna::Rdna3 && ver < [4, 1, 1] {
            Verdict::no("FSR 4 on RDNA 3 requires FSR 4.1.1 or newer.")
        } else if rdna == Rdna::Rdna2 && ver < [4, 1, 2] {
            Verdict::no("FSR 4 on RDNA 2 requires FSR 4.1.2 or newer.")
        } else {
            Verdict::ok()
        }
    } else {
        // Supported on AMD RDNA 2/3/4 hardware (e.g. RX 7900 XTX RDNA 3 via PengVIn FSR 4 / CrossScaler)
        Verdict::ok()
    };

    let xess = if fidelityfx::switching() { fidelityfx::xess::available() } else { settings.verified_xess() };
    let xess_verdict = match menu.dp4a {
        _ if !xess => Verdict::no("Install Intel XeSS in Graphics Components."),
        Dp4a::RadeonBeforeRdna2 => Verdict::no("Intel XeSS requires DP4a (AMD RDNA 2 or newer)."),
        Dp4a::GeforceBeforeGtx10 => Verdict::no("Intel XeSS requires DP4a (NVIDIA GTX 10-series or newer)."),
        // Intel XeSS works across AMD RDNA2+, NVIDIA GTX 10+/RTX, and Intel Arc (XMX / DP4a)
        Dp4a::Present => Verdict::ok(),
    };

    let native_verdict = Verdict::ok();

    let caps = GpuCaps {
        adapter_name,
        card,
        tensor_cores: menu.tensor_cores,
        amd_rdna: rdna,
        dlss_verdict,
        dlssg: pengvin_gpu::settings::settings().dlssg.is_some(),
        fsr3_verdict,
        fsr4_verdict,
        xess_verdict,
        native_verdict,
        amd_frames: settings.paths.fsr4().join(fidelityfx::FRAMEGEN_DLL).is_file(),
    };

    super::log(&format!(
        "gpu_caps (Vulkan): adapter={:?} pci={:04x}:{:04x} tensor_cores={} rdna={:?} | DLSS={} FSR3={} FSR4={} XeSS={} ApexNR={}",
        caps.adapter_name,
        caps.card.vendor,
        caps.card.device,
        caps.tensor_cores,
        caps.amd_rdna,
        caps.dlss_verdict.supported,
        caps.fsr3_verdict.supported,
        caps.fsr4_verdict.supported,
        caps.xess_verdict.supported,
        pengvin_gpu::vk::dlssg::apex::available(),
    ));
    caps
}

pub fn get() -> &'static GpuCaps {
    CAPS.get_or_init(probe)
}

pub fn backend_verdict(b: Upscaler) -> &'static Verdict {
    let c = get();
    match b {
        Upscaler::Off | Upscaler::Title => &c.native_verdict,
        Upscaler::Dlss => &c.dlss_verdict,
        Upscaler::Fsr3 => &c.fsr3_verdict,
        Upscaler::Fsr4 => &c.fsr4_verdict,
        Upscaler::Xess => &c.xess_verdict,
    }
}

pub fn supported_upscalers() -> Vec<Upscaler> {
    let all = [Upscaler::Off, Upscaler::Fsr4, Upscaler::Fsr3, Upscaler::Dlss, Upscaler::Xess, Upscaler::Title];
    all.into_iter()
        .filter(|&b| backend_verdict(b).supported)
        .collect()
}

pub fn supported_fg_backends() -> Vec<i32> {
    let mut out = vec![0];
    if get().amd_frames {
        out.push(1);
    }
    if get().dlssg {
        out.extend([2, 3]);
    }
    if pengvin_gpu::vk::dlssg::xefg::available() {
        out.push(4);
    }
    if pengvin_gpu::vk::dlssg::apex::available() {
        out.push(5);
    }
    out
}
