#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    E,
    F,
    J,
    K,
    L,
    #[default]
    M,
}

pengvin_core::choices!(Preset {
    Preset::M => "M",
    Preset::L => "L",
    Preset::K => "K",
    Preset::J => "J",
    Preset::F => "F",
    Preset::E => "E",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reconstruction {
    #[default]
    Off,
    A,
    B,
    C,
    D,
    E,
    F,
}

pengvin_core::choices!(Reconstruction {
    Reconstruction::Off => "Off",
    Reconstruction::F => "Preset F",
    Reconstruction::E => "Preset E",
    Reconstruction::D => "Preset D",
    Reconstruction::C => "Preset C",
    Reconstruction::B => "Preset B",
    Reconstruction::A => "Preset A",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    Fp8,
    Half,
    Dot2,
}

impl Arithmetic {
    pub const ALL: [Self; 3] = [Self::Fp8, Self::Half, Self::Dot2];

    pub fn marker(self) -> Option<&'static str> {
        match self {
            Self::Fp8 => None,
            Self::Half => Some("gfx11"),
            Self::Dot2 => Some("gfx10"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Active {
    E = 5,
    F = 6,
    J = 10,
    K = 11,
    L = 12,
    M = 13,
    RayA = 101,
    RayB = 102,
    RayC = 103,
    RayD = 104,
    RayE = 105,
    RayF = 106,
}

impl Preset {
    pub fn active(self) -> Active {
        match self {
            Self::E => Active::E,
            Self::F => Active::F,
            Self::J => Active::J,
            Self::K => Active::K,
            Self::L => Active::L,
            Self::M => Active::M,
        }
    }
}

impl Reconstruction {
    pub fn active(self) -> Option<Active> {
        match self {
            Self::Off => None,
            Self::A => Some(Active::RayA),
            Self::B => Some(Active::RayB),
            Self::C => Some(Active::RayC),
            Self::D => Some(Active::RayD),
            Self::E => Some(Active::RayE),
            Self::F => Some(Active::RayF),
        }
    }
}

impl Active {
    pub const ALL: [Self; 12] = [
        Self::E,
        Self::F,
        Self::J,
        Self::K,
        Self::L,
        Self::M,
        Self::RayA,
        Self::RayB,
        Self::RayC,
        Self::RayD,
        Self::RayE,
        Self::RayF,
    ];

    pub fn folder(self) -> &'static str {
        match self {
            Self::E => "e",
            Self::F => "f",
            Self::J => "j",
            Self::K => "k",
            Self::L => "l",
            Self::M => "m",
            Self::RayA => "rr-a",
            Self::RayB => "rr-b",
            Self::RayC => "rr-c",
            Self::RayD => "rr-d",
            Self::RayE => "rr-e",
            Self::RayF => "rr-f",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::E => "dlss_e",
            Self::F => "dlss_f",
            Self::J => "dlss_j",
            Self::K => "dlss_k",
            Self::L => "dlss_l",
            Self::M => "dlss_m",
            Self::RayA => "dlss_rr_a",
            Self::RayB => "dlss_rr_b",
            Self::RayC => "dlss_rr_c",
            Self::RayD => "dlss_rr_d",
            Self::RayE => "dlss_rr_e",
            Self::RayF => "dlss_rr_f",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::E => "DLSS Preset E",
            Self::F => "DLSS Preset F",
            Self::J => "DLSS Preset J",
            Self::K => "DLSS Preset K",
            Self::L => "DLSS Preset L",
            Self::M => "DLSS Preset M",
            Self::RayA => "DLSS RR Preset A",
            Self::RayB => "DLSS RR Preset B",
            Self::RayC => "DLSS RR Preset C",
            Self::RayD => "DLSS RR Preset D",
            Self::RayE => "DLSS RR Preset E",
            Self::RayF => "DLSS RR Preset F",
        }
    }

    pub fn selection(self, fallback: Preset) -> (Preset, Reconstruction) {
        use Reconstruction::{A, B, C, D, E, F, Off};
        match self {
            Self::E => (Preset::E, Off),
            Self::F => (Preset::F, Off),
            Self::J => (Preset::J, Off),
            Self::K => (Preset::K, Off),
            Self::L => (Preset::L, Off),
            Self::M => (Preset::M, Off),
            Self::RayA => (fallback, A),
            Self::RayB => (fallback, B),
            Self::RayC => (fallback, C),
            Self::RayD => (fallback, D),
            Self::RayE => (fallback, E),
            Self::RayF => (fallback, F),
        }
    }

    pub fn pwin(self) -> bool {
        matches!(self, Self::J | Self::K)
    }

    pub fn ray(self) -> bool {
        self.legacy_ray() || matches!(self, Self::RayD | Self::RayE | Self::RayF)
    }

    pub fn legacy_ray(self) -> bool {
        matches!(self, Self::RayA | Self::RayB | Self::RayC)
    }

    pub fn runs_on(self, arithmetic: Arithmetic) -> bool {
        !self.ray() || self == Self::RayF || arithmetic != Arithmetic::Dot2
    }

    pub fn variant(self, arithmetic: Arithmetic) -> String {
        let base = self.folder();
        match arithmetic.marker() {
            Some(marker) if self.ray() && !self.legacy_ray() => format!("{base}-{marker}"),
            _ => base.to_owned(),
        }
    }

    pub fn variants(self, cards: &[Arithmetic]) -> Vec<String> {
        let base = self.folder();
        if self.ray() && !self.legacy_ray() {
            return cards
                .iter()
                .filter(|&&card| self.runs_on(card))
                .map(|&card| self.variant(card))
                .collect();
        }
        let mut paths = vec![base.to_owned()];
        if matches!(self, Self::J | Self::K | Self::L | Self::M) {
            paths.push(format!("{base}-ldr"));
        }
        paths
    }
}
