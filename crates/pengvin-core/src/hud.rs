/// Session preference supplied by the launcher before starting the title.
/// Library users and builds without the launcher keep the English UI.
static MENU_ZH_CN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

pub fn set_menu_zh_cn(enabled: bool) {
    let _ = MENU_ZH_CN.set(enabled);
}

pub fn menu_zh_cn() -> bool {
    MENU_ZH_CN.get().copied().unwrap_or(false)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    #[default]
    Off,
    /// One line of small figures with no panel behind them: the frame rate, the frames shown with
    /// frame generation and the frame time.
    Mini,
    Fps,
    Frame,
    Full,
    Ultra,
}

crate::choices!(rows Level {
    Level::Off => "Off",
    Level::Mini => "Mini",
    Level::Fps => "FPS",
    Level::Frame => "Frame Timing",
    Level::Full => "Full",
    Level::Ultra => "Ultra",
});

/// The corner of the picture the performance HUD sits in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Corner {
    #[default]
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl Corner {
    pub fn right(self) -> bool {
        matches!(self, Corner::TopRight | Corner::BottomRight)
    }

    pub fn bottom(self) -> bool {
        matches!(self, Corner::BottomLeft | Corner::BottomRight)
    }
}

crate::choices!(rows Corner {
    Corner::TopLeft => "Top Left",
    Corner::TopRight => "Top Right",
    Corner::BottomLeft => "Bottom Left",
    Corner::BottomRight => "Bottom Right",
});

#[derive(Clone)]
pub struct LayeredFrame {
    pub width: i32,
    pub height: i32,
    pub bgra: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypingView {
    pub word: &'static str,
    pub typed: usize,
    pub lowering: bool,
    pub waiting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Labels {
    Keyboard,
    Xbox,
    PlayStation,
    Nintendo,
}

impl Labels {
    pub fn run_benchmark(self) -> &'static str {
        match self {
            Self::Keyboard => "F6  Run benchmark",
            Self::Xbox => "View  Run benchmark",
            Self::PlayStation => "Create  Run benchmark",
            Self::Nintendo => "Minus  Run benchmark",
        }
    }

    pub fn choose(self) -> &'static str {
        match self {
            Self::Keyboard => "Arrow keys to choose   Enter to confirm",
            Self::Xbox => "D-pad to choose   A to confirm",
            Self::PlayStation => "D-pad to choose   Cross to confirm",
            Self::Nintendo => "D-pad to choose   B to confirm",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Toast {
    pub id: String,
    pub name: String,
    pub description: String,
    pub gamerscore: u32,
    pub icon: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToastView {
    pub content: std::sync::Arc<Toast>,
    /// Visual opacity `0.0..=1.0`.
    pub alpha: f32,
    /// Vertical slide offset factor `0.0` (in place) .. `1.0` (off-screen).
    pub slide: f32,
    /// Remaining bar fraction `1.0` -> `0.0` shrinking toward the center during hold.
    pub progress: f32,
}
