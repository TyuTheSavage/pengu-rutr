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
    Level::Frame => "Frame timing" / "Frame Timing",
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
    Corner::TopLeft => "Top left" / "Top Left",
    Corner::TopRight => "Top right" / "Top Right",
    Corner::BottomLeft => "Bottom left" / "Bottom Left",
    Corner::BottomRight => "Bottom right" / "Bottom Right",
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
