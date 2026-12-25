//! The nail salon camera (owner 12-11, run 36 measured in a salon, findings/DF-salon-session-20261211.txt): fov 14,
//! looking almost straight down (forward row -0.079,-0.027,-0.996: 85 degrees below the horizon), both hands resting
//! palm-down, only hands and wrists in frame. Pure numbers for `cam_frame.rs` (View::Nails); host-tested by
//! `dll/probe-pure`.

/// The salon's lens (degrees, vertical).
pub const FOV_DEG: f32 = 14.0;
/// Degrees below the horizon the camera looks (lower front-down angle so fingernails fill the frame).
pub const PITCH_DEG: f32 = 48.0;
