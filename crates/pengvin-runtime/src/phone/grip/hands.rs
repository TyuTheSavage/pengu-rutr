//! How each of the title's two leads holds a phone on its side, fitted to their own hands.

use super::Turn;

/// What a grip does to a bone.
#[derive(Clone, Copy)]
pub(super) enum Bend {
    /// Turns it on from where the title has it, by the second. The first is how the title has it while
    /// the lead stands and looks ahead: from that and where it has it now, leaning or walking, comes
    /// how the arm is moved so that the hand is right there too.
    By(Turn, Turn),
    /// Turns it to there, wherever the title has it.
    To(Turn),
}
use Bend::{By, To};

/// The bones a grip bends: `skel_r_upperarm`, from which all the others hang, `skel_r_forearm` and
/// `skel_r_hand`, which raise the elbow so that the wrist stays nearly straight; then the thumb, and
/// from the knuckle on the index, middle, ring and little finger.
pub(super) const BENT: [u32; 18] = [
    0x0295_D8F8,
    0xB409_B89D,
    0xB35A_BA83,
    0xD70D_3104,
    0xF3D5_6A94,
    0xE197_4618,
    0x664F_4C02,
    0x4850_9005,
    0x3F3E_7DE1,
    0xF60D_682C,
    0xC863_8CD9,
    0xD992_2F36,
    0xBFA6_810B,
    0xD21B_25F4,
    0xFC3C_7A36,
    0xBD22_FC68,
    0x8B55_18CD,
    0x998A_3537,
];
/// The knuckle of the index finger among them.
pub(super) const INDEX: usize = 6;

/// How a hand holds the phone on its side.
pub(super) struct Grip {
    /// What it does to each of [`BENT`].
    pub bends: [Bend; BENT.len()],
    /// Where the turned phone goes from the upright one, to the right, back and up, in meters.
    pub phone: [f32; 3],
}

pub(super) static JASON: Grip = Grip {
    bends: [
        By(
            [-0.0028, 0.3702, 0.5672, 0.7357],
            [-0.0550, -0.2014, 0.0717, 0.9753],
        ),
        By(
            [-0.0241, -0.0027, 0.7920, 0.6100],
            [0.2320, -0.0161, -0.0416, 0.9717],
        ),
        By(
            [0.4498, -0.0779, -0.0342, 0.8891],
            [0.0432, 0.0859, -0.1497, 0.9840],
        ),
        To([-0.0647, 0.0572, 0.2884, 0.9536]),
        To([0.0, 0.0, -0.1392, 0.9903]),
        To([0.0, 0.0, -0.3937, 0.9193]),
        To([-0.0481, -0.1586, -0.1867, 0.9683]),
        To([0.0, 0.0, -0.1195, 0.9928]),
        To([0.0, 0.0, -0.0417, 0.9991]),
        To([-0.0277, -0.0824, -0.1971, 0.9765]),
        To([0.0, 0.0, -0.1300, 0.9915]),
        To([0.0, 0.0, -0.0488, 0.9988]),
        To([-0.0057, 0.0022, -0.1034, 0.9946]),
        To([0.0, 0.0, -0.1486, 0.9889]),
        To([0.0, 0.0, -0.0579, 0.9983]),
        To([0.0670, -0.0847, -0.0742, 0.9914]),
        To([0.0, 0.0, -0.1305, 0.9914]),
        To([0.0, 0.0, -0.0523, 0.9986]),
    ],
    phone: [-0.0492, -0.0069, 0.0007],
};

pub(super) static LUCIA: Grip = Grip {
    bends: [
        By(
            [0.0154, 0.3762, 0.5460, 0.7485],
            [-0.1223, -0.1150, 0.0464, 0.9847],
        ),
        By(
            [-0.0157, 0.0080, 0.8173, 0.5760],
            [-0.2988, -0.1589, -0.1037, 0.9353],
        ),
        By(
            [0.4888, -0.0765, -0.1462, 0.8566],
            [-0.0125, 0.1052, -0.0217, 0.9941],
        ),
        To([0.0249, 0.5193, -0.0105, 0.8541]),
        To([-0.1143, -0.0062, -0.0540, 0.9920]),
        To([-0.2136, -0.0378, -0.1699, 0.9613]),
        To([0.0005, -0.0089, 0.0612, 0.9981]),
        To([0.0, 0.0, -0.4304, 0.9027]),
        To([0.0, 0.0, -0.1742, 0.9847]),
        To([0.0249, 0.0761, -0.3101, 0.9473]),
        To([0.0, 0.0, -0.1591, 0.9873]),
        To([0.0, 0.0, -0.1009, 0.9949]),
        To([0.0107, 0.0395, -0.2612, 0.9644]),
        To([0.0, 0.0, -0.4188, 0.9081]),
        To([0.0, 0.0, -0.2359, 0.9718]),
        To([0.0109, 0.0563, -0.1903, 0.9801]),
        To([0.0, 0.0, -0.4592, 0.8883]),
        To([0.0, 0.0, -0.2636, 0.9646]),
    ],
    phone: [-0.0398, 0.0005, 0.0125],
};

/// The grip for a hand whose index finger's knuckle is this far, in meters, from the bone it hangs
/// on: 0.073 on Jason's hand and 0.061 on Lucia's.
pub(super) fn grip(knuckle: f32) -> &'static Grip {
    if knuckle > 0.067 { &JASON } else { &LUCIA }
}
