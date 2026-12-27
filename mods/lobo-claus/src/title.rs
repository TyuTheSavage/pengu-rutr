//! The title's own functions for what he asks of the player and the ground. On the script thread only: anywhere else, and
//! where the title has no answer, there is `None` or `false`.

use pengvin_mod::Host;

/// A place or a direction, in meters. `z` is up.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn distance(self, other: Self) -> f32 {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z).length()
    }

    /// `x` and `y` share the first cell.
    pub fn cells(self) -> [u64; 2] {
        let cell = |value: f32| u64::from(value.to_bits());
        [cell(self.x) | (cell(self.y) << 32), cell(self.z)]
    }

    fn from_cells([xy, z]: [u64; 2]) -> Option<Self> {
        let at = Self::new(float(xy), float(xy >> 32), float(z));
        at.length().is_finite().then_some(at)
    }
}

fn float(cell: u64) -> f32 {
    f32::from_bits(cell as u32)
}

/// Who is being played.
#[derive(Clone, Copy, PartialEq)]
pub enum Character {
    Jason,
    Lucia,
}

#[derive(Clone, Copy)]
pub struct Game(pub Host);

impl Game {
    fn call<const N: usize>(self, native: u64, arguments: &[u64]) -> Option<[u64; N]> {
        let natives = self.0.natives();
        // SAFETY: on the script thread. Everything below passes the native's own arguments, and places to write to that
        // outlive the call.
        natives
            .on_script_thread()
            .then(|| unsafe { natives.call(native, arguments) })?
    }

    fn is(self, native: u64, arguments: &[u64]) -> bool {
        self.call::<1>(native, arguments)
            .is_some_and(|[yes]| yes & 0xFF != 0)
    }

    /// The player's character. `None` while the title loads.
    pub fn player(self) -> Option<Player> {
        self.call(0x6471_F11F_F69D_8A77, &[])
            .filter(|id: &[u64; 2]| id[0] != 0)
            .map(|id| Player { game: self, id })
    }

    pub fn is_switching_character(self) -> bool {
        self.is(0xAD68_86E2_12DF_34E0, &[])
    }

    pub fn is_on_all_wheels(self, vehicle: [u64; 2]) -> bool {
        self.is(0xD69A_B11F_F2A2_EE6A, &vehicle)
    }

    /// The height of the ground under `from`. `None` where the title has not loaded it.
    pub fn ground_below(self, from: Vec3) -> Option<f32> {
        /// What the native writes a height or a direction into.
        #[repr(C, align(16))]
        struct Out([u64; 4]);
        let [xy, z] = from.cells();
        let (mut height, mut normal) = (Out([0; 4]), Out([0; 4]));
        self.is(
            0x9CE6_1954_D5D6_3565,
            &[xy, z, &raw mut height as u64, &raw mut normal as u64],
        )
        .then(|| float(height.0[0]))
        .filter(|height| height.is_finite())
    }
}

#[derive(Clone, Copy)]
pub struct Player {
    game: Game,
    id: [u64; 2],
}

impl Player {
    /// The handle natives take, as their first two arguments.
    pub fn cells(&self) -> [u64; 2] {
        self.id
    }

    pub fn position(&self) -> Option<Vec3> {
        self.game
            .call(0x6C66_0BB2_5792_A0F9, &[self.id[0], self.id[1], 1])
            .and_then(Vec3::from_cells)
    }

    /// The way they face, one meter long.
    pub fn forward(&self) -> Option<Vec3> {
        self.game
            .call(0xA44F_6468_DBED_263F, &self.id)
            .and_then(Vec3::from_cells)
    }

    /// The way they face, in radians: 0 is north, and it grows to the left.
    pub fn heading(&self) -> Option<f32> {
        self.game
            .call(0x91D0_AAF8_3DCF_226A, &self.id)
            .map(|[heading]| float(heading))
            .filter(|heading| heading.is_finite())
    }

    pub fn set_heading(&self, radians: f32) {
        if radians.is_finite() {
            let cells = [self.id[0], self.id[1], radians.to_bits().into()];
            self.game.call::<0>(0xBA3B_9AE4_30D4_63F9, &cells);
        }
    }

    pub fn is_on_foot(&self) -> bool {
        self.game.is(0x4C80_A64D_FE01_1982, &self.id)
    }

    pub fn is_swimming(&self) -> bool {
        self.game.is(0xED6A_4B3D_621C_D89C, &self.id)
    }

    /// The vehicle they are in.
    pub fn vehicle(&self) -> Option<[u64; 2]> {
        self.game
            .call(0xE5D1_5782_9F6B_52FE, &[self.id[0], self.id[1], 0])
            .filter(|id: &[u64; 2]| id[0] != 0)
    }

    pub fn character(&self) -> Option<Character> {
        let [index] = self.game.call(0x26A8_372B_B81C_7A4F, &[])?;
        let [model] = self
            .game
            .call(0x6BB6_83FC_651C_CE47, &[u64::from(index as u32)])?;
        match model as u32 {
            0x072B_3FF4 => Some(Character::Jason),
            0xD058_819F => Some(Character::Lucia),
            _ => None,
        }
    }
}
