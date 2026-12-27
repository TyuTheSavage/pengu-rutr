//! An animal of ours in the world, and what the title can do with it. All of it on the script thread.

use pengvin_mod::Host;

use crate::title::{Game, Player, Vec3};

use crate::figure::MIDDLE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Animal {
    host: Handle,
    id: [u64; 2],
}

/// The host, compared as always the same: there is one.
#[derive(Clone, Copy)]
struct Handle(Host);

impl std::fmt::Debug for Handle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("host")
    }
}

impl PartialEq for Handle {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Eq for Handle {}

fn f(value: f32) -> u64 {
    value.to_bits().into()
}

fn place(at: Vec3) -> [u64; 2] {
    [f(at.x) | (f(at.y) << 32), f(at.z)]
}

/// What a scripted clip takes: the title reads it from 8 bytes in.
#[repr(C, align(16))]
struct Clip([u8; 0x100]);

/// How a clip plays: once, or over what the legs do, again and again.
#[derive(Clone, Copy)]
pub enum How {
    Once,
    Arms,
}

/// Plays a clip on a person or an animal. False while its file loads.
pub fn play_clip(host: Host, who: [u64; 2], dictionary: &str, clip: &str, how: How) -> bool {
    let natives = host.natives();
    let dictionary = u64::from(joaat(dictionary));
    // SAFETY: on the script thread, as every function here; the natives' own arguments.
    unsafe {
        if natives
            .call::<1>(0xFF64_BF35_D800_9017, &[dictionary])
            .is_none_or(|[yes]| yes & 0xFF == 0)
        {
            crate::spawn::load_clips(dictionary);
            return false;
        }
    }
    let mut block = Clip([0; 0x100]);
    let mut put =
        |at: usize, bytes: &[u8]| block.0[8 + at..8 + at + bytes.len()].copy_from_slice(bytes);
    put(0, &(dictionary as u32).to_le_bytes());
    put(4, &joaat(clip).to_le_bytes());
    put(12, &1f32.to_le_bytes());
    put(16, &1f32.to_le_bytes());
    put(24, &0.2f32.to_le_bytes());
    put(28, &0.2f32.to_le_bytes());
    put(32, &(-1i32).to_le_bytes());
    // 1 again and again, 16 the upper body, 32 beside what else plays
    let flags: u64 = match how {
        How::Once => 0,
        How::Arms => 1 | 16 | 32,
    };
    put(48, &flags.to_le_bytes());
    if let How::Once = how
        && let (Some(at), Some(heading)) = (
            Animal::new(host, who).position(),
            Animal::new(host, who).heading(),
        )
    {
        // the whole body, legs too, from where they stand
        put(56, &0x8010u64.to_le_bytes());
        for (i, v) in [at.x, at.y, at.z].into_iter().enumerate() {
            put(80 + 4 * i, &v.to_le_bytes());
        }
        put(104, &heading.to_degrees().rem_euclid(360.0).to_le_bytes());
    } else {
        put(56, &1u64.to_le_bytes());
        put(64, &0x8000u64.to_le_bytes());
    }
    put(72, &(-1f32).to_le_bytes());
    // SAFETY: as above, and the block outlives the call.
    unsafe {
        natives.call_void(
            0xB818_030E_885E_113A,
            &[who[0], who[1], &raw const block as u64],
        )
    }
}

pub fn stop_clip(host: Host, who: [u64; 2], dictionary: &str, clip: &str) {
    // SAFETY: as above.
    unsafe {
        host.natives().call_void(
            0x2BF1_5FF5_6800_C95E,
            &[
                who[0],
                who[1],
                joaat(dictionary).into(),
                joaat(clip).into(),
                f(-4.0),
            ],
        )
    };
}

/// Whether somebody has a weapon in their hands.
pub fn is_armed(host: Host, who: [u64; 2]) -> bool {
    // SAFETY: as above; the person, any kind of weapon, and a yes or no.
    unsafe {
        host.natives()
            .call::<1>(0xF5C1_568E_3496_F097, &[who[0], who[1], 7])
    }
    .is_some_and(|[yes]| yes & 0xFF != 0)
}

/// Whether the player watches a scene: a cutscene plays, or another camera than their own shows the world.
pub fn is_scene(host: Host) -> bool {
    let is = |native| {
        // SAFETY: as above; no arguments, and a yes or no.
        unsafe { host.natives().call::<1>(native, &[]) }.is_some_and(|[yes]| yes & 0xFF != 0)
    };
    is(0x5729_0336_25ED_A6F2) || !is(0xB7CB_1BED_799F_158E)
}

/// For the title the player just moved the stick a little: otherwise its idle camera looks elsewhere after half a minute.
pub fn stay_awake(host: Host) {
    // SAFETY: as above; group 0, the control's hash, and how far. It lasts for one frame.
    unsafe {
        host.natives().call_void(
            0x045C_4FA1_175D_A798,
            &[0, joaat("INPUT_MOVE_LR").into(), f(0.3)],
        );
    }
}

/// What carries an animal.
#[derive(Clone, Copy)]
pub enum On {
    Vehicle([u64; 2]),
    Person([u64; 2]),
    Thing([u64; 2]),
}

/// Where the camera looks: pitch and heading. This native answers in radians already.
pub fn camera(host: Host) -> Option<(f32, f32)> {
    // SAFETY: as above.
    let [xy, z] = unsafe { host.natives().call::<2>(0xA7D6_A859_FDAD_2D4A, &[2]) }?;
    let (pitch, heading) = (f32::from_bits(xy as u32), f32::from_bits(z as u32));
    (pitch.is_finite() && heading.is_finite()).then_some((pitch, heading))
}

/// Where the camera is.
pub fn camera_place(host: Host) -> Option<Vec3> {
    // SAFETY: as above.
    let [xy, z] = unsafe { host.natives().call::<2>(0xF467_A691_A6AC_DFDF, &[]) }?;
    let [x, y, z] = [xy as u32, (xy >> 32) as u32, z as u32].map(f32::from_bits);
    (x.is_finite() && y.is_finite() && z.is_finite()).then_some(Vec3::new(x, y, z))
}

/// Whether the middle of the picture is at most this far beside a place.
pub fn looks_at(host: Host, what: Vec3, within: f32) -> bool {
    let (Some(from), Some((pitch, heading))) = (camera_place(host), camera(host)) else {
        return false;
    };
    let way = [
        -heading.sin() * pitch.cos(),
        heading.cos() * pitch.cos(),
        pitch.sin(),
    ];
    let to = [what.x - from.x, what.y - from.y, what.z - from.z];
    let along: f32 = to.iter().zip(way).map(|(a, b)| a * b).sum();
    let beside: f32 = to
        .iter()
        .zip(way)
        .map(|(a, b)| (a - b * along).powi(2))
        .sum();
    along > 0.0 && beside < within * within
}

/// Whether a place may be in the picture, behind a wall or not.
pub fn is_on_screen(host: Host, what: Vec3) -> bool {
    camera_place(host)
        .zip(camera(host))
        .is_some_and(|(from, (_, heading))| {
            (toward(from, what) - heading).cos() > 0.4 || flat(from, what) < 1.0
        })
}

/// Whether somebody or something has a bone of that name.
pub fn has_bone(host: Host, who: [u64; 2], name: &str) -> bool {
    // SAFETY: on the script thread; the body or the vehicle, and the bone's name.
    unsafe {
        host.natives()
            .call::<1>(0x3893_EDB1_4535_7016, &[who[0], who[1], joaat(name).into()])
    }
    .is_some_and(|[index]| index as i32 >= 0)
}

/// Where one of a person's bones is.
pub fn bone(host: Host, who: [u64; 2], name: &str) -> Option<Vec3> {
    let natives = host.natives();
    // SAFETY: on the script thread; the natives' own arguments.
    unsafe {
        let [index] =
            natives.call::<1>(0x3893_EDB1_4535_7016, &[who[0], who[1], joaat(name).into()])?;
        let [xy, z] = natives.call::<2>(
            0xCB97_E35A_7D30_5AF1,
            &[who[0], who[1], index & 0xFFFF_FFFF],
        )?;
        Some(Vec3::new(
            f32::from_bits(xy as u32),
            f32::from_bits((xy >> 32) as u32),
            f32::from_bits(z as u32),
        ))
    }
}

/// The title's short hash of a name, or the hash itself after a `#` where nobody knows the name.
pub fn joaat(name: &str) -> u32 {
    if let Some(hash) = name
        .strip_prefix('#')
        .and_then(|hash| u32::from_str_radix(hash, 16).ok())
    {
        return hash;
    }
    let mut hash = 0u32;
    for byte in name.bytes() {
        hash = hash.wrapping_add(byte.to_ascii_lowercase().into());
        hash = hash.wrapping_add(hash << 10);
        hash ^= hash >> 6;
    }
    hash = hash.wrapping_add(hash << 3);
    hash ^= hash >> 11;
    hash.wrapping_add(hash << 15)
}

impl Animal {
    pub fn new(host: Host, id: [u64; 2]) -> Self {
        Self {
            host: Handle(host),
            id,
        }
    }

    pub fn cells(&self) -> [u64; 2] {
        self.id
    }

    fn change(&self, native: u64, rest: &[u64]) {
        let mut all = [0; 16];
        all[..2].copy_from_slice(&self.id);
        all[2..2 + rest.len()].copy_from_slice(rest);
        // SAFETY: on the script thread; every caller below passes the native's own arguments.
        unsafe {
            self.host
                .0
                .natives()
                .call_void(native, &all[..2 + rest.len()])
        };
    }

    fn is(&self, native: u64) -> bool {
        // SAFETY: as above.
        unsafe { self.host.0.natives().call::<1>(native, &self.id) }
            .is_some_and(|[yes]| yes & 0xFF != 0)
    }

    pub fn exists(&self) -> bool {
        self.is(0xD1F0_E988_2BD4_2914)
    }

    /// The whole hash of its model.
    pub fn model(&self) -> Option<u64> {
        // SAFETY: as above.
        unsafe {
            self.host
                .0
                .natives()
                .call::<1>(0x6DEF_2C9A_2589_560C, &self.id)
        }
        .map(|[model]| model)
    }

    /// Somebody who has no hand free: knocked over, climbing, or in the water.
    pub fn has_no_hands(&self) -> bool {
        [
            0xA7E3_A4AA_B81B_1688,
            0xB740_19DC_AC17_34B0,
            0x4972_AD4A_A69B_CBDB,
            0xED6A_4B3D_621C_D89C,
        ]
        .into_iter()
        .any(|native| self.is(native))
    }

    pub fn position(&self) -> Option<Vec3> {
        // SAFETY: as above.
        let [xy, z] = unsafe {
            self.host
                .0
                .natives()
                .call::<2>(0x6C66_0BB2_5792_A0F9, &[self.id[0], self.id[1], 1])
        }?;
        let at = Vec3::new(
            f32::from_bits(xy as u32),
            f32::from_bits((xy >> 32) as u32),
            f32::from_bits(z as u32),
        );
        (at.x.is_finite() && at.y.is_finite() && at.z.is_finite()).then_some(at)
    }

    pub fn heading(&self) -> Option<f32> {
        // SAFETY: as above.
        let [heading] = unsafe {
            self.host
                .0
                .natives()
                .call::<1>(0x91D0_AAF8_3DCF_226A, &self.id)
        }?;
        Some(f32::from_bits(heading as u32)).filter(|h| h.is_finite())
    }

    /// Moves it when the title is ready for it: at once can crash, while other threads work with the animal.
    pub fn put(&self, at: Vec3) {
        let [xy, z] = place(at);
        self.change(0x8A3B_B2FC_B350_7760, &[xy, z, 0, 0, 0, f(-1.0)]);
    }

    /// Pitch, roll and heading, in radians.
    fn turn(&self, pitch: f32, roll: f32, heading: f32) {
        let [xy, z] = place(Vec3::new(pitch, roll, heading));
        self.change(0x0121_BBE1_6337_CEB2, &[xy, z, 2, 1]);
    }

    /// Stands it with the middle of its body at a place, which is also what it turns about.
    pub fn pose(&self, at: Vec3, pitch: f32, roll: f32, heading: f32) {
        self.put(at);
        self.turn(pitch, roll, heading);
    }

    /// Fastens it to somebody or a vehicle, the middle of its body at a place seen from there, turned as `pose` turns it.
    /// Again and again: that is how it moves on what moves itself.
    pub fn ride(&self, on: On, at: Vec3, pitch: f32, roll: f32, heading: f32) {
        let (who, bone) = match on {
            On::Vehicle(who) => (who, 0),
            // their first bone sways with every step: not that one, but all of them
            On::Person(who) | On::Thing(who) => (who, u64::from(u32::MAX)),
        };
        let [xy, z] = place(at);
        let [turn, last] = place(Vec3::new(pitch, roll, heading));
        self.change(
            0x54F8_6920_9464_42C7,
            &[who[0], who[1], bone, xy, z, turn, last, 0, 0, 0, 1, 2],
        );
    }

    /// Fastens a thing to one of somebody's bones, turned by so many radians.
    pub fn put_in_hand(&self, who: [u64; 2], bone: &str, at: Vec3, turned: Vec3) {
        // SAFETY: on the script thread; the body and the bone's name.
        let Some([index]) = (unsafe {
            self.host
                .0
                .natives()
                .call::<1>(0x3893_EDB1_4535_7016, &[who[0], who[1], joaat(bone).into()])
        }) else {
            return;
        };
        let ([xy, z], [turn, last]) = (place(at), place(turned));
        self.change(
            0x54F8_6920_9464_42C7,
            &[
                who[0],
                who[1],
                index & 0xFFFF_FFFF,
                xy,
                z,
                turn,
                last,
                0,
                0,
                0,
                1,
                2,
            ],
        );
    }

    pub fn loosen(&self) {
        self.change(0x4071_352C_9B32_1629, &[0, 0]);
    }

    /// Nothing bumps into a thing any more.
    pub fn touch_nothing(&self) {
        self.change(0xF6BA_C473_0990_7DF6, &[0, 0]);
    }

    /// Puts the sleigh at a place, its bow so far up. The title keeps it with the bow to the back.
    pub fn stand(&self, at: Vec3, climbs: f32, heading: f32) {
        self.put(at);
        self.turn(-climbs, 0.0, heading + std::f32::consts::PI);
    }

    /// Stretches a string, which lies to its right by itself, from a place toward another.
    pub fn stretch(&self, from: Vec3, to: Vec3) {
        let (x, y, z) = (to.x - from.x, to.y - from.y, to.z - from.z);
        self.put(from);
        self.turn(0.0, -z.atan2(x.hypot(y)), y.atan2(x));
    }

    /// Puts a thing upright at a place.
    pub fn stand_thing(&self, at: Vec3, heading: f32) {
        self.put(at);
        self.turn(0.0, 0.0, heading);
    }

    /// How much of it is there to see, from 1 to 0.
    pub fn show_through(&self, part: f32) {
        let part = (part.clamp(0.0, 1.0) * 255.0) as u64;
        self.change(0xE261_8458_F208_96D4, &[part, 0]);
    }

    pub fn freeze(&self, frozen: bool) {
        self.change(0x294E_68AB_8261_0485, &[frozen.into()]);
    }

    /// Out of sight, until it is removed.
    pub fn hide_thing(&self, near: Vec3) {
        self.put(Vec3::new(near.x, near.y, near.z - 4.0));
    }

    /// Takes a thing out of the world.
    pub fn remove_thing(self) {
        self.loosen();
        /// What the native takes, and clears.
        #[repr(align(16))]
        struct Ref(#[expect(dead_code, reason = "the native reads it")] [u64; 2]);
        if !self.exists() {
            return;
        }
        let mut it = Ref(self.id);
        // SAFETY: on the script thread; the native clears the handle it is given, which outlives the call.
        unsafe {
            self.host
                .0
                .natives()
                .call_void(0x78DD_3D9C_6CE6_EBD9, &[&raw mut it as u64])
        };
    }
}

/// The heading from one place to another.
pub fn toward(from: Vec3, to: Vec3) -> f32 {
    (-(to.x - from.x)).atan2(to.y - from.y)
}

/// So far ahead in a heading, and so far up.
pub fn ahead_of(heading: f32, ahead: f32, up: f32) -> Vec3 {
    Vec3::new(-heading.sin() * ahead, heading.cos() * ahead, up)
}

/// How far apart two places are on the map.
pub fn flat(a: Vec3, b: Vec3) -> f32 {
    (a.x - b.x).hypot(a.y - b.y)
}

/// A direction, and a part of one, that look like chance.
pub fn roll(dice: &mut u32) -> (f32, f32) {
    *dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (
        (*dice >> 16) as f32 / 65_536.0 * std::f32::consts::TAU,
        (*dice >> 8 & 0xFF) as f32 / 255.0,
    )
}

/// A place to stand behind the player.
pub fn beside(host: Host, me: &Player, here: Vec3, back: f32) -> Option<Vec3> {
    let ahead = me.forward()?;
    let (x, y) = (
        here.x - ahead.x * back + ahead.y * 0.8,
        here.y - ahead.y * back - ahead.x * 0.8,
    );
    let ground = Game(host).ground_below(Vec3::new(x, y, here.z + 1.0))?;
    ((ground - here.z).abs() < 4.0).then_some(Vec3::new(x, y, ground + MIDDLE))
}

/// How high the water is there, if there is any.
pub fn water(host: Host, at: Vec3) -> Option<f32> {
    #[repr(C, align(16))]
    struct Height(f32);
    let mut height = Height(f32::MIN);
    let [xy, z] = place(Vec3::new(at.x, at.y, at.z + 1.0));
    // SAFETY: on the script thread; a place, and room for the height that is written when there is water.
    unsafe {
        host.natives()
            .call::<1>(0xD77E_C096_0357_4DC0, &[xy, z, &raw mut height as u64])
    }
    .filter(|[yes]| yes & 0xFF != 0)
    .map(|_| height.0)
}

/// Whether something solid is between two places. The animal itself does not count.
pub fn wall_between(host: Host, from: Vec3, to: Vec3, but: Animal) -> bool {
    ground_hit(host, from, to, but).is_some()
}

/// The first solid thing on the way between two places. The animal itself does not count.
pub fn ground_hit(host: Host, from: Vec3, to: Vec3, but: Animal) -> Option<Vec3> {
    /// What the title writes its answer to.
    #[repr(C, align(16))]
    #[derive(Default)]
    struct Answer([u64; 2]);
    let ([a, b], [c, d]) = (place(from), place(to));
    let natives = host.natives();
    // SAFETY: on the script thread; the natives' own arguments, and room for all four answers of 16 bytes.
    unsafe {
        let [test] = natives.call::<1>(
            0x5CE1_AA79_C886_F927,
            &[a, b, c, d, u32::MAX.into(), but.id[0], but.id[1], 7],
        )?;
        if test as i32 <= 0 {
            return None;
        }
        let (mut hit, mut end, mut normal, mut what) = (
            Answer::default(),
            Answer::default(),
            Answer::default(),
            Answer::default(),
        );
        let done = natives.call::<1>(
            0xAEF7_04E2_1217_5383,
            &[
                test,
                &raw mut hit as u64,
                &raw mut end as u64,
                &raw mut normal as u64,
                &raw mut what as u64,
                0,
            ],
        );
        let end = [end.0[0] as u32, (end.0[0] >> 32) as u32, end.0[1] as u32].map(f32::from_bits);
        (done.is_some_and(|[done]| done as u32 == 2) && hit.0[0] & 0xFF != 0)
            .then_some(Vec3::new(end[0], end[1], end[2]))
    }
}
