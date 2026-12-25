
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

const COUNTER: u64 = (1 << 37) - (20 << 20);
const BYTES: usize = 4096;
const _: () = assert!(COUNTER + BYTES as u64 <= (1 << 37) - (16 << 20));

/// The word of `host_rt::parts` switches, in the counter's page.
const PARTS_OFF: u64 = COUNTER + 64;

pub(crate) fn counter(target: &pengvin_shader::Target) -> Option<u64> {
    (target.ray_nodes == pengvin_shader::RayNodes::Structures).then_some(COUNTER)
}

/// The switch a ray-query program reads: the parts word and its part's bit.
pub(crate) fn part_switch(target: &pengvin_shader::Target, program: u32) -> Option<(u64, u32)> {
    counter(target)?;
    let program = super::pro_shadows::shipped_id(program);
    crate::host_rt::parts::part_of(program).map(|part| (PARTS_OFF, part.bit()))
}

pub(crate) fn force_opaque_for(part: Option<crate::host_rt::parts::Part>, fast_lighting: bool) -> bool {
    fast_lighting && matches!(part, Some(crate::host_rt::parts::Part::Lighting))
}

pub(crate) fn force_opaque(target: &pengvin_shader::Target, program: u32) -> bool {
    if counter(target).is_none() {
        return false;
    }
    let program = super::pro_shadows::shipped_id(program);
    force_opaque_for(
        crate::host_rt::parts::part_of(program),
        crate::settings::settings().fast_lighting,
    )
}

pub(crate) fn tmax_cap_for(
    part: Option<crate::host_rt::parts::Part>,
    program: u32,
    fast_lighting: bool,
) -> Option<u32> {
    if !fast_lighting {
        return None;
    }
    match part {
        Some(crate::host_rt::parts::Part::Lighting) => Some(20.0f32.to_bits()),
        Some(crate::host_rt::parts::Part::Reflections) => Some(40.0f32.to_bits()),
        Some(crate::host_rt::parts::Part::Shadows) => None,
        None => matches!(
            program,
            0x149d_4855 // CS_GatherAlphaVBuffer_WithFar
                | 0x4c15_0977 // CS_GatherAlphaVBuffer
        )
        .then_some(14.0f32.to_bits()),
    }
}

pub(crate) fn tmax_cap(target: &pengvin_shader::Target, program: u32) -> Option<u32> {
    if counter(target).is_none() {
        return None;
    }
    let program = super::pro_shadows::shipped_id(program);
    tmax_cap_for(
        crate::host_rt::parts::part_of(program),
        program,
        crate::settings::settings().fast_lighting,
    )
}

pub(crate) fn write_parts_off(mask: u32) {
    if READY.get() == Some(&true) {
        unsafe { (*(PARTS_OFF as *const AtomicU32)).store(mask, Ordering::Release) };
    }
}

static READY: OnceLock<bool> = OnceLock::new();
static REPORTED: AtomicU32 = AtomicU32::new(0);

pub(crate) fn start() {
    if super::backend::shader_target().ray_nodes != pengvin_shader::RayNodes::Structures {
        return;
    }
    READY.get_or_init(|| {
        let made = crate::um::own_at(COUNTER as usize, BYTES).is_some();
        if !made {
            panic!("the ray-query null-TLAS counter at {COUNTER:#x} cannot be made");
        }
        unsafe { std::ptr::write_bytes(COUNTER as *mut u8, 0, BYTES) };
        true
    });
    write_parts_off(crate::host_rt::parts::parts_off());
}

fn take_new(current: u32, reported: &AtomicU32) -> Option<u32> {
    let prev = reported.load(Ordering::Relaxed);
    if current > prev {
        reported.store(current, Ordering::Relaxed);
        Some(current)
    } else {
        None
    }
}

pub(crate) fn report() {
    if READY.get() != Some(&true) {
        return;
    }
    let current = unsafe { (*(COUNTER as *const AtomicU32)).load(Ordering::Acquire) };
    if let Some(total) = take_new(current, &REPORTED) {
        tracing::error!(
            lanes = total,
            "ray query traced against a null or out-of-range TLAS"
        );
    }
}
