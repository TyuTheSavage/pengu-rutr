use pengvin_game::hooks::Function;
use pengvin_gpu::d3d12x::{WorldWidget, begin_world_widget, end_world_widget};
use pengvin_linux::title::read;
use pengvin_loader::detour::{DetourError, detour};
use std::sync::atomic::{AtomicUsize, Ordering};

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

type Emit = extern "win64" fn(usize, usize, usize);

extern "win64" fn emit(primitive: usize, item: usize, queue: usize) {
    // Scaleform emits a matching null-data primitive at the end of each scope.
    // Include other scopes so nesting cannot leak a marker into the next draw.
    if let Some(data) = read::<usize>(primitive + 8) {
        if data == 0 {
            end_world_widget();
        } else {
            let widget = pengvin_gpu::frame_generation_running()
                .then(|| widget(primitive, data))
                .flatten();
            begin_world_widget(widget);
        }
    }
    // SAFETY: detour publishes the trampoline before redirecting the entry.
    let original = unsafe { std::mem::transmute::<usize, Emit>(ORIGINAL.load(Ordering::Acquire)) };
    original(primitive, item, queue);
}

fn widget(primitive: usize, data: usize) -> Option<WorldWidget> {
    // The title's HAL selects the occlusion effects by user data at 0xB8_33E0.
    if read::<u32>(data.checked_add(0x38)?)? & 9 != 9 {
        return None;
    }
    let name = (read::<usize>(data + 0x18)? & !3).checked_add(12)?;
    if read::<[u8; 16]>(name)? != *b"StencilOccluded\0"
        && read::<[u8; 14]>(name)? != *b"DepthOccluded\0"
    {
        return None;
    }

    // The user-data primitive is embedded in the bundle at +0x48 (0xF5_BD70).
    // Its sole entry points to the TreeCacheNode owning the entire subtree.
    let bundle = primitive.checked_sub(0x48)?;
    let [entries, 1] = read::<[usize; 2]>(bundle + 0x10)? else {
        return None;
    };
    let entry = read::<usize>(entries)?;
    let node = read::<usize>(entry.checked_add(0x38)?)?;
    let root = read::<usize>(node.checked_add(0x20)?)?;
    let object = read::<usize>(node + 0x28)?;
    let position = origin(node, root, |n| {
        let [entry, parent] = read::<[usize; 2]>(n.checked_add(0x28)?)?;
        // GetDisplayData (0x503_E0D0) reads the render snapshot. The live
        // movie can already be changing the next frame's transforms.
        let (page, slot) = display_slot(entry)?;
        let snapshot = read::<usize>(page + 0x28)?;
        let data = read::<usize>(snapshot.checked_add(0x28 + slot * 8)?)?;
        Some((parent, read::<[f32; 8]>(data.checked_add(0x10)?)?))
    })?;
    Some(WorldWidget {
        node,
        object,
        position,
    })
}

fn display_slot(entry: usize) -> Option<(usize, usize)> {
    let offset = (entry & 0xfff).checked_sub(0x30)?;
    offset
        .is_multiple_of(0x48)
        .then_some((entry & !0xfff, offset / 0x48))
}

// Transform the widget origin through its ancestors, including the root's
// conversion from twips to UI pixels. A prompt can move several parents up.
fn origin(
    mut node: usize,
    root: usize,
    mut get: impl FnMut(usize) -> Option<(usize, [f32; 8])>,
) -> Option<[f32; 2]> {
    let mut point = [0.0, 0.0];
    for _ in 0..64 {
        let (parent, m) = get(node)?;
        let [x, y] = point;
        point = [m[0] * x + m[1] * y + m[3], m[4] * x + m[5] * y + m[7]];
        if node == root {
            return point.into_iter().all(f32::is_finite).then_some(point);
        }
        node = parent;
    }
    None
}

/// # Safety
/// The retail image at `base` has passed the hook table checks and no title thread is running.
pub unsafe fn place(base: usize, hook: Function) -> Result<(), DetourError> {
    // SAFETY: the two checked loads start Scaleform's three-argument queue callback.
    unsafe {
        detour(
            base + hook.rva,
            hook.entry,
            hook.rip_relative,
            emit as *const () as usize,
            &ORIGINAL,
        )
    }
}
