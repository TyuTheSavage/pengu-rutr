
use super::descriptors::native::{available_bytes, records_within};
use crate::d3d12x::list::CommandList;
use crate::object::This;
use crate::{resource, signature};

pub(crate) const ARG_DRAW: u32 = 0;
pub(crate) const ARG_DRAW_INDEXED: u32 = 1;
pub(crate) const ARG_DISPATCH: u32 = 2;
pub(crate) const ARG_DISPATCH_MESH: u32 = 10;
pub(crate) const ARG_DISPATCH_SINGLE: u32 = 105;
pub(crate) const USE_THREAD_DIMENSIONS: u32 = 0x20;

thread_local! {
    static SEEN_HERE: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn source(buffer: This, offset: u64, bytes: u64) -> Option<(u64, u64)> {
    let (address, width) = resource::buffer_range(buffer)?;
    let va = address.checked_add(offset)?;
    let remaining = width.checked_sub(offset)?;
    let available = remaining.min(available_bytes("indirect arguments", va, bytes, &[]));
    (available >= bytes).then_some((va, available))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_indirect(
    list: &mut CommandList,
    sig: This,
    max_count: u32,
    arg_buffer: This,
    arg_offset: u64,
    count_buffer: This,
    count_offset: u64,
) {
    if max_count == 0 {
        return;
    }
    let Some(action) = signature::action(sig) else {
        return;
    };
    if cfg!(feature = "diagnostics") && !SEEN_HERE.with(|seen| seen.borrow().contains(&(sig as usize))) {
        SEEN_HERE.with(|seen| seen.borrow_mut().push(sig as usize));
        static SEEN: pengvin_probe::Mutex<Vec<usize>> = pengvin_probe::Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&(sig as usize)) {
            seen.push(sig as usize);
            if let Some((stride, arguments)) = signature::layout(sig) {
                tracing::info!(stride, ?arguments, max_count, counted = !count_buffer.is_null(), "indirect execution (first time for this signature)");
            }
        }
    }
    let (kind, stride, bytes) = match action {
        signature::Action::Single { kind, stride, bytes } => (kind, stride, bytes),
        signature::Action::ZeroStride => return,
        signature::Action::ThreadDimensions => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!("ExecuteIndirect of dispatches counted in threads is not supported: not run"));
            return;
        }
        signature::Action::StateChanging => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                let kinds = signature::layout(sig)
                    .map(|(_, args)| args.iter().map(|a| a[0]).collect::<Vec<_>>())
                    .unwrap_or_default();
                tracing::warn!(
                    ?kinds,
                    "ExecuteIndirect with a signature that changes state is not supported: not run"
                );
            });
            return;
        }
    };
    let Some((base_va, available)) = source(arg_buffer, arg_offset, bytes) else {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| tracing::warn!("ExecuteIndirect without a complete argument record is not run"));
        return;
    };
    let count_va = if count_buffer.is_null() {
        0
    } else if let Some((address, _)) = source(count_buffer, count_offset, 4) {
        address
    } else {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| tracing::warn!("ExecuteIndirect without a readable count is not run"));
        return;
    };
    let max_count = records_within(available, stride, bytes, max_count);
    list.record_indirect(kind, base_va, stride, max_count, count_va);
}
