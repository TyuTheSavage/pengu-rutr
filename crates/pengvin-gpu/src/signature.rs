
use crate::object::{
    self, COMMAND_SIGNATURE, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const SIGNATURE_IIDS: [Iid; 4] = [
    guid(
        0xc36a797c,
        0xec80,
        0x4f0a,
        [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Desc {
    stride: u32,
    count: u32,
    arguments: *const [u32; 4],
    nodes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Single { kind: u32, stride: u32, bytes: u64 },
    ZeroStride,
    ThreadDimensions,
    StateChanging,
}

fn classify(stride: u32, arguments: &[[u32; 4]]) -> Action {
    use crate::d3d12x::indirect::{
        ARG_DISPATCH, ARG_DISPATCH_MESH, ARG_DISPATCH_SINGLE, ARG_DRAW, ARG_DRAW_INDEXED,
        USE_THREAD_DIMENSIONS,
    };
    let kind = match arguments {
        [[ARG_DISPATCH_SINGLE, flags, ..]] if flags & USE_THREAD_DIMENSIONS == 0 => ARG_DISPATCH_SINGLE,
        [[ARG_DISPATCH_SINGLE, ..]] => return Action::ThreadDimensions,
        [[kind @ (ARG_DRAW | ARG_DRAW_INDEXED | ARG_DISPATCH | ARG_DISPATCH_MESH), ..]] => *kind,
        _ => return Action::StateChanging,
    };
    if stride == 0 {
        return Action::ZeroStride;
    }
    let bytes = match kind {
        ARG_DRAW => 16,
        ARG_DRAW_INDEXED => 20,
        _ => 12,
    };
    Action::Single { kind, stride, bytes }
}

#[repr(C)]
struct Signature {
    object: Object,
    action: Action,
    stride: u32,
    arguments: Vec<[u32; 4]>,
}

pub(crate) extern "win64" fn create(
    _: This,
    desc: *const Desc,
    _root: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.arguments.is_null() && desc.count > 0 {
        return E_INVALIDARG;
    }
    let arguments = if desc.count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` argument descriptions.
        unsafe { std::slice::from_raw_parts(desc.arguments, desc.count as usize) }.to_vec()
    };
    tracing::debug!(stride = desc.stride, ?arguments, "command signature");
    let action = classify(desc.stride, &arguments);
    let signature = Box::new(Signature {
        object: Object::new(&FUNCTIONS),
        action,
        stride: desc.stride,
        arguments,
    });
    object::hand_out(COMMAND_SIGNATURE, signature, iid, &SIGNATURE_IIDS, out)
}

#[inline]
pub(crate) fn action(this: This) -> Option<Action> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our signatures.
    Some(unsafe { (*this.cast::<Signature>()).action })
}

pub(crate) fn layout<'a>(this: This) -> Option<(u32, &'a [[u32; 4]])> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our signatures.
    let s = unsafe { &*this.cast::<Signature>() };
    Some((s.stride, &s.arguments))
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &SIGNATURE_IIDS).then_some(this);
    object::answer(COMMAND_SIGNATURE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Signature>(this)
}

/// IUnknown 3, object 4, device child 1.
pub(crate) static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<COMMAND_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = crate::device::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    #[test]
    fn arguments_are_copied_out_of_title_memory() {
        assert!(
            layout(std::ptr::null()).is_none(),
            "no signature, no layout"
        );
        let draw = [0u32, 3, 1, 0];
        let dispatch = [2u32, 4, 1, 1];
        let expected = [draw, dispatch];
        let mut title_memory = expected;
        let desc = Desc {
            stride: 20,
            count: 2,
            arguments: title_memory.as_ptr(),
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut signature = null;
        assert_eq!(
            create(null, &desc, null, &SIGNATURE_IIDS[0], &mut signature),
            S_OK
        );
        title_memory.fill([9, 9, 9, 9]);
        let (stride, arguments) = layout(signature).expect("one of our signatures");
        assert_eq!(stride, 20);
        assert_eq!(arguments, &expected[..]);
        assert_eq!(action(signature), Some(Action::StateChanging));
        assert_eq!(action(std::ptr::null()), None);
        assert_eq!(
            slot::<extern "win64" fn(This) -> u32>(signature, 0x10)(signature),
            0
        );
    }
}
