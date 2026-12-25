#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{LazyLock, RwLock};
use pengvin_probe::Mutex;

/// Windows COM `GUID` (16 bytes, little-endian layout matching `guiddef.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    pub const fn from_fields(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }
}

pub type HResult = i32;

pub const S_OK: HResult = 0;
pub const S_FALSE: HResult = 1;
pub const E_INVALIDARG: HResult = 0x8007_0057_u32 as i32;
pub const E_NOTIMPL: HResult = 0x8000_4001_u32 as i32;
pub const E_POINTER: HResult = 0x8000_4003_u32 as i32;
pub const E_NOINTERFACE: HResult = 0x8000_4002_u32 as i32;
pub const CLASS_E_NOAGGREGATION: HResult = 0x8004_0110_u32 as i32;
pub const REGDB_E_CLASSNOTREG: HResult = 0x8004_0154_u32 as i32;

pub const IID_IUNKNOWN: Guid = Guid::from_fields(0, 0, 0, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);

pub(crate) type QueryFn<T> =
    unsafe extern "win64" fn(*mut T, *const Guid, *mut *mut c_void) -> HResult;
pub(crate) type AddRefFn<T> = unsafe extern "win64" fn(*mut T) -> u32;
pub(crate) type ReleaseFn<T> = unsafe extern "win64" fn(*mut T) -> u32;

pub(crate) trait Interface: Sized {
    const IDS: &'static [Guid];
    unsafe fn refs(this: *mut Self) -> *const AtomicU32;
    unsafe fn release(this: *mut Self);
}

pub(crate) unsafe extern "win64" fn query<T: Interface>(
    this: *mut T,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> HResult {
    if out.is_null() || riid.is_null() {
        return E_POINTER;
    }
    if !T::IDS.contains(unsafe { &*riid }) {
        unsafe { *out = std::ptr::null_mut() };
        return E_NOINTERFACE;
    }
    unsafe {
        com_addref(this);
        *out = this.cast();
    }
    S_OK
}

pub(crate) unsafe extern "win64" fn com_addref<T: Interface>(this: *mut T) -> u32 {
    unsafe { &*T::refs(this) }.fetch_add(1, Ordering::Relaxed) + 1
}

pub(crate) unsafe extern "win64" fn com_release<T: Interface>(this: *mut T) -> u32 {
    let count = unsafe { &*T::refs(this) }.fetch_sub(1, Ordering::AcqRel) - 1;
    if count == 0 {
        // SAFETY: `this` was allocated with `Box::into_raw` and refcount hit 0.
        unsafe { drop(Box::from_raw(this)) };
    }
    count
}

#[repr(transparent)]
pub(crate) struct Retained<T: Interface>(*mut T);

impl<T: Interface> Retained<T> {
    pub(crate) unsafe fn new(ptr: *mut T) -> Self {
        unsafe { com_addref(ptr) };
        Self(ptr)
    }

    pub(crate) fn share(&self) -> *mut c_void {
        unsafe { com_addref(self.0) };
        self.0.cast()
    }
}

impl<T: Interface> Clone for Retained<T> {
    fn clone(&self) -> Self {
        unsafe { Self::new(self.0) }
    }
}

impl<T: Interface> Drop for Retained<T> {
    fn drop(&mut self) {
        unsafe { T::release(self.0) };
    }
}

macro_rules! interface {
    ($object:ident: $vtbl:ident = $table:ident [$($id:ident),+] { $($slots:tt)* }) => {
        $crate::com::interface! {
            @table $object: $vtbl = $table [$($id),+] {
                QueryInterface: $crate::com::QueryFn<$object> = $crate::com::query,
                AddRef: $crate::com::AddRefFn<$object> = $crate::com::com_addref,
                Release: $crate::com::ReleaseFn<$object> = $crate::com::com_release,
            } { $($slots)* }
        }
    };
    (@table $object:ident: $vtbl:ident = $table:ident [$($id:ident),+] $(via $base:ident)?
        { $($prefix:ident: $kind:ty = $value:expr,)+ }
        { $($slot:ident($($arg:ty),*) $(-> $ret:ty)? = $method:expr;)* }
    ) => {
        impl $crate::com::Interface for $object {
            const IDS: &'static [$crate::com::Guid] = &[$($id,)+ $crate::com::IID_IUNKNOWN];

            unsafe fn refs(this: *mut Self) -> *const std::sync::atomic::AtomicU32 {
                unsafe { &raw const (*this).$($base.)?refs }
            }

            unsafe fn release(this: *mut Self) {
                unsafe { ((*(*this).$($base.)?vtbl).Release)(this.cast()) };
            }
        }

        #[repr(C)]
        pub(crate) struct $vtbl {
            $(pub $prefix: $kind,)+
            $(pub $slot: unsafe extern "win64" fn(*mut $object $(, $arg)*) $(-> $ret)?,)*
        }

        static $table: $vtbl = $vtbl {
            $($prefix: $value,)+
            $($slot: $method,)*
        };
    };
}

pub(crate) use interface;

pub(crate) unsafe extern "win64" fn stub_notimpl<T>(_this: *mut T) -> HResult {
    E_NOTIMPL
}

pub type ComClassFactory =
    unsafe extern "win64" fn(rclsid: *const Guid, riid: *const Guid, ppv: *mut *mut c_void) -> HResult;

pub type ActivateAudioInterfaceAsyncFn = unsafe extern "win64" fn(
    device_interface_path: *const u16,
    riid: *const Guid,
    activation_params: *mut c_void,
    completion_handler: *mut c_void,
    activation_operation: *mut *mut c_void,
) -> HResult;

static FACTORIES: LazyLock<RwLock<HashMap<Guid, ComClassFactory>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

static ACTIVATE_AUDIO_ASYNC: Mutex<Option<ActivateAudioInterfaceAsyncFn>> = Mutex::new(None);

/// # Safety
///
/// `factory` must accept every call allowed by [`create_registered_instance`] for `clsid`,
/// including concurrent calls. It cannot require initialized output storage.
pub unsafe fn register_class_factory(clsid: Guid, factory: ComClassFactory) {
    let mut map = FACTORIES.write().unwrap_or_else(|e| e.into_inner());
    map.insert(clsid, factory);
}

/// # Safety
///
/// `rclsid`, `riid` and `ppv` are each null or valid: the first two to read a [`Guid`], `ppv` to
/// write a pointer.
pub unsafe fn create_registered_instance(
    rclsid: *const Guid,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> Option<HResult> {
    if rclsid.is_null() || riid.is_null() || ppv.is_null() {
        return Some(E_POINTER);
    }
    // SAFETY: checked non-null; the caller passes a readable `Guid`.
    let clsid = unsafe { *rclsid };
    let factory = {
        let map = FACTORIES.read().unwrap_or_else(|e| e.into_inner());
        map.get(&clsid).copied()
    }?;
    // SAFETY: the caller's pointers, as a factory takes them.
    Some(unsafe { factory(rclsid, riid, ppv) })
}

/// # Safety
///
/// `handler` must accept every call allowed by [`ActivateAudioInterfaceAsync`], including
/// concurrent calls and a null operation slot.
pub unsafe fn register_activate_audio_interface_async(handler: ActivateAudioInterfaceAsyncFn) {
    let mut slot = ACTIVATE_AUDIO_ASYNC
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *slot = Some(handler);
}

/// # Safety
///
/// `rclsid`, `riid` and `ppv` are each null or valid: the first two to read a [`Guid`], `ppv` to
/// write a pointer.
pub unsafe extern "win64" fn CoCreateInstance(
    rclsid: *const Guid,
    punk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` checked non-null.
    unsafe { *ppv = std::ptr::null_mut() };
    if rclsid.is_null() || riid.is_null() {
        return E_POINTER;
    }
    if !punk_outer.is_null() {
        return CLASS_E_NOAGGREGATION;
    }
    // SAFETY: all three checked non-null; the caller vouches for them.
    unsafe { create_registered_instance(rclsid, riid, ppv) }
        .or_else(|| unsafe { crate::wic::try_create_factory_instance(rclsid, riid, ppv) })
        .unwrap_or(REGDB_E_CLASSNOTREG)
}

/// # Safety
///
/// `activation_operation` is null or valid to write a pointer. All five arguments are what the
/// registered [`ActivateAudioInterfaceAsyncFn`] takes: Windows' `ActivateAudioInterfaceAsync`
/// contract.
pub unsafe extern "win64" fn ActivateAudioInterfaceAsync(
    device_interface_path: *const u16,
    riid: *const Guid,
    activation_params: *mut c_void,
    completion_handler: *mut c_void,
    activation_operation: *mut *mut c_void,
) -> HResult {
    if !activation_operation.is_null() {
        // SAFETY: checked non-null.
        unsafe { *activation_operation = std::ptr::null_mut() };
    }
    let handler = *ACTIVATE_AUDIO_ASYNC
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match handler {
        // SAFETY: the caller's arguments, passed on unchanged.
        Some(f) => unsafe {
            f(
                device_interface_path,
                riid,
                activation_params,
                completion_handler,
                activation_operation,
            )
        },
        None => E_NOTIMPL,
    }
}

/// What stands before a `BSTR`'s text in its block: padding, then the text's length in bytes in
/// the last four.
const BSTR_HEAD: usize = 8;

/// # Safety
///
/// `text` is null or a NUL-terminated wide string.
pub unsafe extern "win64" fn SysAllocString(text: *const u16) -> *mut u16 {
    if text.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the caller's promise.
    let len = unsafe { crate::crt::wcslen(text) };
    let Some(bytes) = len
        .checked_mul(2)
        .and_then(|bytes| u32::try_from(bytes).ok())
    else {
        return std::ptr::null_mut();
    };
    // SAFETY: a block with room for the head, the text and its NUL, all written here.
    unsafe {
        let block = libc::malloc(BSTR_HEAD + bytes as usize + 2).cast::<u8>();
        if block.is_null() {
            return std::ptr::null_mut();
        }
        block.add(BSTR_HEAD - 4).cast::<u32>().write(bytes);
        let string = block.add(BSTR_HEAD).cast::<u16>();
        std::ptr::copy_nonoverlapping(text, string, len + 1);
        string
    }
}

/// # Safety
///
/// `string` is null or a `BSTR`.
pub unsafe extern "win64" fn SysStringLen(string: *const u16) -> u32 {
    if string.is_null() {
        return 0;
    }
    // SAFETY: the length in bytes stands right before a `BSTR`'s text.
    unsafe { string.cast::<u32>().sub(1).read_unaligned() / 2 }
}

/// # Safety
///
/// `string` is null or came from [`SysAllocString`] and was not freed.
pub unsafe extern "win64" fn SysFreeString(string: *mut u16) {
    if !string.is_null() {
        // SAFETY: the block `SysAllocString` took, whose head stands before the text.
        unsafe { libc::free(string.cast::<u8>().sub(BSTR_HEAD).cast()) };
    }
}

/// Nothing here sets an error object, so there is never one to give.
///
/// # Safety
///
/// `info` is null or valid to write a pointer.
pub unsafe extern "win64" fn GetErrorInfo(reserved: u32, info: *mut *mut c_void) -> HResult {
    if reserved != 0 || info.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the caller promises the rest.
    unsafe { info.write(std::ptr::null_mut()) };
    S_FALSE
}

pub fn resolve(dll: &str, name: &str) -> Option<usize> {
    let lower = dll.to_ascii_lowercase();
    if lower == "oleaut32.dll" {
        return match name {
            // The DLL's import library binds by ordinal.
            "SysAllocString" | "#2" => Some(SysAllocString as *const () as usize),
            "SysStringLen" | "#7" => Some(SysStringLen as *const () as usize),
            "SysFreeString" | "#6" => Some(SysFreeString as *const () as usize),
            "GetErrorInfo" | "#200" => Some(GetErrorInfo as *const () as usize),
            _ => None,
        };
    }
    if lower == "mmdevapi.dll" {
        return match name {
            "ActivateAudioInterfaceAsync" => Some(ActivateAudioInterfaceAsync as *const () as usize),
            _ => None,
        };
    }
    if lower == "ole32.dll"
        || lower == "combase.dll"
        || lower.starts_with("api-ms-win-core-com-")
    {
        return match name {
            "CoCreateInstance" => Some(CoCreateInstance as *const () as usize),
            _ => None,
        };
    }
    None
}
