//! The resources of a mapped image: `FindResource` walks its resource directory (type, name,
//! language), and the handle it gives is the address of the resource's data entry, as on Windows.
#![allow(non_snake_case)]

use std::ffi::{c_char, c_void};

use crate::fs::Text;
use crate::loader::HMODULE;
use crate::version::{u16_at, u32_at};
use crate::winerror::{
    ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND, ERROR_RESOURCE_DATA_NOT_FOUND,
    ERROR_RESOURCE_LANG_NOT_FOUND, ERROR_RESOURCE_NAME_NOT_FOUND, ERROR_RESOURCE_TYPE_NOT_FOUND,
};
use crate::{fail, guard};

const HEADERS: usize = 0x1000;
const SUBDIRECTORY: u32 = 0x8000_0000;
const NAMED: u32 = 0x8000_0000;
const ENGLISH_US: u32 = 0x0409;
const ENGLISH: u32 = 0x0009;
const RESOURCE_ENTRY_INDEX: usize = 2;
const DATA_DIRECTORY_OFFSET: usize = 112;
const DATA_ENTRY_SIZE: usize = 16;

/// A type or name: `MAKEINTRESOURCE`'s number, or text, which matches in any case.
#[derive(Debug, PartialEq, Eq)]
enum Id {
    Number(u32),
    Text(String),
}

impl Id {
    fn of(text: &str) -> Self {
        text.strip_prefix('#')
            .filter(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|digits| digits.parse::<u16>().ok())
            .map_or_else(|| Id::Text(text.to_uppercase()), |n| Id::Number(n.into()))
    }

    /// # Safety
    /// `id` is null, a number below 0x10000, or a NUL-terminated string.
    unsafe fn read<T: Text>(id: *const T) -> Option<Self> {
        if id.is_null() {
            return None;
        }
        if id as usize >> 16 == 0 {
            return Some(Id::Number(id as usize as u32));
        }
        // SAFETY: the caller's contract.
        unsafe { crate::fs::read_text(id) }.map(|text| Self::of(&text))
    }
}

/// Where the resource directory is in the image whose headers these are: its RVA and size.
fn directory(headers: &[u8]) -> Option<(usize, usize)> {
    let pe = u32_at(headers, 0x3c)? as usize;
    if headers.get(pe..pe.checked_add(4)?)? != b"PE\0\0" {
        return None;
    }
    let optional_size = usize::from(u16_at(headers, pe.checked_add(20)?)?);
    let optional = pe.checked_add(24)?;
    if u16_at(headers, optional)? != 0x20b {
        return None;
    }
    let needed = DATA_DIRECTORY_OFFSET + (RESOURCE_ENTRY_INDEX + 1) * 8;
    let count = u32_at(headers, optional.checked_add(108)?)? as usize;
    if optional_size < needed || count <= RESOURCE_ENTRY_INDEX {
        return None;
    }
    let entry = optional.checked_add(DATA_DIRECTORY_OFFSET + RESOURCE_ENTRY_INDEX * 8)?;
    let (rva, size) = (
        u32_at(headers, entry)? as usize,
        u32_at(headers, entry + 4)? as usize,
    );
    (rva != 0 && size >= DATA_ENTRY_SIZE).then_some((rva, size))
}

/// The entries of the directory at `at`: each one's name and what it leads to.
fn entries(section: &[u8], at: usize) -> impl Iterator<Item = (u32, u32)> {
    let total = u16_at(section, at + 12)
        .zip(u16_at(section, at + 14))
        .map_or(0, |(named, id)| usize::from(named) + usize::from(id));
    (0..total).map_while(move |i| {
        let entry = at + 16 + i * 8;
        Some((u32_at(section, entry)?, u32_at(section, entry + 4)?))
    })
}

fn named(section: &[u8], name: u32, id: &Id) -> bool {
    match id {
        Id::Number(n) => name == *n,
        Id::Text(text) if name & NAMED != 0 => {
            let at = (name & !NAMED) as usize;
            let Some(len) = u16_at(section, at).map(usize::from) else {
                return false;
            };
            let Some(bytes) = section.get(at + 2..at + 2 + len * 2) else {
                return false;
            };
            let units = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c));
            let decoded: String = char::decode_utf16(units)
                .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect();
            decoded.to_uppercase() == *text
        }
        Id::Text(_) => false,
    }
}

/// The offset in `section` of the data entry of `kind` and `name`. With no `language` (0) it is
/// the neutral one, else US English, else primary English, else the first.
fn find(section: &[u8], kind: &Id, name: &Id, language: u16) -> Result<usize, u32> {
    let below = |at: usize, id: &Id| {
        entries(section, at)
            .find(|&(own, to)| named(section, own, id) && to & SUBDIRECTORY != 0)
            .map(|(_, to)| (to & !SUBDIRECTORY) as usize)
    };
    let names = below(0, kind).ok_or(ERROR_RESOURCE_TYPE_NOT_FOUND)?;
    let languages = below(names, name).ok_or(ERROR_RESOURCE_NAME_NOT_FOUND)?;
    let data = || entries(section, languages).filter(|(_, to)| to & SUBDIRECTORY == 0);
    let of = |wanted: u32| data().find(|&(own, _)| own == wanted);
    let found = match language {
        0 => of(0)
            .or_else(|| of(ENGLISH_US))
            .or_else(|| of(ENGLISH))
            .or_else(|| data().next()),
        language => of(language.into()),
    };
    let entry = found
        .map(|(_, to)| to as usize)
        .ok_or(ERROR_RESOURCE_LANG_NOT_FOUND)?;
    if entry
        .checked_add(DATA_ENTRY_SIZE)
        .is_none_or(|end| end > section.len())
    {
        return Err(ERROR_RESOURCE_DATA_NOT_FOUND);
    }
    Ok(entry)
}

/// The base and size of the mapped image `module`, the title's for null.
fn image(module: HMODULE) -> Result<(usize, usize), u32> {
    let base = if module.is_null() {
        crate::loader::main()
    } else {
        Some(module as usize)
    };
    let image = base
        .and_then(crate::loader::image)
        .ok_or(ERROR_MOD_NOT_FOUND)?;
    Ok((image.base, image.size as usize))
}

/// Where the resource directory lies in the image at `base`: its RVA and size.
///
/// # Safety
/// `size` bytes of an image are mapped at `base`, with its headers readable.
unsafe fn resource_section((base, size): (usize, usize)) -> Option<(usize, usize)> {
    // SAFETY: the caller's contract; headers are not written after the load.
    let headers = unsafe { std::slice::from_raw_parts(base as *const u8, size.min(HEADERS)) };
    directory(headers).filter(|&(at, len)| at.checked_add(len).is_some_and(|end| end <= size))
}

/// The address of a data entry in the image at `base`.
///
/// # Safety
/// `size` bytes of an image are mapped at `base`, with its headers and resource section readable.
unsafe fn find_in(
    (base, size): (usize, usize),
    kind: &Id,
    name: &Id,
    language: u16,
) -> Result<usize, u32> {
    // SAFETY: the caller's contract.
    let (at, len) =
        unsafe { resource_section((base, size)) }.ok_or(ERROR_RESOURCE_DATA_NOT_FOUND)?;
    // SAFETY: `at..at + len` lies within the mapped image's read-only resource section.
    let section = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
    find(section, kind, name, language).map(|entry| base + at + entry)
}

/// The address and size a data entry of the image at `base` names.
///
/// # Safety
/// `size` bytes of an image are mapped at `base`, with its headers and resource section readable.
unsafe fn data((base, size): (usize, usize), entry: usize) -> Option<(usize, u32)> {
    // SAFETY: the caller's contract.
    let (at, len) = unsafe { resource_section((base, size)) }?;
    let offset = entry.checked_sub(base + at)?;
    if offset
        .checked_add(DATA_ENTRY_SIZE)
        .is_none_or(|end| end > len)
    {
        return None;
    }
    // SAFETY: `at..at + len` lies within the mapped image's read-only resource section.
    let section = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
    let rva = u32_at(section, offset)? as usize;
    let data_size = u32_at(section, offset + 4)?;
    (rva.checked_add(data_size as usize)? <= size).then_some((base + rva, data_size))
}

/// # Safety
/// As [`Id::read`] for `kind` and `name`.
unsafe fn find_resource<T: Text>(
    module: HMODULE,
    kind: *const T,
    name: *const T,
    language: u16,
) -> *mut c_void {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        let (kind, name) = unsafe { (Id::read(kind), Id::read(name)) };
        let (kind, name) = kind.zip(name).ok_or(ERROR_INVALID_PARAMETER)?;
        // SAFETY: a mapped image the loader lists.
        unsafe { find_in(image(module)?, &kind, &name, language) }.map(|entry| entry as *mut c_void)
    })
}

/// # Safety
/// `name` and `kind` are null, numbers below 0x10000, or NUL-terminated strings.
pub unsafe extern "win64" fn FindResourceW(
    module: HMODULE,
    name: *const u16,
    kind: *const u16,
) -> *mut c_void {
    // SAFETY: the caller's contract.
    unsafe { find_resource(module, kind, name, 0) }
}

/// # Safety
/// As [`FindResourceW`].
pub unsafe extern "win64" fn FindResourceA(
    module: HMODULE,
    name: *const c_char,
    kind: *const c_char,
) -> *mut c_void {
    // SAFETY: the caller's contract.
    unsafe { find_resource(module, kind, name, 0) }
}

/// # Safety
/// As [`FindResourceW`].
pub unsafe extern "win64" fn FindResourceExW(
    module: HMODULE,
    kind: *const u16,
    name: *const u16,
    language: u16,
) -> *mut c_void {
    // SAFETY: the caller's contract.
    unsafe { find_resource(module, kind, name, language) }
}

/// # Safety
/// As [`FindResourceW`].
pub unsafe extern "win64" fn FindResourceExA(
    module: HMODULE,
    kind: *const c_char,
    name: *const c_char,
    language: u16,
) -> *mut c_void {
    // SAFETY: the caller's contract.
    unsafe { find_resource(module, kind, name, language) }
}

/// # Safety
/// `resource` is null or came from a `FindResource` on `module`.
unsafe fn found(module: HMODULE, resource: *mut c_void) -> Option<(usize, u32)> {
    let Some(entry) = (!resource.is_null()).then_some(resource as usize) else {
        return fail(ERROR_RESOURCE_DATA_NOT_FOUND, None);
    };
    match image(module) {
        // SAFETY: the caller's contract.
        Ok(image) => {
            unsafe { data(image, entry) }.or_else(|| fail(ERROR_RESOURCE_DATA_NOT_FOUND, None))
        }
        Err(code) => fail(code, None),
    }
}

/// # Safety
/// `resource` is null or came from a `FindResource` on `module`.
pub unsafe extern "win64" fn LoadResource(module: HMODULE, resource: *mut c_void) -> *mut c_void {
    // SAFETY: the caller's contract.
    unsafe { found(module, resource) }.map_or(std::ptr::null_mut(), |(at, _)| at as *mut c_void)
}

/// # Safety
/// As [`LoadResource`].
pub unsafe extern "win64" fn SizeofResource(module: HMODULE, resource: *mut c_void) -> u32 {
    // SAFETY: the caller's contract.
    unsafe { found(module, resource) }.map_or(0, |(_, size)| size)
}

/// `LoadResource` already gives the address.
pub extern "win64" fn LockResource(data: *mut c_void) -> *mut c_void {
    data
}

/// The data stays mapped with its image; 0 is success.
pub extern "win64" fn FreeResource(_data: *mut c_void) -> i32 {
    0
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        FindResourceW, FindResourceA, FindResourceExW, FindResourceExA, LoadResource,
        SizeofResource, LockResource, FreeResource,
    }
}
