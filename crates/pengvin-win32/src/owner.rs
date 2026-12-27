use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Slice {
    N02,
    N03,
    N04,
    N05,
    N06,
    N07,
    N08,
}

impl fmt::Display for Slice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

const FAMILIES: &[(&str, Slice)] = &[
    ("core-memory", Slice::N03),
    ("core-heap", Slice::N03),
    ("core-synch", Slice::N04),
    ("core-processthreads", Slice::N04),
    ("core-processtopology", Slice::N04),
    ("core-threadpool", Slice::N04),
    ("core-fibers", Slice::N04),
    ("core-interlocked", Slice::N04),
    ("core-profile", Slice::N04),
    ("core-realtime", Slice::N04),
    ("core-sysinfo", Slice::N04),
    ("core-datetime", Slice::N04),
    ("core-timezone", Slice::N04),
    ("core-handle", Slice::N04),
    ("core-file", Slice::N05),
    ("core-namedpipe", Slice::N05),
    ("core-console", Slice::N05),
    ("core-io", Slice::N05),
    ("core-libraryloader", Slice::N02),
    ("core-errorhandling", Slice::N02),
    ("core-rtlsupport", Slice::N02),
    ("core-windowserrorreporting", Slice::N02),
    ("rtcore-ntuser", Slice::N06),
    ("core-psm", Slice::N06),
    ("shcore", Slice::N06),
    ("crt", Slice::N08),
];

const DLLS: &[(&str, Slice)] = &[
    ("ucrtbase.dll", Slice::N08),
    ("msvcp_win.dll", Slice::N08),
    ("ws2_32.dll", Slice::N08),
    ("winhttp.dll", Slice::N08),
    ("crypt32.dll", Slice::N08),
    // Loaded by name: libHttpClient and the title look up `RegGetValueW`, the crash handler
    // `MiniDumpWriteDump`.
    ("advapi32.dll", Slice::N08),
    ("bcrypt.dll", Slice::N08),
    ("bcryptprimitives.dll", Slice::N08),
    ("dbghelp.dll", Slice::N08),
    ("xaudio2_9.dll", Slice::N07),
    ("mfplat.dll", Slice::N07),
    ("mfreadwrite.dll", Slice::N07),
    ("avrt.dll", Slice::N07),
    ("mmdevapi.dll", Slice::N07),
    ("oleaut32.dll", Slice::N07),
    // Imported by AMD's FidelityFX DLLs; claimed, `LoadLibrary("vulkan-1.dll")` also gets a handle.
    ("vulkan-1.dll", Slice::N08),
    ("windowscodecs.dll", Slice::N08),
    ("xinput1_4.dll", Slice::N08),
    ("xinput9_1_0.dll", Slice::N08),
    ("xinput1_3.dll", Slice::N08),
    ("xinputuap.dll", Slice::N08),
    // AMD's frame generation imports it; a function N06 does not answer is refused by name, not N08's.
    ("user32.dll", Slice::N06),
];

const MIXED: &[&str] = &["kernel32.dll", "kernelbase.dll", "ntdll.dll"];

enum Provider {
    Mixed,
    Fixed(Slice),
}

pub fn owner(dll: &str, function: &str) -> Slice {
    match provider(dll) {
        Some(Provider::Mixed) => by_name(function),
        Some(Provider::Fixed(slice)) => slice,
        None => Slice::N08,
    }
}

pub fn claims(dll: &str) -> bool {
    provider(dll).is_some()
}

fn provider(dll: &str) -> Option<Provider> {
    let dll = dll.to_ascii_lowercase();
    if MIXED.contains(&dll.as_str()) {
        return Some(Provider::Mixed);
    }
    if let Some(&(_, slice)) = DLLS.iter().find(|(name, _)| *name == dll) {
        return Some(Provider::Fixed(slice));
    }
    let family = dll.strip_prefix("api-ms-win-").or_else(|| dll.strip_prefix("ext-ms-win-"))?;
    FAMILIES.iter().find(|(name, _)| in_family(family, name)).map(|&(_, slice)| Provider::Fixed(slice))
}

fn in_family(family: &str, name: &str) -> bool {
    family
        .strip_prefix(name)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
}

const NAME_RULES: &[(&[&str], &[&str], Slice)] = &[
    // `FreeLibraryWhenCallbackReturns` lives in threadpool (`N04`), not loader (`N02`).
    (&["FreeLibraryWhenCallbackReturns"], &[], Slice::N04),
    (
        &[
            "LoadLibrary",
            "GetProcAddress",
            "GetModule",
            "FreeLibrary",
            "FindResource",
            "LoadResource",
            "LockResource",
            "SizeofResource",
            "FreeResource",
            "DisableThreadLibraryCalls",
            "Rtl",
            "AddVectored",
            "RemoveVectored",
            "SetUnhandledExceptionFilter",
            "UnhandledExceptionFilter",
            "RaiseException",
            "RaiseFailFastException",
            "GetLastError",
            "SetLastError",
            "Wer",
        ],
        &[],
        Slice::N02,
    ),
    (
        &[
            "Virtual",
            "Heap",
            "GetProcessHeap",
            "LocalAlloc",
            "LocalReAlloc",
            "LocalFree",
            "Global",
            "MapViewOfFile",
            "UnmapViewOfFile",
            "FlushViewOfFile",
            "OpenFileMapping",
            "CreateFileMapping",
        ],
        &["WriteWatch", "MemoryStatus"],
        Slice::N03,
    ),
    (&["GetFileTime", "SetFileTime"], &[], Slice::N05),
    (
        &[
            "QueryPerformance",
            "GetTickCount",
            "Sleep",
            "SwitchToThread",
            // Must precede N05's `"File"` substring rule (`K32GetModuleFileNameEx*`).
            "K32",
            "WakeByAddress",
            "QueueUserWorkItem",
            "GetNativeSystemInfo",
            "NtDelayExecution",
        ],
        &["Time"],
        Slice::N04,
    ),
    (
        &["FindClose", "CreateHardLink", "CreateSymbolicLink"],
        &[
            "File",
            "Directory",
            "Drive",
            "Disk",
            "Volume",
            "Path",
            "IoControl",
            "Overlapped",
            "CompletionPort",
            "QueuedCompletion",
            "Console",
            "Pipe",
            "StdHandle",
            "Profile",
            "CancelIo",
        ],
        Slice::N05,
    ),
    (
        &[
            "Wait",
            "Interlocked",
            "Tls",
            "Fls",
            "Fiber",
            "ConvertThreadToFiber",
            "CloseHandle",
            "DuplicateHandle",
            "GetCurrentProcess",
            "GetCurrentThread",
            "ExitThread",
            "ExitProcess",
            "TerminateThread",
            "ResumeThread",
            "SuspendThread",
            "QueueUserAPC",
            "CallbackMayRunLong",
            "GetStartupInfo",
            "Module32",
        ],
        &[
            "Fiber",
            "Toolhelp",
            "Thread",
            "Process",
            "Event",
            "Mutex",
            "Semaphore",
            "CriticalSection",
            "SRW",
            "ConditionVariable",
            "InitOnce",
            "SList",
            "Timer",
            "Affinity",
            "Processor",
            "Priority",
        ],
        Slice::N04,
    ),
];

fn by_name(function: &str) -> Slice {
    // Exact `Ex` form only: `GetDateFormatW` (and any other `GetDateFormat*`) live in `stubs` (`N08`).
    if function == "GetDateFormatEx" {
        return Slice::N04;
    }
    NAME_RULES
        .iter()
        .find(|(prefixes, contains, _)| {
            prefixes.iter().any(|p| function.starts_with(p))
                || contains.iter().any(|c| function.contains(c))
        })
        .map_or(Slice::N08, |&(_, _, slice)| slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_resolve_exports(src: &str) -> Vec<&str> {
        let start = src
            .find("pub fn resolve(")
            .expect("module should define pub fn resolve");
        let after = &src[start..];
        let macro_start = after
            .find("resolve_exports!")
            .expect("resolve should use resolve_exports!");
        let body = &after[macro_start..];
        let semi_after_name = body
            .find(';')
            .expect("resolve_exports! should name its match scrutinee");
        let body = &body[semi_after_name + 1..];
        let end = body
            .find("_ => return None")
            .or_else(|| body.find('}'))
            .expect("resolve_exports! should end with `_ => return None` or `}`");
        let section = &body[..end];
        let (idents, arms) = match section.find(';') {
            Some(semi) => (&section[..semi], &section[semi + 1..]),
            None => (section, ""),
        };
        let mut names = Vec::new();
        for line in idents.lines() {
            let code = line.split("//").next().unwrap_or("");
            for token in code.split(',') {
                let ident = token.trim();
                if !ident.is_empty() {
                    names.push(ident);
                }
            }
        }
        for line in arms.lines() {
            let code = line.split("//").next().unwrap_or("");
            let Some((lhs, _)) = code.split_once("=>") else {
                continue;
            };
            let mut rest = lhs;
            while let Some(open) = rest.find('"') {
                let after_open = &rest[open + 1..];
                let Some(close) = after_open.find('"') else {
                    break;
                };
                names.push(&after_open[..close]);
                rest = &after_open[close + 1..];
            }
        }
        assert!(!names.is_empty(), "expected at least one exported symbol");
        names
    }

    fn resolve_in_slice(slice: Slice, dll: &str, name: &str) -> Option<usize> {
        match slice {
            Slice::N02 => {
                crate::loader::resolve(dll, name).or_else(|| crate::resource::resolve(dll, name))
            }
            Slice::N03 => crate::winmem::resolve(dll, name),
            Slice::N04 => crate::sync::resolve(dll, name)
                .or_else(|| crate::thread::resolve(dll, name))
                .or_else(|| crate::time::resolve(dll, name)),
            Slice::N05 => crate::fs::resolve(dll, name),
            Slice::N08 => crate::stubs::resolve(dll, name),
            _ => None,
        }
    }

    #[test]
    fn mixed_dll_exports_route_to_implementing_slice() {
        let sources: &[(Slice, &str, &str)] = &[
            (Slice::N02, "loader.rs", include_str!("loader.rs")),
            (Slice::N02, "resource.rs", include_str!("resource.rs")),
            (Slice::N03, "winmem.rs", include_str!("winmem.rs")),
            (Slice::N04, "sync.rs", include_str!("sync.rs")),
            (Slice::N04, "thread.rs", include_str!("thread.rs")),
            (Slice::N04, "time.rs", include_str!("time.rs")),
            (Slice::N05, "fs.rs", include_str!("fs.rs")),
        ];

        // Intentional dual-slice shims where `api-ms-win-*` routes to one slice
        // while `kernel32`/`kernelbase`/`ntdll` route to the canonical slice.
        let dual_slice_aliases: &[(&str, Slice, Slice)] = &[
            ("GlobalMemoryStatusEx", Slice::N04, Slice::N03),
            ("FileTimeToLocalFileTime", Slice::N05, Slice::N04),
            ("LocalFileTimeToFileTime", Slice::N05, Slice::N04),
            ("CompareFileTime", Slice::N05, Slice::N04),
        ];

        for &(expected_slice, module, src) in sources {
            let exports = extract_resolve_exports(src);
            for name in exports {
                assert!(
                    resolve_in_slice(expected_slice, "kernel32.dll", name).is_some(),
                    "extracted symbol {name} did not resolve in {module} ({expected_slice})"
                );
                for dll in MIXED {
                    let routed = owner(dll, name);
                    let allowed_alias = dual_slice_aliases.iter().any(|&(sym, from, to)| {
                        sym == name && from == expected_slice && to == routed
                    });
                    assert!(
                        routed == expected_slice || allowed_alias,
                        "{dll}!{name} ({module}) routed to {routed}, expected {expected_slice}"
                    );
                    assert!(
                        resolve_in_slice(routed, dll, name).is_some(),
                        "{dll}!{name} routed to {routed}, which does not resolve it"
                    );
                }
            }
        }
    }
}
