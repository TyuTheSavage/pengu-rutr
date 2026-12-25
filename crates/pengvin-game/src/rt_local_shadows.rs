//! The lighting shaders read the RT local shadow atlas unpacked.
//!
//! Port of graphics.rt-local-shadows-unpack / -bind / -resolve of Hufflez's Linux build (host/app/src/rt_local_shadows_*).
//! With RT local shadows on (`g_CRtShadows_Enabled` != 0, `g_CShadowMask_TracePairingEnabled` == 0; the PS5 Pro preset
//! turns them on), `CShadowMask_Denoise(0)` (+0x142a430) leaves `g_CShadowMask_BankedFormat3ETargets[idx]` packed
//! (6-bit sqrt shadow, 2-bit penumbra) and `CShadowMask_BindGlobalResources` (+0x50d0960) binds it to t232, which the
//! 240 `TL_PS_*` shaders read as `byte / 255`: blocky penumbras.
//!
//! - Unpack: the epilogue of `CShadowMask_Denoise` (+0x142bf50) jumps to a stub of ours; on the last pass of the
//!   frame (bpl == `g_CRtShadows_SecondaryPassEnabled & 1`) with RT local shadows on it calls [`denoised`] with the
//!   gfx context (rsi), which records a pass of pengvin-gpu's into the context's open list: Banked[idx] ->
//!   `g_CShadowMask_TraceResolveFormat3ETarget`, `round(((b & 63) / 63)^2 * 255)`. The stub then runs the title's
//!   epilogue.
//! - Composite: with the secondary (hair / non-BVH) pass on (the Pro preset turns it on with RT local shadows) the
//!   pass instead composites both layers per tile (graphics.rt-local-shadows-resolve):
//!   the secondary tile map `g_CShadowMask_DenoiseFormat2ATarget` is overwritten with the composite tile map and the
//!   tiles that need texels are resolved from Banked[idx] and `g_CShadowMask_RtResolveTarget` into TraceResolve.
//!   Without it the lighting reads the primary tile map alone: no hair and non-BVH shadows, and the primary
//!   tile map's uniform tiles where the secondary pass has per-texel shadow (blocks).
//! - Bind: at +0x50d09ad the `cmovne r8, &Banked[idx]` that picks t232 is called into a stub that keeps
//!   r8 = &TraceResolve when RT local shadows are on **and our pass has recorded**, else does exactly the title's;
//!   when the composite recorded it also hands t231 (r15, `BankedFormat2ATargets[idx]`) the composite tile map.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

/// `CShadowMask_Denoise` from its load of the target index to its `ret` (Hufflez's pattern, every byte here):
/// `mov eax,[g_CShadowMask_TargetBufferIndex]; lea rcx,[g_CShadowMask_BankedFormat3ETargets]; ...
/// lea rax,[g_CShadowMask_TraceResolveFormat3ETarget]; ...; call transition; nop; add rsp,0x78; pop x8; ret`.
const DENOISE_END: Site = Site {
    at: 0x142_bef3,
    what: "CShadowMask_Denoise's last transition and epilogue",
    bytes: &[
        0x8b, 0x05, 0x3f, 0x63, 0x91, 0x07, 0x48, 0x8d, 0x0d, 0x90, 0x61, 0x91, 0x07, 0x48, 0x8d, 0x04, 0xc1, 0xeb,
        0x07, 0x48, 0x8d, 0x05, 0xe3, 0x60, 0x91, 0x07, 0x48, 0x8b, 0x00, 0x4c, 0x8b, 0x40, 0x08, 0x41, 0x0f, 0xb7,
        0x48, 0x12, 0xff, 0xc9, 0x66, 0x3b, 0x0d, 0x96, 0x7b, 0x51, 0x09, 0x73, 0x2c, 0x0f, 0xb7, 0x48, 0x1c, 0x4c,
        0x8d, 0x4c, 0x24, 0x30, 0x31, 0xd2, 0x66, 0x41, 0x89, 0x49, 0x04, 0x48, 0x89, 0xf1, 0x8b, 0x40, 0x18, 0x41,
        0x89, 0x01, 0xc6, 0x86, 0xa4, 0x21, 0x01, 0x00, 0x01, 0x66, 0xc7, 0x44, 0x24, 0x20, 0x03, 0x01, 0xe8, 0xb0,
        0x0e, 0x99, 0x03, 0x90, 0x48, 0x83, 0xc4, 0x78, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e,
        0x41, 0x5f, 0xc3,
    ],
};
/// The epilogue the jump replaces: `nop; add rsp,0x78; pop rbx,rbp,rdi,rsi,r12,r13,r14,r15; ret`.
const EPILOGUE_AT: usize = 0x142_bf50;
const EPILOGUE: [u8; 18] =
    [0x90, 0x48, 0x83, 0xc4, 0x78, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3];

/// `CShadowMask_BindGlobalResources` from its target index load to the t232 pick and the loads after it
/// (`cmp [g_CShadowMask_DenoiseHistoryState],0; ...; lea r8,[TraceResolve]; mov rdx,gs:[0x58]; cmovne r8,rax;
/// mov eax,[crt_tls_index]; mov r14,[r8]; mov rax,[rdx+rax*8]`).
const BIND: Site = Site {
    at: 0x50d_096d,
    what: "CShadowMask_BindGlobalResources' pick of t232",
    bytes: &[
        0x8b, 0x05, 0xc5, 0x18, 0xc7, 0x03, 0x83, 0x3d, 0x26, 0x19, 0xc7, 0x03, 0x00, 0x89, 0xcb, 0x48, 0x8d, 0x0d,
        0x2d, 0x17, 0xc7, 0x03, 0x4c, 0x8d, 0x05, 0x96, 0x17, 0xc7, 0x03, 0x48, 0x8d, 0x15, 0xff, 0x16, 0xc7, 0x03,
        0x49, 0x8b, 0x3c, 0xc0, 0x4c, 0x8b, 0x3c, 0xc1, 0x48, 0x8d, 0x04, 0xc2, 0x4c, 0x8d, 0x05, 0x4c, 0x16, 0xc7,
        0x03, 0x65, 0x48, 0x8b, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00, 0x4c, 0x0f, 0x45, 0xc0, 0x8b, 0x05, 0x75, 0x81,
        0xd3, 0x01, 0x4d, 0x8b, 0x30, 0x48, 0x8b, 0x04, 0xc2,
    ],
};
const PICK_AT: usize = 0x50d_09ad;
const PICK: [u8; 17] = [0x4c, 0x0f, 0x45, 0xc0, 0x8b, 0x05, 0x75, 0x81, 0xd3, 0x01, 0x4d, 0x8b, 0x30, 0x48, 0x8b, 0x04, 0xc2];

/// `CShadowMask_BindGlobalResources`' binds of the secondary pass's outputs: `cmp byte [..],1; jne; test byte
/// [g_CRtShadows_SecondaryPassEnabled],1; ...; mov rax,[g_CShadowMask_DenoiseFormat2ATarget]; ...;
/// mov rax,[g_CShadowMask_RtResolveTarget]` (Hufflez's located patterns for the three globals).
const BIND_SECONDARY: Site = Site {
    at: 0x50d_0b18,
    what: "CShadowMask_BindGlobalResources' binds of the secondary shadow pass",
    bytes: &[
        0x80, 0x3d, 0x0a, 0x91, 0xc8, 0x03, 0x01, 0x75, 0x09, 0xf6, 0x05, 0xb8, 0x9f, 0xca, 0x03, 0x01, 0x75, 0x69,
        0x84, 0xdb, 0x75, 0x49, 0xe8, 0x2d, 0x01, 0x00, 0x00, 0x0f, 0xb7, 0x15, 0xb8, 0x12, 0xc7, 0x03, 0x48, 0x85,
        0xd2, 0x74, 0x38, 0x89, 0xd7, 0xc1, 0xef, 0x02, 0x48, 0x39, 0x44, 0xfe, 0x40, 0x74, 0x2c, 0x48, 0x89, 0x44,
        0xfe, 0x40, 0x89, 0xd0, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x45, 0x31, 0xc0, 0x24, 0x03, 0xc4, 0xe2, 0xf9, 0xf7,
        0xc1, 0x48, 0x89, 0xf1, 0x48, 0x09, 0x46, 0x20, 0xe8, 0x43, 0xd1, 0xcc, 0xff, 0x66, 0xc7, 0x84, 0x7e, 0x00,
        0x62, 0x00, 0x00, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5e, 0x41, 0x5f,
        0xe9, 0xc7, 0x00, 0x00, 0x00, 0xe8, 0x06, 0xae, 0x50, 0x00, 0xe9, 0x38, 0xfe, 0xff, 0xff, 0x0f, 0xb7, 0x15,
        0x8c, 0x12, 0xc7, 0x03, 0x48, 0x85, 0xd2, 0x74, 0x47, 0x48, 0x8b, 0x05, 0x2a, 0x15, 0xc7, 0x03, 0x89, 0xd7,
        0xc1, 0xef, 0x02, 0x48, 0x8b, 0x40, 0x08, 0x48, 0x8b, 0x40, 0x28, 0x48, 0x39, 0x44, 0xfe, 0x40, 0x74, 0x2c,
        0x48, 0x89, 0x44, 0xfe, 0x40, 0x89, 0xd0, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x45, 0x31, 0xc0, 0x24, 0x03, 0xc4,
        0xe2, 0xf9, 0xf7, 0xc1, 0x48, 0x89, 0xf1, 0x48, 0x09, 0x46, 0x20, 0xe8, 0xd4, 0xd0, 0xcc, 0xff, 0x66, 0xc7,
        0x84, 0x7e, 0x00, 0x62, 0x00, 0x00, 0x00, 0x00, 0x0f, 0xb7, 0x15, 0x3b, 0x12, 0xc7, 0x03, 0x48, 0x85, 0xd2,
        0x0f, 0x84, 0x34, 0xff, 0xff, 0xff, 0x48, 0x8b, 0x05, 0x83, 0x14, 0xc7, 0x03,
    ],
};

/// The writers of `g_CRtShadows_Enabled` in `CRtBvhBuilder_ApplySystemSettings` (`mov [+0x8d59c29], cl` = rtLocalShadows
/// != Low) and a reader of `g_CShadowMask_TracePairingEnabled` (`movzx eax, byte [+0x6b53208]`).
const ENABLED_WRITE: Site =
    Site { at: 0x5b2_8134, what: "the write of g_CRtShadows_Enabled", bytes: &[0x88, 0x0d, 0xef, 0x1a, 0x23, 0x03] };
const PAIRING_READ: Site = Site {
    at: 0x142_b8d6,
    what: "a read of g_CShadowMask_TracePairingEnabled",
    bytes: &[0x0f, 0xb6, 0x05, 0x2b, 0x79, 0x72, 0x05],
};
/// `mov rdi,[rcx+0x127c8]; mov rbx,rdx; mov rsi,rcx; lea r14,[rcx+0x12780]; test rdi,rdi; jne; mov rcx,r14;
/// call gfxCommandContext_Begin; mov rdi,[rsi+0x127c8]`: the gfx context's open list sits at +0x127c8.
const OPEN_LIST: Site = Site {
    at: 0x003_2147,
    what: "a read of the gfx context's open list",
    bytes: &[
        0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48, 0x89, 0xd3, 0x48, 0x89, 0xce, 0x4c, 0x8d, 0xb1, 0x80, 0x27,
        0x01, 0x00, 0x48, 0x85, 0xff, 0x75, 0x0f, 0x4c, 0x89, 0xf1, 0xe8, 0xc8, 0x62, 0x15, 0x00, 0x48, 0x8b, 0xbe,
        0xc8, 0x27, 0x01, 0x00,
    ],
};

const SCENE_READY: Site = Site {
    at: 0x049_be10,
    what: "RtLocalShadows_SceneReady",
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x0d, 0x3d, 0x2c, 0x03, 0x08, 0x48, 0x85, 0xc9, 0x74, 0x14, 0x31, 0xd2,
        0xe8, 0x49, 0xc7, 0xb3, 0x04, 0x84, 0xc0, 0x74, 0x09, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0x8c, 0xfb, 0xa0, 0x04,
        0x31, 0xc0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
    ],
};

const RT_SHADOWS_ENABLED: usize = 0x8d5_9c29;
const TRACE_PAIRING: usize = 0x6b5_3208;
const TARGET_INDEX: usize = 0x8d4_2238;
const BANKED: usize = 0x8d4_2090;
const TRACE_RESOLVE: usize = 0x8d4_1ff0;
const CRT_TLS_INDEX: usize = 0x6e0_8b2c;
const CONTEXT_LIST: usize = 0x127c8;
const SECONDARY_PASS: usize = 0x8d7_aae0;
const BANKED_FORMAT2A: usize = 0x8d4_20b0;
const DENOISE_FORMAT2A: usize = 0x8d4_20d0;
const RT_RESOLVE: usize = 0x8d4_2080;

use pengvin_core::gpu::shadows::{Ask, Recorded, Secondary};

pub type Record = fn(&Ask) -> Recorded;

static RECORD: OnceLock<(Record, bool)> = OnceLock::new();
static BASE: AtomicUsize = AtomicUsize::new(0);
/// 1 while the last pass recorded: only then does the bind stub hand out the unpacked target.
static UNPACKED: AtomicU8 = AtomicU8::new(0);
/// 1 while the last pass recorded the composite: only then does the bind stub hand t231 the composite tile map.
static COMPOSITED: AtomicU8 = AtomicU8::new(0);
static SEEN_COMPOSITE: OnceLock<()> = OnceLock::new();
static SEEN: OnceLock<()> = OnceLock::new();

/// A `grcRenderTarget*` to its `ID3D12Resource*` (target +8: texture, texture +0x20: resource).
///
/// # Safety
/// `target` is null or one of the title's render targets.
unsafe fn resource(target: usize) -> usize {
    if target == 0 {
        return 0;
    }
    // SAFETY: the caller's promise; the title's objects.
    unsafe {
        let texture = *((target + 8) as *const usize);
        if texture == 0 { 0 } else { *((texture + 0x20) as *const usize) }
    }
}

/// Called by the epilogue stub after the frame's last denoise pass (the secondary one when it is on), RT local
/// shadows on; `context` is the gfx context.
extern "win64" fn denoised(context: usize) {
    let base = BASE.load(Ordering::Acquire);
    let Some(&(record, product)) = RECORD.get() else { return };
    // SAFETY: the title's globals and its gfx context, as Hufflez's build reads them.
    let recorded = unsafe {
        let list = *((context + CONTEXT_LIST) as *const usize);
        let index = *((base + TARGET_INDEX) as *const u32) as usize;
        let layer = *((base + SECONDARY_PASS) as *const u8);
        let ready = || {
            let scene_ready = std::mem::transmute::<usize, extern "win64" fn() -> u8>(base + SCENE_READY.at);
            layer == 1 && scene_ready() != 0
        };
        if list == 0 || index >= 2 || (product && !ready()) {
            Recorded::Nothing
        } else {
            let packed = resource(*((base + BANKED + index * 8) as *const usize));
            let target = resource(*((base + TRACE_RESOLVE) as *const usize));
            let secondary = (layer & 1 != 0)
                .then(|| Secondary {
                    product,
                    primary_map: resource(*((base + BANKED_FORMAT2A + index * 8) as *const usize)),
                    secondary_map: resource(*((base + DENOISE_FORMAT2A) as *const usize)),
                    secondary_atlas: resource(*((base + RT_RESOLVE) as *const usize)),
                })
                .filter(|s| s.primary_map != 0 && s.secondary_map != 0 && s.secondary_atlas != 0);
            if packed == 0 || target == 0 { Recorded::Nothing } else { record(&Ask { list, packed, target, secondary }) }
        }
    };
    UNPACKED.store(u8::from(recorded != Recorded::Nothing), Ordering::Release);
    COMPOSITED.store(u8::from(recorded == Recorded::Composited), Ordering::Release);
    let first = match recorded {
        Recorded::Nothing => None,
        Recorded::Unpacked => SEEN.set(()).is_ok().then_some("first atlas unpacked; t232 now reads the unpacked target"),
        Recorded::Composited => SEEN_COMPOSITE
            .set(())
            .is_ok()
            .then_some("first secondary pass composited; t231 / t232 now read the composite"),
    };
    if let Some(what) = first {
        let text = format!("RT local shadow unpack: {what}");
        tracing::info!("{text}");
        println!("{text}");
    }
}

/// A little assembler: bytes, and forward `rel8` jumps patched at their label.
#[derive(Default)]
struct Code {
    bytes: Vec<u8>,
    jumps: Vec<(usize, &'static str)>,
    labels: Vec<(usize, &'static str)>,
}

impl Code {
    fn put(&mut self, bytes: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(bytes);
        self
    }
    fn mov_rax(&mut self, value: u64) -> &mut Self {
        self.put(&[0x48, 0xb8]).put(&value.to_le_bytes())
    }
    /// `cmp byte [rax], 0`.
    fn cmp_rax_byte_zero(&mut self) -> &mut Self {
        self.put(&[0x80, 0x38, 0x00])
    }
    fn jump(&mut self, opcode: u8, to: &'static str) -> &mut Self {
        self.put(&[opcode, 0]);
        self.jumps.push((self.bytes.len() - 1, to));
        self
    }
    fn label(&mut self, name: &'static str) -> &mut Self {
        self.labels.push((self.bytes.len(), name));
        self
    }
    fn finish(mut self) -> Vec<u8> {
        for &(at, to) in &self.jumps {
            let (target, _) = *self.labels.iter().find(|(_, n)| *n == to).expect("a defined label");
            self.bytes[at] = i8::try_from(target as isize - (at as isize + 1)).expect("a short jump") as u8;
        }
        self.bytes
    }
}

const JE: u8 = 0x74;
const JNE: u8 = 0x75;

/// Entered by `call` from the t232 pick with the title's ZF (DenoiseHistoryState != 0) live; returns behind it.
/// r15 holds `BankedFormat2ATargets[idx]` for t231; with the composite recorded it becomes `*denoise_format2a`.
pub(crate) fn bind_stub(
    enabled: u64,
    pairing: u64,
    unpacked: u64,
    composited: u64,
    denoise_format2a: u64,
    tls_index: u64,
) -> Vec<u8> {
    let mut c = Code::default();
    c.put(&[0x4d, 0x89, 0xc6]) // mov r14, r8          (&TraceResolve)
        .put(&[0x4c, 0x0f, 0x45, 0xc0]) // cmovne r8, rax (the title's pick)
        .mov_rax(enabled)
        .cmp_rax_byte_zero()
        .jump(JE, "load")
        .mov_rax(pairing)
        .cmp_rax_byte_zero()
        .jump(JNE, "load")
        .mov_rax(unpacked)
        .cmp_rax_byte_zero()
        .jump(JE, "load")
        .put(&[0x4d, 0x89, 0xf0]) // mov r8, r14
        .mov_rax(composited)
        .cmp_rax_byte_zero()
        .jump(JE, "load")
        .mov_rax(denoise_format2a)
        .put(&[0x48, 0x8b, 0x00]) // mov rax, [rax]
        .put(&[0x48, 0x85, 0xc0]) // test rax, rax
        .jump(JE, "load")
        .put(&[0x49, 0x89, 0xc7]) // mov r15, rax
        .label("load")
        .mov_rax(tls_index)
        .put(&[0x8b, 0x00]) // mov eax, [rax]
        .put(&[0x4d, 0x8b, 0x30]) // mov r14, [r8]
        .put(&[0x48, 0x8b, 0x04, 0xc2]) // mov rax, [rdx + rax*8]
        .put(&[0xc3]);
    c.finish()
}

/// Entered by `jmp` at the denoise epilogue (rsp 16-aligned, bpl = pass, rsi = gfx context); ends in the epilogue.
/// Calls `hook` after the frame's last pass: bpl == `*secondary & 1`.
pub(crate) fn epilogue_stub(secondary: u64, enabled: u64, pairing: u64, hook: u64) -> Vec<u8> {
    let mut c = Code::default();
    c.put(&[0x50]) // push rax
        .mov_rax(secondary)
        .put(&[0x0f, 0xb6, 0x00]) // movzx eax, byte [rax]
        .put(&[0x83, 0xe0, 0x01]) // and eax, 1
        .put(&[0x40, 0x38, 0xe8]) // cmp al, bpl
        .jump(JNE, "restore")
        .mov_rax(enabled)
        .cmp_rax_byte_zero()
        .jump(JE, "restore")
        .mov_rax(pairing)
        .cmp_rax_byte_zero()
        .jump(JNE, "restore")
        .put(&[0x48, 0x89, 0xf1]) // mov rcx, rsi
        .put(&[0x48, 0x83, 0xec, 0x28]) // sub rsp, 0x28
        .mov_rax(hook)
        .put(&[0xff, 0xd0]) // call rax
        .put(&[0x48, 0x83, 0xc4, 0x28]) // add rsp, 0x28
        .label("restore")
        .put(&[0x58]) // pop rax
        .put(&EPILOGUE[1..]);
    c.finish()
}

/// Installs both hooks; nothing when any site differs.
///
/// # Safety
/// `base..base + size` is the title's mapped image and no thread runs its code yet.
pub unsafe fn apply(base: usize, size: usize, record: Record, product: bool) {
    let say = |text: String| {
        tracing::warn!("{text}");
        println!("{text}");
    };
    for site in [&DENOISE_END, &BIND, &BIND_SECONDARY, &ENABLED_WRITE, &PAIRING_READ, &OPEN_LIST, &SCENE_READY] {
        // SAFETY: the caller's promise.
        let found = unsafe { matches(base, size, site) };
        if found != Patched::Done {
            return say(format!("RT local shadow unpack: NOT installed, {} at +{:#x}: {found:?}", site.what, site.at));
        }
    }
    if RECORD.set((record, product)).is_err() {
        return;
    }
    BASE.store(base, Ordering::Release);
    let enabled = (base + RT_SHADOWS_ENABLED) as u64;
    let pairing = (base + TRACE_PAIRING) as u64;
    let epilogue = epilogue_stub((base + SECONDARY_PASS) as u64, enabled, pairing, denoised as *const () as u64);
    // SAFETY: the bytes checked above; nothing runs yet.
    if let Err(e) = unsafe { pengvin_loader::detour::jump_stub(base + EPILOGUE_AT, &EPILOGUE, &epilogue) } {
        return say(format!("RT local shadow unpack: NOT installed (epilogue): {e}"));
    }
    let bind = bind_stub(
        enabled,
        pairing,
        UNPACKED.as_ptr() as u64,
        COMPOSITED.as_ptr() as u64,
        (base + DENOISE_FORMAT2A) as u64,
        (base + CRT_TLS_INDEX) as u64,
    );
    // SAFETY: as above.
    match unsafe { pengvin_loader::detour::call_stub(base + PICK_AT, &PICK, &bind) } {
        Ok(()) => {
            let text = format!("RT local shadow unpack: hooks at +{EPILOGUE_AT:#x} (unpack) and +{PICK_AT:#x} (t232)");
            tracing::info!("{text}");
            println!("{text}");
        }
        // The epilogue hook alone only fills a target nothing reads.
        Err(e) => say(format!("RT local shadow unpack: t232 hook NOT installed: {e}")),
    }
}
