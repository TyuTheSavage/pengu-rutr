# Native Linux Mods for PengVIn

PengVIn loads native Linux x86-64 shared libraries (`.so`) built against ABI v1 (`pengvin-mod` in Rust or `crates/pengvin-mod/include/pengvin_mod.h` in C/C++). Mod selection lives in the **PengVIn Launcher → Mods** tab, while live typed settings and cross-mod hotkey rebinds live in the title's **Pause → Settings → PengVIn → Mods** tab.

> **Security note:** Native mods execute arbitrary code in-process with your user privileges. Only install mods from sources you trust.

---

## Using Mods

### 1. Configure the Mods Folder

Set the folder path in any of three ways:

- **Launcher:** **Mods** tab (choose the mods folder and enable or disable discovered mods)
- **Config file** (`~/.config/PengVIn/config.toml`):

  ```toml
  [title]
  mods = "/path/to/mods"
  ```

- **CLI (single run):** `--set title.mods=/path/to/mods`

When `title.mods` is unset, or nothing in it is enabled, the mod subsystem stays inactive with zero frame overhead.

Some mods come with PengVIn's source. The **Mods** tab offers them, and switching one on builds it into your mods folder. Updates keep it current.

### 2. Folder Layout

Each mod is either a package folder containing `mod.toml` + its `.so`, or a loose `.so` placed directly in `<title.mods>`:

```text
<title.mods>/
├── example-mod/
│   ├── mod.toml
│   ├── libexample_mod.so
│   ├── icon.svg                   # optional: its tile on the Mods page (or icon.png)
│   ├── README.md                  # optional: shown on the Mods page
│   └── images/                    # optional: PNG or JPEG pictures shown beside the README
├── quick-test.so                  # optional loose .so (mod id = "quick-test")
└── .pengvin/                      # created and managed automatically by PengVIn
    ├── state.toml                 # enabled/disabled overrides per mod
    ├── hotkeys.toml               # per-action hotkey rebinds
    ├── config/
    │   └── <mod-id>.toml          # persisted typed settings per mod
    ├── data/
    │   └── <mod-id>/              # persistent mod-owned data directory
    └── logs/
        └── <mod-id>.log           # asynchronous per-mod log output
```

A package's `README.md` is shown under its settings on the Mods page, with the pictures in its `images/` folder (up to six, in file-name order) beside it. A loose `.so` keeps both in its data folder, `.pengvin/data/<mod-id>/`, or its README beside itself as `<mod-id>.md`, which shows no pictures. See [Icon, README and pictures](#icon-readme-and-pictures).

Dot-prefixed entries (such as `.pengvin/`) are skipped during discovery. Symlinked package directories and libraries resolving outside their package folder are rejected. A failing manifest, missing dependency, failed `dlopen`, or refused init is isolated to that mod (and its dependents) and shown in the Launcher's **Mods** tab (and logs) without stopping other mods.

### 3. Managing Mods, Settings, and Hotkeys

- **Enable / disable mods (PengVIn Launcher → Mods):** Pick the mods folder, inspect every discovered mod (name, version, author, description, dependencies, and status), and toggle mods on or off. Newly discovered mods start disabled by default; toggles save to `.pengvin/state.toml` and take effect on the next launch.
- **Live settings and hotkeys (Pause → Settings → PengVIn → Mods):** When `title.mods` is configured and mods are discovered, PengVIn adds a native **Mods** tab inside the title's **Settings → PengVIn** menu, grouping each mod's hotkeys and typed settings (`bool`, `int`, `float`, `choice`, `button`) under its own section:
  - **Hotkeys:** Shows each registered action with its current keyboard and gamepad bindings. Any binding shared by two or more actions is flagged with `[Conflict]`; all conflicting actions still fire until rebound. Select a hotkey row to capture a new key combo or gamepad chord (`Esc` cancels, `Backspace` clears), persisted to `.pengvin/hotkeys.toml`.
  - **Settings:** Edit typed settings live, persisted immediately to `.pengvin/config/<mod-id>.toml`. Use the native restore-default actions to reset the focused setting/hotkey or the whole **Mods** tab.

---

## Writing a Native Mod (ABI v1)

Three working native mods live alongside this guide:

- [`mods/example-mod/`](example-mod/) — Minimal Rust mod with `declare_mod!`, typed settings (`bool`, `float`, `choice`, `button`), a hotkey action (`Ctrl+F7`), toasts, an overlay badge, and `tick`.
- [`mods/cheat-menu/`](cheat-menu/) — F11 Cheats ModMenu (`D-pad Down + Y` on gamepad) with world time/weather, teleports, vehicle spawner, wallet, god mode, noclip, Stats HUD switching, session holds, and cached overlay card rendering.
- [`mods/villain-wear/`](villain-wear/) — Wardrobe Studio, appearance editor, animation wheel, and protagonist swap with PengVIn Hotkey Editor integration (`Pause → Settings → PengVIn → Mods`).

### Package Manifest (`mod.toml`)

```toml
name = "Example Mod"             # optional; defaults to folder name (mod-id)
version = "0.1.0"                # optional
author = "Author"                # optional
description = "One-line summary."# optional
library = "libexample_mod.so"    # required: plain filename ending in .so in this folder
requires = ["other-mod"]         # optional: dependency mod-ids loaded first
enabled = false                  # optional; default false (overridden by .pengvin/state.toml)
abi = "1.4"                      # optional: the mod interface it needs (ABI_MINOR in pengvin-mod)
```

Unknown fields are rejected, except that a mod whose `abi` is newer than PengVIn's mod interface fails as needing a newer PengVIn. `library` must be a plain filename inside the package folder with no path separators.

For the mods PengVIn builds itself, `version` is what tells players about an update: the **Mods** tab offers to build one again when its source declares a later version than the build in the folder carries. Raise it when a change should reach them. Versions compare part by part as numbers (`1.10.0` is after `1.9.0`), and a release is after its pre-releases (`0.13.1` is after `0.13.1-alpha`).

### Icon, README and pictures

What the Launcher's **Mods** tab shows of a package, all optional, beside its `mod.toml`:

- **`icon.svg` or `icon.png`:** the mod's tile, square (40×40, corners rounded for you; transparent parts show the tile behind). When both are there, `icon.svg` wins. Files over 1 MiB, PNGs over 2048 pixels on a side, symlinks and files that don't decode are ignored. A mod without an icon gets its initial on a colour picked from its name. The mods that come with PengVIn keep theirs in their source folders (`mods/<id>/icon.svg`), and [`example-mod`](example-mod/) carries one.
- **`README.md`:** what the mod is and how to use it, shown in place of its `description`. Headings, lists, tables, quotes, code, links and emphasis are drawn, and so is the HTML READMEs often use: centred headings, paragraphs and logos, picture sizes, line breaks and keys. A first heading that repeats the mod's name is left out. Up to 128 KiB and 500 blocks are read.
  - Pictures in it are PNG or JPEG files inside the README's own folder (up to 16, 8 MiB each); nothing is fetched, so a picture on the web shows as a link to it.
  - Links open in the browser on a click, `http` and `https` only.
- **`images/`:** up to six PNG or JPEG pictures of the mod, in file-name order, beside the README on a wide window or above it on a narrow one. A click shows one larger.

A mod in the Mod Browser's catalog (`catalog.json` on the `mods` branch) can show its icon before it is installed: the catalog entry's `icon` holds the text of its `icon.svg` (up to 64 KiB). PNG icons show once the mod is installed.

A catalog can list a mod that lives in its own repository without copying its code. Its entry goes in the top-level `linked` list, not `mods` (launchers from before this refuse a catalog whose `mods` holds one, and skip `linked`), and instead of `path`, its `source` is a link to the mod's folder, pinned to a full commit, in any form the Sources panel takes (for example `https://github.com/<owner>/<repo>/tree/<40-digit commit>/<folder>`). The folder needs the same `mod.toml` and `Cargo.toml` as one added in the Sources panel. The launcher fetches that commit and builds it with the `release` profile; set `cxx` when it needs a C++ compiler. Pinning a newer commit offers the update. A link to a branch, or one beside `path` or `workspace`, is refused.

### Rust Quickstart (`pengvin-mod`)

Create a standalone `cdylib` crate (`[workspace]` table keeps it independent of PengVIn's root workspace):

```toml
[package]
name = "my-mod"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib"]

[dependencies]
pengvin-mod = { path = "/path/to/PengVIn/crates/pengvin-mod" }

[workspace]
```

Implement `NativeMod` and export `pengvin_mod_entry` with `declare_mod!`:

```rust
use pengvin_mod::overlay::Overlay;
use pengvin_mod::{Host, LogLevel, NativeMod, declare_mod};

struct MyMod {
    host: Host,
}

impl NativeMod for MyMod {
    const HAS_OVERLAY: bool = false; // set true only when drawing in `overlay()`

    fn init(host: Host) -> Result<Self, String> {
        host.log(LogLevel::Info, "my-mod loaded");
        Ok(Self { host })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        // `self` now has a stable heap address until `shutdown` finishes.
        let _user = std::ptr::from_ref(self) as usize;
        let _ = host;
        Ok(())
    }

    fn tick(&self, _frame: u32, _dt: f64, _player_ready: bool) {}

    fn overlay(&self, _surface: &Overlay) {}

    fn shutdown(&self) {
        self.host.log(LogLevel::Info, "my-mod stopped");
    }
}

declare_mod!(MyMod);
```

Build with:

```sh
cargo build --release --manifest-path /path/to/my-mod/Cargo.toml
```

### C / C++ Quickstart (`pengvin_mod.h`)

Include `crates/pengvin-mod/include/pengvin_mod.h` and export `pengvin_mod_entry`:

```c
#include "pengvin_mod.h"

static const pengvin_host_api_t *g_host = NULL;

static void on_tick(uintptr_t user, uint32_t frame, double dt, bool player_ready) {
    (void)user;
    (void)frame;
    (void)dt;
    (void)player_ready;
}

static void on_shutdown(uintptr_t user) {
    (void)user;
    if (g_host) {
        g_host->log(g_host->ctx, PENGVIN_LOG_INFO, PENGVIN_UTF8_LIT("c-mod stopped"));
    }
}

bool pengvin_mod_entry(const pengvin_host_api_t *host, pengvin_mod_callbacks_t *callbacks) {
    if (!host || !callbacks ||
        host->abi_version != PENGVIN_MOD_ABI_VERSION ||
        host->size < sizeof(pengvin_host_api_t) ||
        callbacks->size < sizeof(pengvin_mod_callbacks_t)) {
        return false;
    }

    g_host = host;
    host->log(host->ctx, PENGVIN_LOG_INFO, PENGVIN_UTF8_LIT("c-mod loaded"));
    callbacks->tick = on_tick;
    callbacks->shutdown = on_shutdown;
    return true;
}
```

Compile as a Linux shared library:

```sh
cc -shared -fPIC -O2 -Icrates/pengvin-mod/include my_mod.c -o libmy_mod.so
```

### Host Services Summary

`Host` / `pengvin_host_api_t` exposes:

- **Core:** `title_base`, `title_image_size`, `title_timestamp`, `mod_id`, `data_dir`, `log`, `toast`.
- **Actions (`host.actions()`):** Named hotkey actions (keyboard + gamepad chords, optional input consumption) surfaced in **Settings → PengVIn → Mods**. Registration is valid during `pengvin_mod_entry` only.
- **Config (`host.config()`):** Typed settings (`bool`, `int`, `float`, `choice`, `button`) persisted automatically and editable live in **Settings → PengVIn → Mods**. Registration is valid during `pengvin_mod_entry` only.
- **Natives (`host.natives()`):** `resolve`, `exists`, `invoke` (up to 32 args / 16 result cells), and `on_script_thread`.
- **Memory (`host.memory()`):** Guarded `read`, `write`, `is_readable`, `find_pattern`, `call_win64`, `title_tls_block`, `win32_tid`.
- **Hooks (`host.hooks()`):** Pre-boot `stage_patch`, `stage_entry`, `stage_call` (init only) and runtime `install_detour`, `remove_detour`, `trampoline_for`, `alloc_near_stub`. Hook callbacks use standard Linux System V ABI (`void fn(uintptr_t user, pengvin_regs_t *regs)`). Conflicting patches or detours across mods are rejected and logged with a structured collision record; multiple entry/call hooks at the same site chain in load order. Other mods and the host also call hooked natives, under a guard that can abandon the call: a Rust mod that does its work inside one uses `gate::Gate` and `native_hook!`.
- **Input (`host.input()`):** Exclusive mod `focus`, 1-frame auto-lapsing `block_title`, key/pad/pointer polling, cursor visibility, and window focus queries.
- **Audio (`host.audio()`):** 8-slot clip channels, streaming PCM, 3D spatial voices, and APU PCM taps.
- **Events (`host.events()`):** Cross-mod pub/sub bus (`EVENT_DEFERRED`, `EVENT_EXCLUDE_SELF`).
- **World (`host.world()`):** File read watchers (`watch_files`), DirectStorage VFS overrides (`register_vfs_override`), and pre-upscale Vulkan render hooks (`register_pre_upscale`).
- **Phone (`host.phone()`, ABI v1.7):** Apps on the in-game phone's home screen, added, changed, locked, marked and removed at any time once `add` or `prepare` was called during `pengvin_mod_entry`. An app paints the phone's 512x1024 screen, or 1024x512 with the phone on its side, which the player can turn if the app allows it, and gets the player's presses, draws itself as an overlay, or opens one of the title's apps. The player can put apps in folders, which `tiles` lists too; an app's `key` keeps its place from run to run. `mods/phone-app` is an example.
- **Files (`host.files()`, ABI v1.8):** The mod's own files in the title's folder, read-only, without touching the folder on disk. `overlay("common.rpf", "common.rpf")` replaces a file of the title's, `overlay("pack", "pack")` joins a folder with the title's, and `overlay("", "files")` lays one over its whole folder; `remove` takes it away. Do it during `pengvin_mod_entry` for files the title opens at its start. Sources are in `mod_dir` or `data_dir`, and are listed once, by `overlay`: a file added later is not shown, and one deleted later is not found, nor is the title's own file it stands for. The first mod to show a file keeps it; a later one is refused, with both named in the log. The title's executable, DLLs, and shader warm-up read the real folder directly; `session.to_host_path` resolves overlaid paths to the mod's file, and file watchers / VFS overrides still match the title's path.
- **Calls (`host.calls()`, ABI v1.9):** Calls to and from the player on the title's own call screen, with the mod's name and picture. Each needs the phone ready as an app does, and waits while the player has the phone out; `news` tells when it rings, is answered and how it ended. The line is silent: play what is said with `host.audio()`.

### Thread-Safety & ABI Rules

| Callback / API | Thread | Notes |
|---|---|---|
| `pengvin_mod_entry` (`init` + `register`) | Main loader thread (serial, pre-boot) | Only phase where `actions.register`, `config.register_*`, and `hooks.stage_*` succeed. |
| `tick`, action callbacks, config `on_change` / button callbacks, deferred events | Title script thread | **Only** thread where `natives.invoke` is permitted (`natives.on_script_thread() == true`). |
| `overlay` | HUD compositing thread | `Overlay` pointer is borrowed only for the callback; leave `overlay = None` (`HAS_OVERLAY = false`) when unused. |
| `on_key`, `on_mouse`, `on_gamepad` | Input thread | Skipped while a hotkey rebind is being captured or another mod holds exclusive focus. |
| Call callback (`on_news`) | Title script thread | Return at once; `calls.start` and `calls.end` are for any thread, also from inside it. |
| Phone app callbacks (`on_chosen`, `on_opened`, `on_press`, `on_wheel`, `on_closed`) | Title script thread | Return at once; `phone.paint` can come later from any thread. |
| `FileWatcher` (`on_open`, `before_read`, `after_read`, `on_close`) | Title I/O & DirectStorage threads | Can run concurrently across multiple threads. |
| `files.overlay`, `files.remove` | Any thread | `files.overlay` lists the whole source folder on disk before it returns, so call it during `pengvin_mod_entry` or from a thread of the mod's own. |
| `shutdown` | Shutdown thread | Stop worker threads and unregister watchers before returning. `HostApi` stays pinned until after `shutdown` returns. |

- **Never unwind across `extern "C"` boundaries:** `declare_mod!` wraps `NativeMod` callbacks in `catch_unwind` automatically; wrap any standalone `extern "C"` callbacks (actions, configs, hooks, events, file watchers) in `catch_unwind` in Rust or `noexcept` / `try { ... } catch (...)` in C++.
- **No hot-unloading:** Libraries stay mapped (`RTLD_NOW | RTLD_LOCAL`, no `dlclose`); enabling or disabling a mod in the Launcher's **Mods** tab takes effect on the next launch.

### Licensing

PengVIn is licensed under `GPL-3.0-or-later`. These parts, which mods link or include, are under the MIT License instead: `crates/pengvin-mod` (with `include/pengvin_mod.h`), `mods/sdk/include/pengvin_mod.hpp`, and `mods/vise-bridge` (its `sdk/` is from VISE, also MIT; see `mods/vise-bridge/sdk/LICENSE`). The starter templates and examples in `mods/sdk` (`templates/`, `examples/`, and the `src/main.cpp` generated by `pengvin-mod new` / `port`) are under MIT-0. Using these files does not by itself require a mod to be under the GPL; keep the MIT copyright and license notice when redistributing the MIT-licensed crate or headers. This covers only those files: it does not change the license of the rest of PengVIn, and is not legal advice about a particular mod or its distribution.
