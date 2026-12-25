# C++ mods for PengVIn

`pengvin-mod` builds C++ into a Linux library that PengVIn's native mod host starts through
`pengvin_mod_entry`, ABI v1 of [`crates/pengvin-mod`](../../crates/pengvin-mod). It needs
GCC or Clang with C++17; the mod itself needs no Rust. A mod is trusted native code: it runs
in the title's process with your permissions. Build and load only code you trust.

Build the tool from the repository root, or install it on your `PATH`:

```sh
cargo run --release -p pengvin-mod-sdk -- --help
cargo install --locked --path mods/sdk    # then: pengvin-mod --help
```

## Start a mod

```sh
pengvin-mod new MyMod                 # a script; --kind tick for a periodic function
pengvin-mod build MyMod               # writes MyMod/build/MyMod.so and checks it
```

A project is a folder named after the mod, with no manifest:

| Path | What it is |
| --- | --- |
| `src/` | Every `.cpp`, `.cc` and `.cxx` file under it is compiled. `src/` and `src/original/` are include folders. |
| `reference/` | Files kept for reading, never compiled (`port` puts Windows-only files here). |
| `build/MyMod.so` | The library. `build/include/` holds the headers it was built with; point your editor at it. |

Start from the closest template or example:

| Starting point | Template | Example | How it runs |
| --- | --- | --- | --- |
| A Script Hook-style loop | `script` | [`examples/hola`](examples/hola/src/main.cpp) | A fiber on the title's script thread, on its own 1 MiB stack. `pengvin::wait(ms)` gives each frame back. |
| A per-frame or periodic callback | `tick` | [`examples/pulse`](examples/pulse/src/main.cpp) | Called on the script thread on the first frame, then after the milliseconds it returns. |

The examples are projects: `pengvin-mod build mods/sdk/examples/hola`.

## Install

Copy `build/MyMod.so` into your mods folder (**PengVIn Launcher → Mods**, `title.mods` in
`config.toml`) and enable it there: a new mod starts disabled. The host takes the mod's id from the
file name (see [`mods.md`](../mods.md) for the folder layout):

- `MyMod.ini` beside the library is the path `pengvin::ini_path` holds; read your settings there.
- `.pengvin/logs/MyMod.log` receives `pengvin::log` lines.
- `.pengvin/data/MyMod/` is the mod's own folder, `pengvin::host->data_dir`.

To ship a name, version and author, put the library in a `MyMod/` folder with a `mod.toml` whose
`library = "MyMod.so"`; `pengvin::ini_path` then points into that folder. Beside the `mod.toml`, an
`icon.svg` (or `icon.png`) is the mod's tile on the Mods page, and a `README.md` with an `images/`
folder of PNG or JPEG pictures is shown there too (see [`mods.md`](../mods.md#icon-readme-and-pictures)).

Mods load when the title starts; a rebuilt library takes effect at the next start. They do not
load on downtown or flight route runs.

## Port an existing mod

Work on a copy, in a new project outside the original's folder. `audit` and `port` only read
the original and never run its build.

```sh
pengvin-mod audit "/path/to/Windows Mod"
pengvin-mod port "/path/to/Windows Mod" MyMod --entry OriginalLoop
cat MyMod/PORTING.txt
pengvin-mod build MyMod
```

`port` copies the C and C++ sources and headers to `src/original/`, keeping their relative
paths. It skips hidden entries, symbolic links, build output folders (`build`, `out`, `bin`,
`obj`, `debug`, `release`, `x64`, `target` and the like) and everything that is not C or C++.
`DllMain`, `pch` and `stdafx` files go to `reference/`. Copy the assets your mod needs yourself.

`src/main.cpp` starts the original's entry: `--entry` names a global `void()` function,
`ScriptMain` by default. With `--kind tick --entry OnTick --interval 250` it calls `void OnTick()`
every 250 ms instead (0, the default, is every frame). `PORTING.txt` lists the files left out of
the build and every line that calls Windows or Script Hook functions, with what to use instead.
It is a text scan: matches in comments count too. Everything with a C++ extension under `src/`
is compiled, so move whatever should not be built (Windows UI, tools, tests) to `reference/`.

| Windows or Script Hook | PengVIn |
| --- | --- |
| `DllMain`, attach and detach | `PENGVIN_SCRIPT` or `PENGVIN_TICK`. A mod is never unloaded. |
| `scriptRegister(ScriptMain)` | `PENGVIN_SCRIPT(ScriptMain)` |
| `WAIT(ms)`, `Sleep` in the loop | `pengvin::wait(ms)`, from a script only |
| `nativeInit`, `nativePush64`, `nativeCall` | `pengvin::invoke(pengvin::native("NAMESPACE::NAME"), {args...}, out)`; a float argument is `pengvin::cell(value)` |
| `drawRect`, `drawText`, `showNotification` | `pengvin::rect`, `pengvin::text` (on every frame), `pengvin::notify`; images through an overlay callback |
| `GetAsyncKeyState`, keyboard handlers, XInput | `pengvin::host->input` (`is_key_down`, `pad_state`), or actions and `on_key` in your own entry |
| Threads that call the title | A script or the tick function only. Other threads may log, play audio and send events. |
| Direct3D, ImGui | `pengvin::rect` and `pengvin::text`, or an overlay callback |
| `.ini` and folder APIs | `pengvin::ini_path` and `pengvin::host->data_dir`, UTF-8 and case-sensitive; or typed settings through `host->config` in your own entry |
| `VirtualProtect`, detours, patches | `host->hooks` in your own entry; `pengvin::host->memory` reads and writes title memory |

Code ported from Windows also meets a 32-bit `long` turned 64-bit, a 4-byte `wchar_t` and the
System V calling convention: call a function in the title through `pengvin::host->memory.call_win64`.
Keep exceptions inside your code; the entry points catch what a script or tick function throws.

## The headers

- [`pengvin_mod.h`](../../crates/pengvin-mod/include/pengvin_mod.h) is the C view of the whole
  ABI: the host table and its sub-tables (actions, settings, natives, memory, hooks, input,
  audio, events, world), the callbacks and the overlay. It matches the Rust types field for field
  (the `pengvin-mod` crate's tests compare them), and the Rust doc comments are the contract.
  The thread each callback runs on is in [`mods.md`](../mods.md).
- [`pengvin_mod.hpp`](include/pengvin_mod.hpp) adds the two entry points and the `pengvin::`
  helpers. Both entry points keep the host table in `pengvin::host` and refuse a host whose ABI
  version differs or whose table is shorter than the header's.

`pengvin_mod.h` and `pengvin_mod.hpp` are licensed under the MIT License (with the full notice at
the top of each header); the starter templates under `templates/`, the examples under `examples/`,
and the `src/main.cpp` generated by `pengvin-mod new` / `port` are under MIT-0 (no attribution
required). The `pengvin-mod` CLI tool itself and the rest of PengVIn remain `GPL-3.0-or-later`.

Actions, typed settings and staged hooks can only be registered inside `pengvin_mod_entry`. For
those, define it yourself with `PENGVIN_MOD_EXPORT`, in one translation unit, register what you
need through `host`, and end with `return pengvin::start_script(host, callbacks, ScriptMain);`
(or `start_tick`). Returning `false` refuses to start and discards what you staged. The entry
points take the tick callback; if you fill `callbacks->overlay` yourself, call
`pengvin::draw(surface)` in it to keep `pengvin::rect` and `pengvin::text`. Never let an
exception or a `longjmp` leave a callback.

## Build and check

`build` compiles with `-std=c++17 -O2 -fPIC -shared -fvisibility=hidden
-fvisibility-inlines-hidden`, `-fno-gnu-unique` with GCC, and `-Wl,-z,defs,-z,now,-z,relro`:
only the entry point is exported, no variable is shared with another mod, and a symbol left
unresolved (a Windows call, a missing source) fails the build instead of the title's start.
`--cxx clang++` picks the compiler; flags after `--` are added, as in
`pengvin-mod build MyMod -- -DMY_OPTION -lz`.

`pengvin-mod check MyMod.so` reads a library without loading it and tells which entry the host
would call: `pengvin_mod_entry`, or a legacy `pengvin_mod_v2` or `pengvin_mod_v1` it starts through
its compatibility shim.
It refuses a library that is not a Linux x86-64 shared object, exports no entry the host knows,
exports one that is not a function, exports only an entry the host no longer starts
(`pengvin_mod_load_v1`), or has GNU unique symbols. It cannot tell whether a
mod works with your build of the title: test it with a copy of your save, then read
`.pengvin/logs/MyMod.log` and the run log, which names a library the host could not load or that
refused to start.
