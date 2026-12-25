# example-mod

Minimal native Linux mod built against `pengvin-mod` (ABI v1). It draws a small status badge in a screen corner, tracks whether the player is ready on `tick`, exposes live settings (`Show badge`, `Badge scale`, `Corner`, `Send test toast`) in the title's **Settings → PengVIn → Mods** tab, and binds `Ctrl+F7` to toggle the badge with a corner toast.

## Build

```sh
cargo build --release --manifest-path mods/example-mod/Cargo.toml
```

This writes `mods/example-mod/target/release/libexample_mod.so`. The crate is standalone and not a member of the root workspace.

## Install

1. Create `<mods-folder>/example-mod/` and copy the manifest, the library and the icon into it:

   ```sh
   mkdir -p /path/to/mods/example-mod
   cp mods/example-mod/mod.toml mods/example-mod/icon.svg /path/to/mods/example-mod/
   cp mods/example-mod/target/release/libexample_mod.so /path/to/mods/example-mod/
   ```

   `icon.svg` is the mod's tile on the Mods page. A `README.md` and an `images/` folder beside them
   would show there too: see [Icon, README and pictures](../mods.md#icon-readme-and-pictures).

2. Point PengVIn at `/path/to/mods` in the **PengVIn Launcher → Mods** tab, in `~/.config/PengVIn/config.toml`:

   ```toml
   [title]
   mods = "/path/to/mods"
   ```

   or for one run with `--set title.mods=/path/to/mods`.

3. Enable **Example Mod** in the **PengVIn Launcher → Mods** tab (mods start disabled by default), then launch the title:
   - Press `Ctrl+F7` to toggle the badge.
   - Open **Pause → Settings → PengVIn → Mods** to edit settings live or rebind `Ctrl+F7`.
