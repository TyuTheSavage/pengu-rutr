# Villain Wear

In-game wardrobe, character, and outfit studio for PengVIn (`mods/villain-wear`).

## Enabling in PengVIn

Switch Villain Wear on or off on the launcher's **Mods** page. It loads from the mods folder (`title.mods`) and is skipped automatically on benchmark route runs.

## Zero-Setup Defaults

Villain Wear is **self-contained** — no external files are required to use it:

- **Data folder & config:** Villain Wear keeps its files in the mods folder's `.pengvin/data/villain-wear/`, created on first load. A `villain-wear-render.txt` there overrides the render settings, which otherwise come from [`release-render.txt`](release-render.txt). `frame_work` is intentionally off (legacy `vicky-swap.ini` path only).
- **Native script host:** Uses PengVIn's built-in 1.0.2.1 native table automatically (an optional `<data-folder>/profiles/natives.1.0.2.1.json` overrides it if present).
- **Catalogs & metadata:** Core wardrobe, model, people, story-cast, fur, tattoo-zone, animation, and pack-owner TSVs are embedded and used automatically. Placing any matching `.tsv` file in `<data-folder>/` overrides the built-in copy.

## Controls & Frame Generation

- **Open / close studio:** `F5` or `RB + D-pad Left` (configurable via `menu_key` in `vicky-swap.ini`; `F3` remains PengVIn's perf HUD).
- **Frame generation:** Supported on FSR FG, Apex NR, XeFG, and DLSS-G (SDR and HDR10). The studio plane is composited after frame interpolation on both real and generated frames.

## Attribution & License

Licensed under GPL-3.0-or-later. See [`NOTICE.md`](NOTICE.md) and [`NOTICE-Z-ROX.md`](NOTICE-Z-ROX.md) for third-party credits.
