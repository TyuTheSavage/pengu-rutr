#!/usr/bin/env python3
"""Regenerate crates/pengvin-runtime/src/native_catalog.rs from a pinned VISE natives profile.

Usage: python3 scripts/gen-asi-natives.py <path-to-natives.1.0.2.1.json> [out.rs]
Source catalog: letilav0/VISE @ f0e28445c64387e5fc266a31fc62cb4092ddb3ea
profiles/natives.1.0.2.1.json (MIT), upstream ragetools/vi-natives sync.
Pinned file SHA-256: 3b6db1b775748ce3fd73008fefb1fd9264aeb4512bc00c2547292ecc4c1f18df
Entries are (name, hash, handler RVA), name-sorted.
"""
import hashlib
import json
import sys
from pathlib import Path

VISE_COMMIT = "f0e28445c64387e5fc266a31fc62cb4092ddb3ea"
SOURCE_SHA256 = "3b6db1b775748ce3fd73008fefb1fd9264aeb4512bc00c2547292ecc4c1f18df"

if len(sys.argv) < 2:
    sys.exit("usage: gen-asi-natives.py <path-to-natives.1.0.2.1.json> [out.rs]")
src = Path(sys.argv[1])
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "crates/pengvin-runtime/src/native_catalog.rs"

raw = src.read_bytes()
actual = hashlib.sha256(raw).hexdigest()
if actual != SOURCE_SHA256:
    sys.exit(
        f"{src}: sha256 {actual}, expected {SOURCE_SHA256} "
        f"(letilav0/VISE {VISE_COMMIT} profiles/natives.1.0.2.1.json)"
    )
data = json.loads(raw)
rows = sorted(data["natives"], key=lambda e: e["name"])
out = [
    "//! Build 1.0.2.1 native catalog: (name, hash, handler RVA), sorted by name.",
    "//! Source: VISE `profiles/natives.1.0.2.1.json` (letilav0/VISE, MIT), upstream",
    "//! ragetools/vi-natives sync with 1.0.2.1 handler-RVA verification. Regenerate with",
    "//! `scripts/gen-asi-natives.py` in this repo (see mods/mods.md).",
    "",
    "pub(crate) static NATIVES: &[(&str, u64, u32)] = &[",
]
for e in rows:
    out.append(f'    ("{e["name"]}", {e["hash"]}, {e["rva"]}),')
out.append("];\n")
dst.write_text("\n".join(out))
print(f"wrote {len(rows)} entries to {dst}")
