#!/usr/bin/env bash
set -euo pipefail

for level in x86-64 x86-64-v2 x86-64-v3 x86-64-v4; do
    name=${level##*-}
    [[ $level == x86-64 ]] && name=v1

    echo "Building PengVIn $name..."

    RUSTFLAGS="-C target-cpu=$level" \
    CARGO_TARGET_DIR="target-$name" \
        cargo build --release --locked -p pengvin

    mkdir -p dist
    cp "target-$name/release/pengvin" "dist/pengvin-$name"
done

echo "All four builds are ready in ./dist/"