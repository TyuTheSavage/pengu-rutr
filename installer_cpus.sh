
#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FLAGS=$(awk '/^flags[[:space:]]*:/ {print; exit}' /proc/cpuinfo)

supports() {
    for feature in "$@"; do
        [[ " $FLAGS " == *" $feature "* ]] || return 1
    done
}

LEVEL=v1

# x86-64-v2
if supports cx16 lahf_lm popcnt ssse3 sse4_1 sse4_2; then
    LEVEL=v2
fi

# x86-64-v3
if [[ $LEVEL == v2 ]] &&
   supports avx avx2 bmi1 bmi2 f16c fma abm movbe xsave; then
    LEVEL=v3
fi

# x86-64-v4
if [[ $LEVEL == v3 ]] &&
   supports avx512f avx512bw avx512cd avx512dq avx512vl; then
    LEVEL=v4
fi

SOURCE="$DIR/$LEVEL/pengvin"
DEST="$DIR/pengvin"

if [[ ! -x "$SOURCE" ]]; then
    echo "ERROR: Missing executable: $SOURCE" >&2
    exit 1
fi

echo "Detected CPU compatibility: $LEVEL"
echo "Installing PengVIn from $LEVEL..."

install -m755 "$SOURCE" "$DEST"

echo "Running PengVIn installer..."
"$DEST" install

echo "PengVIn installation completed."
