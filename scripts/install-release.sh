set -euo pipefail

target=$1
report=$2
progress() {
  [[ -z $report ]] || printf '::pengvin::%s\n' "$*"
}

progress build
printf '\n==> Building PengVIn\n'
cargo build --target-dir "$target" --release --locked -p pengvin --no-default-features --features launcher || exit 40
exe=$target/release/pengvin
"$exe" --version >/dev/null || exit 40
progress install
"$exe" install --source "$PWD" --staged || exit 40
