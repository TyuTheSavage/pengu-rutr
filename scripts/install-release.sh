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
standalone=
[[ ! -e /run/.containerenv && ! -e /.dockerenv ]] || standalone='-C target-feature=+crt-static'
if RUSTFLAGS=$standalone cargo build --target-dir "$target/priority" --target x86_64-unknown-linux-gnu --release --locked -p pengvin-priority; then
  cp -f -- "$target/priority/x86_64-unknown-linux-gnu/release/pengvin-priority" "$target/release/pengvin-priority" || exit 40
else
  printf 'CPU priority is left out of this build.\n' >&2
fi
"$exe" --version >/dev/null || exit 40
progress install
"$exe" install --source "$PWD" --staged || exit 40
