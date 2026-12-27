#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
  printf 'Usage: %s KEY\n       %s --check\n' "$0" "$0" >&2
  exit 1
fi
key=$1
cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.."
[[ $key == --check || $key == /* ]] || key=$OLDPWD/$key
package=apps/pengvin-priority
signed=$package/signed/pengvin-priority
target=x86_64-unknown-linux-musl
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

public() {
  printf '\x30\x2a\x30\x05\x06\x03\x2b\x65\x70\x03\x21\x00'
  cat "$package/src/signer.pub"
}

rustup target add "$target" >/dev/null
flags=(-Clinker=rust-lld -Clink-self-contained=yes -Ctarget-cpu=x86-64
  "--remap-path-prefix=$PWD=/pengvin" "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo")
CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f'; printf '%s' "${flags[*]}") cargo build --locked --profile priority -p pengvin-priority --target "$target" --target-dir "$work/target"
program=$work/target/$target/priority/pengvin-priority
read -r _ release sources < <("$program" version)

if [[ $key == --check ]]; then
  size=$(stat -c %s "$signed")
  head -c "$((size - 64))" "$signed" >"$work/message"
  tail -c 64 "$signed" >"$work/signature"
  public | openssl pkeyutl -verify -pubin -keyform DER -inkey /dev/stdin -rawin -in "$work/message" -sigfile "$work/signature"
  head -c "$((size - 76))" "$signed" | cmp - "$program"
  printf 'Release %s is this source.\n' "$release"
  exit
fi

openssl pkey -in "$key" -pubout -outform DER | cmp - <(public) || { printf 'This is not the key the installed program knows.\n' >&2; exit 1; }
if [[ -e $signed ]] && last=$(tail -c 68 "$signed" | head -c 4 | od -An -tu4 | tr -d ' ') && ((release <= last)); then
  printf 'Release %s was already signed: raise RELEASE in %s/src/signed.rs.\n' "$last" "$package" >&2
  exit 1
fi
bytes() {
  local value=$1 count=$2
  while ((count--)); do
    printf "\\x$(printf %02x "$((value & 255))")"
    value=$((value >> 8))
  done
}
{ cat "$program"; bytes "0x$sources" 8; bytes "$release" 4; } >"$work/message"
openssl pkeyutl -sign -inkey "$key" -rawin -in "$work/message" -out "$work/signature"
mkdir -p "$(dirname "$signed")"
cat "$work/message" "$work/signature" >"$work/signed"
install -m 755 "$work/signed" "$signed"
printf 'Signed release %s, %s bytes.\n' "$release" "$(stat -c %s "$signed")"
