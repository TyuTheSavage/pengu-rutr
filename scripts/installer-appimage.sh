#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
exe=${1:-target/quick/pengvin-installer}
output=${2:-target/PengVIn-Installer-x86_64.AppImage}
mkdir -p "$(dirname "$output")"
work=$(mktemp -d "$(dirname "$output")/.installer.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
app=$work/AppDir
runtime=${3:-$work/runtime}
license=${4:-$work/runtime-license}
if [[ $# == 0 ]]; then
  RUSTFLAGS="-Ctarget-cpu=x86-64 --remap-path-prefix=$PWD=/src --remap-path-prefix=$HOME=/home/build" \
    cargo build --locked --profile quick -p pengvin-installer
fi
if [[ $# -lt 3 ]]; then
  curl -qfsSL --proto '=https' --max-time 90 -o "$runtime" https://github.com/VHSgunzo/uruntime/releases/download/v0.8.5/uruntime-appimage-squashfs-lite-x86_64
  curl -qfsSL --proto '=https' --max-time 30 -o "$license" https://raw.githubusercontent.com/VHSgunzo/uruntime/v0.8.5/LICENSE
fi
printf '%s  %s\n' 95fcae18298788ee08e8fc29c4e33ac85dcd2b01fb631dda33d60b8ab8e5b4a5 "$runtime" \
  c4b670b0607ef626e670733093c9e4304b3bacc5076742de826d45f83e12e9d3 "$license" | sha256sum --check --status
mkdir -p "$app/lib"
install -m755 "$exe" "$app/AppRun"
strip --strip-unneeded "$app/AppRun"
install -Dm644 "$license" "$app/share/licenses/uruntime/LICENSE"
install -Dm644 LICENSE "$app/share/licenses/pengvin/LICENSE"
for font in inter jetbrains-mono; do
  install -Dm644 "crates/pengvin-gui/assets/fonts/$font/OFL.txt" "$app/share/licenses/$font/OFL.txt"
done
install -m644 crates/pengvin-gui/assets/icon-256.png "$app/pengvin.png"
ln -s pengvin.png "$app/.DirIcon"
cat >"$app/pengvin.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Install PengVIn
Exec=AppRun
Icon=pengvin
Terminal=false
Categories=Game;
EOF
libs=("${@:5}")
if ((${#libs[@]} == 0)); then
  for lib in libfontconfig.so.1 libX11.so.6 libX11-xcb.so.1 libXcursor.so.1 libXrandr.so.2 libXi.so.6 libxkbcommon.so.0 libxkbcommon-x11.so.0 libwayland-client.so.0 libwayland-cursor.so.0 libxcb.so.1; do
    path=$(ldconfig -p | awk -v lib="$lib" '$1 == lib && /x86-64/ && !found {print $NF; found=1}')
    [[ -f $path ]] || { printf 'Missing %s\n' "$lib" >&2; exit 1; }
    libs+=("$path")
  done
fi
ldd "$app/AppRun" "${libs[@]}" >"$work/dependencies"
if grep 'not found' "$work/dependencies"; then exit 1; fi
{ printf '%s\n' "${libs[@]}"; awk '$2 == "=>" && $3 ~ /^\// {print $3}' "$work/dependencies"; } | sort -u | while read -r lib; do
  name=${lib##*/}
  case $name in libc.so.*|libpthread.so.*|libm.so.*|libmvec.so.*|libresolv.so.*|libdl.so.*|libutil.so.*|librt.so.*|ld-linux*) continue ;; esac
  install -m755 "$lib" "$app/lib/$name"
  patchelf --set-rpath '$ORIGIN' "$app/lib/$name"
done
patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 --set-rpath '$ORIGIN/lib' "$app/AppRun"
image=$work/installer.AppImage
env -u SOURCE_DATE_EPOCH mksquashfs "$app" "$image" -offset "$(stat -Lc%s "$runtime")" -all-root -noappend -no-xattrs -processors 2 -comp zstd -Xcompression-level 12 -all-time 0 -mkfs-time 0 -no-progress -quiet
dd if="$runtime" of="$image" conv=notrunc status=none
chmod 755 "$image"
mv -T "$image" "$output"
printf '%s\n' "$output"
