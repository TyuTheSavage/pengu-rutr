#!/usr/bin/env bash
set -euo pipefail

src=$(realpath -e "${1:?linux source tree}")
out=${2:?output .ko path}
headers=$(realpath -e "${3:-/lib/modules/$(uname -r)/build}")
here=$(realpath -e "$(dirname "$0")")
patches=("$here/nouveau.patch")
case ${5:-} in
    ad103-hdmi)
        printf '%s\n' 'Experimental HDMI support. Hardware testing was limited to one RTX 4070 Ti SUPER and Philips UHDTV.' \
            'Use a separate module and boot entry. Keep the standard Nouveau build available.' >&2
        patches+=("$here/ad103-hdmi.patch")
        ;;
    gb206-r580) patches+=("$here/gb206-r580.patch") ;;
    "") ;;
    *) printf 'unknown Nouveau profile: %s\n' "$5" >&2; exit 2 ;;
esac
module=drivers/gpu/drm/nouveau
uapi=include/uapi/drm
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

tar -C "$src" --exclude='*.o' --exclude='*.ko' --exclude='*.cmd' --exclude='*.mod*' \
    -cf - "$module" "$uapi/nouveau_drm.h" | tar -C "$work" -xf -
git -C "$work" apply "${patches[@]}"
# The driver's operations are a struct before Linux 7.4 and a macro after, so the fdinfo hook goes in here.
sed -i 's/^\(\t\.postclose = nouveau_drm_postclose,\)\( *\\\)\?$/&\n\t.show_fdinfo = nouveau_show_fdinfo,\2/' \
    "$work/$module/nouveau_drm.c"
grep -q '\.show_fdinfo = nouveau_show_fdinfo' "$work/$module/nouveau_drm.c" || {
    echo 'nouveau_drm.c has no nouveau_drm_postclose to put the fdinfo hook beside' >&2
    exit 1
}
ln -s "$headers/$uapi/drm.h" "$work/$uapi/drm.h"
ln -s "$work/include/uapi" "$work/$module/uapi"
llvm=()
grep -qx 'CONFIG_CC_IS_CLANG=y' "$headers/.config" && llvm=(LLVM=1)
make -C "$headers" M="$work/$module" "${llvm[@]}" -j"${4:-4}" modules
strip=strip
((${#llvm[@]})) && strip=llvm-strip
"$strip" --strip-debug "$work/$module/nouveau.ko"
install -m 644 "$work/$module/nouveau.ko" "$out"
