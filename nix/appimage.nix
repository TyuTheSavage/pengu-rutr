{
  pkgs,
  compat ? pkgs,
  source,
  rustPlatform,
  cargoDeps,
}:
let
  runtime = pkgs.fetchurl {
    url = "https://github.com/VHSgunzo/uruntime/releases/download/v0.8.5/uruntime-appimage-squashfs-lite-x86_64";
    hash = "sha256-lfyuGCmHiO4I6PwpxOM6yF3NKwH7Yx3aM9YLirjltKU=";
  };
  license = pkgs.fetchurl {
    url = "https://raw.githubusercontent.com/VHSgunzo/uruntime/v0.8.5/LICENSE";
    hash = "sha256-xLZwsGB+9ibmcHMwk8nkMEs7rMUHZ0Legm1F+D4S6dM=";
  };
  math = pkgs.runCommand "pengvin-libm" { } ''
    mkdir "$out"
    ln -s ${compat.glibc}/lib/libm.so.6 "$out/libm.so"
  '';
  installer = rustPlatform.buildRustPackage {
    pname = "pengvin-installer";
    version = (pkgs.lib.importTOML ../Cargo.toml).workspace.package.version;
    src = source;
    inherit cargoDeps;
    cargoBuildFlags = [ "-p" "pengvin-installer" ];
    doCheck = false;
    env.RUSTFLAGS = "-C target-cpu=x86-64 -L native=${math}";
    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ pkgs.fontconfig ];
  };
  libraries = with pkgs; [
    "${lib.getLib fontconfig}/lib/libfontconfig.so.1"
    "${libx11}/lib/libX11.so.6"
    "${libx11}/lib/libX11-xcb.so.1"
    "${libxcb}/lib/libxcb.so.1"
    "${libxcursor}/lib/libXcursor.so.1"
    "${libxi}/lib/libXi.so.6"
    "${libxkbcommon}/lib/libxkbcommon.so.0"
    "${libxkbcommon}/lib/libxkbcommon-x11.so.0"
    "${libxrandr}/lib/libXrandr.so.2"
    "${wayland}/lib/libwayland-client.so.0"
    "${wayland}/lib/libwayland-cursor.so.0"
  ];
in
pkgs.runCommand "pengvin-installer-appimage"
  {
    nativeBuildInputs = with pkgs; [ glibc.bin binutils patchelf squashfsTools ];
  }
  ''
    bash ${source}/scripts/installer-appimage.sh ${installer}/bin/pengvin-installer \
      "$out/PengVIn-Installer-x86_64.AppImage" ${runtime} ${license} ${pkgs.lib.escapeShellArgs libraries}
  ''
