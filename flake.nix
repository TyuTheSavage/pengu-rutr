{
  description = "PengVIn: the title on Linux over patched RADV";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
      };
      inherit (pkgs) lib;

      # The one toolchain pin is rust-toolchain.toml.
      rust = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
      rustPlatform = pkgs.makeRustPlatform {
        cargo = rust;
        rustc = rust;
      };

      cargoDeps = rustPlatform.importCargoLock { lockFile = ./Cargo.lock; };
      experimentRust = pkgs.symlinkJoin {
        name = "pengvin-rust";
        paths = [ rust ];
        postBuild = ''
          mkdir -p $out/etc/pengvin
          substitute ${cargoDeps}/.cargo/config.toml $out/etc/pengvin/cargo.toml \
            --replace-fail '"cargo-vendor-dir"' '"${cargoDeps}"'
        '';
      };

      # What `pengvin setup` builds patched RADV against (apps/pengvin/src/setup/mesa.rs).
      # libxrender is here for its header: Xrandr.h includes it and xrandr.pc does not name it.
      mesaLibs = with pkgs; [
        expat
        libdrm
        libx11
        libxau
        libxcb
        libxdmcp
        libxext
        libxrandr
        libxrender
        libxshmfence
        systemd
        wayland
        wayland-protocols
        wayland-scanner
        xorgproto
        zlib
        zstd
      ];

      # What `pengvin setup` builds AMD Ray Regeneration's denoiser against (apps/pengvin/src/setup/rr.rs).
      rrLibs = with pkgs; [
        vulkan-headers
        vulkan-loader
      ];

      # DLSS setup needs NumPy even when the host already has python3 on PATH.
      pythonWithNumpy = pkgs.python3.withPackages (ps: [ ps.numpy ]);

      # What `pengvin setup` and `pengvin run` start by name.
      runtimeTools = with pkgs; [
        experimentRust
        _7zz
        bash
        binutils
        bison
        bubblewrap
        cmake
        coreutils
        curl
        flex
        gcc
        git
        glslang
        gnumake
        gnutar
        gzip
        ninja
        patch
        pkg-config
        systemd
        unzip
        wayland-scanner
      ];

      # What is opened by name at run time: the Vulkan loader, the window system and the audio sinks.
      runLibs = with pkgs; [
        alsa-lib
        dbus
        fontconfig
        libglvnd
        libpulseaudio
        libx11
        libxcb
        libxcursor
        libxi
        libxkbcommon
        libxrandr
        pipewire
        vulkan-loader
        wayland
      ];

      # A RADV built by `pengvin setup` gets this runpath, so it loads without LD_LIBRARY_PATH.
      mesaRunpath = "-Wl,-rpath,${lib.makeLibraryPath mesaLibs}";

      pkgConfigPath =
        lib.concatMapStringsSep ":" (dir: lib.makeSearchPathOutput "dev" dir (mesaLibs ++ rrLibs))
          [
            "lib/pkgconfig"
            "share/pkgconfig"
          ];

      # pengvin-kernel's build.rs runs `clang -target bpf`, which nixpkgs' wrapped clang cannot do.
      bpfClang = pkgs.writeShellScriptBin "clang" ''
        exec ${pkgs.llvmPackages.clang-unwrapped}/bin/clang \
          -resource-dir ${pkgs.llvmPackages.clang}/resource-root \
          -idirafter ${pkgs.libbpf}/include \
          -idirafter ${pkgs.linuxHeaders}/include \
          "$@"
      '';

      pengvin = rustPlatform.buildRustPackage {
        pname = "pengvin";
        version = (lib.importTOML ./Cargo.toml).workspace.package.version;
        src = self;
        inherit cargoDeps;

        cargoBuildFlags = [
          "-p"
          "pengvin"
          "--no-default-features"
          "--features"
          "launcher"
        ];
        doCheck = false;

        # .cargo/config.toml asks for target-cpu=native, which would tie the package to the
        # machine that built it. The released package uses x86-64-v3.
        env.RUSTFLAGS = "-C target-cpu=x86-64-v3";

        buildInputs = with pkgs; [
          sqlite
          zstd
        ];

        nativeBuildInputs = with pkgs; [
          git
          glslang
          makeWrapper
          pkg-config
        ];

        postInstall = ''
          wrapProgram $out/bin/pengvin \
            --prefix PATH : ${pythonWithNumpy}/bin \
            --suffix PATH : ${lib.makeBinPath runtimeTools} \
            --suffix PKG_CONFIG_PATH : ${pkgConfigPath} \
            --suffix CPATH : ${lib.makeSearchPathOutput "dev" "include" (mesaLibs ++ rrLibs)} \
            --suffix LIBRARY_PATH : ${lib.makeLibraryPath (mesaLibs ++ rrLibs)} \
            --suffix CMAKE_PREFIX_PATH : ${lib.concatMapStringsSep ":" toString rrLibs} \
            --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath runLibs} \
            --prefix LDFLAGS " " "${mesaRunpath}"
        '';

        meta = {
          description = "PengVIn runner";
          license = lib.licenses.gpl3Plus;
          mainProgram = "pengvin";
          platforms = [ system ];
        };
      };
    in
    {
      packages.${system} = {
        default = pengvin;
        inherit pengvin;
        appimage = import ./nix/appimage.nix {
          inherit pkgs cargoDeps rustPlatform;
          source = self;
        };
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          bpfClang
          pythonWithNumpy
        ]
        ++ runtimeTools
        ++ [ pkgs.spirv-tools ];
        buildInputs = mesaLibs ++ rrLibs ++ [ pkgs.libbpf ];

        shellHook = ''
          export LDFLAGS="${mesaRunpath}''${LDFLAGS:+ $LDFLAGS}"
          export LD_LIBRARY_PATH="${lib.makeLibraryPath runLibs}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };

      formatter.${system} = pkgs.nixfmt;
    };
}
