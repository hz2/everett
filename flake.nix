{
  description = "everett - a zero-dependency statevector quantum simulator";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    crane.url = "github:ipetkov/crane";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    flake-utils.url = "github:numtide/flake-utils";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      crane,
      fenix,
      flake-utils,
      treefmt-nix,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        fenixPkgs = fenix.packages.${system};

        # stable toolchain pinned via rust-toolchain.toml, used by crane for
        # all production builds and checks.
        stableToolchain = fenixPkgs.fromToolchainFile {
          file = ./rust-toolchain.toml;
          # hash of the pinned toolchain from rust-toolchain.toml. if the pin
          # changes, `nix build` prints the new expected hash to paste here.
          sha256 = "sha256-gh/xTkxKHL4eiRXzWv8KP7vfjSk61Iq48x47BEDFgfk=";
        };
        craneLib = (crane.mkLib pkgs).overrideToolchain stableToolchain;

        src = craneLib.cleanCargoSource ./.;
        commonArgs = {
          inherit src;
          strictDeps = true;
        };
        cargoArtifacts = craneLib.buildDepsOnly commonArgs;

        everett = craneLib.buildPackage (commonArgs // { inherit cargoArtifacts; });

        # demo/ is a separate, non-workspace crate (like everett-py), so it
        # gets its own cargoExtraArgs rather than `-p`. Neither it nor everett
        # has a registry dependency, so there is nothing worth pre-building
        # with buildDepsOnly here.
        demoArgs = {
          inherit src;
          strictDeps = true;
          pname = "everett-demo";
          version = "0.0.0";
          cargoExtraArgs = "--manifest-path demo/Cargo.toml";
          # no registry deps to pre-build (everett has none either), so skip
          # crane's deps-only caching stage.
          cargoArtifacts = null;
        };

        # builds for wasm32-unknown-unknown; fails the check if the demo
        # crate does not compile for the browser target. `cargo test` can't
        # run a foreign-target binary, so this check skips it (the native
        # `demo-test` check below covers the same handler logic).
        demoWasm = craneLib.buildPackage (
          demoArgs
          // {
            pname = "everett-demo-wasm";
            cargoExtraArgs = "${demoArgs.cargoExtraArgs} --target wasm32-unknown-unknown";
            doCheck = false;
          }
        );

        # nightly toolchain carrying miri + rust-src (cargo-miri builds its own
        # sysroot from rust-src). lives only in the `.#miri` devShell, separate
        # from the stable build toolchain above.
        miriToolchain = fenixPkgs.complete.withComponents [
          "cargo"
          "rustc"
          "rust-src"
          "miri"
          "clippy"
          "rustfmt"
        ];

        treefmtEval = treefmt-nix.lib.evalModule pkgs ./treefmt.nix;
      in
      {
        packages.default = everett;

        checks = {
          inherit everett demoWasm;

          clippy = craneLib.cargoClippy (
            commonArgs
            // {
              inherit cargoArtifacts;
              cargoClippyExtraArgs = "--all-features --all-targets -- --deny warnings";
            }
          );

          demo-test = craneLib.cargoTest demoArgs;

          demo-clippy = craneLib.cargoClippy (
            demoArgs
            // {
              cargoClippyExtraArgs = "--all-targets -- --deny warnings";
            }
          );

          nextest = craneLib.cargoNextest (
            commonArgs
            // {
              inherit cargoArtifacts;
              partitions = 1;
              partitionType = "count";
            }
          );

          doctest = craneLib.cargoDocTest (commonArgs // { inherit cargoArtifacts; });

          doc = craneLib.cargoDoc (
            commonArgs
            // {
              inherit cargoArtifacts;
              env.RUSTDOCFLAGS = "--deny warnings";
            }
          );

          formatting = treefmtEval.config.build.check self;
        };

        # `nix develop` - stable toolchain for normal work.
        devShells.default = craneLib.devShell {
          checks = self.checks.${system};
          packages = [
            pkgs.cargo-nextest
            pkgs.cargo-llvm-cov
          ];
        };

        # `nix develop .#miri` - nightly + miri for undefined-behavior checking.
        devShells.miri = pkgs.mkShell {
          buildInputs = [ miriToolchain ];
          shellHook = ''
            echo "everett miri shell (nightly + miri)"
            echo "  MIRIFLAGS=\"-Zmiri-strict-provenance -Zmiri-tree-borrows\" cargo miri test miri_"
          '';
        };

        # `nix develop .#kani` - kani bounded model checker for the index math.
        devShells.kani = pkgs.mkShell {
          buildInputs = [
            stableToolchain
            pkgs.python3
          ];
          shellHook = ''
            echo "everett kani shell"
            if ! command -v cargo-kani &> /dev/null; then
              echo "  install once with: cargo install --locked kani-verifier && cargo kani setup"
            fi
            echo "  then: cargo kani"
          '';
        };

        # `nix develop .#python` - python3 + maturin, for the everett-py PyO3
        # bindings (a separate, non-workspace crate under ./everett-py).
        devShells.python = pkgs.mkShell {
          buildInputs = [
            stableToolchain
            pkgs.python3
            pkgs.maturin
          ];
          # pip-installed manylinux wheels (numpy, ...) expect libstdc++/libz at
          # standard paths; NixOS has none unless explicitly added here. Harmless
          # on FHS distros (CI), where it just adds a redundant search path.
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc.lib
            pkgs.zlib
          ];
          shellHook = ''
            echo "everett-py shell (python3 + maturin)"
            echo "  cd everett-py"
            echo "  python3 -m venv .venv && source .venv/bin/activate"
            echo "  pip install -e '.[test]' && pytest"
          '';
        };

        formatter = treefmtEval.config.build.wrapper;
      }
    );
}
