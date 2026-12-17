{
  description = "pdfreq: raw linguistic and structural data from PDFs for numpy, scipy, PyTorch, pandas, polars and Arrow";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    nixpkgs-x86_64-darwin.url = "github:NixOS/nixpkgs/nixpkgs-26.05-darwin";
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-x86_64-darwin,
    }:
    let
      lib = nixpkgs.lib;

      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];

      version = builtins.head (
        builtins.match ".*__version__ = \"([^\"]+)\".*" (builtins.readFile ./src/pdfreq/_version.py)
      );

      src = lib.fileset.toSource {
        root = ./.;
        fileset = lib.fileset.unions [
          ./pyproject.toml
          ./README.md
          ./LICENSE
          ./src
          ./tests
          ./benchmarks
        ];
      };

      usable = p: (builtins.tryEval p.outPath).success;

      pdfreqFor =
        plib: ps:
        ps.buildPythonPackage {
          pname = "pdfreq";
          inherit version src;
          pyproject = true;

          build-system = [ ps.hatchling ];

          dependencies = [
            ps.numpy
            ps.pypdfium2
          ];

          optional-dependencies = {
            scipy = [ ps.scipy ];
            torch = [ ps.torch ];
            pandas = [ ps.pandas ];
            polars = [ ps.polars ];
            arrow = [ ps.pyarrow ];
            lemma = [ ps.simplemma ];
            ocr = [ ps.ocrmypdf ];
          };

          nativeCheckInputs = [
            ps.pytestCheckHook
            ps.reportlab
            ps.pillow
            ps.matplotlib
          ]
          ++ builtins.filter usable [
            ps.scipy
            ps.pandas
            ps.polars
            ps.pyarrow
            ps.simplemma
          ];

          preCheck = ''
            export HOME="$(mktemp -d)"
            export PDFREQ_CACHE_DIR="$HOME/pdfreq-cache"
          '';

          pythonImportsCheck = [ "pdfreq" ];

          meta = {
            description = "Raw linguistic and structural data from PDFs: counts, token streams, layout and structure";
            homepage = "https://github.com/Slop-Kingdom/pdfreq";
            license = plib.licenses.mit;
            platforms = plib.platforms.unix;
          };
        };

      overlay = final: prev: {
        pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
          (pyfinal: pyprev: { pdfreq = pdfreqFor final.lib pyfinal; })
        ];
      };

      nixpkgsFor = system: if system == "x86_64-darwin" then nixpkgs-x86_64-darwin else nixpkgs;

      forAllSystems =
        f:
        lib.genAttrs systems (
          system:
          f (
            import (nixpkgsFor system) {
              inherit system;
              overlays = [ overlay ];
            }
          )
        );
    in
    {
      overlays.default = overlay;

      packages = forAllSystems (pkgs: {
        default = pkgs.python3Packages.pdfreq;
        pdfreq = pkgs.python3Packages.pdfreq;
      });

      checks = forAllSystems (pkgs: {
        pdfreq = pkgs.python3Packages.pdfreq;
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            (pkgs.python3.withPackages (
              ps:
              builtins.filter usable (
                with ps;
                [
                  numpy
                  pypdfium2
                  scipy
                  torch
                  pandas
                  polars
                  pyarrow
                  simplemma
                  ocrmypdf
                  pytest
                  reportlab
                  pillow
                  hatchling
                  build
                  mypy
                ]
              )
            ))
            pkgs.ruff
            pkgs.tesseract
          ];
          shellHook = ''
            export PYTHONPATH="$PWD/src''${PYTHONPATH:+:$PYTHONPATH}"
          '';
        };
      });

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
