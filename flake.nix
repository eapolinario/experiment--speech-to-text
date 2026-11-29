{
  description = "Speech-to-text and speaker diarization experiment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in
      let
        commonPackages = [ pkgs.uv pkgs.just pkgs.portaudio ];
        libPath = pkgs.lib.makeLibraryPath [ pkgs.portaudio ];
        libPathHook = if pkgs.stdenv.isDarwin
          then "export DYLD_LIBRARY_PATH=${libPath}:$DYLD_LIBRARY_PATH"
          else "export LD_LIBRARY_PATH=${libPath}:$LD_LIBRARY_PATH";
      in
      {
        devShells.default = pkgs.mkShell {
          packages = commonPackages;
          shellHook = ''
            ${libPathHook}
            export UV_PYTHON_PREFERENCE=only-managed
            export UV_PYTHON=3.14
            uv python install 3.14
          '';
        };
      });
}
