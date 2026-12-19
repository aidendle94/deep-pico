#!/usr/bin/env bash
# Recreate the selected recipe from committed files, even in a dirty checkout.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
here=$PWD
root=$(git rev-parse --show-toplevel)
jobs=${JOBS:-2}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || exit 2
export PATH="/usr/local/cuda-13.0/bin:$HOME/.cargo/bin:$PATH"
sha256sum --check SHA256SUMS
(cd .. && sha256sum --check SHA256SUMS)
out="$here/build"
mkdir "$out" || { echo 'Use a clean concurrent/build directory for a new build.' >&2;exit 1; }
src="$out/src"
mkdir "$src"
git -C "$root" archive HEAD:ds41f-4xgx10-switchless engine frontend | tar -x -C "$src"
patch --batch --fuzz=0 -d "$src" -p1 <runtime.patch
mkdir -p "$src/fleet"
: >"$src/fleet/homelab.conf"
cmake -S "$src/engine" -B "$out/engine" -DCMAKE_BUILD_TYPE=Release
cmake --build "$out/engine" --target dsgb10_rank --parallel "$jobs"
(
  cd "$src/frontend"
  cargo test --locked -j "$jobs"
  cargo build --locked --release -j "$jobs"
)
cd "$out"
sha256sum engine/server/dsgb10_rank src/frontend/target/release/dsfront | tee binaries.sha256
