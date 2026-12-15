#!/usr/bin/env bash
# Build on the GB10 head node. No service changes, model downloads or SSH.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../../ds41f-4xgx10-switchless" && pwd)
jobs=${JOBS:-2}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'JOBS must be a positive integer' >&2; exit 2; }
export PATH="/usr/local/cuda-13.0/bin:$HOME/.cargo/bin:$PATH"
cd "$here"
sha256sum --check SHA256SUMS
cmake -S "$src/engine" -B "$src/engine/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$src/engine/build" --target dsgb10_rank dsw_convert engram_pack ring_test --parallel "$jobs"
cd "$src/frontend"
cargo test --locked -j "$jobs"
cargo build --locked --release -j "$jobs"
cd "$src"
sha256sum engine/build/server/dsgb10_rank frontend/target/release/dsfront
