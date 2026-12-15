#!/usr/bin/env python3
"""Check the pinned 1214 inputs and optionally pack a new directory of TP4 files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1] / "ds41f-4xgx10-switchless/engine"
CONVERT = ENGINE / "build/weights/dsw_convert"
PACK = ENGINE / "build/engram/engram_pack"
HASHMAP = ENGINE / "engram/py/make_hashmap_stdlib.py"
HASHMAP_SHA256 = "2405ae1d345ec2f76f637e2de71918060c2160f24bc7ed5a0e0ac4f9e123b02e"


def verify(checkpoint, manifest, plan=False):
    """Small files use the repository's Git blob IDs. LFS files use SHA-256."""
    files = manifest["files"]
    for name in files:
        if Path(name).is_absolute() or ".." in Path(name).parts or not (checkpoint/name).is_file():
            raise ValueError(f"Missing or invalid file {name}")
    for name, expected in files.items():
        path = checkpoint/name
        if plan and name.endswith(".safetensors"):
            continue
        if len(expected) == 40:
            digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        elif len(expected) == 64:
            digest = hashlib.sha256()
        else:
            raise ValueError(f"Invalid manifest hash for {name}")
        print("Checking", name, flush=True)
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{name} differs from {manifest['revision']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true", help="Check metadata and show partition sizes without hashing shard payloads")
    group.add_argument("--verify", action="store_true", help="Verify every model input without writing output")
    group.add_argument("--out", type=Path, help="New, non-existing directory for the packed files")
    a = parser.parse_args()
    checkpoint = a.checkpoint.resolve()
    if a.out and a.out.exists():
        parser.error("Output exists. Use a fresh directory to protect existing ranks.")
    if not a.verify and (not CONVERT.is_file() or not PACK.is_file()):
        parser.error("Run build.sh first")
    os.umask(0o077)
    manifest = json.loads((HERE/"snapshot.json").read_text())
    print(manifest["repo"], manifest["revision"], flush=True)
    verify(checkpoint, manifest, a.plan)
    if a.verify:
        print("All model inputs passed")
        return
    if a.plan:
        for rank in range(4):
            subprocess.run([CONVERT, "--ckpt", checkpoint, "--rank", str(rank), "--plan"], check=True)
        print("Plan only. Packing also checks the full contents of all shards.")
        return
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    hashmap = out/"engram_hashmap.bin"
    subprocess.run([sys.executable, HASHMAP, checkpoint, hashmap], check=True)
    if hashlib.sha256(hashmap.read_bytes()).hexdigest() != HASHMAP_SHA256:
        raise ValueError("Engram token map differs from the verified map")
    shutil.copyfile(checkpoint/"tokenizer.json", out/"tokenizer.json")
    for rank in range(4):
        dest = out/f"rank{rank}"
        dest.mkdir()
        subprocess.run([CONVERT, "--ckpt", checkpoint, "--rank", str(rank),
                        "--out", dest/f"rank{rank}.dsw"], check=True)
        subprocess.run([PACK, checkpoint, dest, str(rank)], check=True)
        shutil.copyfile(hashmap, dest/hashmap.name)
        for layer in (1, 14):
            file = dest/f"engram-l{layer}-r{rank}of4.bin"
            if file.stat().st_size == 0:
                raise ValueError(f"Empty shard {file}")
        print("Packed", dest, flush=True)
    (out/"COMPLETE").write_text(manifest["revision"]+"\n")
    print("Copy each rank directory to its corresponding machine before starting the service.")


if __name__ == "__main__":
    main()
