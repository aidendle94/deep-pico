# Flash-1214 on four DGX Sparks

For the newer ten-slot profile, see the [concurrent serving recipe](concurrent/). It uses four-way decode context parallelism, sharded saved sessions and a 262,144-token output cap. The instructions below reproduce the earlier 16-slot profile.

This is the December 15, 2026 recipe for [deep-pico](../../README.md). Run the commands in **Bash on rank 0**, the machine serving HTTP. The other three machines run ranks 1, 2 and 3. Use a dedicated service account on a trusted cluster.

The profile has 16 slots, four for larger requests, a 1,048,576-token context ceiling and a 131,072-token generation ceiling. A request needs room for both input and output. Sixteen slots do not guarantee sixteen simultaneous million-token requests. The launcher reserves 6 GiB per rank for sessions and disables disk spill.

## 1. Build on rank 0

Use four 128 GB GB10 systems with Linux, local NVMe for Engram, working RoCEv2, passwordless SSH from rank 0 to each worker and a shared ring lock for all jobs on this hardware. We used a 200 Gb/s RoCE switch and two PCI domains. This build targets `sm_121a`. On rank 0 install Git, CMake 3.28+, a C++20 compiler, `libibverbs-dev`, CUDA 13.0 under `/usr/local/cuda-13.0`, a recent Rust toolchain, Python 3.12, the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and rsync. Workers need the matching driver, RDMA runtime, rsync and SSH access. Keep home and project paths free of spaces.

```bash
git clone https://github.com/aidendle94/deep-pico.git
cd deep-pico
R=./recipes/flash-1214
S=./ds41f-4xgx10-switchless
STATE="$HOME/dsgb10/deep-pico-1214"
umask 077
JOBS=2 "$R/build.sh"
"$R/serve.sh" profile
python3 "$R/measure.py" --suite all --dry-run
```

Keep this shell open for the following steps. The build verifies the recipe checksums, builds the engine, converters and ring test, runs the Rust tests and builds the API server. The dry run prepares 263 requests without contacting the server.

## 2. Pin the model and pack it once

The [1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) is about 510 GB. Packing all ranks on rank 0 adds about 514 GB. Allow **at least 1.1 TB free** there for a fresh installation and about 130 GB per worker for its own files, plus free space for the OS and tools. If you already have this exact model in Hugging Face's cache, the download command can reuse it.

```bash
REV=1589ebaad349c28fa53ee02584ff0b48c1728522
CKPT=$(hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision "$REV")
python3 "$R/pack.py" "$CKPT" --plan
python3 "$R/pack.py" "$CKPT" --out "$STATE"
cat "$STATE/COMPLETE"
```

Expect 48 shards, 96,085 tensors and a 72.38 GiB weight file per rank, plus the two Engram tables and map. `--plan` checks metadata and reads headers. `--out` requires a new directory, checks every listed input in [snapshot.json](snapshot.json), repacks the existing weights without further quantization and writes `COMPLETE` only after all four ranks finish. `--verify` checks all inputs without packing. Keep an interrupted pack separate and use a fresh output directory on retry.

**Already serving 1214?** You can skip repacking if the four rank files and Engram tables came from this revision using the same converters. Make a private `$STATE` directory, copy the pinned `tokenizer.json` into it and point each rank at its existing files below. Never mix this checkpoint with 1017 shards. Keep the old installation intact for rollback.

## 3. Configure the four machines

```bash
export FLEET="$STATE/fleet.conf"
cp -n "$R/fleet.example.conf" "$FLEET"
```

Edit `$FLEET` before running anything over SSH. The [example](fleet.example.conf) uses documentation addresses. Replace all hostnames, SSH targets, IPs, RDMA devices, GID index and storage paths. On a switch, each rank uses its own address for both directions of each domain. Use the same physical ring lock as existing Pico jobs. The original [ring notes](../../ds41f-4xgx10-switchless/docs/ring.md) describe the different cabling for a direct ring.

```bash
"$R/serve.sh" prepare
"$R/serve.sh" check
```

`prepare` creates a private local API key if missing and copies the verified 5,536-byte draft confidence file to every rank over SSH. This file controls the draft length decision. The main model checks the proposed tokens. `check` validates the local binaries, tokenizer, key permissions, fleet syntax and local confidence file. It does not test connectivity or validate remote weights.

For a fresh pack with the example layout, copy each worker's directory from rank 0. Skip this step for pre-staged or custom paths. Use fresh destinations and verify that the SSH names point at the right workers.

```bash
(
  set -eu
  source "$S/engine/server/fleet.sh"
  fleet_load "$FLEET"
  test "$(cat "$STATE/COMPLETE")" = "$REV"
  for rank in 1 2 3; do
    worker=$(fleet_get "RANK${rank}_SSH")
    rsync -a --info=progress2 "$STATE/rank$rank/" "$worker:dsgb10/deep-pico-1214/rank$rank/"
  done
)
```

With no other jobs on the ring, check connectivity before loading the model. Inspect the rank logs for errors and mismatches.

```bash
"$S/engine/server/ring.sh" "$S/engine/comm/run4.sh" "$S/engine/build/comm/ring_test" --direct 2
```

## 4. Start and test the API

Stop any earlier service on this ring with **its own launcher** first. Keep just one service in control of all four GPUs.

```bash
"$R/serve.sh" start
"$R/serve.sh" status
```

Once the ranks are ready, run the single-request check. The endpoint is `http://127.0.0.1:8210/v1`, the model name is `deepseek-v4.1-flash` and the bearer key is stored in `$STATE/api-key` with mode 600. Use a tunnel for remote clients. Keep the key and fleet file private.

```bash
python3 "$R/measure.py"
python3 "$R/measure.py" --suite edits --users 8
```

The first command sends one request. On an idle cluster, use `python3 "$R/measure.py" --suite all` to issue 47 bursts with up to 32 requests. Start from empty sessions to measure cold timings. Repeating a test can reuse cached history. A nonzero exit or a mismatch means you should inspect the model revision, settings, tokenizer and logs before comparing speed.

### Options to set before starting

- **Storage.** Leave `PICO_NFS_RANK1` unset for local weights. We used `PICO_NFS_RANK1=1` because rank 1 exported the files for ranks 2 and 3. This option asks Linux to release clean file-cache pages after loading. It requires `rank1.dsw`, `rank2.dsw` and `rank3.dsw` in the same directory on rank 1. Configure those mounts separately. Keep Engram on local NVMe.
- **Prefix sharing.** The measurements enable it within one trusted deployment. Set `PICO_SHARED_PREFIX=0` to disable sharing across sessions. Use separate deployments for separate trust domains.
- **Vision.** The default is text only. For images, first set up the [vision dependencies](../../ds41f-4xgx10-switchless/docs/vision.md) and review the pinned checkpoint's Python code. Run `python3 "$S/tools/vision/vision_encoder.py" --model "$CKPT" --host 127.0.0.1 --port 18951` in its own environment, then start the API with `PICO_VISION_ADDR=127.0.0.1:18951`. The encoder runs separately and loads code from the checkpoint.
- **Port.** Set `PICO_PORT` and pass the same number to `measure.py --port`. The upstream supervisor reserves port 8888. The launcher keeps the listener on loopback.
- **Reproducing our settings.** The measured service had NFS and vision enabled. Compare the output of `PICO_NFS_RANK1=1 PICO_VISION_ADDR=127.0.0.1:18951 "$R/serve.sh" profile` with your installation. The `1017` value in `--encoding` names the chat format used with the 1214 tokenizer.

### Stop or roll back

Use `"$R/serve.sh" stop` and check `"$R/serve.sh" status`. If needed, restart your earlier installation with its original fleet, binaries and matching weights. The new logs are under `$STATE/service/logs`. Stop the separate vision process if you started one for this deployment.

## Reading the results

[performance.csv](performance.csv) contains 27 workload and concurrency combinations. The `exact` columns use the prior kernels with expert rerouting disabled and exact arithmetic at all batch sizes. The `private` columns are the candidate before deployment. The `public` columns measure the deployed endpoint from rank 0. Where available, `previous_service` records the earlier deployed profile, which changed some answers. The before and after tests used the same 1214 weights, precision, sampling parameters and output limits.

- **Throughput** divides summed completion tokens by summed burst duration. Queueing, prefill and streaming count. Median stream decode excludes the first token. Last TTFT measures the slowest first token in a burst, averaged over repeats.
- **Output checks** use [the synthetic prompts and reference hashes](replay.json). At temperature zero, `measure.py` checks input and output token counts and the SHA-256 of UTF-8 reasoning, a zero byte and the answer. It saves no response text. All 263 timed requests matched, with 75,753 output tokens in 344.58 s versus 395.63 s. The one-user 34K row uses an isolated repeat because another job overlapped the first timing. The original total retains that first timing.
- **Additional checks** covered 72 conversation turns and 15 image or text probes. Separately, we compared 168,322,560 FP32 vocabulary scores byte for byte across ordinary and wide shapes. The HTTP replay reproduces the timed subset only. These checks cover the tested inputs and lengths. They cannot establish identical behavior for every prompt, benchmark task quality or validate one million tokens.
- **Why gains vary.** Up to 16 short prompt segments share matrix operations while attention, positions and sampling remain separate. New turns reuse prefilled history and replay a decoder window. A paused answer resumes its own decode state. Copy speculation helps edits, ordered expert reductions preserve arithmetic, and command broadcasts use both branches of the ring. Distinct long prompts share little work. Expect small differences in short tests and slower results on some workloads.
