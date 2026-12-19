# Flash-1214 concurrent serving on four GB10 nodes

This profile uses two 131,072-token slots, four 524,288-token slots and
four 1,048,576-token slots. The API output limit is 262,144 tokens, subject
to remaining context. The [original 16-slot profile](../README.md) is still
available.

## Results on December 18, 2026

These numbers compare the previous Fusion5 service with this profile on
the same four-node ring. Both launches used the slot layout above, a fresh
session table, 2 GiB of saved-session memory per rank and an isolated
2 GiB disk tier. The serving configuration uses 32 GiB of disk per rank.

| Short prompts | Original decode tok/s | New decode tok/s | Change | Original end-to-end tok/s | New end-to-end tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four clients | 199.86 | 209.88 | +5.0% | 180.12 | 189.30 |
| Eight clients | 266.44 | 296.63 | +11.33% | 239.49 | 264.21 |

Each engine handled six bursts per concurrency level. Each stream generated
192 tokens with greedy sampling. [Rank timings](bursts.csv) cover the
portion with the full batch active. End-to-end rates divide all output tokens
by summed wall time from the first request to the last stream finishing.
The largest observed pause between chunks increased from 202 to 260 ms
at four clients and from 367 to 412 ms at eight.

With 137,216 cached tokens per request, [end-to-end throughput](long.csv)
rose from 212.39 to 217.70 tok/s at eight clients and from 194.63 to
202.57 tok/s at ten. Priming the shared history took 13.13 seconds,
up from 12.84 seconds. This workload reuses a common prefix and does
not measure independent cold long prompts.

All 91 streams matched in prompt length, generated token count and content
digest. Each build had one launch for this comparison. Timing is sensitive
to arrival order, hardware and workload. The residual FP4 path changes
arithmetic relative to the original 16-slot profile and can change outputs.
The comparison here used that path on both builds.

The public build passed 50 Rust tests and its local configuration check.
The fleet tests used the same rank and frontend source with a private
launcher. The public recipe retains the repository's key-protected service
script, portable test paths and separate local state.

## Build and launch

Use the [prerequisites and model packing instructions](../README.md).
Run the following on rank 0 in a clean Git checkout. The build creates
`concurrent/build`, extracts the committed engine and frontend, applies the
[release patch](runtime.patch) there, compiles the CUDA rank and tests
and builds the Rust frontend. Run the parent build too if you need
its model converters. Existing compatible 1214 shards can be reused.

```bash
git clone https://github.com/aidendle94/deep-pico.git
cd deep-pico
R=./recipes/flash-1214/concurrent
STATE="$HOME/dsgb10/deep-pico-1214"
export FLEET="$STATE/fleet.conf"
umask 077
mkdir -p "$STATE"
JOBS=3 "$R/build.sh"
"$R/serve.sh" profile
python3 "$R/compare.py" --long
```

Prepare the tokenizer and weights as in the parent recipe. For a new fleet,
copy [fleet.example.conf](../fleet.example.conf) to `$FLEET` and replace
its example values with your own addresses, devices, paths and SSH targets.
Use the physical ring lock shared by all jobs on the hardware. Stop any
existing job before starting this one.

```bash
"$R/serve.sh" prepare
"$R/serve.sh" check
"$R/serve.sh" start
"$R/serve.sh" status
```

The launcher binds to loopback and requires the private key at
`$STATE/api-key`. The prepare command creates the key if absent and stages
the checked confidence file on the workers. It needs SSH access.
The check command validates local configuration. Validate RDMA connectivity
separately before the first launch.
The launcher keeps service state and spill files separate from the parent
recipe. Allow enough space on every node. Use `PICO_SPILL_GIB=2` to
match the benchmark's disk budget or `PICO_SPILL_GIB=0` to disable it.
Expect a cold cache after switching binaries. Keep the original conversation
history available to replay when a saved session cannot be reused.

- Set `PICO_NFS_RANK1=1` only for the rank-1 storage arrangement described
  in the parent recipe. Use `PICO_PORT` to change the port from 8210.
- Text works without a vision service. Set `PICO_VISION_ADDR` for an
  existing local encoder and `PICO_VISION_SOCKET` for a compatible
  distributed broker. Image limits are 110,000 rows per request and
  550,000 rows in flight.
- Prefix sharing is enabled for this single trusted deployment. Set
  `PICO_SHARED_PREFIX=0` before starting to disable it.
- Optional alternate weights require separate compatible shards and
  adequate memory. Set `PICO_UNBOUND_DIR` to the absolute directory
  containing `rank{rank}.dsw` on each rank. The `uncensored` header
  selects that variant for a request. Any authenticated client can
  request an installed variant. Keep this service private. No model
  weights, local key or real fleet configuration are included here.

## Reproduce and roll back

Start with a fresh benchmark session store. The command below submits
91 requests and saves timings and content digests. Omit `--long` for
only the 72 short requests. Without `--run` it prints the plan.

```bash
python3 "$R/compare.py" --run --long --out "$STATE/measurement.json"
"$R/serve.sh" stop
```

The client checks [the expected outputs](expected.json) and reports
end-to-end rates. Full-batch decode rates also need the rank-0
`serve: batch of` lines from the service log. Use a new output path
for every run. To roll back, stop this service and start the former
one with its original binaries, settings and saved-session directory.

## Implementation

The profile shards compressed attention state and saved sessions across
four ranks, reuses KV transfers within a session, skips unneeded attention
work for short prefixes, batches draft acceptance and overlaps MoE
communication with local computation. Compact scale metadata preserves
exceptions. No retraining was required.

A [separate GPU test](sparse.csv) tried a specialized up projection for
experts selected by up to four or eight rows. Both versions matched the
reference and were slower on all 18 timed shapes. Neither is enabled.

The `fork` rows in [long.csv](long.csv) tested reusing selected KV
entries across sessions with a common saved prefix. That trial passed
the output checks. At eight clients it delivered 217.43 tokens/s versus
217.70 for the candidate. At ten it delivered 198.02 versus 202.57.
The release omits this experiment and keeps the existing prefix cache.
