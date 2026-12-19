# deep-pico

**[Four-node concurrent serving recipe](recipes/flash-1214/concurrent/)** · December 18, 2026

On the same ten-slot layout, aggregate decode improved from 199.86 to 209.88 tokens/s with four clients and from 266.44 to 296.63 tokens/s with eight. All 91 benchmark streams matched. The [results and tradeoffs](recipes/flash-1214/concurrent/#results-on-december-18-2026) include warm long contexts and streaming pauses. The earlier 16-slot profile remains available below.

Serve **DeepSeek-V4.1-Flash-1214** on four NVIDIA DGX Spark (GB10) machines. This fork adds a 16-slot serving profile, batches short prompts, reuses matching prompt prefixes and verifies speculative tokens with the main model.

**[Build and serve on four Sparks](recipes/flash-1214/)** · [Measured results](recipes/flash-1214/performance.csv) · [Replay the tests](recipes/flash-1214/measure.py) · [Upstream README](UPSTREAM.md)

## What changed for users

On December 15, 2026, the service generated 75,753 tokens across 263 requests in **344.58 seconds**, down from 395.63 seconds with the same model and exact reference settings. That gives **14.8% more throughput** across this mix. All 263 replies matched the reference reasoning and answer hashes and token counts.

| Workload | Concurrent requests | Reference tok/s | deep-pico tok/s | Last stream to first token |
|---|---:|---:|---:|---:|
| General writing and code | 1 | 112.7 | 111.1 | 0.137 → 0.133 s |
| Edits and reviews on held-out files | 1 | 184.6 | 194.6 | 0.197 → 0.192 s |
| New Python code | 16 | 342.1 | 403.2 | 2.459 → 0.438 s |
| Python file edits | 16 | 418.1 | 518.6 | 3.318 → 1.163 s |
| Reasoning enabled | 16 | 254.8 | 283.2 | 2.557 → 0.473 s |
| Shared 9.65K-token prefix | 16 | 85.3 | 225.5 | 16.989 → 2.127 s |
| Distinct 34.45K-token prompts | 4 | 29.7 | 30.0 | 13.806 → 13.710 s |

Rates are **combined** output tokens divided by elapsed time, including queueing and prefill. The last column shows how long it took every stream to receive its first token. Short runs fluctuate. Single-user general generation was slightly slower.

The reference uses the earlier kernels with exact arithmetic across batch sizes and expert rerouting disabled. Our previous service took a shortcut that changed all 56 batched general replies. At 16 users it reached 308.0 tok/s on that task, compared with 256.9 for the exact reference and 277.4 for this release. See [the measurement notes](recipes/flash-1214/#reading-the-results) for the scope of the comparison.

## Start here

On rank 0, build the engine and preview the test suite without making any requests.

```bash
git clone https://github.com/aidendle94/deep-pico.git
cd deep-pico
./recipes/flash-1214/build.sh
python3 recipes/flash-1214/measure.py --suite all --dry-run
```

Then [download and pack the pinned checkpoint, configure the fleet and start the service](recipes/flash-1214/). Keep the private configuration and key outside the checkout. The launcher listens on `127.0.0.1:8210` by default. Model weights are downloaded separately. This profile runs without a loop adapter and keeps the checkpoint's native precision.

## Credits

This is a fork of [Patrick Moorhead’s Pico](https://github.com/Picom-code/pico-dgx-ds4) on top of [Andy Shu’s dsgx10](https://github.com/blaesus/dsgx10). Their engine, frontend, communication layer and speculative decoder are the starting point for these changes. The [original project notes](UPSTREAM.md) cover earlier checkpoints and profiles. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution and third-party material.
