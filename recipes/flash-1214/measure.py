#!/usr/bin/env python3
"""Replay synthetic 1214 requests against the local Pico API. No responses are saved."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import sys
import threading
from urllib.error import URLError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ds41f-4xgx10-switchless/bench"))
from bench import post_stream


def payloads(prompts, burst):
    context = "".join(
        f"def example_{j}(xs):\n    return sum(x ** 2 for x in xs if x > {j})\n"
        for j in range(burst["lines"])
    )
    for i, request in enumerate(burst["requests"]):
        prompt = prompts[request["task"]]
        content = f"Job {request['job']}.\n{context}\nTask {i}. {prompt}"
        yield {
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": burst["limit"],
            "temperature": 0,
            "chat_template_kwargs": {"thinking": burst["thinking"]},
        }


def verify(result, expected):
    usage = result.get("usage") or {}
    if not result.get("t_first") or not usage.get("completion_tokens"):
        raise ValueError("No streamed tokens or no final token usage")
    digest = hashlib.sha256((result["reasoning"] + "\0" + result["text"]).encode()).hexdigest()
    return (digest == expected["sha256"] and
            all(usage.get(k) == expected[k] for k in ("prompt_tokens", "completion_tokens")))


def run(url, key, bodies, expected):
    users = len(bodies)
    barrier = threading.Barrier(users, timeout=60)

    def send(body):
        barrier.wait()
        return post_stream(url, key, body, timeout=600)

    with ThreadPoolExecutor(max_workers=users) as pool:
        rows = list(pool.map(send, bodies))
    bad = [i for i, (r, e) in enumerate(zip(rows, expected)) if not verify(r, e)]
    wall = max(r["t1"] for r in rows) - min(r["t0"] for r in rows)
    tokens = sum(r["usage"]["completion_tokens"] for r in rows)
    cached = sum((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0) for r in rows)
    last = max(r["ttft"] for r in rows)
    decode = statistics.median(
        (r["usage"]["completion_tokens"] - 1) / max(1e-5, r["t1"] - r["t_first"]) for r in rows
    )
    print(f"{tokens / wall:6.1f} tok/s  median stream decode {decode:5.1f} tok/s  "
          f"last TTFT {last:6.3f}s  cached {cached}  mismatches {bad}", flush=True)
    return tokens, wall, len(bad)


def main():
    fixture = json.loads((HERE / "replay.json").read_text())
    suites = sorted({b["suite"] for b in fixture["bursts"]})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["smoke", "all", *suites], default="smoke",
                        help="smoke sends one request, all sends 263 in bursts of up to 32")
    parser.add_argument("--users", type=int, help="Restrict to bursts with this concurrency")
    parser.add_argument("--port", type=int, default=8210)
    parser.add_argument("--key-file", type=Path, default=Path.home() / "dsgb10/deep-pico-1214/api-key")
    parser.add_argument("--dry-run", action="store_true", help="Assemble the requests offline")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    bursts = fixture["bursts"]
    if args.suite == "smoke":
        bursts = bursts[:1]
    elif args.suite != "all":
        bursts = [b for b in bursts if b["suite"] == args.suite]
    if args.users is not None:
        bursts = [b for b in bursts if len(b["requests"]) == args.users]
    if not bursts:
        parser.error("No recorded bursts for that concurrency and suite")
    url = f"http://127.0.0.1:{args.port}/v1"
    if not args.dry_run:
        key = args.key_file.read_text().strip()
        if not key:
            parser.error("The API key file is empty")
    count = tokens = mismatches = 0
    elapsed = 0.0
    for b in bursts:
        bodies = list(payloads(fixture["prompts"], b))
        count += len(bodies)
        if args.dry_run:
            tokens += sum(r["completion_tokens"] for r in b["requests"])
            continue
        print(f"{b['suite']:10s} users={len(bodies):2d}  ", end="", flush=True)
        n, wall, bad = run(url, key, bodies, b["requests"])
        tokens += n
        elapsed += wall
        mismatches += bad
    if args.dry_run:
        print(f"Prepared {count} requests in {len(bursts)} bursts, {tokens} expected completion tokens")
    else:
        print(f"{count} requests, {tokens} tokens, {elapsed:.2f}s, {tokens/elapsed:.1f} tok/s, "
              f"{mismatches} mismatches")
    return 1 if mismatches else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, URLError, threading.BrokenBarrierError) as exc:
        sys.exit(str(exc))
