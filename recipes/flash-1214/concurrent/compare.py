"""Replay the four- and eight-client bursts and optional shared-context test on loopback."""

import argparse
import hashlib
import itertools
import json
import os
import threading
import time
import urllib.request
from concurrent import futures
from pathlib import Path


def burst(tag, sizes, length, port, key):
    barrier = threading.Barrier(len(sizes))

    def send(i):
        topic = (
            "Venus",
            "Saturn",
            "Mars",
            "Earth",
            "Neptune",
            "Mercury",
            "Uranus",
            "Jupiter",
            "Pluto",
            "Ceres",
        )[i]
        instruction = f"Write a detailed 1500 word essay about {topic}."
        if tag.startswith("code"):
            instruction = f"Implement a Python simulator of {topic}'s orbit with detailed tests and a CLI."
        if tag.startswith(("agent", "long", "ten")):
            instruction = (
                "Write a detailed implementation plan and test strategy for a durable job queue in Python.",
                "Implement a Python class that schedules jobs with exponential retry and jitter. Include tests.",
                "Write a Go implementation of a bounded queue with cancellation and a worker pool.",
                "Implement a Rust priority queue for a job scheduler with tests and comments.",
                "Write a Python CLI that streams JSONL job history, validates records and prints a summary.",
                "Write a Python module for parsing git patch headers with unit tests.",
                "Implement a Rust parser for a simple markdown table with escaped separators.",
                "Implement a multi-threaded file checksum tool in C++ with sample inputs.",
                "Implement a Go command line program to query SQLite with pagination.",
                "Write a Python CLI to compare two JSON documents with a recursive diff.",
            )[i]
        prompt = (
            f"Job {tag}-{i}. Ignore filler."
            + " apples pears" * sizes[i]
            + " "
            + instruction
        )
        if tag.startswith(("prime", "long", "ten")):
            prompt = (
                "Context 1218."
                + " apples pears" * 45900
                + "\nEnd of context. "
                + prompt
            )
        cap = length
        data = {
            "model": "deepseek-v4.1-flash",
            "stream": True,
            "temperature": 0,
            "seed": 501 + i,
            "max_tokens": cap,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False},
            "messages": [{"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(data).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        barrier.wait(10)
        start = time.monotonic()
        parts, times, usage = [], [], {}
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            request, timeout=360
        ) as response:
            for line in response:
                if line.strip() == b"data: [DONE]":
                    break
                if not line.startswith(b"data: "):
                    continue
                evt = json.loads(line[6:])
                usage = evt.get("usage") or usage
                for choice in evt["choices"]:
                    delta = choice["delta"]
                    part = delta.get("content") or delta.get("reasoning_content")
                    if part:
                        parts.append(part)
                        times.append(time.monotonic())
            else:
                raise RuntimeError("incomplete response")
        assert times and usage["completion_tokens"] == cap, (tag, i, usage)
        return {
            "start": start,
            "first": times[0],
            "last": times[-1],
            "gap": max((y - x for x, y in itertools.pairwise(times)), default=0),
            "prompt": usage["prompt_tokens"],
            "tokens": usage["completion_tokens"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "digest": hashlib.sha256("".join(parts).encode()).hexdigest(),
        }

    with futures.ThreadPoolExecutor(len(sizes)) as pool:
        rows = list(pool.map(send, range(len(sizes))))
    origin = min(x["start"] for x in rows)
    first = max(x["first"] for x in rows) - origin
    end = max(x["last"] for x in rows) - origin
    gap = max(x["gap"] for x in rows)
    rate = sum(x["tokens"] for x in rows) / end
    print(
        f"{tag:12} all_first={first:.3f} done={end:.3f} max_gap={gap:.3f} output/s={rate:.2f}",
        flush=True,
    )
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=int(os.getenv("PICO_PORT", "8210")))
    cli.add_argument(
        "--key-file", type=Path, default=Path.home() / "dsgb10/deep-pico-1214/api-key"
    )
    cli.add_argument(
        "--out",
        type=Path,
        help="new JSON file for per-stream timings and content hashes",
    )
    cli.add_argument(
        "--long",
        action="store_true",
        help="also prime 138k tokens and issue warm bursts",
    )
    cli.add_argument(
        "--run", action="store_true", help="send the requests, otherwise print the plan"
    )
    args = cli.parse_args()
    if not 1 <= args.port <= 65535 or not __debug__:
        cli.error("Use a valid port and enable assertions")
    four = [(case, 4, 192) for case in ("agent4", "code4", "text4")]
    cases = (
        four
        + [
            (case, 8, 192)
            for case in ("agent", "code", "text", "agent2", "code2", "text2")
        ]
        + four
    )
    if args.long:
        cases.extend([("prime", 1, 5), ("long", 8, 160), ("ten", 10, 160)])
    if not args.run:
        for case, n, length in cases:
            print(case, n, length)
        return
    if not args.out or args.out.exists():
        cli.error("choose a new output file")
    key = args.key_file.read_text().strip()
    if not key:
        cli.error("empty API key")
    ref = json.loads(Path(__file__).with_name("expected.json").read_text())
    data = []
    for case, n, length in cases:
        rows = burst(case, [50] * n, length, args.port, key)
        if [(r["prompt"], r["tokens"], r["digest"]) for r in rows] != [
            tuple(r) for r in ref[case]
        ]:
            raise ValueError(f"unexpected output in {case}")
        if case in ("long", "ten") and any(r["cached"] < 131072 for r in rows):
            raise ValueError(f"insufficient prefix reuse for {case}")
        data.append({"case": case, "streams": rows})
    with args.out.open("x") as f:
        json.dump(data, f, indent=2)
    print("Matched", sum(len(b["streams"]) for b in data), "streams")


if __name__ == "__main__":
    main()
