#!/usr/bin/env python3
"""Run a reproducible llama.cpp HTTP baseline with resource telemetry."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(base: str, endpoint: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + endpoint, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read())


def rss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, OSError, ValueError):
        pass
    return 0


def gpu_bytes() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
        return sum(int(line.strip()) for line in out.splitlines() if line.strip()) * 1024 * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", default="Answer in one concise sentence: what is mmap?")
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--output", type=Path, default=Path("/tmp/llama-baseline.json"))
    parser.add_argument("--ngl", type=int, default=99)
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    command = ["llama-server", "-m", str(args.model), "-c", str(args.ctx),
               "-n", str(args.tokens), "-ngl", str(args.ngl),
               "--port", str(args.port), "--host", "127.0.0.1",
               "--no-webui"]
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, text=True)
    samples: list[dict] = []
    stop = threading.Event()

    def monitor() -> None:
        while not stop.is_set():
            samples.append({"t": time.monotonic(), "rss": rss_bytes(proc.pid),
                            "vram": gpu_bytes()})
            stop.wait(0.5)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        for _ in range(600):
            try:
                request(base, "/health")
                break
            except (urllib.error.URLError, TimeoutError):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited before becoming healthy")
                time.sleep(0.5)
        else:
            raise RuntimeError("llama-server health timeout")
        result = request(base, "/completion", {
            "prompt": args.prompt, "n_predict": args.tokens,
            "temperature": 0.0, "top_k": 1, "cache_prompt": False,
            "stream": False,
        })
    finally:
        stop.set()
        thread.join(timeout=2)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    elapsed = time.monotonic() - started
    output = {"command": command, "prompt": args.prompt, "result": result,
              "elapsed_seconds": elapsed, "peak_rss_bytes": max((x["rss"] for x in samples), default=0),
              "peak_vram_bytes": max((x["vram"] for x in samples), default=0),
              "telemetry": samples}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: output[k] for k in ("elapsed_seconds", "peak_rss_bytes", "peak_vram_bytes")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
