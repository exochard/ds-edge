#!/usr/bin/env python3
"""Validate and convert a Meta Llama 3.3 source checkout.

The script is intentionally conservative: it never removes partial shards and
will not start a multi-hour conversion until every expected safetensors shard
is present and non-empty.  Conversion and quantization are separate stages so
the F16 GGUF remains available as an audit artifact.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


SHARD_RE = re.compile(r"model-(\d{5})-of-(\d{5})\.safetensors$")


def shard_status(source: Path) -> tuple[int, int, list[Path]]:
    found: dict[int, Path] = {}
    total = 0
    for path in source.glob("model-*-of-*.safetensors"):
        match = SHARD_RE.match(path.name)
        if not match:
            continue
        index, declared = int(match.group(1)), int(match.group(2))
        total = max(total, declared)
        if path.stat().st_size:
            found[index] = path
    missing = [source / f"model-{i:05d}-of-{total:05d}.safetensors"
               for i in range(1, total + 1) if i not in found]
    return total, len(found), missing


def check_source(source: Path) -> int:
    config = source / "config.json"
    if not config.is_file():
        print(f"source check: missing {config}", file=sys.stderr)
        return 1
    try:
        data = json.loads(config.read_text())
    except (OSError, ValueError) as exc:
        print(f"source check: invalid config.json: {exc}", file=sys.stderr)
        return 1
    if data.get("model_type") != "llama":
        print("source check: config.json is not a Llama model", file=sys.stderr)
        return 1
    total, present, missing = shard_status(source)
    print(f"source: {source}")
    print(f"architecture: {data.get('model_type')} layers={data.get('num_hidden_layers')} "
          f"hidden={data.get('hidden_size')} heads={data.get('num_attention_heads')} "
          f"kv_heads={data.get('num_key_value_heads')}")
    print(f"safetensors: {present}/{total} complete")
    if total == 0:
        print("source check: no model safetensors shards found", file=sys.stderr)
        return 2
    if missing:
        print("missing or still-empty shards:")
        for path in missing:
            print(f"  {path.name}")
        return 2
    return 0


def run_checked(argv: list[str]) -> None:
    print("+", " ".join(map(str, argv)), flush=True)
    subprocess.run(argv, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("gguf/llama33"))
    parser.add_argument("--convert-script", type=Path,
                        default=Path("/home/peppe/.local/share/llama-convert/convert_hf_to_gguf.py"))
    parser.add_argument("--quantize", type=Path, default=Path("/usr/bin/llama-quantize"))
    parser.add_argument("--quant-type", default="Q4_K_M")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rc = check_source(args.source)
    if rc != 0 or args.check_only:
        return rc
    if not args.convert_script.is_file():
        print(f"conversion script not found: {args.convert_script}", file=sys.stderr)
        return 1
    if shutil.which(str(args.quantize)) is None and not args.quantize.is_file():
        print(f"quantizer not found: {args.quantize}", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    f16 = args.out_dir / "Llama-3.3-70B-Instruct-f16.gguf"
    quant = args.out_dir / f"Llama-3.3-70B-Instruct-{args.quant_type}.gguf"
    convert = [args.python, str(args.convert_script), str(args.source), "--outfile", str(f16), "--outtype", "f16"]
    quantize = [str(args.quantize), str(f16), str(quant), args.quant_type]
    if args.dry_run:
        print("planned conversion:", " ".join(convert))
        print("planned quantization:", " ".join(quantize))
        return 0
    run_checked(convert)
    run_checked(quantize)
    print(f"created {quant}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
