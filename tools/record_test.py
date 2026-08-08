#!/usr/bin/env python3
"""Run one test command and append its result to the benchmark ledger.

The wrapper records identity and timing, not command arguments or test output,
so prompts and accidental credentials are not copied into the repository.
"""

import argparse
import datetime as dt
from pathlib import Path
import subprocess
import time
import uuid


CSV_HEADER = (
    "run_id,timestamp,kind,name,commit,model,backend,quality,ssd_streaming,"
    "ctx_tokens,prefill_tokens,prefill_tps,gen_tokens,gen_tps,gen_first_ms,"
    "gen_steady_tokens,gen_steady_tps,kvcache_bytes,status,elapsed_seconds,"
    "command,notes\n"
)


def csv_field(value: object) -> str:
    text = str(value).replace('"', '""')
    return f'"{text}"'


def git_commit(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def ensure_csv(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        path.write_text(CSV_HEADER, encoding="utf-8")
        return
    with path.open("r", encoding="utf-8", newline="") as fp:
        first = fp.readline()
    if first != CSV_HEADER:
        raise SystemExit(f"{path}: incompatible benchmark ledger header")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="stable test name")
    parser.add_argument("--notes", default="", help="safe human-readable note")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.command[0] != "--":
        parser.error("provide the test command after --")
    command = args.command[1:]
    if not command:
        parser.error("test command is empty")

    root = args.root.resolve()
    csv_path = root / "BENCHMARKS.csv"
    md_path = root / "BENCHMARKS.md"
    ensure_csv(csv_path)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{run_id}-{uuid.uuid4().hex[:8]}"
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    commit = git_commit(root)
    started = time.monotonic()
    completed = subprocess.run(command, cwd=root)
    elapsed = time.monotonic() - started
    status = "passed" if completed.returncode == 0 else f"failed({completed.returncode})"
    command_name = Path(command[0]).name

    with csv_path.open("a", encoding="utf-8", newline="") as fp:
        fp.write(",".join(
            csv_field(value)
            for value in (
                run_id,
                timestamp,
                "test",
                args.name,
                commit,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                status,
                f"{elapsed:.3f}",
                command_name,
                args.notes,
            )
        ) + "\n")
    with md_path.open("a", encoding="utf-8") as fp:
        fp.write(
            f"\n### Test {run_id}: {args.name}\n\n"
            f"- commit: `{commit}`\n"
            f"- command: `{command_name}`\n"
            f"- status: **{status}**\n"
            f"- elapsed: `{elapsed:.3f}s`\n"
        )
        if args.notes:
            fp.write(f"- notes: {args.notes}\n")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
