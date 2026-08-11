#!/usr/bin/env python3
"""Plan and evaluate reproducible DeepSeek Flash quantization candidates.

The ``plan`` command generates shell-free quantizer argv vectors and can, when
explicitly requested, run only the quantizer's metadata/header dry-run.  The
``evaluate`` command consumes JSONL results produced by later quality and speed
gates.  It never treats missing runtime evidence as a zero or as acceptance.

No command in this tool launches inference.  GPU quality and throughput gates
remain external because candidate acceptance needs the real ds4 runtime.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryFile
from typing import Any, Iterable, Mapping


PROFILE_FIELDS = (
    "experts",
    "routed_w2",
    "attention_proj",
    "attention",
    "shared",
    "output",
    "dense",
)
PROFILE_OPTIONS = {
    "experts": "--experts",
    "routed_w2": "--routed-w2",
    "attention_proj": "--attention-proj",
    "attention": "--attention",
    "shared": "--shared",
    "output": "--output",
    "dense": "--dense",
}
SUPPORTED_TYPES = frozenset(
    {
        "f16",
        "f32",
        "bf16",
        "q8_0",
        "q8_k",
        "q4_k",
        "q2_k",
        "iq2_xxs",
    }
)
MANIFEST_KEYS = (
    "routed_slot_bytes_unpadded",
    "routed_slot_bytes_padded",
    "bytes_unpadded",
    "bytes_padded",
)
RESULT_FIELDS = (
    "avg_nll",
    "first_match",
    "avg_lcp",
    "prefill_tps",
    "gen_tps",
)
PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class CandidateError(ValueError):
    """Input or evidence cannot be accepted by the planner."""


@dataclass(frozen=True)
class CandidateProfile:
    name: str
    purpose: str
    values: Mapping[str, str]


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CandidateError(f"{field} must be a non-empty string")
    return value.strip()


def load_profiles(path: Path) -> list[CandidateProfile]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateError(f"cannot read profile file {path}: {exc}") from exc

    if isinstance(raw, dict):
        profiles_raw = raw.get("profiles")
        if raw.get("schema_version") != 1:
            raise CandidateError(f"{path}: schema_version must be 1")
    else:
        profiles_raw = raw
    if not isinstance(profiles_raw, list) or not profiles_raw:
        raise CandidateError(f"{path}: profiles must be a non-empty list")

    profiles: list[CandidateProfile] = []
    names: set[str] = set()
    allowed = {"name", "purpose", *PROFILE_FIELDS}
    for index, item in enumerate(profiles_raw):
        if not isinstance(item, dict):
            raise CandidateError(f"{path}: profile {index} is not an object")
        unknown = sorted(set(item) - allowed)
        if unknown:
            raise CandidateError(
                f"{path}: profile {index} has unknown fields: {', '.join(unknown)}"
            )
        name = _require_string(item.get("name"), f"{path}: profile {index}.name")
        if not PROFILE_NAME.fullmatch(name):
            raise CandidateError(
                f"{path}: profile name {name!r} contains unsafe path characters"
            )
        if name in names:
            raise CandidateError(f"{path}: duplicate profile name {name}")
        names.add(name)
        purpose = str(item.get("purpose", "")).strip()
        values: dict[str, str] = {}
        for field in PROFILE_FIELDS:
            value = _require_string(
                item.get(field), f"{path}: profile {name}.{field}"
            ).lower()
            if value not in SUPPORTED_TYPES:
                allowed_types = ", ".join(sorted(SUPPORTED_TYPES))
                raise CandidateError(
                    f"{path}: profile {name}.{field} has unsupported type {value!r}; "
                    f"choose one of {allowed_types}"
                )
            values[field] = value
        profiles.append(CandidateProfile(name=name, purpose=purpose, values=values))
    return profiles


def select_profiles(
    profiles: Iterable[CandidateProfile], requested: list[str]
) -> list[CandidateProfile]:
    profiles = list(profiles)
    if not requested:
        return profiles
    by_name = {profile.name: profile for profile in profiles}
    missing = [name for name in requested if name not in by_name]
    if missing:
        raise CandidateError(f"unknown candidate profile(s): {', '.join(missing)}")
    return [by_name[name] for name in requested]


def output_path(output_dir: Path, profile: CandidateProfile) -> Path:
    return output_dir / f"{profile.name}.gguf"


def build_argv(
    profile: CandidateProfile,
    *,
    quantizer: Path,
    hf: Path,
    template: Path,
    imatrix: Path | None,
    output: Path | None,
    dry_run: bool,
    imatrix_strict: bool,
    threads: int,
) -> list[str]:
    argv = [
        str(quantizer),
        "--hf",
        str(hf),
        "--template",
        str(template),
    ]
    if output is not None:
        argv.extend(("--out", str(output)))
    if dry_run:
        argv.append("--dry-run")
    if imatrix is not None:
        argv.extend(("--imatrix", str(imatrix)))
    if imatrix_strict:
        argv.append("--imatrix-strict")
    for field in PROFILE_FIELDS:
        argv.extend((PROFILE_OPTIONS[field], profile.values[field]))
    if threads <= 0:
        raise CandidateError("threads must be positive")
    argv.extend(("--threads", str(threads)))
    return argv


def _parse_numeric_line(lines: Iterable[str], key: str) -> int | None:
    pattern = re.compile(rf"^{re.escape(key)}:\s*([0-9]+)\s*$")
    for line in lines:
        match = pattern.match(line.strip())
        if match:
            return int(match.group(1))
    return None


def parse_manifest_output(stdout: str) -> dict[str, Any]:
    lines = stdout.splitlines()
    manifest: str | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("precision_manifest:"):
            manifest = stripped.split(":", 1)[1].strip()
            break
        if stripped.startswith("precision_manifest="):
            manifest = stripped.split("=", 1)[1].strip()
            break
    if not manifest:
        raise CandidateError("dry-run output has no precision_manifest")
    fields: dict[str, str] = {}
    for item in manifest.split(";"):
        key, separator, value = item.partition("=")
        if separator:
            fields[key] = value
    parsed: dict[str, Any] = {
        "precision_manifest": manifest,
        "imatrix": fields.get("imatrix", "unknown"),
        "manifest_fields": fields,
    }
    for key in MANIFEST_KEYS:
        value = fields.get(key)
        if value is None or not value.isdigit() or int(value) <= 0:
            raise CandidateError(f"precision manifest has invalid {key}")
        parsed[key] = int(value)
    for key in (
        "tensor_bytes_unpadded",
        "tensor_bytes_padded",
        "approx_file_bytes",
        "n_tensors",
        "meta_bytes",
        "type_changes",
    ):
        value = _parse_numeric_line(lines, key)
        if value is not None:
            parsed[key] = value
    for key in ("tensor_bytes_unpadded", "tensor_bytes_padded", "approx_file_bytes"):
        if not isinstance(parsed.get(key), int) or parsed[key] <= 0:
            raise CandidateError(f"dry-run output has invalid {key}")
    return parsed


def _tail_file(stream: Any, limit: int = 120, max_bytes: int = 16_384) -> list[str]:
    stream.flush()
    stream.seek(0, 2)
    size = stream.tell()
    stream.seek(max(0, size - max_bytes))
    text = stream.read().decode("utf-8", errors="replace")
    lines = text.splitlines()[-limit:]
    if size > max_bytes:
        return ["[tail truncated]", *lines]
    return lines


def plan_candidates(args: argparse.Namespace) -> list[dict[str, Any]]:
    profiles = select_profiles(load_profiles(args.profile_file), args.candidate)
    output_dir = args.output_dir.resolve()
    records: list[dict[str, Any]] = []
    for profile in profiles:
        output = output_path(output_dir, profile)
        argv = build_argv(
            profile,
            quantizer=args.quantizer,
            hf=args.hf,
            template=args.template,
            imatrix=args.imatrix,
            output=None,
            dry_run=True,
            imatrix_strict=args.imatrix_strict,
            threads=args.threads,
        )
        materialize_argv = build_argv(
            profile,
            quantizer=args.quantizer,
            hf=args.hf,
            template=args.template,
            imatrix=args.imatrix,
            output=output,
            dry_run=False,
            imatrix_strict=args.imatrix_strict,
            threads=args.threads,
        )
        record: dict[str, Any] = {
            "schema_version": 1,
            "name": profile.name,
            "purpose": profile.purpose,
            "profile": dict(profile.values),
            "dry_run_argv": argv,
            "dry_run_command": shlex.join(argv),
            "materialize_argv": materialize_argv,
            "materialize_command": shlex.join(materialize_argv),
            "output": str(output),
            "status": "planned",
        }
        if args.run_dry_run:
            try:
                with TemporaryFile() as stdout_log, TemporaryFile() as stderr_log:
                    completed = subprocess.run(
                        argv,
                        check=False,
                        stdout=stdout_log,
                        stderr=stderr_log,
                    )
                    stdout_tail = _tail_file(stdout_log)
                    stderr_tail = _tail_file(stderr_log)
                record["status"] = "dry_run_passed" if completed.returncode == 0 else "dry_run_failed"
                record["returncode"] = completed.returncode
                record["stdout_tail"] = stdout_tail
                record["stderr_tail"] = stderr_tail
                if completed.returncode == 0:
                    try:
                        record["manifest"] = parse_manifest_output("\n".join(stdout_tail))
                    except CandidateError as exc:
                        record["status"] = "dry_run_invalid"
                        record["parse_error"] = str(exc)
            except OSError as exc:
                record["status"] = "dry_run_failed"
                record["error"] = str(exc)
        records.append(record)
    return records


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateError(f"cannot read JSON {path}: {exc}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CandidateError(f"cannot read result file {path}: {exc}") from exc
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CandidateError(f"{path}:{number}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise CandidateError(f"{path}:{number}: result is not an object")
        records.append(value)
    return records


def evaluate_record(
    record: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    max_nll_delta: float,
    min_first_match: int,
    min_avg_lcp: float,
    min_prefill_ratio: float,
    min_gen_ratio: float,
) -> dict[str, Any]:
    result = dict(record)
    result["status"] = "incomplete"
    missing = [field for field in RESULT_FIELDS if field not in record]
    if missing:
        result["missing"] = missing
        return result
    for field in RESULT_FIELDS:
        if (
            not isinstance(record[field], (int, float))
            or isinstance(record[field], bool)
            or not math.isfinite(float(record[field]))
        ):
            result["missing"] = [field]
            return result
    if not isinstance(record["first_match"], int) or isinstance(record["first_match"], bool):
        result["missing"] = ["first_match"]
        return result
    baseline_missing = [field for field in RESULT_FIELDS if field not in baseline]
    if baseline_missing:
        raise CandidateError(
            "baseline is missing required fields: " + ", ".join(baseline_missing)
        )
    for field in RESULT_FIELDS:
        if (
            not isinstance(baseline[field], (int, float))
            or isinstance(baseline[field], bool)
            or not math.isfinite(float(baseline[field]))
        ):
            raise CandidateError(f"baseline field {field} is not a finite number")
    if not isinstance(baseline["first_match"], int) or isinstance(baseline["first_match"], bool):
        raise CandidateError("baseline field first_match must be an integer")
    if float(baseline["prefill_tps"]) <= 0 or float(baseline["gen_tps"]) <= 0:
        raise CandidateError("baseline prefill_tps and gen_tps must be positive")
    result["nll_delta"] = float(record["avg_nll"]) - float(baseline["avg_nll"])
    result["prefill_ratio"] = float(record["prefill_tps"]) / float(baseline["prefill_tps"])
    result["gen_ratio"] = float(record["gen_tps"]) / float(baseline["gen_tps"])
    quality_reasons: list[str] = []
    if result["nll_delta"] > max_nll_delta:
        quality_reasons.append("nll_delta")
    if int(record["first_match"]) < min_first_match:
        quality_reasons.append("first_match")
    if float(record["avg_lcp"]) < min_avg_lcp:
        quality_reasons.append("avg_lcp")
    if quality_reasons:
        result["status"] = "rejected_quality"
        result["reasons"] = quality_reasons
        return result
    speed_reasons: list[str] = []
    if result["prefill_ratio"] < min_prefill_ratio:
        speed_reasons.append("prefill_tps")
    if result["gen_ratio"] < min_gen_ratio:
        speed_reasons.append("gen_tps")
    if speed_reasons:
        result["status"] = "rejected_speed"
        result["reasons"] = speed_reasons
        return result
    result["status"] = "accepted"
    return result


def evaluate_candidates(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.max_nll_delta < 0:
        raise CandidateError("max-nll-delta must be non-negative")
    if args.min_first_match < 0 or args.min_avg_lcp < 0:
        raise CandidateError("quality floors must be non-negative")
    if args.min_prefill_ratio <= 0 or args.min_gen_ratio <= 0:
        raise CandidateError("speed ratios must be positive")
    baseline = _read_json(args.baseline)
    if not isinstance(baseline, dict):
        raise CandidateError("baseline JSON must be an object")
    records = _read_jsonl(args.results)
    return [
        evaluate_record(
            record,
            baseline,
            max_nll_delta=args.max_nll_delta,
            min_first_match=args.min_first_match,
            min_avg_lcp=args.min_avg_lcp,
            min_prefill_ratio=args.min_prefill_ratio,
            min_gen_ratio=args.min_gen_ratio,
        )
        for record in records
    ]


def write_json(value: Any, path: Path | None) -> None:
    text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if path is None:
        sys.stdout.write(text)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def write_tsv(records: list[dict[str, Any]], path: Path) -> None:
    keys = [
        "name",
        "status",
        "avg_nll",
        "nll_delta",
        "first_match",
        "avg_lcp",
        "prefill_tps",
        "prefill_ratio",
        "gen_tps",
        "gen_ratio",
        "routed_slot_bytes_padded",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        fp.write("\t".join(keys) + "\n")
        for record in records:
            manifest = record.get("manifest", {})
            if not isinstance(manifest, dict):
                manifest = {}
            values = [record.get(key, manifest.get(key, "")) for key in keys]
            fp.write("\t".join(str(value) for value in values) + "\n")


def add_common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile-file", type=Path, required=True)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--quantizer", type=Path, default=Path("./gguf-tools/deepseek4-quantize"))
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--imatrix-strict", action="store_true")
    parser.add_argument("--threads", type=int, default=8)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="generate candidate quantizer plans")
    add_common_paths(plan)
    plan.add_argument("--output-dir", type=Path, default=Path("/tmp/ds4-candidates"))
    plan.add_argument("--candidate", action="append", default=[])
    plan.add_argument(
        "--run-dry-run",
        action="store_true",
        help="run quantizer metadata dry-runs; never launches inference",
    )
    plan.add_argument("--json-out", type=Path)
    plan.add_argument("--tsv-out", type=Path)

    evaluate = subparsers.add_parser("evaluate", help="classify recorded candidate evidence")
    evaluate.add_argument("--results", type=Path, required=True, help="JSONL runtime result records")
    evaluate.add_argument("--baseline", type=Path, required=True, help="JSON baseline result")
    evaluate.add_argument("--max-nll-delta", type=float, required=True)
    evaluate.add_argument("--min-first-match", type=int, required=True)
    evaluate.add_argument("--min-avg-lcp", type=float, required=True)
    evaluate.add_argument("--min-prefill-ratio", type=float, required=True)
    evaluate.add_argument("--min-gen-ratio", type=float, required=True)
    evaluate.add_argument("--json-out", type=Path)
    evaluate.add_argument("--tsv-out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "plan":
            records = plan_candidates(args)
        else:
            records = evaluate_candidates(args)
        write_json(records, args.json_out)
        if args.tsv_out is not None:
            write_tsv(records, args.tsv_out)
        return 0
    except CandidateError as exc:
        print(f"quantize-candidate-search: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
