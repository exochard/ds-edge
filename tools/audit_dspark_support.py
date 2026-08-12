#!/usr/bin/env python3
"""Audit a DSpark support GGUF without loading CUDA or tensor payloads.

The audit is deliberately stricter than a filename check.  It validates the
GGUF header, metadata contract, tensor directory, offsets, known tensor
families, stage coverage, expert count, and non-overlapping payload bounds.
Runtime acceptance still requires the existing DSpark fixtures and quality /
throughput gates.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any


MAX_STRING_BYTES = 1 << 20
MAX_ARRAY_ITEMS = 1 << 20
MAX_TENSORS = 1 << 20
MAX_DIMS = 8
MAX_METADATA_DEPTH = 8
UINT64_MAX = (1 << 64) - 1

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPES = {
    # type id: (block element count, bytes per block)
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    8: (32, 34),     # Q8_0
    10: (256, 84),   # Q2_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    30: (1, 2),      # BF16
    39: (32, 17),    # MXFP4
}

EXPECTED_SUFFIXES = frozenset(
    {
        "hc_attn_base.weight",
        "hc_attn_fn.weight",
        "hc_attn_scale.weight",
        "hc_ffn_base.weight",
        "hc_ffn_fn.weight",
        "hc_ffn_scale.weight",
        "hc_head_base.weight",
        "hc_head_fn.weight",
        "hc_head_scale.weight",
        "attn_sinks.weight",
        "attn_q_a.weight",
        "attn_q_a_norm.weight",
        "attn_q_b.weight",
        "attn_kv.weight",
        "attn_kv_a_norm.weight",
        "attn_output_a.weight",
        "attn_output_b.weight",
        "attn_norm.weight",
        "ffn_gate_inp.weight",
        "exp_probs_b.bias",
        "ffn_norm.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "main_proj.weight",
        "main_norm.weight",
        "norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    }
)
EXPERT_SUFFIXES = frozenset(
    {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}
)
STAGE0_ONLY_SUFFIXES = frozenset({"main_proj.weight", "main_norm.weight"})
FINAL_ONLY_SUFFIXES = frozenset(
    {
        "norm.weight",
        "hc_head_base.weight",
        "hc_head_fn.weight",
        "hc_head_scale.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
    }
)
COMMON_SUFFIXES = EXPECTED_SUFFIXES - STAGE0_ONLY_SUFFIXES - FINAL_ONLY_SUFFIXES
F32_SUFFIXES = frozenset(
    {
        "hc_attn_base.weight",
        "hc_attn_scale.weight",
        "attn_sinks.weight",
        "attn_q_a_norm.weight",
        "attn_kv_a_norm.weight",
        "attn_norm.weight",
        "hc_ffn_base.weight",
        "hc_ffn_scale.weight",
        "ffn_norm.weight",
        "exp_probs_b.bias",
        "main_norm.weight",
        "norm.weight",
        "hc_head_base.weight",
        "hc_head_scale.weight",
    }
)
PLAIN_SUFFIXES = frozenset(
    {"hc_attn_fn.weight", "hc_ffn_fn.weight", "hc_head_fn.weight"}
)
DENSE_SUFFIXES = frozenset(
    {
        "attn_q_a.weight",
        "attn_q_b.weight",
        "attn_kv.weight",
        "attn_output_a.weight",
        "attn_output_b.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "main_proj.weight",
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
    }
)
F32_TYPES = frozenset({0})
PLAIN_TYPES = frozenset({0, 1})
DENSE_TYPES = frozenset({0, 1, 8})
ROUTED_TYPES = frozenset({8, 10, 12, 13, 14, 16, 39})
STAGE_NAME = re.compile(r"^mtp\.(\d+)\.(.+)$")


class AuditError(ValueError):
    """The support artifact is absent, malformed, or incompatible."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int
    size: int


class Reader:
    def __init__(self, path: Path):
        try:
            self.fp = path.open("rb")
            self.size = path.stat().st_size
        except OSError as exc:
            if hasattr(self, "fp"):
                self.fp.close()
            raise AuditError(f"cannot open {path}: {exc}") from exc
        self.pos = 0

    def close(self) -> None:
        self.fp.close()

    def read(self, size: int) -> bytes:
        if size < 0 or self.pos + size > self.size:
            raise AuditError(f"truncated GGUF at byte {self.pos}")
        value = self.fp.read(size)
        if len(value) != size:
            raise AuditError(f"short GGUF read at byte {self.pos}")
        self.pos += size
        return value

    def unpack(self, fmt: str) -> int | float:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))[0]

    def u32(self) -> int:
        return int(self.unpack("<I"))

    def u64(self) -> int:
        return int(self.unpack("<Q"))

    def string(self) -> str:
        length = self.u64()
        if length > MAX_STRING_BYTES:
            raise AuditError(f"GGUF string is too large: {length} bytes")
        try:
            return self.read(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AuditError(f"invalid UTF-8 GGUF string at byte {self.pos}") from exc

    def value(self, value_type: int, depth: int = 0) -> Any:
        if depth > MAX_METADATA_DEPTH:
            raise AuditError("GGUF metadata array nesting is too deep")
        scalar_formats = {
            GGUF_TYPE_UINT8: "<B",
            GGUF_TYPE_INT8: "<b",
            GGUF_TYPE_UINT16: "<H",
            GGUF_TYPE_INT16: "<h",
            GGUF_TYPE_UINT32: "<I",
            GGUF_TYPE_INT32: "<i",
            GGUF_TYPE_FLOAT32: "<f",
            GGUF_TYPE_UINT64: "<Q",
            GGUF_TYPE_INT64: "<q",
            GGUF_TYPE_FLOAT64: "<d",
        }
        if value_type in scalar_formats:
            return self.unpack(scalar_formats[value_type])
        if value_type == GGUF_TYPE_BOOL:
            return bool(self.unpack("<B"))
        if value_type == GGUF_TYPE_STRING:
            return self.string()
        if value_type == GGUF_TYPE_ARRAY:
            element_type = self.u32()
            count = self.u64()
            if count > MAX_ARRAY_ITEMS:
                raise AuditError(f"GGUF metadata array is too large: {count}")
            return [self.value(element_type, depth + 1) for _ in range(count)]
        raise AuditError(f"unsupported GGUF metadata type {value_type}")


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise AuditError(f"invalid GGUF alignment {alignment}")
    return (value + alignment - 1) & ~(alignment - 1)


def tensor_size(ggml_type: int, dims: tuple[int, ...]) -> int:
    traits = GGML_TYPES.get(ggml_type)
    if traits is None:
        raise AuditError(f"unsupported DSpark tensor GGML type id {ggml_type}")
    if not dims or any(dim <= 0 for dim in dims):
        raise AuditError("DSpark tensor has an invalid shape")
    block_elements, block_bytes = traits
    if dims[0] % block_elements:
        raise AuditError(
            f"DSpark tensor shape {dims} is not divisible by type block {block_elements}"
        )
    rows = 1
    for dim in dims[1:]:
        rows *= dim
    return (dims[0] // block_elements) * block_bytes * rows


def parse_target_layers(value: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise AuditError(f"invalid target layer list: {value}") from exc
    if not layers or any(layer < 0 for layer in layers) or len(set(layers)) != len(layers):
        raise AuditError(f"invalid target layer list: {value}")
    return layers


def required_suffixes_for_stage(stage: int, stage_count: int) -> frozenset[str]:
    if stage_count <= 0 or stage < 0 or stage >= stage_count:
        raise AuditError(f"invalid DSpark stage {stage} of {stage_count}")
    required = set(COMMON_SUFFIXES)
    if stage == 0:
        required.update(STAGE0_ONLY_SUFFIXES)
    if stage == stage_count - 1:
        required.update(FINAL_ONLY_SUFFIXES)
    return frozenset(required)


def stage_payload_bytes(
    stages: Mapping[int, Mapping[str, TensorInfo]],
) -> dict[int, int]:
    """Return the validated payload total for each independently loadable stage."""
    totals: dict[int, int] = {}
    for stage, tensors_for_stage in stages.items():
        total = 0
        for tensor in tensors_for_stage.values():
            if tensor.size < 0 or total > UINT64_MAX - tensor.size:
                raise AuditError(f"DSpark stage {stage} payload size overflows")
            total += tensor.size
        totals[stage] = total
    return totals


def _tensor(stage: Mapping[str, TensorInfo], suffix: str) -> TensorInfo:
    try:
        return stage[suffix]
    except KeyError as exc:
        raise AuditError(f"missing DSpark tensor {suffix}") from exc


def _require_type(tensor: TensorInfo, allowed: frozenset[int]) -> None:
    if tensor.ggml_type not in allowed:
        raise AuditError(
            f"{tensor.name} uses unsupported runtime type id {tensor.ggml_type}"
        )


def _require_rank(tensor: TensorInfo, rank: int) -> None:
    if len(tensor.dims) != rank:
        raise AuditError(
            f"{tensor.name} rank {len(tensor.dims)}, expected {rank}"
        )


def _require_dims(tensor: TensorInfo, expected: tuple[int, ...]) -> None:
    if tensor.dims != expected:
        raise AuditError(
            f"{tensor.name} shape {tensor.dims}, expected {expected}"
        )


def _validate_block_layout(
    stage: Mapping[str, TensorInfo],
    experts: int,
) -> dict[str, tuple[int, ...]]:
    for suffix in COMMON_SUFFIXES:
        tensor = _tensor(stage, suffix)
        if suffix in EXPERT_SUFFIXES:
            _require_type(tensor, ROUTED_TYPES)
            _require_rank(tensor, 3)
        elif suffix in F32_SUFFIXES:
            _require_type(tensor, F32_TYPES)
            _require_rank(tensor, 1)
        elif suffix in PLAIN_SUFFIXES:
            _require_type(tensor, PLAIN_TYPES)
            _require_rank(tensor, 2)
        elif suffix in DENSE_SUFFIXES:
            _require_type(tensor, DENSE_TYPES)
            _require_rank(tensor, 2)
        else:
            raise AuditError(f"no DSpark type contract for {suffix}")

    n_embd = _tensor(stage, "attn_norm.weight").dims[0]
    if n_embd <= 0:
        raise AuditError("DSpark embedding dimension must be positive")
    _require_dims(_tensor(stage, "ffn_norm.weight"), (n_embd,))

    n_lora_q = _tensor(stage, "attn_q_a_norm.weight").dims[0]
    _require_dims(_tensor(stage, "attn_q_a.weight"), (n_embd, n_lora_q))
    q_b = _tensor(stage, "attn_q_b.weight")
    n_head_dim = _tensor(stage, "attn_kv_a_norm.weight").dims[0]
    _require_dims(_tensor(stage, "attn_kv.weight"), (n_embd, n_head_dim))
    n_head = _tensor(stage, "attn_sinks.weight").dims[0]
    if q_b.dims[1] != n_head * n_head_dim:
        raise AuditError(
            f"attn_q_b.weight output {q_b.dims[1]} does not equal "
            f"n_head*n_head_dim ({n_head}*{n_head_dim})"
        )

    output_a = _tensor(stage, "attn_output_a.weight")
    output_b = _tensor(stage, "attn_output_b.weight")
    if output_a.dims[0] <= 0 or output_a.dims[0] % n_head_dim:
        raise AuditError("attn_output_a.weight has an invalid grouped head dimension")
    head_groups = output_a.dims[0] // n_head_dim
    if head_groups <= 0 or n_head % head_groups:
        raise AuditError("attn_output_a.weight has an invalid head-group dimension")
    _require_dims(output_b, (output_a.dims[1], n_embd))

    hc_fn = _tensor(stage, "hc_attn_fn.weight")
    if hc_fn.dims[0] % n_embd:
        raise AuditError("hc_attn_fn.weight input is not divisible by embedding size")
    n_hc = hc_fn.dims[0] // n_embd
    hc_mix_dim = 2 * n_hc + n_hc * n_hc
    _require_dims(hc_fn, (n_embd * n_hc, hc_mix_dim))
    _require_dims(_tensor(stage, "hc_attn_base.weight"), (hc_mix_dim,))
    _require_dims(_tensor(stage, "hc_ffn_fn.weight"), (n_embd * n_hc, hc_mix_dim))
    _require_dims(_tensor(stage, "hc_ffn_base.weight"), (hc_mix_dim,))
    _require_dims(_tensor(stage, "hc_attn_scale.weight"), (3,))
    _require_dims(_tensor(stage, "hc_ffn_scale.weight"), (3,))

    n_expert = _tensor(stage, "ffn_gate_inp.weight").dims[1]
    _require_dims(_tensor(stage, "ffn_gate_inp.weight"), (n_embd, n_expert))
    _require_dims(_tensor(stage, "exp_probs_b.bias"), (n_expert,))
    n_ff_exp = _tensor(stage, "ffn_gate_shexp.weight").dims[1]
    _require_dims(_tensor(stage, "ffn_gate_shexp.weight"), (n_embd, n_ff_exp))
    _require_dims(_tensor(stage, "ffn_up_shexp.weight"), (n_embd, n_ff_exp))
    _require_dims(_tensor(stage, "ffn_down_shexp.weight"), (n_ff_exp, n_embd))
    for suffix, dims in {
        "ffn_gate_exps.weight": (n_embd, n_ff_exp, experts),
        "ffn_up_exps.weight": (n_embd, n_ff_exp, experts),
        "ffn_down_exps.weight": (n_ff_exp, n_embd, experts),
    }.items():
        _require_dims(_tensor(stage, suffix), dims)
    if _tensor(stage, "ffn_gate_exps.weight").ggml_type != _tensor(
        stage, "ffn_up_exps.weight"
    ).ggml_type:
        raise AuditError("DSpark routed gate/up experts use different quant types")

    return {suffix: _tensor(stage, suffix).dims for suffix in COMMON_SUFFIXES}


def _validate_stage_layout(
    stages: Mapping[int, Mapping[str, TensorInfo]],
    target_layers: tuple[int, ...],
    experts: int,
    markov_rank: int,
) -> None:
    reference_shapes: dict[str, tuple[int, ...]] | None = None
    for stage_id in range(len(target_layers)):
        stage = stages[stage_id]
        shapes = _validate_block_layout(stage, experts)
        if reference_shapes is None:
            reference_shapes = shapes
        elif shapes != reference_shapes:
            raise AuditError(f"DSpark stage {stage_id} block shapes differ from stage 0")

    first = stages[0]
    n_embd = _tensor(first, "attn_norm.weight").dims[0]
    _require_type(_tensor(first, "main_proj.weight"), DENSE_TYPES)
    _require_type(_tensor(first, "main_norm.weight"), F32_TYPES)
    _require_dims(
        _tensor(first, "main_proj.weight"),
        (len(target_layers) * n_embd, n_embd),
    )
    _require_dims(_tensor(first, "main_norm.weight"), (n_embd,))

    final = stages[len(target_layers) - 1]
    n_hc = _tensor(first, "hc_attn_fn.weight").dims[0] // n_embd
    _require_type(_tensor(final, "norm.weight"), F32_TYPES)
    _require_type(_tensor(final, "hc_head_base.weight"), F32_TYPES)
    _require_type(_tensor(final, "hc_head_fn.weight"), PLAIN_TYPES)
    _require_type(_tensor(final, "hc_head_scale.weight"), F32_TYPES)
    _require_dims(_tensor(final, "norm.weight"), (n_embd,))
    _require_dims(_tensor(final, "hc_head_base.weight"), (n_hc,))
    _require_dims(
        _tensor(final, "hc_head_fn.weight"),
        (n_embd * n_hc, n_hc),
    )
    _require_dims(_tensor(final, "hc_head_scale.weight"), (1,))

    markov_w1 = _tensor(final, "markov_head.markov_w1.weight")
    markov_w2 = _tensor(final, "markov_head.markov_w2.weight")
    confidence = _tensor(final, "confidence_head.proj.weight")
    _require_rank(markov_w1, 2)
    _require_rank(markov_w2, 2)
    _require_rank(confidence, 2)
    _require_type(markov_w1, DENSE_TYPES)
    _require_type(markov_w2, DENSE_TYPES)
    _require_type(confidence, DENSE_TYPES)
    _require_dims(markov_w2, markov_w1.dims)
    _require_dims(confidence, (n_embd + markov_rank, 1))
    if markov_w1.dims[0] != markov_rank or markov_w1.dims[1] <= 0:
        raise AuditError("DSpark Markov tensors have an invalid rank/vocabulary shape")


def audit_support(path: Path, target_layers: tuple[int, ...], experts: int) -> dict[str, Any]:
    if not path.is_file():
        raise AuditError(f"missing DSpark support GGUF: {path}")
    if experts <= 0:
        raise AuditError("expert count must be positive")

    reader = Reader(path)
    try:
        if reader.read(4) != b"GGUF":
            raise AuditError("invalid GGUF magic")
        version = reader.u32()
        if version not in (2, 3):
            raise AuditError(f"unsupported GGUF version {version}")
        tensor_count = reader.u64()
        kv_count = reader.u64()
        if tensor_count > MAX_TENSORS or kv_count > MAX_TENSORS:
            raise AuditError("GGUF directory counts are unreasonably large")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = reader.string()
            if key in metadata:
                raise AuditError(f"duplicate GGUF metadata key {key}")
            metadata[key] = reader.value(reader.u32())

        alignment_value = metadata.get("general.alignment", 32)
        if not isinstance(alignment_value, int) or isinstance(alignment_value, bool):
            raise AuditError("general.alignment is not an integer")
        data_alignment = int(alignment_value)

        tensors: list[TensorInfo] = []
        names: set[str] = set()
        spans: list[tuple[int, int, str]] = []
        for _ in range(tensor_count):
            name = reader.string()
            if name in names:
                raise AuditError(f"duplicate tensor name {name}")
            names.add(name)
            n_dims = reader.u32()
            if n_dims < 1 or n_dims > MAX_DIMS:
                raise AuditError(f"invalid rank for tensor {name}: {n_dims}")
            dims = tuple(reader.u64() for _ in range(n_dims))
            ggml_type = reader.u32()
            offset = reader.u64()
            size = tensor_size(ggml_type, dims)
            tensors.append(TensorInfo(name, dims, ggml_type, offset, size))

        data_offset = align_up(reader.pos, data_alignment)
        if data_offset > reader.size:
            raise AuditError("GGUF tensor data starts beyond end of file")
        for tensor in tensors:
            if tensor.offset % data_alignment:
                raise AuditError(f"tensor {tensor.name} offset is not aligned")
            start = data_offset + tensor.offset
            end = start + tensor.size
            if start < data_offset or end > reader.size:
                raise AuditError(f"tensor {tensor.name} payload exceeds file bounds")
            spans.append((start, end, tensor.name))
        spans.sort()
        for previous, current in zip(spans, spans[1:]):
            if current[0] < previous[1]:
                raise AuditError(f"overlapping tensor payloads: {previous[2]} and {current[2]}")

        architecture = metadata.get("general.architecture")
        if architecture != "deepseek4-dspark":
            raise AuditError(f"unexpected DSpark architecture: {architecture!r}")
        expected_metadata = {
            "dspark.block_size": 5,
            "dspark.markov_rank": 256,
            "dspark.noise_token_id": 128799,
            "dspark.stage_count": len(target_layers),
            "dspark.n_layers": len(target_layers),
        }
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise AuditError(f"{key}={metadata.get(key)!r}, expected {expected}")
        actual_layers = metadata.get("dspark.target_layer_ids")
        if (
            not isinstance(actual_layers, list)
            or any(not isinstance(layer, int) or isinstance(layer, bool) for layer in actual_layers)
            or tuple(actual_layers) != target_layers
        ):
            raise AuditError(f"dspark.target_layer_ids={actual_layers!r}, expected {target_layers}")

        per_stage: dict[int, set[str]] = {stage: set() for stage in range(len(target_layers))}
        stage_tensors: dict[int, dict[str, TensorInfo]] = {
            stage: {} for stage in range(len(target_layers))
        }
        for tensor in tensors:
            match = STAGE_NAME.fullmatch(tensor.name)
            if not match:
                raise AuditError(f"unexpected non-stage tensor name {tensor.name}")
            stage = int(match.group(1))
            suffix = match.group(2)
            if stage not in per_stage:
                raise AuditError(f"unexpected DSpark stage {stage}")
            if suffix not in EXPECTED_SUFFIXES:
                raise AuditError(f"unexpected DSpark tensor suffix {suffix}")
            per_stage[stage].add(suffix)
            stage_tensors[stage][suffix] = tensor

        contract_errors: list[str] = []
        for stage, suffixes in per_stage.items():
            required = required_suffixes_for_stage(stage, len(target_layers))
            missing = sorted(required - suffixes)
            unexpected = sorted(suffixes - required)
            if missing:
                contract_errors.append(f"stage {stage} missing {missing}")
            if unexpected:
                contract_errors.append(f"stage {stage} unexpected {unexpected}")
        if contract_errors:
            raise AuditError("DSpark tensor family contract: " + "; ".join(contract_errors))

        _validate_stage_layout(
            stage_tensors,
            target_layers,
            experts,
            int(metadata["dspark.markov_rank"]),
        )
        stage_bytes = stage_payload_bytes(stage_tensors)

        return {
            "status": "accepted_metadata",
            "file": str(path),
            "bytes": reader.size,
            "gguf_version": version,
            "data_offset": data_offset,
            "tensor_count": len(tensors),
            "stage_count": len(per_stage),
            "target_layers": list(target_layers),
            "experts": experts,
            "stage_tensor_counts": {
                str(stage): len(suffixes) for stage, suffixes in per_stage.items()
            },
            "stage_tensor_bytes": {
                str(stage): stage_bytes[stage]
                for stage in sorted(stage_bytes)
            },
            "max_stage_tensor_bytes": max(stage_bytes.values()),
            "expert_tensor_families": sorted(EXPERT_SUFFIXES),
            "layout_validated": True,
        }
    finally:
        reader.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("support", type=Path)
    parser.add_argument("--target-layers", default="40,41,42")
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = audit_support(
            args.support,
            parse_target_layers(args.target_layers),
            args.experts,
        )
    except AuditError as exc:
        if args.json:
            print(json.dumps({"status": "rejected", "error": str(exc)}, sort_keys=True))
        else:
            print(f"dspark-support: rejected: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("dspark-support: metadata accepted")
        for key, value in result.items():
            if key != "status":
                print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
