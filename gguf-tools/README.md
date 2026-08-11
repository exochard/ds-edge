# DS4 GGUF Tools

This directory contains the offline tools used to build and evaluate DeepSeek
V4 Flash GGUF files for `ds4`.

The important pieces are:

- `deepseek4-quantize.c`: C HF-safetensors to GGUF quantizer.
- `deepseek4-pack-experts.c`: C exact-byte routed-expert sidecar packer and
  verifier for one-read CUDA streaming.
- `quants.[ch]`: the deliberately small local quantization implementation used
  by the quantizer.  It implements the DS4 output formats we actually ship:
  `q8_0`, `q8_K`, `q4_K`, `q2_K`, and `iq2_xxs`.
- `imatrix/`: dataset and instructions for collecting routed-MoE activation
  importance with `ds4`.
- `quality-testing/`: prompts and scripts used to compare local GGUF variants
  against official DeepSeek V4 Flash continuations.

## Build

```sh
make -C gguf-tools
```

The quantizer is plain C and does not link GGML.  GGUF metadata handling,
safetensors loading, FP4/FP8 dequantization, and the quantizers used by our Q2
and Q4 recipes live in this directory.

## Pack Routed Experts For Streaming

`deepseek4-pack-experts` creates the optional exact-byte sidecar used by the
CUDA streaming engine. Each routed `(layer, expert)` becomes one
4096-byte-aligned `[gate|up|down]` record, replacing three distant source-GGUF
reads with one direct read. The source model stays authoritative and runs
unchanged when the sidecar is absent or rejected.

```sh
make -C gguf-tools deepseek4-pack-experts
gguf-tools/deepseek4-pack-experts \
  --model /path/to/model.gguf \
  --out /path/to/model.gguf.experts.ds4pack.gguf
```

The packer writes an `.incomplete.<pid>` sibling, verifies every packed span
against the source, then atomically installs the final file. It needs enough
free disk for a second copy of the routed-expert tensors, but never holds the
complete artifact in RAM. Verify an existing artifact without writing:

```sh
gguf-tools/deepseek4-pack-experts \
  --model /path/to/model.gguf \
  --verify-only /path/to/model.gguf.experts.ds4pack.gguf
```

The CUDA runtime discovers that exact suffix automatically, validates the
complete source SHA-256, and requires `O_DIRECT` for activation.
`DS4_CUDA_NO_EXPERT_PACK=1` disables it. Absence, stale source identity,
malformed metadata, direct-I/O refusal, short reads, or CRC failure leaves the
existing source-GGUF three-read path in service.

## Generate An Imatrix

First regenerate or inspect the calibration dataset:

```sh
python3 gguf-tools/imatrix/dataset/build_ds4_imatrix_dataset.py
```

Then collect activation statistics with the DS4 runtime:

```sh
./ds4 \
  -m gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --imatrix-dataset gguf-tools/imatrix/dataset/rendered_prompts.txt \
  --imatrix-out gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat \
  --ctx 32768
```

The imatrix file is useful immediately with this DS4 quantizer.  Generic GGUF
tools need DS4-specific tensor-name mapping and per-expert slicing before they
can use it correctly.  The accepted imatrix format is the legacy llama.cpp
binary `.dat` file emitted by `ds4 --imatrix-out`.

Generating this `.dat` file locally is possible, but slow: it runs the DS4
prefill graph over the full calibration corpus and reads routed-MoE activation
statistics back from the GPU.  The latest published imatrix-generated GGUF files
are available in the antirez Hugging Face repository:

```text
https://huggingface.co/antirez/deepseek-v4-gguf/tree/main
```

## Generate Q2 And Q4 GGUFs

The template GGUF supplies metadata, tokenizer, tensor order, and logical
shapes.  Tensor bytes are regenerated from the Hugging Face safetensors.  Full
generation is intentionally offline and heavy: expect roughly 80-90 GB outputs
for the 2-bit template family and roughly 150-170 GB for the 4-bit routed-expert
family, plus enough free disk for the temporary output.  Use `--dry-run` and
`--compare-tensor` before starting a full write, and use `--overwrite` only when
you really mean to replace an existing GGUF.

Q2 routed experts with imatrix:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2.gguf \
  --out gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf \
  --imatrix gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat
```

Q4 routed experts with imatrix:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --out gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix.gguf \
  --imatrix gguf/DeepSeek-V4-Flash-chat-v2-routed-moe-ds4.dat
```

True Q8_K routed experts:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template gguf/DeepSeek-V4-Flash-Q4KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2-imatrix.gguf \
  --out gguf/DeepSeek-V4-Flash-Q8KExperts-F16HC-F16Compressor-F16Indexer-Q8Attn-Q8Shared-Q8Out-chat-v2.gguf \
  --experts q8_K \
  --threads 8
```

You can override tensor families:

```sh
--experts iq2_xxs
--routed-w2 q2_k
--attention-proj q8_0
--shared q8_0
--output q8_0
```

Useful checks before writing a full model:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template MODEL.gguf \
  --compare-tensor blk.0.attn_q_a.weight
```

`--compare-tensor` regenerates a single tensor and byte-compares it against the
template or `--compare-gguf`.  `--threads N` controls routed-expert workers.

`--dry-run` also emits a deterministic `precision_manifest` containing the
imatrix provenance, per-format tensor counts and byte totals, routed-layer
expert-slot bytes, and padded output size.  The manifest is stored in generated
GGUF metadata under `quantize.ds4.precision_manifest` and the two
`quantize.ds4.tensor_bytes_*` keys.  It can be attached to an offline route
replay so cache capacities are reported in physical bytes rather than only
abstract slot counts:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash \
  --template MODEL.gguf \
  --dry-run --experts iq2_xxs --routed-w2 q2_k \
  > /tmp/ds4-precision-plan.log

python3 tools/sim_expert_cache.py route-trace.txt 560 640 \
  --precision-manifest /tmp/ds4-precision-plan.log
```

This is accounting and cache-planning instrumentation; it does not claim that
static byte accounting is an activation-aware NLL/error-budget search.  A real
error-budget candidate still requires the original higher-precision source and
calibration measurements.

The repository also carries a deterministic candidate planner. It generates
the exact dry-run and future materialization argv vectors without invoking a
shell, and it can later classify JSONL quality/speed results only when all
required runtime fields are present:

```sh
python3 tools/quantize_candidate_search.py plan \
  --profile-file tools/quantize_candidate_profiles.json \
  --hf /path/to/DeepSeek-V4-Flash \
  --template MODEL.gguf \
  --imatrix /path/to/flash-routed-moe.dat \
  --output-dir /tmp/ds4-candidates \
  --json-out /tmp/ds4-candidate-plan.json
```

Add `--run-dry-run` only when the source and template are available. For a
normal candidate it reads the template metadata and computes the quantizer
plan without converting tensor payloads; DSpark support mode is the separate
path that reads safetensors shard headers. Neither path runs inference.
Candidate acceptance is a separate, explicit step using the recorded `avg_nll`,
`first_match`, `avg_lcp`, `prefill_tps`, and `gen_tps` values:

```sh
python3 tools/quantize_candidate_search.py evaluate \
  --results /tmp/ds4-candidate-results.jsonl \
  --baseline /tmp/ds4-baseline.json \
  --max-nll-delta 0.005 \
  --min-first-match 55 \
  --min-avg-lcp 4.760 \
  --min-prefill-ratio 0.95 \
  --min-gen-ratio 0.95 \
  --json-out /tmp/ds4-candidate-evaluation.json
```

Missing evidence is reported as `incomplete`, never interpreted as a zero or
as acceptance. The shipped `tools/quantize_candidate_profiles.json` contains
the current Q2 accounting baseline, a higher-precision routed-down candidate,
and a whole-routed-Q4 candidate; these are search inputs, not quality claims.

## Convert A DSpark Support Checkpoint

The DSpark Flash checkpoint is published as Hugging Face safetensors and stores
the draft module under `mtp.0`, `mtp.1`, and `mtp.2`.  Before writing a support
GGUF, inspect the official index and verify that every DSpark tensor name is
understood by the converter:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash-0731 \
  --dspark-manifest > /tmp/dspark-manifest.tsv
```

The manifest reads only `model.safetensors.index.json`; it does not require the
large shard files to be present.  The final summary should report three DSpark
stages and zero unknown DSpark tensors before attempting a full conversion.

To build the support GGUF used by `ds4 --mtp`, run the DSpark support mode.  This
mode writes standalone DSpark metadata plus the packed `mtp.*` tensor payloads;
it does not require a base-model GGUF template:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash-0731 \
  --dspark-support \
  --out DeepSeek-V4-Flash-DSpark-support-0731.gguf
```

`--dspark-support --dry-run` reads safetensors shard headers to derive exact
GGUF shapes and types, but it does not read tensor payloads.  The DSpark metadata
defaults match the published Flash DSpark config: block size 5, target layers
40,41,42, Markov rank 256, and noise token 128799.  Override them with
`--dspark-block-size`, `--dspark-target-layers`, `--dspark-markov-rank`, and
`--dspark-noise-token-id` if converting a different checkpoint.

Before using a support GGUF in a runtime gate, audit its metadata and tensor
directory without loading CUDA:

```sh
python3 tools/audit_dspark_support.py \
  gguf/DeepSeek-V4-Flash-DSpark-support-0731.gguf
```

The auditor requires the DSpark architecture metadata, three stages, target
layers 40/41/42, the published block/rank/noise values, stage-correct `mtp.*`
tensor families, runtime-compatible ranks/shapes/types, 256 experts per routed
tensor, aligned non-overlapping payload ranges, and a complete file-bounds
check. Structural metadata acceptance is only the artifact gate;
`make dspark-acceptance` and `make dspark-verify-depth` remain required before
claiming output identity or effective throughput.

Before a full write, regenerate one support tensor and record its checksum:

```sh
gguf-tools/deepseek4-quantize \
  --hf ../deepseek-v4-quants/hf/DeepSeek-V4-Flash-0731 \
  --dspark-support \
  --compare-tensor mtp.0.main_proj.weight
```

This reads only the payloads needed for that tensor.  Add `--compare-gguf
DeepSeek-V4-Flash-DSpark-support-0731.gguf` to byte-compare against an existing
support GGUF.

## When No Imatrix Is Given

`iq2_xxs` requires an importance vector.  If `--imatrix` is not provided and
the target type requires one, `deepseek4-quantize` computes a synthetic fallback
from the dequantized weight itself:

```text
importance[column] = sum(row[column]^2) over all rows
```

This is a weight-energy heuristic.  It is not as good as measuring real DS4
activations, but it gives the quantizer a stable column weighting and was good
enough for the first working 2-bit GGUFs.

## Quality Testing

See `quality-testing/README.md`.  The short version is:

```sh
python3 gguf-tools/quality-testing/collect_official.py
make -C gguf-tools quality-score
gguf-tools/quality-testing/score_official MODEL.gguf gguf-tools/quality-testing/data/manifest.tsv /tmp/model.tsv 4096
python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv
```
