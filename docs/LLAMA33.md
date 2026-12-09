# Llama 3.3 70B support

The Llama path is a dense, decoder-only reference implementation for the
Meta Llama 3.3 70B Instruct GGUF layout. It is intentionally isolated from the
DeepSeek MLA/DSA graph: Llama has ordinary GQA, standard RMSNorm, Llama 3
RoPE scaling, and SwiGLU.

## Validated model

The loader accepts the 80-layer, 8192-hidden, 64-query-head, 8-KV-head,
128-dimension Llama 3.3 layout and validates every embedding, projection, FFN,
normalization, and output-head shape before a session is created. Q4_K, Q5_K,
and Q6_K dense tensors are supported. The installed bartowski Q4_K_M GGUF is
the current runtime fixture.

## Bare llama.cpp control baseline

The Bartowski `Llama-3.3-70B-Instruct-Q4_K_M.gguf` was successfully loaded and
run with `llama-cli`. Each reported run supplied only `hi` as the input. The
initial per-context throughput measurements were:

| Context | Prompt / prefill | Generation |
| ---: | ---: | ---: |
| 512 | 15.0 t/s | 2.0 t/s |
| 2048 | 14.7 t/s | 2.0 t/s |
| 4096 | 12.8 t/s | 1.9 t/s |
| 8192 | 5.7 t/s | 1.2 t/s |
| 16384 | 3.0 t/s | 1.0 t/s |

At context 512, the observed reply was:

> How can I assist you today?

At contexts 2048, 4096, 8192, and 16384, the observed reply was:

> How's it going? Is there something I can help you with or would you like to chat?

This is the bare llama.cpp control result for the active `llama-70b` branch. It
confirms that the Bartowski GGUF can load and generate at every tested context.
The same table remains the acceptance baseline for ds4: an implementation is
not a performance result until it is compared with this exact GGUF on the same
machine and its output quality is checked against the control.

## CPU reference

The CPU session performs the complete transformer recurrence with:

- quantized token embedding and dense matvecs;
- GQA attention with stable max/subtraction softmax;
- fp32 K/V storage for an auditable reference path;
- Llama 3 frequency interpolation for the 500000 RoPE base and 8x context
  extension;
- residual RMSNorm, SiLU-gated FFN, final RMSNorm, and the quantized output
  head;
- checkpoint-aware prompt extension and autoregressive decode through the
  normal `ds4_session_*` API.

Run the layout and tokenizer regression test with:

```sh
DS4_LLAMA_TEST_MODEL=/path/to/Llama-3.3-70B-Instruct-Q4_K_M.gguf \
  ./tests/test_llama_layout
```

The test checks both full CPU binding and a CUDA layer-slice binding, and
compares the rendered `Hello` Llama-3 chat token sequence with llama.cpp's
reference sequence.

The CPU path is a correctness reference, not a practical 70B throughput
target on a small host. Its KV estimate is exposed through the existing memory
report and is deliberately conservative because it keeps K/V in fp32.

## Initial CUDA execution milestone

The branch now has an isolated dense Llama CUDA graph. It does not route the
model through the unrelated DeepSeek graph. The first implementation includes:

- Q4_K, Q5_K, and Q6_K dense GEMV dispatch through the vendored MMQ kernels;
- quantized token embedding;
- Llama 3 RoPE interpolation, GQA attention, and stable softmax;
- an fp32 K/V cache and fp32 activation workspace as the quality reference;
- token-at-a-time prompt and decode integration through `ds4_session_*`.

This is a buildable and benchmarkable correctness milestone, not yet a claim
that ds4 beats `llama-cli`. Live CUDA numerical and throughput validation is
still pending because the current environment has no usable NVIDIA driver.

The current out-of-core implementation keeps a measured fixed prefix resident,
rotates three bounded device slots for the remaining layers, and uses one
dedicated upload stream with pinned per-slot staging and ready/compute-done
events. The embedding, final RMSNorm, and output head are also bound once into
the same Llama residency controller, so the Llama forward path does not use the
generic lazy weight cache. If pinned staging or CUDA events cannot initialize,
the controller falls back to its synchronous layer uploads. A physical-arena
guard also prevents the generic cache's final growth chunk from crossing its
nominal byte limit. After each cold tensor is copied into pinned staging, the
file-backed source pages are released so the host does not accumulate the full
GGUF working set.

The source builds cleanly for both the prior sm_86 validation target and the
native sm_89 target. Live tok/s, logits, generated text, and long-context parity
against the control still require a machine with the RTX 4060 Ti driver exposed.
Batched prefill, a smaller quality-preserving KV format, and measured parity
against the control come after that live residency path is proven.

## Source-weight pipeline

Meta safetensors can be checked without touching active downloads:

```sh
python3 tools/llama33_pipeline.py /path/to/Llama-3.3-70B-Instruct \
  --check-only
```

Once all 30 shards are complete, the conversion pipeline preserves an F16
GGUF and then produces a Q4_K_M artifact with llama.cpp's quantizer:

```sh
python3 tools/llama33_pipeline.py /path/to/Llama-3.3-70B-Instruct \
  --convert-script /path/to/llama.cpp/convert_hf_to_gguf.py \
  --out-dir /path/to/gguf/llama33 --quant-type Q4_K_M
```

The command refuses to run while any shard is missing or empty. It also keeps
the source and F16 intermediate, which makes post-conversion tensor audits and
requantization reproducible.

## Repeatable baseline harness

For repeatable machine-collected measurements, the baseline harness launches one
isolated `llama-server`, polls health, executes a controlled completion, and
records wall time, RSS, and NVIDIA VRAM samples:

```sh
python3 tools/llama_baseline.py /path/to/Llama-3.3-70B-Instruct-Q4_K_M.gguf \
  --output /tmp/llama-baseline.json
```

Do not run this together with a ds4 process: both tools intentionally compete
for the same model file and accelerator memory during a measurement.
