#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

bin=${DS4_BIN:-./ds4}
model=${DS4_TEST_MODEL:-ds4flash.gguf}
limit=${DS4_RESUMED_PREFILL_TIMEOUT:-600}
gen=${DS4_RESUMED_PREFILL_GEN:-1}

if [ ! -x "$bin" ]; then
    echo "cuda-resumed-prefill: missing executable $bin" >&2
    exit 1
fi
if [ ! -f "$model" ]; then
    echo "cuda-resumed-prefill: missing model $model" >&2
    exit 1
fi
if ! command -v timeout >/dev/null 2>&1; then
    echo "cuda-resumed-prefill: GNU timeout is required" >&2
    exit 1
fi

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/ds4-cuda-resumed-prefill.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT HUP TERM

cat >"$tmpdir/input.txt" <<'EOF'
What can you help me with?
Let's say that I say to you "I want to learn C in a week". How would you respond to that?
/exit
EOF

set +e
DS4_CUDA_WEIGHT_CACHE_VERBOSE=1 timeout "$limit" \
    "$bin" -m "$model" --cuda --ssd-streaming --temp 0 --nothink \
    -n "$gen" <"$tmpdir/input.txt" >"$tmpdir/stdout.txt" \
    2>"$tmpdir/stderr.txt"
rc=$?
set -e

fail() {
    echo "cuda-resumed-prefill: FAIL: $1" >&2
    grep -aE 'processing [0-9]+ input tokens|phase switch|memory report|selected union|allocation fail|out of memory|prefill failed|prefill:|generation:' \
        "$tmpdir/stderr.txt" | tail -n 80 >&2 || true
    exit 1
}

[ "$rc" -eq 0 ] || fail "ds4 exited $rc"
[ "$(grep -ac '^ds4: prefill:' "$tmpdir/stderr.txt" || true)" -ge 2 ] || \
    fail "fewer than two chat turns completed"
grep -aq 'processing 29 input tokens' "$tmpdir/stderr.txt" || \
    fail "the 29-token resumed prefill was not observed"
grep -aq 'CUDA phase switch to prefill reclaimed decode weight tail' \
    "$tmpdir/stderr.txt" || fail "decode-tail reclamation was not observed"
grep -aq 'CUDA reserved reclaimed short-prefill core for the resumed batch' \
    "$tmpdir/stderr.txt" || fail "reclaimed core was not reserved from optional cache growth"
if grep -aiEq 'allocation failed|allocation failure|out of memory|resumed prefill failed' \
    "$tmpdir/stderr.txt"; then
    fail "an allocation or resumed-prefill failure was reported"
fi
[ -s "$tmpdir/stdout.txt" ] || fail "no model token stream was emitted"

summary=$(grep -a '^ds4: prefill:' "$tmpdir/stderr.txt" | tail -n 1)
reclaim=$(grep -a 'CUDA phase switch to prefill reclaimed decode weight tail' \
    "$tmpdir/stderr.txt" | tail -n 1)
reserve=$(grep -a 'CUDA reserved reclaimed short-prefill core for the resumed batch' \
    "$tmpdir/stderr.txt" | tail -n 1)
echo "cuda-resumed-prefill: PASS"
echo "cuda-resumed-prefill: $reserve"
echo "cuda-resumed-prefill: $reclaim"
echo "cuda-resumed-prefill: $summary"
