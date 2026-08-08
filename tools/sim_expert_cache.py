#!/usr/bin/env python3
"""Offline replay of a ds4 routed-expert trace against simulated cache sizes.

Feed it a trace produced with DS4_CUDA_ROUTE_TRACE=/path/trace.txt (one line
per selected-expert load: "<phase> <layer> <id> <id> ...", phase 1 = batch
prefill, phase 0 = decode). The replayer walks the decode-phase requests in
execution order through a direct LRU keyed on (layer, expert), the same
policy as the runtime cache, and reports per-capacity hit rates, evictions,
and same-token thrash (entries evicted before the next token could reuse
them). It also prints the policy-independent ceiling: the average fraction
of a token's (layer, expert) set already present in the previous token's
set, which no residency policy can beat at one-token capacity.

Usage:
  python3 tools/sim_expert_cache.py trace.txt [capacity ...]
Default capacities: 320 400 480 512 554 587 640 720 960.
"""
import sys
from collections import OrderedDict


def parse(path):
    tokens = []          # list of token route sets: list[(layer, expert)]
    current = []
    last_layer = None
    seen_decode = False
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            phase, layer = int(parts[0]), int(parts[1])
            ids = [int(x) for x in parts[2:]]
            if phase == 1:
                # A batch prefill between decode phases ends the token stream
                # segment; keep segments separate so prefill unions never
                # count as decode reuse.
                if current:
                    tokens.append(current)
                    current = []
                last_layer = None
                continue
            seen_decode = True
            if last_layer is not None and layer <= last_layer and current:
                tokens.append(current)
                current = []
            last_layer = layer
            for e in dict.fromkeys(ids):    # dedup, keep order
                current.append((layer, e))
    if current:
        tokens.append(current)
    if not seen_decode:
        sys.exit("trace has no decode-phase lines")
    return tokens


def overlap_ceiling(tokens):
    if len(tokens) < 2:
        return 0.0, 0
    total = hits = 0
    for prev, cur in zip(tokens, tokens[1:]):
        prev_set = set(prev)
        total += len(cur)
        hits += sum(1 for k in cur if k in prev_set)
    return hits / total if total else 0.0, total


def replay(tokens, capacity):
    lru = OrderedDict()                 # key -> token index of admission
    hits = misses = evictions = same_token_evict = 0
    for ti, tok in enumerate(tokens):
        for key in tok:
            if key in lru:
                hits += 1
                lru.move_to_end(key)
            else:
                misses += 1
                if len(lru) >= capacity:
                    _, admitted_ti = lru.popitem(last=False)
                    evictions += 1
                    if admitted_ti == ti:
                        same_token_evict += 1
                lru[key] = ti
    total = hits + misses
    return hits, misses, evictions, same_token_evict, total


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tokens = parse(sys.argv[1])
    caps = [int(a) for a in sys.argv[2:]] or \
        [320, 400, 480, 512, 554, 587, 640, 720, 960]
    per_tok = [len(t) for t in tokens]
    uniq = len({k for t in tokens for k in t})
    ceil, _ = overlap_ceiling(tokens)
    print(f"decode tokens: {len(tokens)}  requests/token avg "
          f"{sum(per_tok)/len(per_tok):.1f}  min {min(per_tok)}  "
          f"max {max(per_tok)}  unique (layer,expert) keys: {uniq}")
    print(f"prev-token overlap ceiling: {100.0*ceil:.1f}% "
          f"(hit-rate bound for one-token-scale caches)\n")
    print(f"{'capacity':>8} {'hit%':>7} {'hits':>9} {'misses':>9} "
          f"{'evict':>9} {'same-tok-evict':>14}")
    for cap in caps:
        h, m, e, ste, tot = replay(tokens, cap)
        print(f"{cap:>8} {100.0*h/tot:>6.1f}% {h:>9} {m:>9} {e:>9} {ste:>14}")


if __name__ == "__main__":
    main()
