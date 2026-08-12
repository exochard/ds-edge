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

Two-tier usage:
  python3 tools/sim_expert_cache.py trace.txt \
      --gpu-slots 560 --host-slots 1900 --policy exclusive

Attach the quantizer's dry-run precision manifest to report physical bytes per
cache slot alongside the route replay:
  python3 tools/sim_expert_cache.py trace.txt 560 640 \
      --precision-manifest /tmp/quantizer-plan.log

Repeat --host-slots and --policy to print a comparison matrix. The service
model charges PCIe time for host hits and SSD plus PCIe time for SSD fills.
The requested 560-slot comparison is:
  python3 tools/sim_expert_cache.py trace.txt --gpu-slots 560 \
      --host-slots 1900 --host-slots 2850 --host-slots 4750 \
      --policy exclusive --policy inclusive
"""
import argparse
import sys
from collections import OrderedDict


PROJECTED_REQUESTS_PER_TOKEN = 258


def load_precision_manifest(path):
    value = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("precision_manifest:"):
                value = line.split(":", 1)[1].strip()
                break
            if line.startswith("precision_manifest="):
                value = line.split("=", 1)[1].strip()
                break
    if not value:
        raise SystemExit(f"precision manifest not found in {path}")
    fields = {}
    for item in value.split(";"):
        key, separator, field = item.partition("=")
        if separator:
            fields[key] = field
    try:
        fields["routed_slot_bytes_padded"] = int(
            fields["routed_slot_bytes_padded"])
        fields["bytes_padded"] = int(fields["bytes_padded"])
        fields["bytes_unpadded"] = int(fields["bytes_unpadded"])
    except (KeyError, ValueError):
        raise SystemExit(f"invalid precision manifest in {path}")
    if fields["routed_slot_bytes_padded"] <= 0:
        raise SystemExit(f"precision manifest has no routed slot size: {path}")
    return fields


def print_precision_manifest(path, fields):
    slot = fields["routed_slot_bytes_padded"]
    print(f"precision manifest: {path}  imatrix={fields.get('imatrix', 'unknown')} "
          f"experts={fields.get('experts', '?')} "
          f"routed-slot={slot / 1048576.0:.2f} MiB "
          f"tensor-bytes={fields['bytes_unpadded'] / (1024.0 ** 3):.2f} GiB "
          f"padded={fields['bytes_padded'] / (1024.0 ** 3):.2f} GiB\n")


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


def lru_insert(lru, key, capacity):
    """Insert key as MRU and return the evicted key, if any."""
    if key in lru:
        lru.move_to_end(key)
        return None
    lru[key] = None
    if len(lru) > capacity:
        victim, _ = lru.popitem(last=False)
        return victim
    return None


def replay_two_tier(tokens, gpu_slots, host_slots, policy):
    gpu = OrderedDict()
    host = OrderedDict()
    gpu_hits = host_hits = ssd_fills = 0

    for tok in tokens:
        for key in tok:
            if key in gpu:
                gpu_hits += 1
                gpu.move_to_end(key)
                if policy == "inclusive":
                    if key not in host:
                        raise AssertionError("inclusive host tier lost a GPU key")
                    host.move_to_end(key)
                continue

            if key in host:
                host_hits += 1
                if policy == "exclusive":
                    del host[key]
                    victim = lru_insert(gpu, key, gpu_slots)
                    if victim is not None:
                        lru_insert(host, victim, host_slots)
                else:
                    host.move_to_end(key)
                    lru_insert(gpu, key, gpu_slots)
                continue

            ssd_fills += 1
            if policy == "inclusive":
                host_victim = lru_insert(host, key, host_slots)
                if host_victim is not None and host_victim in gpu:
                    del gpu[host_victim]
                lru_insert(gpu, key, gpu_slots)
            else:
                victim = lru_insert(gpu, key, gpu_slots)
                if victim is not None:
                    lru_insert(host, victim, host_slots)

    total = gpu_hits + host_hits + ssd_fills
    return gpu_hits, host_hits, ssd_fills, total


def projected_service(gpu_hits, host_hits, ssd_fills, total,
                      ssd_us, pcie_us, compute_ms):
    if total == 0:
        return compute_ms, 1000.0 / compute_ms
    service_us_per_request = (
        host_hits * pcie_us + ssd_fills * (ssd_us + pcie_us)
    ) / total
    ms_per_token = compute_ms + (
        PROJECTED_REQUESTS_PER_TOKEN * service_us_per_request / 1000.0
    )
    return ms_per_token, 1000.0 / ms_per_token


def two_tier_args(argv):
    parser = argparse.ArgumentParser(
        description="Replay a routed-expert trace through GPU and host LRUs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""560-slot comparison:
  python3 tools/sim_expert_cache.py TRACE --gpu-slots 560 \\
      --host-slots 1900 --host-slots 2850 --host-slots 4750 \\
      --policy exclusive --policy inclusive""")
    parser.add_argument("trace")
    parser.add_argument("--gpu-slots", type=int, required=True)
    parser.add_argument("--host-slots", type=int, action="append", required=True)
    parser.add_argument("--policy", choices=("exclusive", "inclusive"),
                        action="append")
    parser.add_argument("--ssd-us", type=float, default=450.0,
                        help="SSD service time per expert copy (default: 450)")
    parser.add_argument("--pcie-us", type=float, default=200.0,
                        help="PCIe upload time per expert copy (default: 200)")
    parser.add_argument("--compute-ms", type=float, default=60.0,
                        help="fixed non-I/O time per token (default: 60)")
    parser.add_argument("--precision-manifest",
                        help="quantizer dry-run log containing precision_manifest")
    args = parser.parse_args(argv)
    if args.gpu_slots <= 0:
        parser.error("--gpu-slots must be positive")
    if any(slots <= 0 for slots in args.host_slots):
        parser.error("--host-slots must be positive")
    if args.ssd_us < 0 or args.pcie_us < 0:
        parser.error("--ssd-us and --pcie-us must be non-negative")
    if args.compute_ms <= 0:
        parser.error("--compute-ms must be positive")
    args.host_slots = list(dict.fromkeys(args.host_slots))
    args.policy = list(dict.fromkeys(args.policy or ["exclusive"]))
    if "inclusive" in args.policy and any(
            slots < args.gpu_slots for slots in args.host_slots):
        parser.error("inclusive policy requires host slots >= GPU slots")
    return args


def print_trace_summary(tokens):
    per_tok = [len(t) for t in tokens]
    uniq = len({k for t in tokens for k in t})
    ceil, _ = overlap_ceiling(tokens)
    print(f"decode tokens: {len(tokens)}  requests/token avg "
          f"{sum(per_tok)/len(per_tok):.1f}  min {min(per_tok)}  "
          f"max {max(per_tok)}  unique (layer,expert) keys: {uniq}")
    print(f"prev-token overlap ceiling: {100.0*ceil:.1f}% "
          f"(hit-rate bound for one-token-scale caches)\n")


def two_tier_main(argv):
    args = two_tier_args(argv)
    tokens = parse(args.trace)
    manifest = (load_precision_manifest(args.precision_manifest)
                if args.precision_manifest else None)
    print_trace_summary(tokens)
    if manifest:
        print_precision_manifest(args.precision_manifest, manifest)
    print(f"service model: {PROJECTED_REQUESTS_PER_TOKEN} requests/token, "
          f"ssd={args.ssd_us:g} us, pcie={args.pcie_us:g} us, "
          f"compute={args.compute_ms:g} ms\n")
    if manifest:
        print(f"{'gpu':>6} {'host':>7} {'gpu-MiB':>9} {'host-MiB':>9} "
              f"{'policy':>10} {'gpu-hit%':>9} {'host-hit%':>10} "
              f"{'ssd-fill%':>10} {'ms/token':>10} {'tok/s':>8}")
    else:
        print(f"{'gpu':>6} {'host':>7} {'policy':>10} {'gpu-hit%':>9} "
              f"{'host-hit%':>10} {'ssd-fill%':>10} {'ms/token':>10} {'tok/s':>8}")
    for policy in args.policy:
        for host_slots in args.host_slots:
            gh, hh, sf, total = replay_two_tier(
                tokens, args.gpu_slots, host_slots, policy)
            ms_per_token, tokens_per_sec = projected_service(
                gh, hh, sf, total,
                args.ssd_us, args.pcie_us, args.compute_ms)
            if manifest:
                slot_mib = manifest["routed_slot_bytes_padded"] / 1048576.0
                print(f"{args.gpu_slots:>6} {host_slots:>7} "
                      f"{args.gpu_slots * slot_mib:>9.1f} "
                      f"{host_slots * slot_mib:>9.1f} {policy:>10} "
                      f"{100.0*gh/total:>8.1f}% {100.0*hh/total:>9.1f}% "
                      f"{100.0*sf/total:>9.1f}% {ms_per_token:>10.1f} "
                      f"{tokens_per_sec:>8.2f}")
            else:
                print(f"{args.gpu_slots:>6} {host_slots:>7} {policy:>10} "
                      f"{100.0*gh/total:>8.1f}% {100.0*hh/total:>9.1f}% "
                      f"{100.0*sf/total:>9.1f}% {ms_per_token:>10.1f} "
                      f"{tokens_per_sec:>8.2f}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    two_tier_flags = {
        "--gpu-slots", "--host-slots", "--policy",
        "--ssd-us", "--pcie-us", "--compute-ms", "--help",
    }
    if any(arg.split("=", 1)[0] in two_tier_flags for arg in sys.argv[1:]):
        two_tier_main(sys.argv[1:])
        return
    args = sys.argv[1:]
    manifest_path = None
    for index, arg in enumerate(args):
        if arg == "--precision-manifest":
            if index + 1 >= len(args):
                sys.exit("--precision-manifest needs a file")
            manifest_path = args[index + 1]
            args = args[:index] + args[index + 2:]
            break
        if arg.startswith("--precision-manifest="):
            manifest_path = arg.split("=", 1)[1]
            args = args[:index] + args[index + 1:]
            break
    tokens = parse(args[0])
    manifest = load_precision_manifest(manifest_path) if manifest_path else None
    caps = [int(a) for a in args[1:]] or \
        [320, 400, 480, 512, 554, 587, 640, 720, 960]
    per_tok = [len(t) for t in tokens]
    uniq = len({k for t in tokens for k in t})
    ceil, _ = overlap_ceiling(tokens)
    print(f"decode tokens: {len(tokens)}  requests/token avg "
          f"{sum(per_tok)/len(per_tok):.1f}  min {min(per_tok)}  "
          f"max {max(per_tok)}  unique (layer,expert) keys: {uniq}")
    print(f"prev-token overlap ceiling: {100.0*ceil:.1f}% "
          f"(hit-rate bound for one-token-scale caches)\n")
    if manifest:
        print_precision_manifest(manifest_path, manifest)
        print(f"{'capacity':>8} {'MiB':>9} {'hit%':>7} {'hits':>9} "
              f"{'misses':>9} {'evict':>9} {'same-tok-evict':>14}")
    else:
        print(f"{'capacity':>8} {'hit%':>7} {'hits':>9} {'misses':>9} "
              f"{'evict':>9} {'same-tok-evict':>14}")
    for cap in caps:
        h, m, e, ste, tot = replay(tokens, cap)
        if manifest:
            slot_mib = manifest["routed_slot_bytes_padded"] / 1048576.0
            print(f"{cap:>8} {cap * slot_mib:>9.1f} "
                  f"{100.0*h/tot:>6.1f}% {h:>9} {m:>9} {e:>9} {ste:>14}")
        else:
            print(f"{cap:>8} {100.0*h/tot:>6.1f}% {h:>9} {m:>9} {e:>9} {ste:>14}")


if __name__ == "__main__":
    main()
