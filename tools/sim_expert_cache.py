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
import heapq
import sys
from collections import Counter, OrderedDict, defaultdict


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


class Tier:
    """A residency tier: fixed slot count, pluggable victim selection.

    insert() returns (admitted, victim). An admission filter may decline to
    cache a key it judges colder than the victim it would displace, which is
    why admission is a separate signal from eviction: the request is still
    served, the bytes are simply not retained.
    """

    def __init__(self, capacity):
        self.capacity = capacity

    def __contains__(self, key):
        raise NotImplementedError

    def touch(self, key, pos):
        raise NotImplementedError

    def insert(self, key, pos):
        raise NotImplementedError

    def remove(self, key):
        raise NotImplementedError


class LruTier(Tier):
    """Recency only. This is what the runtime does today."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.entries = OrderedDict()

    def __contains__(self, key):
        return key in self.entries

    def __len__(self):
        return len(self.entries)

    def touch(self, key, pos):
        self.entries.move_to_end(key)

    def insert(self, key, pos):
        if key in self.entries:
            self.entries.move_to_end(key)
            return True, None
        self.entries[key] = pos
        if len(self.entries) > self.capacity:
            victim, _ = self.entries.popitem(last=False)
            return True, victim
        return True, None

    def remove(self, key):
        self.entries.pop(key, None)


class OptTier(Tier):
    """Belady. Evicts whatever is used furthest in the future.

    Not implementable online; it exists to bound every other policy. If OPT
    barely beats LRU on a real trace, the access pattern has no residency
    headroom left and the whole policy line is dead.
    """

    def __init__(self, capacity, next_use):
        super().__init__(capacity)
        self.next_use = next_use          # request position -> next position
        self.entries = {}                 # key -> its next use position
        self.heap = []                    # (-next_use, key), lazily validated

    def __contains__(self, key):
        return key in self.entries

    def __len__(self):
        return len(self.entries)

    def _record(self, key, pos):
        nxt = self.next_use[pos]
        self.entries[key] = nxt
        heapq.heappush(self.heap, (-nxt, key))

    def touch(self, key, pos):
        self._record(key, pos)

    def insert(self, key, pos):
        if key in self.entries:
            self._record(key, pos)
            return True, None
        victim = None
        if len(self.entries) >= self.capacity:
            while self.heap:
                negative, candidate = heapq.heappop(self.heap)
                if self.entries.get(candidate) != -negative:
                    continue
                if -negative <= self.next_use[pos]:
                    # Everything resident is needed sooner than the
                    # candidate, so caching it would cost a nearer key.
                    heapq.heappush(self.heap, (negative, candidate))
                    return False, None
                victim = candidate
                del self.entries[candidate]
                break
        self._record(key, pos)
        return True, victim

    def remove(self, key):
        self.entries.pop(key, None)


class LfuTier(Tier):
    """Frequency, recency as the tie-break. Evicts the least-used resident."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.entries = {}                 # key -> (frequency, last position)
        self.heap = []                    # (frequency, position, key)

    def __contains__(self, key):
        return key in self.entries

    def __len__(self):
        return len(self.entries)

    def _record(self, key, pos, frequency):
        self.entries[key] = (frequency, pos)
        heapq.heappush(self.heap, (frequency, pos, key))

    def touch(self, key, pos):
        frequency = self.entries[key][0] + 1
        self._record(key, pos, frequency)

    def insert(self, key, pos):
        if key in self.entries:
            self.touch(key, pos)
            return True, None
        victim = None
        if len(self.entries) >= self.capacity:
            while self.heap:
                frequency, position, candidate = heapq.heappop(self.heap)
                if self.entries.get(candidate) == (frequency, position):
                    victim = candidate
                    del self.entries[candidate]
                    break
        self._record(key, pos, 1)
        return True, victim

    def remove(self, key):
        self.entries.pop(key, None)


class SlruTier(Tier):
    """Segmented LRU: one reuse promotes a key out of the eviction path.

    An expert seen once sits in probation and leaves first. An expert seen
    twice moves to the protected segment, which is what separates a genuinely
    hot expert from a one-off under a fixed slot count.
    """

    PROTECTED_FRACTION = 0.8

    def __init__(self, capacity):
        super().__init__(capacity)
        self.protected_capacity = max(1, int(capacity * self.PROTECTED_FRACTION))
        self.probation_capacity = max(1, capacity - self.protected_capacity)
        self.probation = OrderedDict()
        self.protected = OrderedDict()

    def __contains__(self, key):
        return key in self.probation or key in self.protected

    def __len__(self):
        return len(self.probation) + len(self.protected)

    def touch(self, key, pos):
        if key in self.protected:
            self.protected.move_to_end(key)
            return
        del self.probation[key]
        self.protected[key] = pos
        if len(self.protected) > self.protected_capacity:
            demoted, demoted_pos = self.protected.popitem(last=False)
            self.probation[demoted] = demoted_pos

    def insert(self, key, pos):
        if key in self:
            self.touch(key, pos)
            return True, None
        self.probation[key] = pos
        victim = None
        if len(self) > self.capacity:
            if self.probation:
                victim, _ = self.probation.popitem(last=False)
            else:
                victim, _ = self.protected.popitem(last=False)
        return True, victim

    def remove(self, key):
        self.probation.pop(key, None)
        self.protected.pop(key, None)


class TinyLfuTier(Tier):
    """LRU with a frequency admission filter.

    On a full cache the candidate must be estimated hotter than the key it
    would displace, otherwise it is served without being retained. This is the
    policy that protects a warm working set from a scan, which is the failure
    mode of plain LRU here: 258 insertions per token sweep the whole tier.

    The frequency estimate is exact rather than sketched, halved every
    sample window so it tracks a moving distribution instead of the whole run.
    """

    def __init__(self, capacity):
        super().__init__(capacity)
        self.entries = OrderedDict()
        self.frequency = defaultdict(int)
        self.sample_window = 10 * capacity
        self.seen = 0

    def __contains__(self, key):
        return key in self.entries

    def __len__(self):
        return len(self.entries)

    def _count(self, key):
        self.frequency[key] += 1
        self.seen += 1
        if self.seen >= self.sample_window:
            self.seen = 0
            for tracked in list(self.frequency):
                halved = self.frequency[tracked] >> 1
                if halved:
                    self.frequency[tracked] = halved
                else:
                    del self.frequency[tracked]

    def touch(self, key, pos):
        self._count(key)
        self.entries.move_to_end(key)

    def insert(self, key, pos):
        self._count(key)
        if key in self.entries:
            self.entries.move_to_end(key)
            return True, None
        if len(self.entries) >= self.capacity:
            victim = next(iter(self.entries))
            if self.frequency[key] <= self.frequency[victim]:
                return False, None
            self.entries.popitem(last=False)
            self.entries[key] = pos
            return True, victim
        self.entries[key] = pos
        return True, None

    def remove(self, key):
        self.entries.pop(key, None)


class PinnedTier(Tier):
    """LRU over a reserved segment, with a profiled hot set pinned resident.

    This is the offline hotlist in ds4_streaming_hotlist.inc expressed as a
    policy. The pinned set is derived from the opening slice of the trace, not
    from the whole of it, so the measurement is not answering with its own
    input.
    """

    def __init__(self, capacity, pinned_keys):
        super().__init__(capacity)
        self.pinned = set(list(pinned_keys)[:max(0, capacity - 1)])
        self.entries = OrderedDict()
        self.lru_capacity = capacity - len(self.pinned)

    def __contains__(self, key):
        return key in self.pinned or key in self.entries

    def __len__(self):
        return len(self.pinned) + len(self.entries)

    def touch(self, key, pos):
        if key in self.entries:
            self.entries.move_to_end(key)

    def insert(self, key, pos):
        if key in self.pinned:
            return True, None
        if key in self.entries:
            self.entries.move_to_end(key)
            return True, None
        self.entries[key] = pos
        if len(self.entries) > self.lru_capacity:
            victim, _ = self.entries.popitem(last=False)
            return True, victim
        return True, None

    def remove(self, key):
        self.entries.pop(key, None)


def flatten(tokens):
    return [key for tok in tokens for key in tok]


def next_use_positions(sequence):
    """For each request position, the next position that asks for the same key."""
    never = len(sequence)
    positions = [never] * never
    last_seen = {}
    for index in range(never - 1, -1, -1):
        key = sequence[index]
        positions[index] = last_seen.get(key, never)
        last_seen[key] = index
    return positions


def profiled_hot_keys(tokens, fraction, capacity):
    """Rank keys by how often they appear in the opening slice of the trace."""
    span = max(1, int(len(tokens) * fraction))
    counts = Counter(key for tok in tokens[:span] for key in tok)
    return [key for key, _ in counts.most_common(capacity)]


def make_gpu_tier(name, capacity, tokens, sequence, pin_fraction):
    if name == "lru":
        return LruTier(capacity)
    if name == "opt":
        return OptTier(capacity, next_use_positions(sequence))
    if name == "lfu":
        return LfuTier(capacity)
    if name == "slru":
        return SlruTier(capacity)
    if name == "tinylfu":
        return TinyLfuTier(capacity)
    if name == "pinned":
        half = max(1, capacity // 2)
        return PinnedTier(capacity,
                          profiled_hot_keys(tokens, pin_fraction, half))
    raise SystemExit(f"unknown gpu policy: {name}")


def replay_two_tier(tokens, gpu_slots, host_slots, policy,
                    gpu_policy="lru", pin_fraction=0.25):
    if policy == "inclusive" and gpu_policy == "pinned":
        raise SystemExit(
            "pinned residency and an inclusive host tier are incompatible: a "
            "pinned key nothing requests ages out of the host tier while "
            "staying in VRAM, so GPU residency stops being a subset")
    sequence = flatten(tokens)
    gpu = make_gpu_tier(gpu_policy, gpu_slots, tokens, sequence, pin_fraction)
    host = LruTier(host_slots)
    gpu_hits = host_hits = ssd_fills = 0

    for pos, key in enumerate(sequence):
        if key in gpu:
            gpu_hits += 1
            gpu.touch(key, pos)
            if policy == "inclusive":
                if key not in host:
                    raise AssertionError("inclusive host tier lost a GPU key")
                host.touch(key, pos)
            continue

        if key in host:
            host_hits += 1
            if policy == "exclusive":
                admitted, victim = gpu.insert(key, pos)
                if admitted:
                    host.remove(key)
                    if victim is not None:
                        host.insert(victim, pos)
                else:
                    # Declined by the admission filter: the bytes are served
                    # from the host tier without being promoted.
                    host.touch(key, pos)
            else:
                host.touch(key, pos)
                gpu.insert(key, pos)
            continue

        ssd_fills += 1
        if policy == "inclusive":
            _, host_victim = host.insert(key, pos)
            if host_victim is not None:
                gpu.remove(host_victim)
            gpu.insert(key, pos)
        else:
            admitted, victim = gpu.insert(key, pos)
            if admitted:
                if victim is not None:
                    host.insert(victim, pos)
            else:
                host.insert(key, pos)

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
    parser.add_argument("--gpu-policy",
                        choices=("lru", "opt", "lfu", "slru", "tinylfu",
                                 "pinned"),
                        action="append",
                        help="GPU-tier residency policy (default: lru, the "
                             "runtime's). opt is Belady and bounds the rest")
    parser.add_argument("--pin-fraction", type=float, default=0.25,
                        help="fraction of the trace the pinned policy profiles "
                             "its hot set from (default: 0.25)")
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
    args.gpu_policy = list(dict.fromkeys(args.gpu_policy or ["lru"]))
    if not 0.0 < args.pin_fraction <= 1.0:
        parser.error("--pin-fraction must be in (0, 1]")
    if "inclusive" in args.policy and any(
            slots < args.gpu_slots for slots in args.host_slots):
        parser.error("inclusive policy requires host slots >= GPU slots")
    if "inclusive" in args.policy and "pinned" in args.gpu_policy:
        parser.error("--gpu-policy pinned cannot pair with --policy inclusive")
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
              f"{'policy':>10} {'gpu-pol':>8} {'gpu-hit%':>9} {'host-hit%':>10} "
              f"{'ssd-fill%':>10} {'ms/token':>10} {'tok/s':>8}")
    else:
        print(f"{'gpu':>6} {'host':>7} {'policy':>10} {'gpu-pol':>8} "
              f"{'gpu-hit%':>9} {'host-hit%':>10} {'ssd-fill%':>10} "
              f"{'ms/token':>10} {'tok/s':>8}")
    for policy in args.policy:
        for gpu_policy in args.gpu_policy:
            for host_slots in args.host_slots:
                gh, hh, sf, total = replay_two_tier(
                    tokens, args.gpu_slots, host_slots, policy,
                    gpu_policy, args.pin_fraction)
                ms_per_token, tokens_per_sec = projected_service(
                    gh, hh, sf, total,
                    args.ssd_us, args.pcie_us, args.compute_ms)
                if manifest:
                    slot_mib = manifest["routed_slot_bytes_padded"] / 1048576.0
                    print(f"{args.gpu_slots:>6} {host_slots:>7} "
                          f"{args.gpu_slots * slot_mib:>9.1f} "
                          f"{host_slots * slot_mib:>9.1f} {policy:>10} "
                          f"{gpu_policy:>8} "
                          f"{100.0*gh/total:>8.1f}% {100.0*hh/total:>9.1f}% "
                          f"{100.0*sf/total:>9.1f}% {ms_per_token:>10.1f} "
                          f"{tokens_per_sec:>8.2f}")
                else:
                    print(f"{args.gpu_slots:>6} {host_slots:>7} {policy:>10} "
                          f"{gpu_policy:>8} "
                          f"{100.0*gh/total:>8.1f}% {100.0*hh/total:>9.1f}% "
                          f"{100.0*sf/total:>9.1f}% {ms_per_token:>10.1f} "
                          f"{tokens_per_sec:>8.2f}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    two_tier_flags = {
        "--gpu-slots", "--host-slots", "--policy", "--gpu-policy",
        "--pin-fraction", "--ssd-us", "--pcie-us", "--compute-ms", "--help",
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
