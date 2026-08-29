#!/usr/bin/env python3
"""CPU-only tests for the routed-expert cache replayer's residency policies."""

import unittest

from tools.sim_expert_cache import (
    LruTier,
    OptTier,
    PinnedTier,
    SlruTier,
    TinyLfuTier,
    flatten,
    next_use_positions,
    profiled_hot_keys,
    replay_two_tier,
)


def token_stream(pattern, repeats):
    """One token per repeat, each token requesting the keys in pattern."""
    return [list(pattern) for _ in range(repeats)]


class NextUseTests(unittest.TestCase):
    def test_last_occurrence_points_past_the_end(self):
        sequence = ["a", "b", "a", "c"]
        self.assertEqual(next_use_positions(sequence), [2, 4, 4, 4])


class TierTests(unittest.TestCase):
    def test_lru_evicts_the_least_recently_used(self):
        tier = LruTier(2)
        self.assertEqual(tier.insert("a", 0), (True, None))
        self.assertEqual(tier.insert("b", 1), (True, None))
        tier.touch("a", 2)
        self.assertEqual(tier.insert("c", 3), (True, "b"))
        self.assertIn("a", tier)
        self.assertNotIn("b", tier)

    def test_opt_evicts_the_key_used_furthest_ahead(self):
        # b is never requested again and c is, so b must be the victim even
        # though a was admitted first and is the older entry.
        sequence = ["a", "b", "c", "a", "c"]
        tier = OptTier(2, next_use_positions(sequence))
        tier.insert("a", 0)
        tier.insert("b", 1)
        self.assertEqual(tier.insert("c", 2), (True, "b"))

    def test_opt_declines_a_candidate_needed_later_than_everything_resident(self):
        # d is never requested again while a and b both are, so caching it
        # would displace a key needed sooner. A tie declines as well: not
        # admitting saves an SSD read and an upload for no loss.
        sequence = ["a", "b", "d", "a", "b"]
        tier = OptTier(2, next_use_positions(sequence))
        tier.insert("a", 0)
        tier.insert("b", 1)
        self.assertEqual(tier.insert("d", 2), (False, None))
        self.assertNotIn("d", tier)

    def test_tinylfu_declines_a_candidate_colder_than_its_victim(self):
        tier = TinyLfuTier(1)
        tier.insert("hot", 0)
        for pos in range(1, 6):
            tier.touch("hot", pos)
        admitted, victim = tier.insert("cold", 6)
        self.assertFalse(admitted)
        self.assertIsNone(victim)
        self.assertIn("hot", tier)

    def test_slru_protects_a_key_after_one_reuse(self):
        tier = SlruTier(4)
        for index, key in enumerate("abcd"):
            tier.insert(key, index)
        tier.touch("a", 4)
        self.assertIn("a", tier.protected)
        self.assertNotIn("a", tier.probation)

    def test_pinned_holds_its_profiled_set_and_respects_capacity(self):
        tier = PinnedTier(3, ["hot"])
        for index in range(10):
            tier.insert(("cold", index), index)
        self.assertIn("hot", tier)
        self.assertLessEqual(len(tier), 3)

    def test_capacity_is_never_exceeded(self):
        for tier in (LruTier(5), SlruTier(5), TinyLfuTier(5)):
            for index in range(50):
                tier.insert(("k", index), index)
            self.assertLessEqual(len(tier), 5, type(tier).__name__)


class ProfiledHotKeysTests(unittest.TestCase):
    def test_the_hot_set_comes_only_from_the_opening_slice(self):
        # Ten tokens: "early" appears only in the first half, "late" only in
        # the second. A hot set profiled from 0.25 of the trace must not have
        # seen "late", or the policy would be answering with its own input.
        tokens = [["early"] for _ in range(5)] + [["late"] for _ in range(5)]
        self.assertEqual(profiled_hot_keys(tokens, 0.25, 4), ["early"])


class ReplayTests(unittest.TestCase):
    def test_flatten_preserves_request_order(self):
        self.assertEqual(flatten([["a", "b"], ["c"]]), ["a", "b", "c"])

    def test_every_request_lands_in_exactly_one_service_class(self):
        tokens = token_stream([(0, e) for e in range(8)], 12)
        for policy in ("exclusive", "inclusive"):
            for gpu_policy in ("lru", "opt", "lfu", "slru", "tinylfu",
                               "pinned"):
                if policy == "inclusive" and gpu_policy == "pinned":
                    continue
                gpu, host, ssd, total = replay_two_tier(
                    tokens, 4, 8, policy, gpu_policy)
                self.assertEqual(gpu + host + ssd, total,
                                 f"{policy}/{gpu_policy}")
                self.assertEqual(total, 8 * 12)

    def test_pinned_residency_refuses_an_inclusive_host_tier(self):
        tokens = token_stream([(0, e) for e in range(4)], 3)
        with self.assertRaises(SystemExit):
            replay_two_tier(tokens, 2, 4, "inclusive", "pinned")

    def test_a_working_set_that_fits_misses_only_once_per_key(self):
        tokens = token_stream([(0, e) for e in range(6)], 20)
        gpu, _, ssd, _ = replay_two_tier(tokens, 6, 6, "exclusive", "lru")
        self.assertEqual(ssd, 6)
        self.assertEqual(gpu, 6 * 20 - 6)

    def test_belady_is_an_upper_bound_on_gpu_residency(self):
        # Two hot keys per token plus a rotating cold one, into three slots.
        tokens = [[("h", 0), ("h", 1), ("c", index % 9)] for index in range(60)]
        best = replay_two_tier(tokens, 3, 3, "exclusive", "opt")[0]
        for gpu_policy in ("lru", "lfu", "slru", "tinylfu"):
            other = replay_two_tier(tokens, 3, 3, "exclusive", gpu_policy)[0]
            self.assertLessEqual(other, best, gpu_policy)


if __name__ == "__main__":
    unittest.main()
