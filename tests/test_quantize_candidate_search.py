#!/usr/bin/env python3
"""CPU-only tests for the offline quantization candidate planner."""

from pathlib import Path
import unittest

from tools.quantize_candidate_search import (
    CandidateError,
    build_argv,
    evaluate_record,
    load_profiles,
    parse_manifest_output,
)


class QuantizeCandidateSearchTests(unittest.TestCase):
    def test_profile_file_and_argv_are_deterministic(self):
        profiles = load_profiles(Path("tools/quantize_candidate_profiles.json"))
        self.assertEqual([profile.name for profile in profiles], [
            "current-q2",
            "q2-q4-down",
            "q4-routed",
        ])
        argv = build_argv(
            profiles[0],
            quantizer=Path("./gguf-tools/deepseek4-quantize"),
            hf=Path("/models/flash"),
            template=Path("/models/template.gguf"),
            imatrix=Path("/models/flash.dat"),
            output=None,
            dry_run=True,
            imatrix_strict=True,
            threads=8,
        )
        self.assertEqual(argv[:6], [
            "gguf-tools/deepseek4-quantize",
            "--hf",
            "/models/flash",
            "--template",
            "/models/template.gguf",
            "--dry-run",
        ])
        self.assertIn("--imatrix", argv)
        self.assertEqual(argv[-2:], ["--threads", "8"])

    def test_manifest_parser_requires_physical_slot_bytes(self):
        output = (
            "n_tensors: 12\n"
            "tensor_bytes_unpadded: 1000\n"
            "tensor_bytes_padded: 1024\n"
            "approx_file_bytes: 2048\n"
            "precision_manifest: version=1;imatrix=external;experts=256;"
            "routed_slot_bytes_unpadded=100;routed_slot_bytes_padded=128;"
            "bytes_unpadded=1000;bytes_padded=1024\n"
        )
        parsed = parse_manifest_output(output)
        self.assertEqual(parsed["routed_slot_bytes_padded"], 128)
        self.assertEqual(parsed["bytes_padded"], 1024)
        self.assertEqual(parsed["tensor_bytes_padded"], 1024)
        self.assertEqual(parsed["imatrix"], "external")

        with self.assertRaises(CandidateError):
            parse_manifest_output("n_tensors: 1\n")

    def test_evaluator_distinguishes_quality_speed_and_incomplete(self):
        baseline = {
            "avg_nll": 0.401186382,
            "first_match": 55,
            "avg_lcp": 4.760,
            "prefill_tps": 230.60,
            "gen_tps": 5.16,
        }
        criteria = dict(
            max_nll_delta=0.005,
            min_first_match=55,
            min_avg_lcp=4.760,
            min_prefill_ratio=0.95,
            min_gen_ratio=0.95,
        )
        accepted = evaluate_record({"name": "good", **baseline}, baseline, **criteria)
        self.assertEqual(accepted["status"], "accepted")

        quality = evaluate_record(
            {"name": "bad-quality", **baseline, "avg_nll": 0.5},
            baseline,
            **criteria,
        )
        self.assertEqual(quality["status"], "rejected_quality")

        speed = evaluate_record(
            {"name": "bad-speed", **baseline, "gen_tps": 1.0},
            baseline,
            **criteria,
        )
        self.assertEqual(speed["status"], "rejected_speed")

        incomplete = evaluate_record({"name": "missing"}, baseline, **criteria)
        self.assertEqual(incomplete["status"], "incomplete")

        with self.assertRaises(CandidateError):
            evaluate_record(
                {"name": "bad-baseline", **baseline},
                {**baseline, "first_match": 55.5},
                **criteria,
            )


if __name__ == "__main__":
    unittest.main()
