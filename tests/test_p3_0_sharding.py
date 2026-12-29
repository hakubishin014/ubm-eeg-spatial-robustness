"""TDD tests for P3-0 CPU sharding, shard_manifest generation, and 318-run verification."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestP30Sharding(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset_dir = PROJECT_ROOT / "data" / "raw" / "ds004362"
        self.config_path = PROJECT_ROOT / "configs" / "exp_matrix.yaml"
        self.folds_path = PROJECT_ROOT / "runs" / "splits" / "subject_folds_seed42.json"
        self.ledger_path = PROJECT_ROOT / "runs" / "cu_ledger.csv"

    def test_expected_318_runs_and_cohort_flags(self) -> None:
        from scripts.build_p3_shards import enumerate_expected_primary_runs
        from src.config_loader import load_experiment_config

        cfg = load_experiment_config(self.config_path, allow_hold_override=False, verify_manifests=True)
        expected = enumerate_expected_primary_runs(self.dataset_dir, cfg)

        self.assertEqual(len(expected), 318)
        ids = [r["shard_id"] for r in expected]
        self.assertEqual(len(set(ids)), 318)

        # Excluded primary subjects must never appear
        excluded = {"sub-088", "sub-092", "sub-100"}
        self.assertTrue(all(r["subject"] not in excluded for r in expected))

        # Cohort totals must match exp_matrix.yaml exactly
        self.assertEqual(sum(1 for r in expected if r["cohort_membership"]["in_primary_n106"]), 318)
        self.assertEqual(sum(1 for r in expected if r["cohort_membership"]["in_loo_sub089_n105"]), 315)
        self.assertEqual(sum(1 for r in expected if r["cohort_membership"]["in_loo_sub104run8_n106"]), 317)
        self.assertEqual(sum(1 for r in expected if r["cohort_membership"]["in_loo_both_n105"]), 314)

        self.assertEqual(
            sum(r["expected_clean_windows"] for r in expected if r["cohort_membership"]["in_primary_n106"]),
            4450,
        )
        self.assertEqual(
            sum(r["expected_clean_windows"] for r in expected if r["cohort_membership"]["in_loo_sub089_n105"]),
            4408,
        )
        self.assertEqual(
            sum(r["expected_clean_windows"] for r in expected if r["cohort_membership"]["in_loo_sub104run8_n106"]),
            4438,
        )
        self.assertEqual(
            sum(r["expected_clean_windows"] for r in expected if r["cohort_membership"]["in_loo_both_n105"]),
            4396,
        )

    def test_verify_shards_detects_sha256_and_window_mismatch(self) -> None:
        from scripts.build_p3_shards import verify_shards_against_expected

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            shard_file = tmp / "sub-001_run-4.npz"
            shard_file.write_bytes(b"fake-npz-bytes")
            real_sha = hashlib.sha256(b"fake-npz-bytes").hexdigest()

            expected = [
                {
                    "shard_id": "sub-001_run-4",
                    "subject": "sub-001",
                    "run": 4,
                    "expected_clean_windows": 14,
                    "cohort_membership": {
                        "in_primary_n106": True,
                        "in_loo_sub089_n105": True,
                        "in_loo_sub104run8_n106": True,
                        "in_loo_both_n105": True,
                    },
                },
                {
                    "shard_id": "sub-001_run-8",
                    "subject": "sub-001",
                    "run": 8,
                    "expected_clean_windows": 14,
                    "cohort_membership": {
                        "in_primary_n106": True,
                        "in_loo_sub089_n105": True,
                        "in_loo_sub104run8_n106": True,
                        "in_loo_both_n105": True,
                    },
                },
            ]

            # Matching manifest
            ok_manifest = {
                "shards": [
                    {
                        "shard_id": "sub-001_run-4",
                        "path": str(shard_file),
                        "sha256": real_sha,
                        "clean_windows": 14,
                        "bad_channel_mask_all_false": True,
                    }
                ]
            }
            res_ok = verify_shards_against_expected(expected, ok_manifest, project_root=tmp)
            self.assertEqual(res_ok["matched_count"], 1)
            self.assertEqual(res_ok["mismatched_count"], 0)
            self.assertEqual(res_ok["missing_count"], 1)

            # Corrupt SHA-256 and wrong window count
            bad_manifest = {
                "shards": [
                    {
                        "shard_id": "sub-001_run-4",
                        "path": str(shard_file),
                        "sha256": "0" * 64,
                        "clean_windows": 12,
                        "bad_channel_mask_all_false": True,
                    }
                ]
            }
            res_bad = verify_shards_against_expected(expected, bad_manifest, project_root=tmp)
            self.assertEqual(res_bad["matched_count"], 0)
            self.assertEqual(res_bad["mismatched_count"], 1)
            self.assertEqual(res_bad["missing_count"], 1)
            issues = res_bad["mismatched"][0]["issues"]
            self.assertIn("sha256_mismatch", issues)
            self.assertIn("clean_windows_mismatch", issues)

    def test_cu_ledger_remains_0_069445(self) -> None:
        """Updated post-P3-1: assert ledger >= 0.164555 CU and sum(est_cu) == cumulative_cu."""
        import csv

        from scripts.build_p3_shards import read_ledger_cumulative_cu

        with self.ledger_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 0)
        est_sum = round(sum(float(r["est_cu"]) for r in rows), 6)
        cum_last = read_ledger_cumulative_cu(self.ledger_path)
        self.assertGreaterEqual(cum_last, 0.164555)
        self.assertAlmostEqual(est_sum, cum_last, places=6)

    def test_real_run_manifest_and_verification_artifacts(self) -> None:
        manifest_path = PROJECT_ROOT / "runs" / "shards" / "shard_manifest.json"
        verify_path = PROJECT_ROOT / "runs" / "shards" / "shard_verification_318.json"
        if not manifest_path.exists() or not verify_path.exists():
            self.skipTest("P3-0 artifacts not generated yet; run scripts/build_p3_shards.py first.")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify = json.loads(verify_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["cu_cost"], 0.0)
        self.assertEqual(manifest["expected_primary_count"], 318)
        self.assertEqual(verify["expected_count"], 318)
        self.assertEqual(
            verify["matched_count"] + verify["mismatched_count"] + verify["missing_count"],
            318,
        )
        self.assertEqual(verify["mismatched_count"], 0)
        self.assertTrue(all(s["bad_channel_mask_all_false"] for s in manifest["shards"]))

    def test_canonical_shard_manifest_roundtrip_on_real_sub001_run4(self) -> None:
        """G-3: Round-trip test generating manifest from real runs/shards/sub-001_run-4.npz and validating SHA-256 + windows."""
        from scripts.build_p3_shards import enumerate_expected_primary_runs
        from src.config_loader import load_experiment_config
        from src.data.shard_builder import compute_file_sha256, generate_shard_manifest
        from src.p3_runner_common import ShardManifestError, validate_single_shard_entry

        real_shard = PROJECT_ROOT / "runs" / "shards" / "sub-001_run-4.npz"
        self.assertTrue(real_shard.is_file(), f"Expected real shard at {real_shard}")

        cfg = load_experiment_config(self.config_path, allow_hold_override=False, verify_manifests=True)
        expected = enumerate_expected_primary_runs(self.dataset_dir, cfg)
        splits = json.loads(self.folds_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            out_manifest_path = Path(td) / "shard_manifest.json"
            manifest = generate_shard_manifest(
                shards_dir=PROJECT_ROOT / "runs" / "shards",
                cfg=cfg,
                expected_runs=expected,
                project_root=PROJECT_ROOT,
                ledger_cumulative_cu=0.069445,
                output_manifest_path=out_manifest_path,
            )
            self.assertTrue(out_manifest_path.is_file())
            self.assertEqual(manifest["expected_primary_count"], 318)
            self.assertEqual(manifest["expected_primary_clean_windows"], 4450)
            self.assertGreaterEqual(manifest["present_shard_count"], 1)

            sub001_entries = [s for s in manifest["shards"] if s["shard_id"] == "sub-001_run-4"]
            self.assertEqual(len(sub001_entries), 1)
            entry = sub001_entries[0]
            self.assertEqual(entry["sha256"], compute_file_sha256(real_shard))
            self.assertEqual(entry["clean_windows"], splits["per_subject_counts"]["sub-001"]["runs"]["4"]["total"])
            self.assertTrue(entry["bad_channel_mask_all_false"])

            # Validate single entry with live SHA-256 recomputation and window check
            validated = validate_single_shard_entry(
                entry,
                expected_clean_windows=14,
                excluded_subjects=set(cfg["cohort_and_exclusions"]["excluded_subjects"]),
                project_root=PROJECT_ROOT,
            )
            self.assertEqual(validated["clean_windows"], 14)

            # Tampering with SHA-256 must fail live recomputation
            tampered = dict(entry, sha256="f" * 64)
            with self.assertRaises(ShardManifestError):
                validate_single_shard_entry(
                    tampered,
                    expected_clean_windows=14,
                    excluded_subjects=set(cfg["cohort_and_exclusions"]["excluded_subjects"]),
                    project_root=PROJECT_ROOT,
                )


if __name__ == "__main__":
    unittest.main()
