"""Unit tests for 0-CU P3-3 official summary & lbfgs probing sync (U-4)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import p3_5_sync_p3_3 as sync_mod  # noqa: E402


class TestP35SyncP33(unittest.TestCase):
    """Tests covering protocol invariants, paired bootstrap math, and sync hygiene."""

    def test_protocol_constants_match_official_p3_5(self) -> None:
        self.assertEqual(sync_mod.SOLVER_NAME, "lbfgs")
        self.assertEqual(sync_mod.SOLVER_TOL, 1e-3)
        self.assertEqual(sync_mod.SOLVER_MAX_ITER, 1000)
        self.assertEqual(sync_mod.CLASS_WEIGHT, "balanced")
        self.assertEqual(sync_mod.PROBE_SEED, 20260202)
        self.assertEqual(sync_mod.BOOTSTRAP_SEED, 20260101)
        self.assertEqual(sync_mod.BOOTSTRAP_RESAMPLES, 1000)
        self.assertEqual(sync_mod.C_GRID_64CH, (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0))
        self.assertEqual(sync_mod.C_GRID_REDUCED_K, (1e-3, 1e-2, 1e-1, 1.0, 10.0))

    def test_paired_subject_cluster_bootstrap_deterministic_and_zero_for_identical(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.uniform(0.55, 0.70, size=106)
        b = a - 0.02 + rng.normal(0.0, 0.005, size=106)

        res_same = sync_mod.paired_subject_bootstrap_diff(a, a, seed=20260101, n_resamples=1000)
        self.assertEqual(res_same["delta_mean"], 0.0)
        self.assertEqual(res_same["delta_ci95"], [0.0, 0.0])

        res_ab_1 = sync_mod.paired_subject_bootstrap_diff(a, b, seed=20260101, n_resamples=1000)
        res_ab_2 = sync_mod.paired_subject_bootstrap_diff(a, b, seed=20260101, n_resamples=1000)
        self.assertEqual(res_ab_1, res_ab_2)
        self.assertGreater(res_ab_1["delta_mean"], 0.0)
        self.assertLessEqual(res_ab_1["delta_ci95"][0], res_ab_1["delta_mean"])
        self.assertGreaterEqual(res_ab_1["delta_ci95"][1], res_ab_1["delta_mean"])

    def test_classify_template_contrast_ci_counts(self) -> None:
        contrasts = {
            "cell_pos_1": {"delta_ba_ci95": [0.001, 0.020]},
            "cell_pos_2": {"delta_ba_ci95": [0.005, 0.030]},
            "cell_cross_1": {"delta_ba_ci95": [-0.005, 0.015]},
            "cell_cross_zero_edge": {"delta_ba_ci95": [0.0, 0.010]},
            "cell_neg_1": {"delta_ba_ci95": [-0.025, -0.002]},
        }
        tally = sync_mod.summarize_ci_signs(contrasts)
        self.assertEqual(tally["total_cells"], 5)
        self.assertEqual(tally["strictly_positive"], 2)
        self.assertEqual(tally["crossing_zero"], 2)
        self.assertEqual(tally["strictly_negative"], 1)
        self.assertEqual(tally["positive_cells"], ["cell_pos_1", "cell_pos_2"])
        self.assertEqual(tally["crossing_cells"], ["cell_cross_1", "cell_cross_zero_edge"])
        self.assertEqual(tally["negative_cells"], ["cell_neg_1"])

    def test_row_cosine_and_block_d_displacement_metrics(self) -> None:
        a = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        b = np.array([[2.0, 0.0], [0.0, -2.0]], dtype=np.float32)
        cos_vals = sync_mod.row_cosine_similarity(a, b)
        self.assertAlmostEqual(float(cos_vals[0]), 1.0, places=6)
        self.assertAlmostEqual(float(cos_vals[1]), -1.0, places=6)

        coords = np.array(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.2, 0.0]],
            dtype=np.float64,
        )
        perm = np.array([0, 2, 1], dtype=np.int32)
        pc_cos = np.array([[0.9, 0.5, 0.6], [0.8, 0.4, 0.5]], dtype=np.float32)
        stats = sync_mod.compute_block_d_spatial_stats(coords, perm, pc_cos)
        self.assertEqual(stats["fixed_point_count"], 1)
        self.assertEqual(stats["fixed_point_indices"], [0])
        self.assertAlmostEqual(stats["pc_sust_cos_fixed_mean"], 0.85, places=6)
        self.assertAlmostEqual(stats["pc_sust_cos_displaced_mean"], 0.5, places=6)
        expected_disp = float(np.sqrt(0.1**2 + 0.2**2))
        self.assertAlmostEqual(stats["coord_displacement_max_m"], expected_disp, places=6)
        self.assertAlmostEqual(
            stats["coord_displacement_mean_m"], (0.0 + expected_disp + expected_disp) / 3.0, places=6
        )

    def test_within_subject_seed_aggregation_before_bootstrap(self) -> None:
        # Three seeds with complementary per-subject offsets cancel out when averaged within subject
        base = np.linspace(0.55, 0.65, 20)
        s1 = base + 0.03
        s2 = base - 0.03
        s3 = base.copy()
        agg = sync_mod.aggregate_per_subject_across_seeds([s1, s2, s3])
        np.testing.assert_allclose(agg, base, atol=1e-12)

    def test_ledger_and_reservations_audit_is_read_only_and_exact(self) -> None:
        ledger_path = REPO_ROOT / "runs" / "cu_ledger.csv"
        res_path = REPO_ROOT / "runs" / "cu_reservations.jsonl"
        before_ledger = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
        before_res = hashlib.sha256(res_path.read_bytes()).hexdigest()

        audit = sync_mod.audit_cu_and_reservations(ledger_path, res_path, max_session_stops=13)
        self.assertEqual(audit["ledger_rows"], 19)
        self.assertAlmostEqual(audit["cumulative_cu"], 10.643075, places=6)
        self.assertAlmostEqual(audit["sum_est_cu"], 10.643075, places=6)
        self.assertAlmostEqual(audit["remaining_to_stop_work_cu"], 3.356925, places=6)
        self.assertAlmostEqual(audit["remaining_to_hard_cap_cu"], 5.356925, places=6)
        self.assertEqual(audit["session_stops_used"], 11)
        self.assertEqual(audit["max_session_stops"], 13)
        self.assertEqual(audit["remaining_session_stops"], 2)
        self.assertEqual(audit["unreconciled_reservations"], [])
        self.assertFalse(audit["freeze_new_ablations"])
        self.assertFalse(audit["halt_gpu"])

        after_ledger = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
        after_res = hashlib.sha256(res_path.read_bytes()).hexdigest()
        self.assertEqual(before_ledger, after_ledger)
        self.assertEqual(before_res, after_res)

    def test_non_destructive_json_merge_preserves_existing_keys(self) -> None:
        existing = {
            "stage_id": "p3_5_cpu_probing_and_ci",
            "deterministic_conditions": {"k64": {"ba_mean": 0.626516}},
            "loo_cohort_sensitivity_64ch": {"primary": 0.626516},
        }
        p3_3_payload = {"block_c_pre_dropout_car_64": {"cell": {"ba_mean": 0.52}}}
        merged = sync_mod.merge_p3_5_probing_payload(existing, p3_3_payload)
        self.assertEqual(merged["deterministic_conditions"], existing["deterministic_conditions"])
        self.assertEqual(merged["loo_cohort_sensitivity_64ch"], existing["loo_cohort_sensitivity_64ch"])
        self.assertEqual(merged["p3_3_probing"], p3_3_payload)
        self.assertNotIn("p3_3_probing", existing)

    def test_sklearn_lbfgs_smoke_when_available(self) -> None:
        if importlib.util.find_spec("sklearn") is None:
            # .venv does not bundle scikit-learn; official U-4 execution uses /opt/anaconda3/bin/python3
            with self.assertRaises(RuntimeError):
                sync_mod.require_sklearn()
            return

        rng = np.random.default_rng(42)
        n_subj = 12
        per_subj = 10
        subs = np.repeat([f"sub-{i:03d}" for i in range(n_subj)], per_subj)
        y = np.tile(np.array([0, 1] * (per_subj // 2), dtype=np.int32), n_subj)
        X = rng.normal(0.0, 1.0, size=(n_subj * per_subj, 8)).astype(np.float64)
        X[:, 0] += 1.5 * (2 * y - 1)
        folds = [
            {"fold_index": fi, "test_subjects": [f"sub-{i:03d}" for i in range(fi * 3, (fi + 1) * 3)]}
            for fi in range(4)
        ]
        res = sync_mod.run_cv_linear_probe(
            X, y, subs, folds, c_grid=(0.1, 1.0), fixed_cs=None
        )
        self.assertEqual(len(res["chosen_cs"]), 4)
        self.assertEqual(len(res["subject_ba"]), n_subj)
        self.assertGreater(float(np.mean(res["subject_ba"])), 0.75)
        self.assertGreater(float(np.mean(res["subject_auc"])), 0.80)


if __name__ == "__main__":
    unittest.main()
