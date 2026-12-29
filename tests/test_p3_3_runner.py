#!/usr/bin/env python3
"""Unit tests for scripts/p3_3_run_l4.py (no GPU / no Colab network)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import p3_3_run_l4 as p33
from src.p3_runner_common import find_direct_cu_guard_violations, run_gpu_stage


class TestP33Runner(unittest.TestCase):
    def test_pass_count_k_histogram_and_priority_order(self) -> None:
        chunks = p33.build_p3_3_chunks(PROJECT_ROOT / p33.CHANNEL_SETS_MANIFEST)
        self.assertEqual(list(chunks.keys()), ["D", "C", "A", "B"])

        all_specs = [s for cid in p33.CHUNK_ORDER for s in chunks[cid]]
        self.assertEqual(len(all_specs), 26)
        self.assertEqual(len({s["condition_key"] for s in all_specs}), 26)

        k_hist = {64: 0, 32: 0, 16: 0, 8: 0}
        for s in all_specs:
            k_hist[int(s["target_channels"])] += 1
        self.assertEqual(k_hist, {64: 5, 32: 7, 16: 7, 8: 7})

        # Block D: coord_shuffled_3d (3 passes, fsaverage_1005, K=64, seeds 701/702/703)
        self.assertEqual(len(chunks["D"]), 3)
        self.assertEqual([s["seed"] for s in chunks["D"]], [701, 702, 703])
        self.assertTrue(all(s["template"] == "fsaverage_1005" for s in chunks["D"]))
        self.assertTrue(all(s["reference_scheme"] == "native_ref" for s in chunks["D"]))
        self.assertTrue(all(s["mode"] == "coord_shuffled_3d" for s in chunks["D"]))
        self.assertTrue(all(s["target_channels"] == 64 for s in chunks["D"]))

        # Block C: pre_dropout_car_64 (6 passes, fsaverage_1005, motor_cortex_drop & uniform, K=32/16/8)
        self.assertEqual(len(chunks["C"]), 6)
        self.assertTrue(all(s["template"] == "fsaverage_1005" for s in chunks["C"]))
        self.assertTrue(all(s["reference_scheme"] == "pre_dropout_car_64" for s in chunks["C"]))
        self.assertEqual({s["mode"] for s in chunks["C"]}, {"motor_cortex_drop", "uniform"})
        self.assertEqual({s["target_channels"] for s in chunks["C"]}, {32, 16, 8})

        # Block A: standard_1005 native_ref (10 passes, shared K=64 FIRST)
        self.assertEqual(len(chunks["A"]), 10)
        self.assertEqual(chunks["A"][0]["target_channels"], 64)
        self.assertTrue(all(s["template"] == "standard_1005" for s in chunks["A"]))
        self.assertTrue(all(s["reference_scheme"] == "native_ref" for s in chunks["A"]))
        self.assertEqual(
            {s["mode"] for s in chunks["A"][1:]},
            {"uniform", "motor_cortex_keep", "motor_cortex_drop"},
        )

        # Block B: standard_1005 post_dropout_car_k (7 passes, shared K=64 FIRST)
        self.assertEqual(len(chunks["B"]), 7)
        self.assertEqual(chunks["B"][0]["target_channels"], 64)
        self.assertTrue(all(s["template"] == "standard_1005" for s in chunks["B"]))
        self.assertTrue(all(s["reference_scheme"] == "post_dropout_car_k" for s in chunks["B"]))
        self.assertEqual(
            {s["mode"] for s in chunks["B"][1:]},
            {"uniform", "motor_cortex_keep"},
        )

    def test_warmup_specs_and_budget_constants(self) -> None:
        warmup = p33.build_warmup_specs(PROJECT_ROOT / p33.CHANNEL_SETS_MANIFEST)
        self.assertEqual(len(warmup), 2)
        self.assertEqual(
            [w["reference_scheme"] for w in warmup],
            ["native_ref", "post_dropout_car_k"],
        )
        self.assertTrue(all(w["template"] == "fsaverage_1005" for w in warmup))
        self.assertTrue(all(w["target_channels"] == 64 for w in warmup))
        self.assertGreaterEqual(p33.SINGLE_SESSION_PLANNED_CU, 4.50)
        self.assertLessEqual(p33.SINGLE_SESSION_PLANNED_CU, 4.80)
        self.assertGreaterEqual(p33.CONTINGENCY_REALLOCATION_CU, 0.0)
        self.assertLessEqual(p33.CONTINGENCY_REALLOCATION_CU, 1.50)

    def test_no_direct_cu_guard_violations(self) -> None:
        violations = find_direct_cu_guard_violations(PROJECT_ROOT)
        p33_violations = [v for v in violations if "p3_3_run_l4.py" in str(v.get("file", ""))]
        self.assertEqual(p33_violations, [])

    def test_dry_run_via_common_runner(self) -> None:
        res = run_gpu_stage(
            p33.STAGE_ID,
            p33.SINGLE_SESSION_PLANNED_CU,
            lambda ctx: {"skipped": True},
            config_path=PROJECT_ROOT / "configs/exp_matrix.yaml",
            ledger_path=PROJECT_ROOT / "runs/cu_ledger.csv",
            reservations_path=PROJECT_ROOT / "runs/cu_reservations.jsonl",
            shard_manifest_path=PROJECT_ROOT / "runs/shards/shard_manifest.json",
            contingency_reallocation_cu=p33.CONTINGENCY_REALLOCATION_CU,
            dry_run=True,
            is_1batch_smoke=False,
            cu_rate_per_hour=p33.DEFAULT_L4_RATE,
            project_root=PROJECT_ROOT,
        )
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["reconciliation_status"], "DRY_RUN_NO_LEDGER_WRITE")
        self.assertLessEqual(res["budget_before"]["projected_cu"], 14.0)
        self.assertEqual(res["session_guard"]["max_concurrent_sessions"], 1)
        self.assertEqual(res["session_guard"]["max_session_stops"], 13)
        self.assertGreaterEqual(res["session_guard"]["remaining_stops"], 1)


if __name__ == "__main__":
    unittest.main()
