"""Unit and governance tests for 0-CU CPU B1 lateralized ocular/gaze proxy baseline check."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "p5_b1_eog_baseline.py"
OUTPUT_JSON_PATH = REPO_ROOT / "runs" / "p5_b1_eog_baseline.json"
CU_LEDGER_PATH = REPO_ROOT / "runs" / "cu_ledger.csv"
CU_RESERVATIONS_PATH = REPO_ROOT / "runs" / "cu_reservations.jsonl"
P3_3_SUMMARY_PATH = REPO_ROOT / "runs" / "p3_3_summary.json"
P3_5_PROBING_PATH = REPO_ROOT / "runs" / "p3_5_probing_ci.json"
SYNC_SCRIPT_PATH = REPO_ROOT / "scripts" / "p3_5_sync_p3_3.py"

IMMUTABLE_SHA256 = {
    CU_LEDGER_PATH: "985579dfb27cba0a435c5e0fdf2c43a2230bb66182e1093b5c7a08a690a126ad",
    CU_RESERVATIONS_PATH: "3848d7f27008011f5a500ae731993d861b6c2c2a2cedd070660a9558727fb27c",
    P3_3_SUMMARY_PATH: "28b1f3f6f4c6a501b00c79e702fdfebff3ff5dc032f8b896cff423fa4c9d3c10",
    P3_5_PROBING_PATH: "d6c0bc7b0409ff62114075ce39ff0fc3a774b0366784c8b35d4c1a2bd5c25a3a",
    SYNC_SCRIPT_PATH: "b4a77162a9079b6809d99a8c13cfc56298cf0f549fb514081ecfa1fdb42fbb66",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_b1_module():
    if not SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"Missing B1 script: {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("p5_b1_eog_baseline", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p5_b1_eog_baseline"] = mod
    spec.loader.exec_module(mod)
    return mod


class TestP5B1EogBaseline(unittest.TestCase):
    """Verifies 0-CU B1 ocular/gaze proxy baseline metrics and immutable governance files."""

    def _assert_immutable_files(self) -> None:
        for path, expected in IMMUTABLE_SHA256.items():
            self.assertTrue(path.is_file(), f"Missing protected file: {path}")
            self.assertEqual(_sha256(path), expected, f"Immutable hash changed for {path}")

    def test_01_b1_script_module_and_output_json_exist(self) -> None:
        self._assert_immutable_files()
        mod = _load_b1_module()
        self.assertTrue(hasattr(mod, "compute_b1_eog_baselines"))
        self.assertTrue(OUTPUT_JSON_PATH.is_file(), f"Missing B1 JSON artifact: {OUTPUT_JSON_PATH}")

        payload = json.loads(OUTPUT_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload["gpu_cu_used"], 0.0)
        self.assertEqual(payload["n_subjects"], 106)
        self.assertEqual(payload["n_recordings"], 318)
        self.assertEqual(payload["n_windows"], 4450)
        self.assertEqual(payload["n_t1_windows"], 2225)
        self.assertEqual(payload["n_t2_windows"], 2225)
        self.assertEqual(payload["time_window_s"], [0.5, 4.0])
        self.assertEqual(payload["patch_indices"], [1, 2, 3, 4, 5, 6, 7])

        proxies = payload["proxies"]
        required_keys = (
            "ubm_f7_minus_f8_mean_1d",
            "ubm_f7_minus_f8_patches_7d",
            "ubm_af7_minus_af8_mean_1d",
            "ubm_af7_minus_af8_patches_7d",
            "ubm_fp1_minus_fp2_patches_7d",
            "ubm_heog_f7f8_af7af8_14d",
            "slow_0p1_4hz_f7_minus_f8_patches_7d",
            "slow_0p1_4hz_af7_minus_af8_patches_7d",
            "mubeta_8_30hz_logpow_f7_minus_f8_7d",
            "mubeta_8_30hz_logpow_c3_minus_c4_7d",
            "ubm_c3_minus_c4_patches_7d",
        )
        for key in required_keys:
            self.assertIn(key, proxies, f"Missing required B1 proxy key: {key}")
            entry = proxies[key]
            for metric_field in ("ba_mean", "ba_ci95", "auc_mean", "auc_ci95", "pooled_ba"):
                self.assertIn(metric_field, entry, f"Missing {metric_field} in {key}")
            self.assertEqual(len(entry["ba_ci95"]), 2)
            self.assertEqual(len(entry["auc_ci95"]), 2)
            self.assertLessEqual(entry["ba_ci95"][0], entry["ba_mean"])
            self.assertGreaterEqual(entry["ba_ci95"][1], entry["ba_mean"])

        # Lateralized peri-ocular 7-patch hEOG/gaze proxies must clearly exceed 0.50 chance
        self.assertGreater(proxies["ubm_f7_minus_f8_patches_7d"]["ba_ci95"][0], 0.55)
        self.assertGreater(proxies["ubm_af7_minus_af8_patches_7d"]["ba_ci95"][0], 0.55)
        self._assert_immutable_files()


if __name__ == "__main__":
    unittest.main()
