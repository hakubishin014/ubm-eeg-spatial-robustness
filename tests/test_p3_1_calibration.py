"""TDD tests for strictly scoped P3-1 1-batch smoke single-shard validation and dry-run guarantees."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.data.shard_builder import compute_file_sha256
from src.p3_runner_common import (
    CUStageBudgetError,
    ShardManifestError,
    run_gpu_stage,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "exp_matrix.yaml"
FOLDS_PATH = PROJECT_ROOT / "runs" / "splits" / "subject_folds_seed42.json"
LEDGER_SRC = PROJECT_ROOT / "runs" / "cu_ledger.csv"


def _make_temp_env(tmp_dir: Path, *, shard_id: str = "sub-001_run-4", subject: str = "sub-001", clean_windows: int = 14, bad_all_false: bool = True, bad_mask=None, tamper_sha: bool = False, include_shards: bool = True):
    ledger_path = tmp_dir / "cu_ledger.csv"
    shutil.copy2(LEDGER_SRC, ledger_path)
    reservations_path = tmp_dir / "cu_reservations.jsonl"

    shard_file = tmp_dir / f"{shard_id}.npz"
    shard_file.write_bytes(b"synthetic-npz-payload-for-sha256-test")
    sha = compute_file_sha256(shard_file)
    if tamper_sha:
        sha = ("0" if sha[0] != "0" else "1") + sha[1:]

    shards = []
    if include_shards:
        entry = {
            "shard_id": shard_id,
            "subject": subject,
            "path": str(shard_file),
            "sha256": sha,
            "clean_windows": clean_windows,
            "bad_channel_mask_all_false": bad_all_false,
            "bad_channel_mask": bad_mask if bad_mask is not None else [False] * 64,
        }
        shards.append(entry)

    manifest_path = tmp_dir / "shard_manifest.json"
    manifest_path.write_text(json.dumps({"shards": shards}, indent=2), encoding="utf-8")
    return ledger_path, reservations_path, manifest_path


class TestP31SmokeSingleShardGate(unittest.TestCase):
    def test_smoke_dry_run_accepts_valid_single_shard_without_mutating_logs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp)
            ledger_before = ledger_path.read_bytes()

            result = run_gpu_stage(
                "p3_1_subcohort_calibration",
                0.08,
                lambda ctx: (_ for _ in ()).throw(AssertionError("stage_fn must not run in dry_run")),
                config_path=CONFIG_PATH,
                ledger_path=ledger_path,
                reservations_path=res_path,
                shard_manifest_path=manifest_path,
                dry_run=True,
                is_1batch_smoke=True,
                project_root=PROJECT_ROOT,
                subject_folds_path=FOLDS_PATH,
            )

            self.assertTrue(result["dry_run"])
            self.assertEqual(result["reconciliation_status"], "DRY_RUN_NO_LEDGER_WRITE")
            self.assertEqual(result["shard_summary"]["validation_mode"], "single_shard_smoke")
            self.assertEqual(result["shard_summary"]["shard_count"], 1)
            self.assertEqual(result["shard_summary"]["shard_id"], "sub-001_run-4")
            self.assertTrue(result["shard_summary"]["sha256_recomputed"])
            self.assertEqual(ledger_path.read_bytes(), ledger_before)
            self.assertFalse(res_path.exists())

    def test_smoke_rejects_empty_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp, include_shards=False)
            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

    def test_smoke_rejects_tampered_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp, tamper_sha=True)
            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

    def test_smoke_rejects_wrong_window_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp, clean_windows=13)
            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

    def test_smoke_rejects_excluded_subject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(
                tmp, shard_id="sub-088_run-4", subject="sub-088"
            )
            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

    def test_smoke_rejects_non_false_bad_channel_mask(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad = [False] * 64
            bad[5] = True
            ledger_path, res_path, manifest_path = _make_temp_env(
                tmp, bad_all_false=True, bad_mask=bad
            )
            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

    def test_non_smoke_p3_1_still_requires_318_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp)
            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.20,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=False,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

    def test_smoke_still_restricted_to_p3_1_and_0_1_cu_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp)
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    "p3_2_core_fsaverage_extraction",
                    0.08,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.12,
                    lambda ctx: {},
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )


if __name__ == "__main__":
    unittest.main()
