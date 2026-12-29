"""TDD tests for P3-2 Colab session operational guards (0 CU)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.config_loader import load_experiment_config
from src.data.shard_builder import compute_file_sha256
from src.p3_runner_common import (
    SessionGuardError,
    assert_session_guards,
    count_active_sessions,
    count_session_stops,
    run_gpu_stage,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "exp_matrix.yaml"
FOLDS_PATH = PROJECT_ROOT / "runs" / "splits" / "subject_folds_seed42.json"
LEDGER_SRC = PROJECT_ROOT / "runs" / "cu_ledger.csv"


def _make_temp_env(tmp_dir: Path):
    ledger_path = tmp_dir / "cu_ledger.csv"
    shutil.copy2(LEDGER_SRC, ledger_path)
    reservations_path = tmp_dir / "cu_reservations.jsonl"

    shard_file = tmp_dir / "sub-001_run-4.npz"
    shard_file.write_bytes(b"synthetic-npz-payload-for-session-guard-test")
    sha = compute_file_sha256(shard_file)

    manifest_path = tmp_dir / "shard_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "shards": [
                    {
                        "shard_id": "sub-001_run-4",
                        "subject": "sub-001",
                        "path": str(shard_file),
                        "sha256": sha,
                        "clean_windows": 14,
                        "bad_channel_mask_all_false": True,
                        "bad_channel_mask": [False] * 64,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return ledger_path, reservations_path, manifest_path


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
        encoding="utf-8",
    )


class TestP32SessionGuards(unittest.TestCase):
    def test_exp_matrix_locks_session_guard_limits(self) -> None:
        cfg = load_experiment_config(CONFIG_PATH, allow_hold_override=False, verify_manifests=True)
        contract = cfg["p3_runner_contract"]
        self.assertEqual(contract["max_concurrent_sessions"], 1)
        self.assertEqual(contract["max_session_stops"], 13)

    def test_count_active_sessions_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_path = Path(td) / "cu_reservations.jsonl"
            _write_jsonl(
                res_path,
                [
                    {"reservation_id": "r1", "event": "OPEN", "stage_id": "p3_1_subcohort_calibration"},
                    {"reservation_id": "r1", "event": "ABORTED"},
                    {"reservation_id": "r1", "event": "RECONCILED"},
                    {"reservation_id": "r2", "event": "OPEN", "stage_id": "p3_1_subcohort_calibration"},
                    {"reservation_id": "r2", "event": "TIMED_OUT"},
                    {"reservation_id": "r2", "event": "RECONCILED"},
                    {"reservation_id": "r3", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                    {"reservation_id": "r3", "event": "STOPPED"},
                    {"reservation_id": "r3", "event": "RECONCILED"},
                    {"reservation_id": "r4", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                ],
            )
            self.assertEqual(count_active_sessions(res_path), 1)
            self.assertEqual(count_session_stops(res_path), 3)

    def test_run_gpu_stage_blocks_when_active_session_exists_in_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp)
            ledger_before = ledger_path.read_bytes()

            with self.assertRaises(SessionGuardError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: (_ for _ in ()).throw(AssertionError("stage_fn must not run")),
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    active_sessions=1,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

            self.assertEqual(ledger_path.read_bytes(), ledger_before)
            self.assertFalse(res_path.exists())

    def test_run_gpu_stage_allows_six_stops_and_blocks_at_seven(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ledger_path, res_path, manifest_path = _make_temp_env(tmp)
            ledger_before = ledger_path.read_bytes()

            five_stops = [
                {"reservation_id": "r1", "event": "OPEN", "stage_id": "p3_1_subcohort_calibration"},
                {"reservation_id": "r1", "event": "ABORTED"},
                {"reservation_id": "r1", "event": "RECONCILED"},
                {"reservation_id": "r2", "event": "OPEN", "stage_id": "p3_1_subcohort_calibration"},
                {"reservation_id": "r2", "event": "TIMED_OUT"},
                {"reservation_id": "r2", "event": "RECONCILED"},
                {"reservation_id": "r3", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                {"reservation_id": "r3", "event": "RESTARTED"},
                {"reservation_id": "r3", "event": "RECONCILED"},
                {"reservation_id": "r4", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                {"reservation_id": "r4", "event": "ABORTED"},
                {"reservation_id": "r4", "event": "RECONCILED"},
                {"reservation_id": "r5", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                {"reservation_id": "r5", "event": "TIMED_OUT"},
                {"reservation_id": "r5", "event": "RECONCILED"},
            ]
            _write_jsonl(res_path, five_stops)

            ok5 = run_gpu_stage(
                "p3_1_subcohort_calibration",
                0.08,
                lambda ctx: (_ for _ in ()).throw(AssertionError("stage_fn must not run in dry_run")),
                config_path=CONFIG_PATH,
                ledger_path=ledger_path,
                reservations_path=res_path,
                shard_manifest_path=manifest_path,
                dry_run=True,
                is_1batch_smoke=True,
                active_sessions=0,
                project_root=PROJECT_ROOT,
                subject_folds_path=FOLDS_PATH,
            )
            self.assertEqual(ok5["session_guard"]["max_concurrent_sessions"], 1)
            self.assertEqual(ok5["session_guard"]["max_session_stops"], 13)
            self.assertEqual(ok5["session_guard"]["session_stops"], 5)
            self.assertEqual(ok5["session_guard"]["remaining_stops"], 8)
            self.assertEqual(ok5["session_guard"]["active_sessions"], 0)
            self.assertEqual(ledger_path.read_bytes(), ledger_before)

            six_stops = five_stops + [
                {"reservation_id": "r6", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                {"reservation_id": "r6", "event": "STOPPED"},
                {"reservation_id": "r6", "event": "RECONCILED"},
            ]
            _write_jsonl(res_path, six_stops)

            ok6 = run_gpu_stage(
                "p3_1_subcohort_calibration",
                0.08,
                lambda ctx: (_ for _ in ()).throw(AssertionError("stage_fn must not run in dry_run")),
                config_path=CONFIG_PATH,
                ledger_path=ledger_path,
                reservations_path=res_path,
                shard_manifest_path=manifest_path,
                dry_run=True,
                is_1batch_smoke=True,
                active_sessions=0,
                project_root=PROJECT_ROOT,
                subject_folds_path=FOLDS_PATH,
            )
            self.assertEqual(ok6["session_guard"]["max_session_stops"], 13)
            self.assertEqual(ok6["session_guard"]["session_stops"], 6)
            self.assertEqual(ok6["session_guard"]["remaining_stops"], 7)
            self.assertEqual(ledger_path.read_bytes(), ledger_before)

            seven_stops = six_stops + [
                {"reservation_id": "r7", "event": "OPEN", "stage_id": "p3_2_core_fsaverage_extraction"},
                {"reservation_id": "r7", "event": "STOPPED"},
                {"reservation_id": "r7", "event": "RECONCILED"},
            ]
            _write_jsonl(res_path, seven_stops)

            ok7 = run_gpu_stage(
                "p3_1_subcohort_calibration",
                0.08,
                lambda ctx: (_ for _ in ()).throw(AssertionError("stage_fn must not run in dry_run")),
                config_path=CONFIG_PATH,
                ledger_path=ledger_path,
                reservations_path=res_path,
                shard_manifest_path=manifest_path,
                dry_run=True,
                is_1batch_smoke=True,
                active_sessions=0,
                project_root=PROJECT_ROOT,
                subject_folds_path=FOLDS_PATH,
            )
            self.assertEqual(ok7["session_guard"]["max_session_stops"], 13)
            self.assertEqual(ok7["session_guard"]["session_stops"], 7)
            self.assertEqual(ok7["session_guard"]["remaining_stops"], 6)

            thirteen_stops = seven_stops + [
                {"reservation_id": f"r{i}", "event": "OPEN", "stage_id": "p3_3_montage_template_and_diagnostics"}
                for i in range(8, 14)
            ] + [
                {"reservation_id": f"r{i}", "event": "STOPPED"}
                for i in range(8, 14)
            ] + [
                {"reservation_id": f"r{i}", "event": "RECONCILED"}
                for i in range(8, 14)
            ]
            _write_jsonl(res_path, thirteen_stops)

            with self.assertRaises(SessionGuardError):
                run_gpu_stage(
                    "p3_1_subcohort_calibration",
                    0.08,
                    lambda ctx: (_ for _ in ()).throw(AssertionError("stage_fn must not run")),
                    config_path=CONFIG_PATH,
                    ledger_path=ledger_path,
                    reservations_path=res_path,
                    shard_manifest_path=manifest_path,
                    dry_run=True,
                    is_1batch_smoke=True,
                    active_sessions=0,
                    project_root=PROJECT_ROOT,
                    subject_folds_path=FOLDS_PATH,
                )

            self.assertEqual(ledger_path.read_bytes(), ledger_before)

    def test_assert_session_guards_rejects_invalid_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res_path = Path(td) / "cu_reservations.jsonl"
            with self.assertRaises(SessionGuardError):
                assert_session_guards(
                    res_path,
                    max_concurrent_sessions=0,
                    max_session_stops=13,
                )
            with self.assertRaises(SessionGuardError):
                assert_session_guards(
                    res_path,
                    max_concurrent_sessions=1,
                    max_session_stops=-1,
                )


if __name__ == "__main__":
    unittest.main()
