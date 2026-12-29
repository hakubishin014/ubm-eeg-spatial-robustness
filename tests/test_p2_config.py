"""Comprehensive TDD validation suite for P2 Round 2 Experimental Design Lock (0 CU).

Covers all 7 MAJOR findings (M-1..M-7), 6 MINOR findings (m-1..m-6), and §5 exit criteria
from reviews/adversarial_p2.md without self-echo assertions.
"""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import src.config_loader as config_loader_mod
from src.config_loader import UnknownHoldFlagError, load_experiment_config
from src.data.provenance_checker import map_channels_to_fsaverage_mni305_m
from src.data.ubm_adapter import (
    ALLOWED_CHANNEL_COUNTS,
    ALLOWED_DROPOUT_MODES,
    BLOCKED_HYPOTHESES,
    BlockedByManualPdfError,
    STANDARD_64_CHANNELS_1010,
    SUSTAINED_MI_TIME_PATCH_INDICES,
    enforce_manual_pdf_gate,
    select_channel_indices,
)
from src.p3_runner_common import (
    CUHardCapError,
    CUStageBudgetError,
    CUStopWorkError,
    DryRunGPUAccessError,
    OrphanReservationError,
    P34GateLockedError,
    SessionWatchdog,
    SessionWatchdogTimeoutError,
    ShardManifestError,
    compute_cumulative_contingency_used,
    compute_max_session_minutes,
    evaluate_p3_1_calibration_and_rederive,
    evaluate_p3_4_unlock_gate,
    find_direct_cu_guard_violations,
    get_cu_budget_status,
    open_cu_reservation,
    reconcile_cu_reservation,
    run_gpu_stage,
    validate_shard_manifest,
    validate_single_shard_entry,
)
from src.smoke_test_l4 import CU_HARD_CAP, CU_STOP_WORK

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_MATRIX_PATH = PROJECT_ROOT / "configs" / "exp_matrix.yaml"
CHANNEL_MANIFEST_PATH = PROJECT_ROOT / "configs" / "channel_sets_manifest.json"
SUBJECT_FOLDS_PATH = PROJECT_ROOT / "runs" / "splits" / "subject_folds_seed42.json"
ADVERSARIAL_P1_PATH = PROJECT_ROOT / "reviews" / "adversarial_p1.md"
LEAKAGE_CHECKLIST_PATH = PROJECT_ROOT / "reviews" / "p2_leakage_checklist.md"
CU_BUDGET_PLAN_PATH = PROJECT_ROOT / "runs" / "cu_budget_plan_p3.md"
CU_LEDGER_PATH = PROJECT_ROOT / "runs" / "cu_ledger.csv"
MANUAL_QUEUE_PATH = PROJECT_ROOT / "papers" / "manual_queue.md"
MANUAL_PDFS_DIR = PROJECT_ROOT / "papers" / "manual_pdfs"

# Immutable SHA-256 of the first 6 historical P0-P1 rows in runs/cu_ledger.csv (m-6 fix)
HISTORICAL_LEDGER_FIRST_6_ROWS_SHA256 = (
    "145736499de3dde6280b31bacc3d857142bc386cda04336767420644cb9e9acb"
)


def _canonical_sha256(obj: dict) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class TestM7HoldGateHardening(unittest.TestCase):
    def test_exp_matrix_loads_and_passes_manual_pdf_gate(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        self.assertEqual(cfg["phase"], "P2_EXPERIMENTAL_DESIGN_LOCK")
        self.assertEqual(cfg["schema_version"], "1.1.0")
        self.assertEqual(cfg["hold_dependencies"], ["HOLD-1"])
        expected_map = {
            "assume_bci2000_hardware_filter": "HOLD-2",
            "assume_bci2000_hardware_reference": "HOLD-2",
            "compare_classical_mi_baselines": "HOLD-3",
            "use_luo2021_dropout_protocol": "HOLD-3",
        }
        self.assertEqual(cfg["hold_gated_conditions"], expected_map)
        for flag in expected_map:
            self.assertIs(cfg[flag], False)
        self.assertIn("luo2021_unlock_policy", cfg)
        self.assertFalse(cfg["p3_runner_contract"]["allow_hold_override"])

    def test_hold_negative_each_flag_blocks_independently(self) -> None:
        base_cfg = yaml.safe_load(EXP_MATRIX_PATH.read_text(encoding="utf-8"))
        flag_to_hold = {
            "assume_bci2000_hardware_filter": "HOLD-2",
            "assume_bci2000_hardware_reference": "HOLD-2",
            "compare_classical_mi_baselines": "HOLD-3",
            "use_luo2021_dropout_protocol": "HOLD-3",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for flag, expected_hold in flag_to_hold.items():
                mutated = copy.deepcopy(base_cfg)
                mutated[flag] = True
                tmp_path = Path(tmp) / f"bad_{flag}.yaml"
                tmp_path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
                with self.assertRaises(BlockedByManualPdfError) as ctx:
                    load_experiment_config(tmp_path, allow_hold_override=False)
                self.assertIn(expected_hold, str(ctx.exception))

    def test_unknown_or_typo_gated_flag_fails_closed(self) -> None:
        base_cfg = yaml.safe_load(EXP_MATRIX_PATH.read_text(encoding="utf-8"))
        bad_flags = [
            "use_luo_2021_typo_protocol",
            "luo_style_channel_dropout_baseline",
            "compare_new_unregistered_baseline",
            "assume_bci2000_analog_filter",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for bad_flag in bad_flags:
                mutated = copy.deepcopy(base_cfg)
                mutated[bad_flag] = True
                tmp_path = Path(tmp) / f"typo_{bad_flag}.yaml"
                tmp_path.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")
                with self.assertRaises(UnknownHoldFlagError):
                    load_experiment_config(tmp_path, allow_hold_override=False)

    def test_typo_status_in_blocked_hypotheses_fails_closed(self) -> None:
        for bad_status in ("PENDING", "OPEN", "", "RESOLVED_TYPO"):
            patched = copy.deepcopy(BLOCKED_HYPOTHESES)
            patched["HOLD-3"]["status"] = bad_status
            with mock.patch.dict(BLOCKED_HYPOTHESES, patched, clear=True):
                with self.assertRaises(BlockedByManualPdfError):
                    enforce_manual_pdf_gate("HOLD-3", allow_override=False)

    def test_allow_hold_override_rejected_by_contract_and_p3_runner(self) -> None:
        with self.assertRaises(PermissionError):
            load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=True)

        # CLI must not expose/allow --allow-hold-override bypass on locked contract
        with self.assertRaises((SystemExit, PermissionError)):
            config_loader_mod.main(["--config", str(EXP_MATRIX_PATH), "--allow-hold-override"])

        # Common P3 runner must not even accept an allow_hold_override parameter
        sig = inspect.signature(run_gpu_stage)
        self.assertNotIn("allow_hold_override", sig.parameters)


class TestM1P3RunnerCommonAndCUGuards(unittest.TestCase):
    def _write_ledger(self, path: Path, cu: float) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "phase", "gpu", "minutes", "est_cu", "cumulative_cu", "artifact_hash"])
            w.writerow(["2026-12-25", "P1", "Tesla T4", "10.0000", f"{cu:.6f}", f"{cu:.6f}", "seed1234"])

    def _write_valid_shard_manifest(
        self,
        path: Path,
        *,
        count: int = 318,
        windows: int = 4450,
        bad_flag: bool = False,
        corrupt_sha_index: int | None = None,
        override_first_id: str | None = None,
        override_first_windows: int | None = None,
    ) -> None:
        split = json.loads(SUBJECT_FOLDS_PATH.read_text(encoding="utf-8"))
        per_sub = split["per_subject_counts"]
        dummy_shard = path.parent / "_dummy_valid_shard.npz"
        dummy_bytes = b"valid-test-shard-bytes"
        dummy_shard.write_bytes(dummy_bytes)
        dummy_sha = hashlib.sha256(dummy_bytes).hexdigest()

        all_entries = []
        for sub in sorted(per_sub.keys()):
            runs_dict = per_sub[sub]["runs"]
            for run_str in ("4", "8", "12"):
                all_entries.append((f"{sub}_run-{run_str}", sub, int(run_str), int(runs_dict[run_str]["total"])))

        selected = all_entries[:count]
        shards = []
        for i, (sid, sub, run_num, exp_w) in enumerate(selected):
            w = exp_w
            if i == 0 and override_first_windows is not None:
                w = override_first_windows
            elif windows != 4450 and i == len(selected) - 1:
                # Adjust last entry window count when testing mismatched totals
                current_sum = sum(s["clean_windows"] for s in shards)
                w = max(1, windows - current_sum)
            bad_mask = [False] * 64
            if bad_flag and i == 0:
                bad_mask[3] = True
            entry_sid = override_first_id if (i == 0 and override_first_id is not None) else sid
            entry_sub = entry_sid.split("_")[0]
            entry_sha = ("0" * 64) if (corrupt_sha_index is not None and i == corrupt_sha_index) else dummy_sha
            shards.append(
                {
                    "shard_id": entry_sid,
                    "subject": entry_sub,
                    "run": run_num,
                    "path": str(dummy_shard),
                    "sha256": entry_sha,
                    "clean_windows": w,
                    "bad_channel_mask_all_false": not any(bad_mask),
                    "bad_channel_mask": bad_mask,
                }
            )
        payload = {
            "expected_shard_count": count,
            "total_clean_windows": sum(s["clean_windows"] for s in shards),
            "shards": shards,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_stage_budget_ceiling_and_vm_overhead_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger = tmp_p / "cu_ledger.csv"
            reservations = tmp_p / "cu_reservations.jsonl"
            manifest = tmp_p / "shard_manifest.json"
            self._write_ledger(ledger, 0.069445)
            self._write_valid_shard_manifest(manifest)

            # Exceeding stage cap (p3_1 cap = 0.60) without contingency reallocation fails
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.80,
                    stage_fn=lambda ctx: {"minutes": 7.0, "est_cu": 0.20, "gpu": "L4", "artifact_payload": b"ok"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            # Below VM boot overhead floor (< 0.15 CU) fails on non-smoke GPU stage
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    stage_id="p3_2_core_fsaverage_extraction",
                    planned_est_cu=0.05,
                    stage_fn=lambda ctx: {"minutes": 1.76, "est_cu": 0.05, "gpu": "L4", "artifact_payload": b"ok"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            # Explicit contingency reallocation within reserve succeeds and writes ledger + closed reservation
            out = run_gpu_stage(
                stage_id="p3_1_subcohort_calibration",
                planned_est_cu=0.75,
                contingency_reallocation_cu=0.20,
                colab_cu_remaining_before=100.0,
                stage_fn=lambda ctx: {
                    "minutes": 8.8235,
                    "est_cu": 0.25,
                    "gpu": "L4",
                    "colab_cu_remaining_after": 99.75,
                    "artifact_payload": b"cal_ok",
                },
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
            )
            self.assertAlmostEqual(out["budget_after"]["cumulative_cu"], 0.319445, places=6)
            res_lines = [json.loads(ln) for ln in reservations.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([r["event"] for r in res_lines], ["OPEN", "CLOSED"])
            self.assertAlmostEqual(res_lines[0]["colab_cu_remaining_before"], 100.0, places=6)
            self.assertAlmostEqual(res_lines[1]["colab_cu_remaining_after"], 99.75, places=6)
            self.assertAlmostEqual(res_lines[1]["colab_cu_delta"], 0.25, places=6)
            self.assertEqual(res_lines[1]["reconciliation_status"], "VERIFIED")

    def test_14_cu_stop_work_and_16_cu_hard_cap_raise_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger = tmp_p / "cu_ledger.csv"
            reservations = tmp_p / "cu_reservations.jsonl"
            manifest = tmp_p / "shard_manifest.json"
            self._write_valid_shard_manifest(manifest)

            # Projected 13.90 + 0.20 = 14.10 >= 14.0 -> CUStopWorkError unless repro_only=True
            self._write_ledger(ledger, 13.90)
            with self.assertRaises(CUStopWorkError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=lambda ctx: {"minutes": 7.0588, "est_cu": 0.20, "gpu": "L4", "artifact_payload": b"x"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                    repro_only=False,
                )

            # repro_only=True allowed between 14.0 and 16.0
            out = run_gpu_stage(
                stage_id="p3_1_subcohort_calibration",
                planned_est_cu=0.20,
                stage_fn=lambda ctx: {"minutes": 5.2941, "est_cu": 0.15, "gpu": "L4", "artifact_payload": b"repro"},
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
                repro_only=True,
            )
            self.assertTrue(out["repro_only"])

            # Projected 15.85 + 0.20 = 16.05 >= 16.0 -> CUHardCapError even with repro_only=True
            self._write_ledger(ledger, 15.85)
            with self.assertRaises(CUHardCapError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=lambda ctx: {"minutes": 7.0588, "est_cu": 0.20, "gpu": "L4", "artifact_payload": b"x"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                    repro_only=True,
                )

    def test_orphan_reservation_blocks_until_reconciled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger = tmp_p / "cu_ledger.csv"
            reservations = tmp_p / "cu_reservations.jsonl"
            manifest = tmp_p / "shard_manifest.json"
            self._write_ledger(ledger, 0.069445)
            self._write_valid_shard_manifest(manifest)

            res_id = open_cu_reservation(
                reservations,
                stage_id="p3_2_core_fsaverage_extraction",
                planned_est_cu=1.0,
                max_session_minutes=35.0,
            )
            with self.assertRaises(OrphanReservationError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=lambda ctx: {"minutes": 3.5294, "est_cu": 0.10, "gpu": "L4", "artifact_payload": b"ok"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            reconcile_cu_reservation(
                reservations_path=reservations,
                ledger_path=ledger,
                reservation_id=res_id,
                phase="P3_2_reconciled_crash",
                gpu="L4",
                minutes=10.0,
                measured_est_cu=0.28,
                note="Colab remaining-CU delta reconciled after preemption",
            )
            out = run_gpu_stage(
                stage_id="p3_1_subcohort_calibration",
                planned_est_cu=0.20,
                stage_fn=lambda ctx: {"minutes": 3.5294, "est_cu": 0.10, "gpu": "L4", "artifact_payload": b"ok2"},
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
            )
            self.assertAlmostEqual(out["budget_after"]["cumulative_cu"], 0.069445 + 0.28 + 0.10, places=6)

    def test_dry_run_enforces_budget_and_blocks_gpu_without_ledger_append(self) -> None:
        """G-1(i): dry_run=True enforces all budget/cap/shard checks, never calls stage_fn, and never mutates ledger."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger = tmp_p / "cu_ledger.csv"
            reservations = tmp_p / "cu_reservations.jsonl"
            manifest = tmp_p / "shard_manifest.json"
            self._write_ledger(ledger, 0.069445)
            self._write_valid_shard_manifest(manifest)
            ledger_before = ledger.read_text(encoding="utf-8")

            called = {"flag": False}

            def _forbidden_stage_fn(ctx):
                called["flag"] = True
                return {"minutes": 5.0, "est_cu": 0.15, "gpu": "L4", "artifact_payload": b"bad"}

            # Valid dry_run passes guards, does NOT call stage_fn, does NOT modify ledger or reservations
            out = run_gpu_stage(
                stage_id="p3_1_subcohort_calibration",
                planned_est_cu=0.25,
                stage_fn=_forbidden_stage_fn,
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
                dry_run=True,
            )
            self.assertFalse(called["flag"])
            self.assertTrue(out["dry_run"])
            self.assertTrue(out["stage_result"]["skipped"])
            self.assertEqual(ledger.read_text(encoding="utf-8"), ledger_before)
            self.assertFalse(reservations.exists())

            # dry_run must NOT bypass VM floor, 14 CU stop-work, 16 CU hard cap, or shard manifest validation
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.05,
                    stage_fn=_forbidden_stage_fn,
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                    dry_run=True,
                )

            with self.assertRaises(ShardManifestError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.25,
                    stage_fn=_forbidden_stage_fn,
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=tmp_p / "missing_manifest.json",
                    dry_run=True,
                )

            self._write_ledger(ledger, 13.90)
            with self.assertRaises(CUStopWorkError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=_forbidden_stage_fn,
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                    dry_run=True,
                    repro_only=False,
                )

            self._write_ledger(ledger, 15.85)
            with self.assertRaises(CUHardCapError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=_forbidden_stage_fn,
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                    dry_run=True,
                    repro_only=True,
                )

            # If torch.cuda.is_available() reports True despite CUDA_VISIBLE_DEVICES="", dry_run raises DryRunGPUAccessError
            self._write_ledger(ledger, 0.069445)
            fake_torch = mock.MagicMock()
            fake_torch.cuda.is_available.return_value = True
            with mock.patch.dict("sys.modules", {"torch": fake_torch}):
                with self.assertRaises(DryRunGPUAccessError):
                    run_gpu_stage(
                        stage_id="p3_1_subcohort_calibration",
                        planned_est_cu=0.25,
                        stage_fn=_forbidden_stage_fn,
                        config_path=EXP_MATRIX_PATH,
                        ledger_path=ledger,
                        reservations_path=reservations,
                        shard_manifest_path=manifest,
                        dry_run=True,
                    )

    def test_active_watchdog_timeout_progress_stall_and_interrupt_logging(self) -> None:
        """G-1(ii): Self-propelled watchdog fires on wall-clock/progress stall & leaves ledger+interrupt records."""
        import time as _time

        # 1. Background daemon timer triggers on progress stall and invokes exit_fn without killing test runner
        fired = []
        exits = []
        wd = SessionWatchdog(
            max_session_minutes=5.0,
            progress_timeout_seconds=0.05,
            poll_interval_seconds=0.01,
            on_timeout=lambda info: fired.append(info),
            hard_exit_on_timeout=True,
            exit_fn=lambda code: exits.append(code),
        )
        wd.start()
        try:
            _time.sleep(0.15)
        finally:
            wd.stop()
        self.assertTrue(wd.timed_out)
        self.assertEqual(wd.timeout_reason, "progress_stall_timeout")
        self.assertEqual(len(fired), 1)
        self.assertEqual(exits, [124])
        with self.assertRaises(SessionWatchdogTimeoutError):
            wd.check()

        # 2. Timeout / crash inside run_gpu_stage writes TIMED_OUT/ABORTED + provisional ledger row & blocks next stage
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger = tmp_p / "cu_ledger.csv"
            reservations = tmp_p / "cu_reservations.jsonl"
            manifest = tmp_p / "shard_manifest.json"
            self._write_ledger(ledger, 0.069445)
            self._write_valid_shard_manifest(manifest)

            def _stalled_stage(ctx):
                ctx["watchdog"].heartbeat("started_batch_0")
                _time.sleep(0.12)
                ctx["watchdog"].check()
                return {"minutes": 1.0, "est_cu": 0.05, "gpu": "L4", "artifact_payload": b"never"}

            with self.assertRaises(SessionWatchdogTimeoutError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=_stalled_stage,
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                    progress_timeout_seconds=0.04,
                    watchdog_poll_interval_seconds=0.01,
                )

            res_records = [json.loads(ln) for ln in reservations.read_text(encoding="utf-8").splitlines() if ln.strip()]
            events = [r["event"] for r in res_records]
            self.assertIn("OPEN", events)
            self.assertIn("TIMED_OUT", events)
            # Ledger received a provisional interruption entry
            with ledger.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertIn("timed_out", rows[-1]["phase"])

            # Next GPU stage must remain BLOCKED until reconciled
            with self.assertRaises(OrphanReservationError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.20,
                    stage_fn=lambda ctx: {"minutes": 5.0, "est_cu": 0.14, "gpu": "L4", "artifact_payload": b"x"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            # Reconciling adjusts only delta (no double counting) and unblocks
            res_id = res_records[0]["reservation_id"]
            reconcile_cu_reservation(
                reservations_path=reservations,
                ledger_path=ledger,
                reservation_id=res_id,
                phase="p3_1_reconciled",
                gpu="L4",
                minutes=1.0,
                measured_est_cu=0.03,
                colab_cu_remaining_before=50.0,
                colab_cu_remaining_after=49.97,
            )
            status_after = get_cu_budget_status(ledger)
            self.assertAlmostEqual(status_after["cumulative_cu"], 0.069445 + 0.03, places=5)

            # 3. Abnormal runtime crash inside stage_fn also logs ABORTED + provisional ledger row & blocks next run
            def _crashing_stage(ctx):
                ctx["watchdog"].heartbeat("before_crash")
                raise RuntimeError("simulated_oom_crash")

            with self.assertRaises(RuntimeError):
                run_gpu_stage(
                    stage_id="p3_2_core_fsaverage_extraction",
                    planned_est_cu=0.50,
                    stage_fn=_crashing_stage,
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )
            res_after_crash = [json.loads(ln) for ln in reservations.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(res_after_crash[-1]["event"], "ABORTED")
            self.assertEqual(res_after_crash[-1]["reconciliation_status"], "RECONCILE_REQUIRED")
            with self.assertRaises(OrphanReservationError):
                run_gpu_stage(
                    stage_id="p3_2_core_fsaverage_extraction",
                    planned_est_cu=0.50,
                    stage_fn=lambda ctx: {"minutes": 5.0, "est_cu": 0.14, "gpu": "L4", "artifact_payload": b"x"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

    def test_g2_smoke_cap_cumulative_contingency_colab_reconcile_and_p3_4_gate(self) -> None:
        """G-2: Enforce 0.1 CU smoke cap, cumulative 1.5 CU reserve, Colab balance reconciliation, 1.25x & P3-4 gates."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ledger = tmp_p / "cu_ledger.csv"
            reservations = tmp_p / "cu_reservations.jsonl"
            manifest = tmp_p / "shard_manifest.json"
            self._write_ledger(ledger, 0.069445)
            self._write_valid_shard_manifest(manifest)

            # 1. Smoke cap > 0.1 CU rejected; non-p3_1 smoke stage rejected; contingency on smoke rejected
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    stage_id="p3_1_subcohort_calibration",
                    planned_est_cu=0.12,
                    is_1batch_smoke=True,
                    stage_fn=lambda ctx: {"minutes": 2.0, "est_cu": 0.05, "gpu": "L4", "artifact_payload": b"s"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )
            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    stage_id="p3_2_core_fsaverage_extraction",
                    planned_est_cu=0.05,
                    is_1batch_smoke=True,
                    stage_fn=lambda ctx: {"minutes": 1.76, "est_cu": 0.05, "gpu": "L4", "artifact_payload": b"s"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            # Valid <= 0.1 CU 1-batch smoke on p3_1 succeeds
            smoke_out = run_gpu_stage(
                stage_id="p3_1_subcohort_calibration",
                planned_est_cu=0.08,
                is_1batch_smoke=True,
                colab_cu_remaining_before=100.0,
                stage_fn=lambda ctx: {
                    "minutes": 1.7647,
                    "est_cu": 0.05,
                    "gpu": "L4",
                    "colab_cu_remaining_after": 99.95,
                    "artifact_payload": b"smoke_ok",
                },
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
            )
            self.assertAlmostEqual(smoke_out["budget_after"]["cumulative_cu"], 0.069445 + 0.05, places=6)

            # 2. Cumulative 1.5 CU contingency reserve tracking across stages (cannot allocate 1.0 + 0.6 > 1.5)
            run_gpu_stage(
                stage_id="p3_2_core_fsaverage_extraction",
                planned_est_cu=1.0,
                contingency_reallocation_cu=1.0,
                colab_cu_remaining_before=99.95,
                stage_fn=lambda ctx: {
                    "minutes": 35.2941,
                    "est_cu": 1.0,
                    "gpu": "L4",
                    "colab_cu_remaining_after": 98.95,
                    "artifact_payload": b"p32",
                },
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
            )
            self.assertAlmostEqual(compute_cumulative_contingency_used(reservations), 1.0, places=6)

            with self.assertRaises(CUStageBudgetError):
                run_gpu_stage(
                    stage_id="p3_3_montage_template_and_diagnostics",
                    planned_est_cu=3.9,
                    contingency_reallocation_cu=0.6,
                    stage_fn=lambda ctx: {"minutes": 100.0, "est_cu": 2.8, "gpu": "L4", "artifact_payload": b"p33"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            # 3. >25% discrepancy vs Colab balance delta triggers RECONCILE_REQUIRED and blocks next run
            disc_out = run_gpu_stage(
                stage_id="p3_3_montage_template_and_diagnostics",
                planned_est_cu=0.50,
                colab_cu_remaining_before=98.95,
                stage_fn=lambda ctx: {
                    "minutes": 17.647,
                    "est_cu": 0.50,
                    "gpu": "L4",
                    "colab_cu_remaining_after": 97.95,  # actual delta=1.00 vs est_cu=0.50 (50% mismatch)
                    "artifact_payload": b"p33_disc",
                },
                config_path=EXP_MATRIX_PATH,
                ledger_path=ledger,
                reservations_path=reservations,
                shard_manifest_path=manifest,
            )
            self.assertEqual(disc_out["reconciliation_status"], "RECONCILE_REQUIRED")
            with self.assertRaises(OrphanReservationError):
                run_gpu_stage(
                    stage_id="p3_3_montage_template_and_diagnostics",
                    planned_est_cu=0.20,
                    stage_fn=lambda ctx: {"minutes": 7.0, "est_cu": 0.20, "gpu": "L4", "artifact_payload": b"blocked"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations,
                    shard_manifest_path=manifest,
                )

            # 4. P3-1 1.25x re-derivation & 4-step reduction priority order
            cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
            high_cost = evaluate_p3_1_calibration_and_rederive(
                cfg,
                {
                    "measured_cu_per_hour": 2.40,
                    "cu_per_4450w_pass_by_K": {"64": 0.19, "32": 0.16, "16": 0.13, "8": 0.10},
                    "batch_size_16_vs_32_max_abs_diff": 2e-5,
                },
                current_cumulative_cu=0.069445,
                p3_1_actual_cu=0.55,
            )
            self.assertTrue(high_cost["rederive_triggered_1_25x"])
            self.assertEqual(high_cost["applied_reductions"][0], "drop_p3_4_optional_task4_replication")

            # 5. P3-4 unlock gate enforced in code and inside run_gpu_stage
            gate_fail = evaluate_p3_4_unlock_gate(
                cfg,
                reprojected_post_p3_4_cumulative_cu=12.4,
                remaining_contingency_reserve_cu=1.5,
                task4_cond1_audit_passed=True,
            )
            self.assertFalse(gate_fail["unlocked"])
            gate_pass = evaluate_p3_4_unlock_gate(
                cfg,
                reprojected_post_p3_4_cumulative_cu=10.5,
                remaining_contingency_reserve_cu=1.5,
                task4_cond1_audit_passed=True,
            )
            self.assertTrue(gate_pass["unlocked"])

            # Attempting p3_4 without satisfying gate raises P34GateLockedError
            reservations_p34 = tmp_p / "res_p34.jsonl"
            with self.assertRaises(P34GateLockedError):
                run_gpu_stage(
                    stage_id="p3_4_optional_task4_replication",
                    planned_est_cu=0.50,
                    stage_fn=lambda ctx: {"minutes": 17.647, "est_cu": 0.50, "gpu": "L4", "artifact_payload": b"p34"},
                    config_path=EXP_MATRIX_PATH,
                    ledger_path=ledger,
                    reservations_path=reservations_p34,
                    shard_manifest_path=manifest,
                    p3_4_gate_inputs={
                        "reprojected_post_p3_4_cumulative_cu": 12.5,
                        "remaining_contingency_reserve_cu": 1.0,
                        "task4_cond1_audit_passed": False,
                    },
                )

    def test_watchdog_and_shard_manifest_validation(self) -> None:
        self.assertAlmostEqual(compute_max_session_minutes(0.85, cu_rate_per_hour=1.70), 30.0, places=4)
        wd = SessionWatchdog(max_session_minutes=0.0001, start_monotonic=0.0)
        with self.assertRaises(SessionWatchdogTimeoutError):
            wd.check(now_monotonic=1.0)

        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Valid 318 shards / 4450 windows / exact 318 IDs / real file SHA-256 / all-False bad mask
            good = tmp_p / "good.json"
            self._write_valid_shard_manifest(good, count=318, windows=4450, bad_flag=False)
            res = validate_shard_manifest(good, cfg)
            self.assertEqual(res["shard_count"], 318)
            self.assertEqual(res["total_clean_windows"], 4450)
            self.assertTrue(res["sha256_recomputed"])
            self.assertTrue(res["per_subject_counts_verified"])

            # Wrong shard count (e.g. 200/318)
            bad_cnt = tmp_p / "bad_cnt.json"
            self._write_valid_shard_manifest(bad_cnt, count=200, windows=4450)
            with self.assertRaises(ShardManifestError):
                validate_shard_manifest(bad_cnt, cfg)

            # Wrong clean window count (sub-001 run-4 altered)
            bad_win = tmp_p / "bad_win.json"
            self._write_valid_shard_manifest(bad_win, count=318, windows=4450, override_first_windows=12)
            with self.assertRaises(ShardManifestError):
                validate_shard_manifest(bad_win, cfg)

            # Non-False bad_channel_mask content
            bad_mask = tmp_p / "bad_mask.json"
            self._write_valid_shard_manifest(bad_mask, count=318, windows=4450, bad_flag=True)
            with self.assertRaises(ShardManifestError):
                validate_shard_manifest(bad_mask, cfg)

            # Corrupt on-disk SHA-256 mismatch (G-3 live recomputation)
            bad_sha = tmp_p / "bad_sha.json"
            self._write_valid_shard_manifest(bad_sha, count=318, windows=4450, corrupt_sha_index=5)
            with self.assertRaises(ShardManifestError) as ctx_sha:
                validate_shard_manifest(bad_sha, cfg)
            self.assertIn("SHA256_MISMATCH", str(ctx_sha.exception))

            # Excluded subject injected in place of valid shard_id (G-3)
            bad_excluded = tmp_p / "bad_excluded.json"
            self._write_valid_shard_manifest(bad_excluded, count=318, windows=4450, override_first_id="sub-088_run-4")
            with self.assertRaises(ShardManifestError) as ctx_ex:
                validate_shard_manifest(bad_excluded, cfg)
            self.assertIn("EXCLUDED_SUBJECT", str(ctx_ex.exception))

    def test_no_p3_script_calls_enforce_cu_budget_or_append_ledger_directly_ast(self) -> None:
        """G-1(iii): Scan entire repo (src/, scripts/, notebooks/) + aliases for direct CU guard/ledger bypasses."""
        violations = find_direct_cu_guard_violations(PROJECT_ROOT)
        self.assertEqual(violations, [], msg=f"Unexpected direct CU guard/ledger calls: {violations}")

        # Negative tests proving alias imports, module aliases, scripts/, notebooks/, and getattr are caught
        synthetic_cases = {
            "scripts/rogue_alias.py": (
                "from src.smoke_test_l4 import enforce_cu_budget as ecb\n"
                "ecb('runs/cu_ledger.csv')\n"
            ),
            "notebooks/converted_cell.py": (
                "import src.smoke_test_l4 as sl4\n"
                "sl4.append_cu_ledger(ledger_path='x', phase='p', gpu='L4', minutes=1, est_cu=0.1, artifact_payload=b'')\n"
            ),
            "scripts/rogue_getattr.py": (
                "import src.smoke_test_l4 as m\n"
                "getattr(m, 'enforce_cu_budget')('runs/cu_ledger.csv')\n"
            ),
        }
        detected = find_direct_cu_guard_violations(PROJECT_ROOT, extra_sources=synthetic_cases)
        detected_files = {v["file"] for v in detected}
        self.assertEqual(detected_files, set(synthetic_cases.keys()))


class TestM2CUBudgetStressTestAndPassDerivation(unittest.TestCase):
    def test_derived_pass_counts_match_budget_plan(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        non_64_ks = [k for k in cfg["channel_counts"] if k != 64]
        n_refs = len(cfg["montage_axes"]["primary_references"])
        det_modes = [m for m, info in cfg["dropout_modes"].items() if not info["stochastic"]]
        n_rand_seeds = len(cfg["dropout_modes"]["random"]["seeds"])

        # P3-2: 64ch x 2 refs + det_modes x 3 Ks x 2 refs + random(5 seeds) x 3 Ks x 2 refs
        p3_2_passes = n_refs + len(det_modes) * len(non_64_ks) * n_refs + n_rand_seeds * len(non_64_ks) * n_refs
        self.assertEqual(p3_2_passes, 50)

        # P3-3: standard_1005 (64ch x 2 refs + native_ref modes x 3 Ks + car_k modes x 3 Ks)
        #     + coord_shuffled (3 seeds) + pre_dropout_car_64_leak_ablation (2 modes x 3 Ks)
        scope = cfg["montage_axes"]["coordinate_templates"]["sensitivity_scope"]
        s1005_ks = [k for k in scope["channel_counts"] if k != 64]
        s1005_passes = (
            n_refs
            + len(scope["native_ref_modes"]) * len(s1005_ks)
            + len(scope["post_dropout_car_k_modes"]) * len(s1005_ks)
        )
        coord_shuf_passes = len(cfg["montage_axes"]["diagnostic_controls"]["coord_shuffled_3d_sensitivity"]["seeds"])
        leak_cfg = cfg["montage_axes"]["diagnostic_controls"]["pre_dropout_car_64_leak_ablation"]
        leak_passes = len(leak_cfg["channel_counts"]) * len(leak_cfg["dropout_modes"])
        p3_3_passes = s1005_passes + coord_shuf_passes + leak_passes
        self.assertEqual(p3_3_passes, 26)

        # P3-4: 64ch native_ref + 3 deterministic modes x 3 Ks x native_ref
        p3_4_passes = 1 + len(det_modes) * len(non_64_ks)
        self.assertEqual(p3_4_passes, 10)

        derived = cfg["cu_budget_lock"]["derived_pass_counts"]
        self.assertEqual(derived["p3_2_core_fsaverage_extraction"], p3_2_passes)
        self.assertEqual(derived["p3_3_montage_template_and_diagnostics"], p3_3_passes)
        self.assertEqual(derived["p3_4_optional_task4_replication"], p3_4_passes)

    def test_stress_test_reduction_order_and_p3_4_gate(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        budget = cfg["cu_budget_lock"]

        # P3-1 1-batch L4 smoke + telemetry re-derivation
        cal = budget["p3_1_calibration_requirements"]
        self.assertTrue(cal["require_l4_1batch_smoke_first"])
        self.assertLessEqual(cal["l4_1batch_smoke_max_cu"], 0.10)
        self.assertIn("measured_cu_per_hour", cal["required_outputs"])
        self.assertIn("cu_per_4450w_pass_by_K", cal["required_outputs"])
        self.assertAlmostEqual(cal["rederive_trigger_multiplier"], 1.25, places=4)

        # Strengthened P3-4 gate + m-3 prerequisite audit
        p3_4_gate = budget["p3_4_unlock_gate"]
        self.assertLessEqual(p3_4_gate["max_reprojected_post_p3_4_cumulative_cu"], 12.0)
        self.assertGreaterEqual(p3_4_gate["min_remaining_contingency_reserve_cu"], 1.5)
        self.assertTrue(p3_4_gate["require_task4_cond1_audit_and_sharding"])
        self.assertTrue(
            cfg["cohort_and_exclusions"]["optional_auxiliary_replication"]["prerequisite_audit_before_p3_4"]["required"]
        )

        # Locked 4-step reduction priority order
        order = [step["step_id"] for step in budget["reduction_priority_order"]]
        self.assertEqual(
            order,
            [
                "drop_p3_4_optional_task4_replication",
                "drop_standard_1005_post_dropout_car_k",
                "reduce_random_seeds_5_to_3",
                "shrink_pre_dropout_car_64_leak_ablation_to_motor_drop_only",
            ],
        )

        # Verify cu_budget_plan_p3.md contains stress-test rates and reduction order
        plan_text = CU_BUDGET_PLAN_PATH.read_text(encoding="utf-8")
        for token in ("1.70", "2.40", "1.5×", "2.0×", "reduction", "P3-4", "post_dropout_car_k"):
            self.assertIn(token.lower(), plan_text.lower())

        # Budget arithmetic consistency
        stage_sum = sum(float(v) for v in budget["planned_active_stages_cu"].values())
        self.assertAlmostEqual(stage_sum, float(budget["planned_active_total_cu"]), places=6)
        self.assertLess(float(budget["projected_cumulative_ceiling_cu"]), CU_STOP_WORK)
        self.assertLess(CU_STOP_WORK, CU_HARD_CAP)


class TestM3M4ChannelManifestAnchorsAndPeripheralConfound(unittest.TestCase):
    def test_channel_sets_manifest_recomputation_and_sha256(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        manifest = json.loads(CHANNEL_MANIFEST_PATH.read_text(encoding="utf-8"))

        # SHA-256 integrity
        body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        self.assertEqual(_canonical_sha256(body), manifest["manifest_sha256"])
        self.assertEqual(
            cfg["dropout_modes_manifest"]["manifest_sha256"],
            manifest["manifest_sha256"],
        )

        # Recompute EVERY (mode, K, seed) using live select_channel_indices on true fsaverage MNI305
        coords_m = map_channels_to_fsaverage_mni305_m(STANDARD_64_CHANNELS_1010)
        for entry in manifest["entries"]:
            seed = 42 if entry["seed"] is None else int(entry["seed"])
            recomputed = select_channel_indices(
                STANDARD_64_CHANNELS_1010,
                target_channels=int(entry["target_channels"]),
                mode=str(entry["mode"]),
                coords_m=coords_m,
                seed=seed,
            )
            self.assertEqual(recomputed, entry["kept_indices"], msg=f"Mismatch for {entry['mode']} K={entry['target_channels']} seed={seed}")
            self.assertEqual(
                [STANDARD_64_CHANNELS_1010[i] for i in recomputed],
                entry["kept_names"],
            )

    def test_random_dropout_is_strictly_nested_per_seed(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        coords_m = map_channels_to_fsaverage_mni305_m(STANDARD_64_CHANNELS_1010)
        for seed in cfg["dropout_modes"]["random"]["seeds"]:
            s8 = set(select_channel_indices(STANDARD_64_CHANNELS_1010, 8, "random", coords_m=coords_m, seed=seed))
            s16 = set(select_channel_indices(STANDARD_64_CHANNELS_1010, 16, "random", coords_m=coords_m, seed=seed))
            s32 = set(select_channel_indices(STANDARD_64_CHANNELS_1010, 32, "random", coords_m=coords_m, seed=seed))
            s64 = set(select_channel_indices(STANDARD_64_CHANNELS_1010, 64, "random", coords_m=coords_m, seed=seed))
            self.assertTrue(s8 < s16 < s32 < s64, msg=f"Non-nested random sets for seed={seed}")

    def test_anchor_survival_redesign_and_peripheral_confound_guard(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        manifest = json.loads(CHANNEL_MANIFEST_PATH.read_text(encoding="utf-8"))
        agg = cfg["aggregation"]
        metrics = cfg["evaluation"]["metrics"]

        # Primary probe feature strictly fixed (no forking paths)
        self.assertEqual(agg["primary"]["primary_probe_feature"], "time_selected_global_mean")
        self.assertEqual(tuple(agg["primary"]["time_patch_indices"]), SUSTAINED_MI_TIME_PATCH_INDICES)

        # Cross-mode primary metrics well-defined at all K; anchor metric is strictly within-mode secondary
        self.assertIn("per_channel_surviving_token_cosine_vs_64ch", metrics["primary"])
        self.assertIn("global_mean_cosine_similarity_vs_64ch", metrics["primary"])
        self.assertNotIn("anchor_token_cosine_similarity_vs_64ch", metrics["primary"])
        self.assertIn("within_mode_common_anchor_cosine_vs_64ch", metrics["secondary"])

        anchor_cfg = agg["secondary"]["within_mode_common_anchor_tokens"]
        self.assertTrue(anchor_cfg["cross_mode_comparison_prohibited"])
        self.assertEqual(anchor_cfg["missing_anchor_policy"], "strict_na_no_imputation")
        # Verified survival: uniform has ONLY Cz across K=8..64 (not C3/C4)
        self.assertEqual(anchor_cfg["by_mode"]["uniform"]["anchors"], ["Cz"])
        self.assertEqual(anchor_cfg["by_mode"]["motor_cortex_keep"]["anchors"], ["C3", "C4", "Cz"])
        self.assertEqual(anchor_cfg["by_mode"]["motor_cortex_drop"]["anchors"], ["O1", "O2", "Oz"])
        self.assertEqual(anchor_cfg["by_mode"]["random"]["anchors"], "per_seed_nested_k8_prefix")
        self.assertEqual(manifest["anchor_survival_summary"]["cross_mode_k8_intersection_keep_vs_drop"], [])

        # M-4 peripheral EOG/EMG confound explicit on motor_cortex_drop
        drop_cfg = cfg["dropout_modes"]["motor_cortex_drop"]
        self.assertIn("farthest-k", drop_cfg["description"].lower())
        periph = manifest["anchor_survival_summary"]["motor_cortex_drop"]["peripheral_eog_emg_summary_by_k"]
        self.assertEqual(periph["8"]["count"], 5)
        self.assertAlmostEqual(periph["8"]["fraction"], 0.625, places=6)
        self.assertEqual(periph["16"]["count"], 9)
        self.assertAlmostEqual(periph["16"]["fraction"], 0.5625, places=6)
        self.assertEqual(periph["32"]["count"], 11)
        self.assertAlmostEqual(periph["32"]["fraction"], 0.34375, places=6)

        # Claim-scope guardrails include m-1, m-4, and M-4 peripheral confound caveats
        guard = cfg["evaluation"]["claim_scope_guardrail"]
        joined_permitted = " ".join(guard["permitted_claims"]).lower()
        joined_prohibited = " ".join(guard["prohibited_claims"]).lower()
        self.assertIn("pretraining", joined_permitted)
        self.assertIn("standard_1005", joined_permitted)
        self.assertIn("emergent", joined_prohibited)
        self.assertIn("peripheral", joined_prohibited)


class TestM5M6EvaluationProtocolSubjectFoldsAndCohortUnity(unittest.TestCase):
    def test_evaluation_protocol_and_role_separated_seeds(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        ev = cfg["evaluation"]

        # Dual probe regimes (M-5a)
        regimes = set(ev["probe_protocol"]["regimes"].keys())
        self.assertEqual(regimes, {"within_condition_retrained", "train_64ch_eval_reduced_k"})

        # 64ch reference matching rule (M-5b)
        ref_match = ev["reference_comparison_protocol"]
        self.assertEqual(ref_match["primary_64ch_reference_matching"], "same_reference_scheme")
        self.assertEqual(ref_match["secondary_total_shift_reference"], "native_ref_64ch")

        # Chance floor & permutation null go/no-go rule (M-5c)
        go_no_go = ev["chance_floor_and_go_no_go"]
        self.assertAlmostEqual(go_no_go["chance_floor_balanced_accuracy"], 0.5, places=6)
        self.assertTrue(go_no_go["require_64ch_ci95_low_gt_chance"])
        self.assertGreaterEqual(go_no_go["label_permutation_null"]["n_permutations"], 100)

        # Hyperparameters & inner CV (M-5d)
        hp = ev["probe_protocol"]["model_and_hyperparameters"]
        self.assertEqual(hp["classifier"], "LogisticRegression")
        self.assertEqual(hp["solver"], "lbfgs")
        self.assertGreaterEqual(hp["max_iter"], 1000)
        self.assertEqual(hp["class_weight"], "balanced")
        self.assertGreaterEqual(len(hp["c_grid"]), 5)
        self.assertEqual(hp["inner_cv"]["type"], "StratifiedGroupKFold")
        self.assertTrue(hp["inner_cv"]["subject_disjoint"])

        # m-2 GPU determinism settings
        det = cfg["p3_runner_contract"]["gpu_determinism"]
        self.assertEqual(det["dtype"], "float32")
        self.assertTrue(det["cudnn_deterministic"])
        self.assertFalse(det["cudnn_benchmark"])
        self.assertFalse(det["allow_tf32"])
        self.assertLessEqual(det["batch_size_parity_max_abs_diff"], 1e-4)

        # m-5 Role-separated seeds (no multi-purpose reuse of seed 42)
        seeds = cfg["seed_registry"]
        self.assertTrue(seeds["seed_change_requires_log"])
        all_scalar_seeds = [
            seeds["outer_split_seed"],
            seeds["inner_cv_and_probe_seed"],
            seeds["bootstrap_ci_seed"],
            seeds["permutation_null_seed"],
        ]
        all_seeds_flat = all_scalar_seeds + list(seeds["random_dropout_seeds"]) + list(seeds["coord_shuffled_seeds"])
        self.assertEqual(len(all_seeds_flat), len(set(all_seeds_flat)), msg=f"Duplicate seeds across roles: {all_seeds_flat}")
        self.assertEqual(seeds["outer_split_seed"], 42)
        self.assertEqual(seeds["random_dropout_seeds"], cfg["dropout_modes"]["random"]["seeds"])
        self.assertEqual(
            seeds["coord_shuffled_seeds"],
            cfg["montage_axes"]["diagnostic_controls"]["coord_shuffled_3d_sensitivity"]["seeds"],
        )

    def test_subject_folds_file_and_sensitivity_cohorts(self) -> None:
        cfg = load_experiment_config(EXP_MATRIX_PATH, allow_hold_override=False)
        split = json.loads(SUBJECT_FOLDS_PATH.read_text(encoding="utf-8"))
        body = {k: v for k, v in split.items() if k != "split_sha256"}
        self.assertEqual(_canonical_sha256(body), split["split_sha256"])
        self.assertEqual(cfg["evaluation"]["split_protocol"]["split_sha256"], split["split_sha256"])

        self.assertEqual(split["n_subjects"], 106)
        self.assertEqual(split["n_splits"], 5)
        self.assertEqual(split["total_clean_windows"], 4450)
        self.assertEqual(split["total_t1_windows"], 2225)
        self.assertEqual(split["total_t2_windows"], 2225)
        self.assertTrue(split["reuse_for_sensitivity_cohorts"])

        seen = set()
        for f in split["folds"]:
            ts = set(f["test_subjects"])
            tr = set(f["train_subjects"])
            self.assertTrue(ts.isdisjoint(tr))
            self.assertEqual(len(ts) + len(tr), 106)
            self.assertTrue(seen.isdisjoint(ts))
            seen |= ts
        self.assertEqual(len(seen), 106)
        self.assertTrue(seen.isdisjoint({"sub-088", "sub-092", "sub-100"}))

        # M-6 sensitivity cohorts exact counts (N=106/105, NO N=104 error)
        sens = cfg["cohort_and_exclusions"]["sensitivity_cohorts"]
        self.assertTrue(sens["reuse_primary_subject_folds_no_reassignment"])
        cohorts = sens["cohorts"]
        self.assertEqual(cohorts["primary_n106_w4450"]["n_subjects"], 106)
        self.assertEqual(cohorts["primary_n106_w4450"]["n_windows"], 4450)
        self.assertEqual(cohorts["loo_sub089_n105_w4408"]["n_subjects"], 105)
        self.assertEqual(cohorts["loo_sub089_n105_w4408"]["n_windows"], 4408)
        self.assertEqual(cohorts["loo_sub104run8_n106_w4438"]["n_subjects"], 106)
        self.assertEqual(cohorts["loo_sub104run8_n106_w4438"]["n_windows"], 4438)
        self.assertEqual(cohorts["loo_both_n105_w4396"]["n_subjects"], 105)
        self.assertEqual(cohorts["loo_both_n105_w4396"]["n_windows"], 4396)
        self.assertEqual(split["sensitivity_cohort_totals"], {
            k: {"n_subjects": v["n_subjects"], "n_recordings": v["n_recordings"], "n_windows": v["n_windows"]}
            for k, v in cohorts.items()
        })

        # Ensure erroneous N=104 wording removed from checklist
        leak_text = LEAKAGE_CHECKLIST_PATH.read_text(encoding="utf-8")
        self.assertNotIn("N=104", leak_text)
        self.assertIn("4,396", leak_text)
        self.assertIn("4,438", leak_text)


class TestLedgerPrefixImmutabilityAndQueueSync(unittest.TestCase):
    def test_manual_queue_sync_and_ledger_prefix_immutability(self) -> None:
        queue_text = MANUAL_QUEUE_PATH.read_text(encoding="utf-8")
        pending_rows = []
        available_rows = []
        for line in queue_text.splitlines():
            if line.startswith("| `"):
                parts = [p.strip() for p in line.strip("|").split("|")]
                key, status = parts[0].strip("`"), parts[-1]
                if status == "PENDING_USER":
                    pending_rows.append(key)
                elif status == "AVAILABLE":
                    available_rows.append(key)

        self.assertEqual(pending_rows, ["luo2021_ch_dropout"])
        self.assertEqual(
            set(available_rows),
            {"banville_ubm_paper", "schalk2004_bci2000", "lee2023_optimal_ch"},
        )
        self.assertTrue((MANUAL_PDFS_DIR / "universal_brain_model.pdf").exists())

        # m-6 fix: validate immutable SHA-256 of the first 6 historical P0-P1 rows
        # (remains valid when P3 appends rows 7+ instead of breaking on len(rows) == 6)
        with CU_LEDGER_PATH.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 6)
        first_six_sha = hashlib.sha256(
            json.dumps(rows[:6], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(first_six_sha, HISTORICAL_LEDGER_FIRST_6_ROWS_SHA256)

        ledger = get_cu_budget_status(CU_LEDGER_PATH, planned_est_cu=0.0)
        self.assertGreaterEqual(ledger["cumulative_cu"], 0.069445)
        self.assertFalse(ledger["halt_gpu"])
        self.assertTrue(math.isclose(sum(float(r["est_cu"]) for r in rows[:6]), 0.069445, abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
