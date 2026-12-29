"""Comprehensive TDD unit tests covering P1 Round 2 + Round 3 (4 MAJOR diffs + 2 MINOR)."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config_loader import load_experiment_config
from src.data.provenance_checker import (
    align_channels_and_electrodes,
    check_dataset_provenance,
    load_fsaverage_mni305_lookup,
    map_channels_to_fsaverage_mni305_m,
    normalize_channel_name,
    validate_mni305_coordinates,
)
from src.data.shard_builder import align_bad_channel_mask, build_subject_run_shard
from src.data.ubm_adapter import (
    BLOCKED_HYPOTHESES,
    BlockedByManualPdfError,
    STANDARD_64_CHANNELS_1010,
    SUSTAINED_MI_TIME_PATCH_INDICES,
    TARGET_SFREQ_HZ,
    TARGET_WINDOW_SAMPLES,
    WINDOW_SECONDS,
    aggregate_ubm_tokens,
    apply_dropout_and_sync,
    enforce_manual_pdf_gate,
    parse_events_tsv,
    preprocess_continuous_and_slice,
    resample_polyphase,
    select_channel_indices,
    slice_event_aligned_windows,
    to_ubm_encoder_inputs,
)
from src.smoke_test_l4 import (
    CU_HARD_CAP,
    CU_STOP_WORK,
    append_cu_ledger,
    enforce_cu_budget,
    run_smoke_test,
)


def _true_mni305_64() -> np.ndarray:
    return map_channels_to_fsaverage_mni305_m(STANDARD_64_CHANNELS_1010)


def _make_spherical_r092_coords() -> np.ndarray:
    """Deliberately spherical r=0.092 m approximation that MUST be rejected by Round 3 RAS guards."""
    r = 0.092
    # y(Cz)=0.0 violates y(Cz)<-0.005; |y(Oz)| == |y(Fpz)| violates |y(Oz)|>|y(Fpz)|+0.015
    layout_xy = {
        "Fp1": (-0.31, 0.90, 0.30), "Fpz": (0.00, 0.95, 0.31), "Fp2": (0.31, 0.90, 0.30),
        "AF7": (-0.58, 0.76, 0.29), "AF3": (-0.33, 0.79, 0.51), "AFz": (0.00, 0.83, 0.56), "AF4": (0.33, 0.79, 0.51), "AF8": (0.58, 0.76, 0.29),
        "F7": (-0.79, 0.56, 0.25), "F5": (-0.64, 0.58, 0.50), "F3": (-0.48, 0.60, 0.64), "F1": (-0.25, 0.62, 0.74), "Fz": (0.00, 0.63, 0.78), "F2": (0.25, 0.62, 0.74), "F4": (0.48, 0.60, 0.64), "F6": (0.64, 0.58, 0.50), "F8": (0.79, 0.56, 0.25),
        "FT7": (-0.92, 0.31, 0.24), "FC5": (-0.75, 0.31, 0.58), "FC3": (-0.55, 0.32, 0.77), "FC1": (-0.28, 0.32, 0.90), "FCz": (0.00, 0.31, 0.95), "FC2": (0.28, 0.32, 0.90), "FC4": (0.55, 0.32, 0.77), "FC6": (0.75, 0.31, 0.58), "FT8": (0.92, 0.31, 0.24),
        "T9": (-0.98, 0.00, -0.18), "T7": (-0.96, 0.00, 0.26), "C5": (-0.81, 0.00, 0.58), "C3": (-0.60, 0.00, 0.80), "C1": (-0.31, 0.00, 0.95), "Cz": (0.00, 0.00, 1.00), "C2": (0.31, 0.00, 0.95), "C4": (0.60, 0.00, 0.80), "C6": (0.81, 0.00, 0.58), "T8": (0.96, 0.00, 0.26), "T10": (0.98, 0.00, -0.18),
        "TP7": (-0.92, -0.31, 0.24), "CP5": (-0.75, -0.31, 0.58), "CP3": (-0.55, -0.32, 0.77), "CP1": (-0.28, -0.32, 0.90), "CPz": (0.00, -0.31, 0.95), "CP2": (0.28, -0.32, 0.90), "CP4": (0.55, -0.32, 0.77), "CP6": (0.75, -0.31, 0.58), "TP8": (0.92, -0.31, 0.24),
        "P7": (-0.79, -0.56, 0.25), "P5": (-0.64, -0.58, 0.50), "P3": (-0.48, -0.60, 0.64), "P1": (-0.25, -0.62, 0.74), "Pz": (0.00, -0.63, 0.78), "P2": (0.25, -0.62, 0.74), "P4": (0.48, -0.60, 0.64), "P6": (0.64, -0.58, 0.50), "P8": (0.79, -0.56, 0.25),
        "PO7": (-0.58, -0.76, 0.29), "PO3": (-0.33, -0.79, 0.51), "POz": (0.00, -0.83, 0.56), "PO4": (0.33, -0.79, 0.51), "PO8": (0.58, -0.76, 0.29),
        "O1": (-0.31, -0.90, 0.30), "Oz": (0.00, -0.95, 0.31), "O2": (0.31, -0.90, 0.30), "Iz": (0.00, -0.98, -0.15),
    }
    coords = []
    for ch in STANDARD_64_CHANNELS_1010:
        x, y, z = layout_xy[ch]
        n = math.sqrt(x * x + y * y + z * z)
        coords.append([r * x / n, r * y / n, r * z / n])
    return np.asarray(coords, dtype=np.float64)


class TestDiff3TrueMNI305AndGuards(unittest.TestCase):
    def test_fsaverage_1005_covers_all_64_and_passes_strict_guards(self) -> None:
        lookup = load_fsaverage_mni305_lookup()
        self.assertTrue(set(STANDARD_64_CHANNELS_1010).issubset(set(lookup.keys())))
        coords = _true_mni305_64()
        validate_mni305_coordinates(STANDARD_64_CHANNELS_1010, coords)

    def test_spherical_approximation_rejected_by_new_anatomical_guards(self) -> None:
        sph = _make_spherical_r092_coords()
        with self.assertRaises(ValueError):
            validate_mni305_coordinates(STANDARD_64_CHANNELS_1010, sph)

    def test_individual_anatomical_guard_failures(self) -> None:
        base = _true_mni305_64()
        idx = {ch: i for i, ch in enumerate(STANDARD_64_CHANNELS_1010)}

        # z(Iz) >= -0.015 fails
        bad_iz = base.copy()
        bad_iz[idx["Iz"], 2] = -0.005
        with self.assertRaises(ValueError):
            validate_mni305_coordinates(STANDARD_64_CHANNELS_1010, bad_iz)

        # z(T9) >= -0.015 fails
        bad_t9 = base.copy()
        bad_t9[idx["T9"], 2] = -0.005
        with self.assertRaises(ValueError):
            validate_mni305_coordinates(STANDARD_64_CHANNELS_1010, bad_t9)

        # y(Cz) >= -0.005 fails
        bad_cz = base.copy()
        bad_cz[idx["Cz"], 1] = 0.0
        with self.assertRaises(ValueError):
            validate_mni305_coordinates(STANDARD_64_CHANNELS_1010, bad_cz)

        # |y(Oz)| <= |y(Fpz)| + 0.015 fails
        bad_oz = base.copy()
        bad_oz[idx["Oz"], 1] = -abs(bad_oz[idx["Fpz"], 1]) - 0.005
        with self.assertRaises(ValueError):
            validate_mni305_coordinates(STANDARD_64_CHANNELS_1010, bad_oz)

    def test_motor_cortex_keep_8ch_on_true_mni305(self) -> None:
        coords = _true_mni305_64()
        kept_8 = select_channel_indices(
            STANDARD_64_CHANNELS_1010,
            target_channels=8,
            mode="motor_cortex_keep",
            coords_m=coords,
            seed=42,
        )
        kept_names = [STANDARD_64_CHANNELS_1010[i] for i in kept_8]
        self.assertEqual(len(kept_names), 8)
        self.assertTrue({"C3", "C4", "Cz"}.issubset(set(kept_names)))
        # Symmetric around x=0 in true MNI305
        self.assertLess(abs(float(coords[kept_8, 0].mean())), 0.005)

    def test_channel_name_normalization_and_key_join(self) -> None:
        coords = _true_mni305_64()
        reversed_rows = list(reversed([(ch, tuple(coords[i])) for i, ch in enumerate(STANDARD_64_CHANNELS_1010)]))
        noisy_channels = [ch.capitalize() + "." for ch in STANDARD_64_CHANNELS_1010]
        norm_names, aligned, reordered = align_channels_and_electrodes(noisy_channels, reversed_rows)
        self.assertTrue(reordered)
        self.assertEqual(norm_names, list(STANDARD_64_CHANNELS_1010))
        np.testing.assert_allclose(aligned, coords)


class TestDiff1ForeignIntrusionAndTimePatches(unittest.TestCase):
    def test_foreign_task_intrusion_excluded_by_default(self) -> None:
        # Simulate sub-088 6.5 s period: T2 at 1.375 s, T0 at 6.5 s, foreign T1 at 7.875 s (< 1.375+8.0)
        with tempfile.TemporaryDirectory() as tmp:
            ev_path = Path(tmp) / "sub-088_events.tsv"
            ev_path.write_text(
                "onset\tduration\tsample\tvalue\n"
                "0.0\tn/a\t0\tTASK2T0\n"
                "1.375\tn/a\t176\tTASK2T2\n"
                "6.500\tn/a\t832\tTASK2T0\n"
                "7.875\tn/a\t1008\tTASK2T1\n"
                "13.000\tn/a\t1664\tTASK2T0\n"
                "14.380\tn/a\t1841\tTASK2T1\n"
                "19.500\tn/a\t2496\tTASK2T0\n",
                encoding="utf-8",
            )
            events = parse_events_tsv(ev_path, recording_duration_s=25.0)
            sig = np.zeros((4, int(25.0 * TARGET_SFREQ_HZ)), dtype=np.float32)

            # Default excludes windows with foreign T1/T2 intrusion
            clean = slice_event_aligned_windows(sig, events, sfreq=TARGET_SFREQ_HZ, window_seconds=WINDOW_SECONDS)
            # First window [1.375, 9.375] contains foreign T1 at 7.875; second [7.875, 15.875] contains foreign T1 at 14.38
            # Third [14.38, 22.38] has no foreign T1/T2 intrusion -> only 1 clean window
            self.assertEqual(len(clean), 1)
            self.assertFalse(clean[0]["has_foreign_task_intrusion"])

            # Flagged mode keeps all 3 but marks intrusion explicitly
            all_wins = slice_event_aligned_windows(
                sig,
                events,
                sfreq=TARGET_SFREQ_HZ,
                window_seconds=WINDOW_SECONDS,
                exclude_foreign_task_intrusion=False,
            )
            self.assertEqual(len(all_wins), 3)
            self.assertTrue(all_wins[0]["has_foreign_task_intrusion"])
            self.assertEqual(all_wins[0]["foreign_task_labels"], ["T1"])

    def test_aggregate_ubm_tokens_time_patch_selection(self) -> None:
        rng = np.random.default_rng(7)
        # (B=2, C=8 * T=16 = 128, D=64)
        tokens = rng.standard_normal((2, 8 * 16, 64)).astype(np.float32)
        names = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4", "FCz"]
        agg = aggregate_ubm_tokens(
            tokens,
            channel_names=names,
            anchor_channels=["C3", "C4", "Cz"],
            time_patch_indices=SUSTAINED_MI_TIME_PATCH_INDICES,
        )
        self.assertEqual(agg["time_patch_indices_used"], list(SUSTAINED_MI_TIME_PATCH_INDICES))
        self.assertEqual(agg["time_selected_global_mean"].shape, (2, 64))
        self.assertEqual(agg["time_selected_per_channel_mean"].shape, (2, 8, 64))
        self.assertEqual(agg["time_selected_anchor_mean"].shape, (2, 64))
        # Verify exact match with manual slice on patches 1..7
        reshaped = tokens.reshape(2, 8, 16, 64)
        expected_sel = reshaped[:, :, list(SUSTAINED_MI_TIME_PATCH_INDICES), :].mean(axis=(1, 2))
        np.testing.assert_allclose(agg["time_selected_global_mean"], expected_sel, atol=1e-6)


class TestDiff2ContinuousPreprocessingAndEquivariance(unittest.TestCase):
    def test_continuous_preprocessing_avoids_fragment_scaling_and_respects_car_leak_guard(self) -> None:
        coords = _true_mni305_64()
        rng = np.random.default_rng(12)
        # 30 s continuous 200 Hz recording
        cont = rng.standard_normal((64, 6000)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            ev_path = Path(tmp) / "events.tsv"
            ev_path.write_text(
                "onset\tduration\tsample\tvalue\n"
                "0.0\tn/a\t0\tTASK2T0\n"
                "4.2\tn/a\t672\tTASK2T1\n"
                "8.3\tn/a\t1328\tTASK2T0\n"
                "12.5\tn/a\t2000\tTASK2T2\n"
                "16.6\tn/a\t2656\tTASK2T0\n"
                "20.8\tn/a\t3328\tTASK2T1\n",
                encoding="utf-8",
            )
            events = parse_events_tsv(ev_path, recording_duration_s=30.0)
            wins = preprocess_continuous_and_slice(
                continuous_200hz=cont,
                channel_names=STANDARD_64_CHANNELS_1010,
                coords_m=coords,
                events=events,
                target_channels=16,
                dropout_mode="motor_cortex_keep",
                reference_scheme="post_dropout_car_k",
                seed=42,
            )
            self.assertGreaterEqual(len(wins), 2)
            self.assertTrue(all(w.is_ubm_preprocessed for w in wins))
            self.assertLessEqual(float(np.max(np.abs(wins[0].data))), 20.0001)

            inputs = to_ubm_encoder_inputs(wins, apply_ubm_preprocess=False, as_torch=False)
            self.assertEqual(inputs["x"].shape, (len(wins), 16, TARGET_WINDOW_SAMPLES))

            # Fragment-level preprocessing must be blocked by default
            raw_win = apply_dropout_and_sync(
                data=cont[:, :TARGET_WINDOW_SAMPLES],
                channel_names=STANDARD_64_CHANNELS_1010,
                coords_m=coords,
                target_channels=16,
                dropout_mode="motor_cortex_keep",
                seed=42,
            )
            with self.assertRaises(ValueError):
                to_ubm_encoder_inputs([raw_win], apply_ubm_preprocess=True)


class TestDiff4StrictCUGuardsAndMinorHooks(unittest.TestCase):
    def _write_ledger(self, path: Path, cu: float) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "phase", "gpu", "minutes", "est_cu", "cumulative_cu", "artifact_hash"])
            w.writerow(["2026-12-25", "P1", "L4", "10.0", f"{cu:.6f}", f"{cu:.6f}", "seed"])

    def test_14_cu_stop_work_blocks_without_repro_only_and_16_cu_rejected_in_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "cu_ledger.csv"
            self._write_ledger(ledger, CU_STOP_WORK)
            # Without repro_only=True, projected_cu >= 14.0 must fail fast even before GPU launch
            with self.assertRaises(RuntimeError):
                run_smoke_test(
                    dry_run=False,
                    seed=42,
                    output_dir=Path(tmp) / "out",
                    ledger_path=ledger,
                    repro_only=False,
                )

            # append_cu_ledger must refuse any append that reaches >= 16.0 CU
            self._write_ledger(ledger, 15.95)
            with self.assertRaises(RuntimeError):
                append_cu_ledger(
                    ledger_path=ledger,
                    phase="P3",
                    gpu="L4",
                    minutes=5.0,
                    est_cu=0.10,
                    artifact_payload=b"over_cap",
                )

    def test_cuda_no_append_ledger_bypass_forbidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "cu_ledger.csv"
            self._write_ledger(ledger, 0.0)
            with self.assertRaises(ValueError):
                run_smoke_test(
                    dry_run=False,
                    seed=42,
                    output_dir=Path(tmp) / "out",
                    ledger_path=ledger,
                    append_ledger=False,
                )

    def test_minor_bad_mask_key_alignment(self) -> None:
        sig_names = ["FC5", "C3", "Cz", "C4"]
        tsv_names = ["c4.", "cz", "fc5.", "c3"]
        tsv_bad = [False, True, False, False]
        aligned = align_bad_channel_mask(sig_names, tsv_names, tsv_bad)
        self.assertEqual(aligned, [False, False, True, False])
        with self.assertRaises(ValueError):
            align_bad_channel_mask(sig_names, ["FC5", "C3", "Cz", "Oz"], tsv_bad)

    def test_minor_config_loader_enforces_manual_pdf_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Resolved HOLD-1 config passes
            ok_cfg = Path(tmp) / "ok.json"
            ok_cfg.write_text(json.dumps({"experiment": "p2_ubm", "hold_dependencies": ["HOLD-1"]}), encoding="utf-8")
            loaded = load_experiment_config(ok_cfg)
            self.assertEqual(loaded["experiment"], "p2_ubm")

            # Unresolved HOLD-3 fails fast
            bad_cfg = Path(tmp) / "bad.json"
            bad_cfg.write_text(json.dumps({"experiment": "baseline_cmp", "hold_dependencies": ["HOLD-3"]}), encoding="utf-8")
            with self.assertRaises(BlockedByManualPdfError):
                load_experiment_config(bad_cfg)

            # Implicit HOLD-2 flag also fails fast
            bad_hw = Path(tmp) / "bad_hw.json"
            bad_hw.write_text(json.dumps({"assume_bci2000_hardware_filter": True}), encoding="utf-8")
            with self.assertRaises(BlockedByManualPdfError):
                load_experiment_config(bad_hw)

    def test_real_dataset_provenance_reports_waveforms_short_runs_and_short_periods(self) -> None:
        real_dir = Path("data/raw/ds004362")
        if not real_dir.exists():
            self.skipTest("Real dataset metadata not present")
        rep = check_dataset_provenance(real_dir, fail_fast=False)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.subjects_scanned, 109)
        self.assertEqual(rep.runs_scanned, 1526)
        self.assertEqual(rep.waveform_present_runs, 318)
        self.assertEqual(rep.waveform_missing_runs, 1208)
        self.assertIn("sub-104_task-motion_run-8", rep.shortened_task_runs)
        self.assertIn("sub-088", rep.short_period_subjects)
        self.assertIn("sub-092", rep.short_period_subjects)


if __name__ == "__main__":
    unittest.main()
