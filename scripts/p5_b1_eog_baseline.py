#!/usr/bin/env python3
"""Zero-CU CPU B1 lateralized horizontal EOG / gaze proxy baseline check.

Evaluates lateralized peri-ocular (`F7 - F8`, `AF7 - AF8`, `Fp1 - Fp2`) and central
sensorimotor (`C3 - C4`) bipolar proxies over the identical sustained motor-imagery
interval (`0.5-4.0 s`, patches `1..7`) across all `318` primary shards (`106` subjects,
`4,450` clean `8 s` windows) on the exact five subject-disjoint cross-validation folds
(`runs/splits/subject_folds_seed42.json`).

Uses the identical `scikit-learn 1.6.1` L2 `LogisticRegression` (`solver="lbfgs"`,
`tol=1e-3`, `max_iter=1000`, `class_weight="balanced"`, inner 4-fold `StratifiedGroupKFold`
over `C_GRID_REDUCED_K`, `random_state=20260202`) and paired subject-cluster bootstrap
95% CIs (`1,000` resamples, `seed=20260101`) as `scripts/p3_5_sync_p3_3.py`.

Strictly read-only with respect to `runs/cu_ledger.csv`, `runs/cu_reservations.jsonl`,
`runs/p3_3_summary.json`, `runs/p3_5_probing_ci.json`, and `scripts/p3_5_sync_p3_3.py`
(`0.000000 CU`, GPU prohibited).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import signal

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.p3_5_sync_p3_3 import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    C_GRID_REDUCED_K,
    PROBE_SEED,
    require_sklearn,
    round6,
    run_cv_linear_probe,
    subject_bootstrap_ci,
)
from src.data.ubm_adapter import (  # noqa: E402
    SUSTAINED_MI_TIME_PATCH_INDICES,
    TARGET_SFREQ_HZ,
    UBM_PATCH_SIZE_SAMPLES,
    WINDOW_SECONDS,
    BidEvent,
    preprocess_ubm_eeg,
    slice_event_aligned_windows,
)

DEFAULT_SHARD_MANIFEST = REPO_ROOT / "runs" / "shards" / "shard_manifest.json"
DEFAULT_FOLDS_JSON = REPO_ROOT / "runs" / "splits" / "subject_folds_seed42.json"
DEFAULT_P3_5_PROBING_JSON = REPO_ROOT / "runs" / "p3_5_probing_ci.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "runs" / "p5_b1_eog_baseline.json"

IMMUTABLE_SHA256: Dict[Path, str] = {
    REPO_ROOT / "runs" / "cu_ledger.csv": "985579dfb27cba0a435c5e0fdf2c43a2230bb66182e1093b5c7a08a690a126ad",
    REPO_ROOT / "runs" / "cu_reservations.jsonl": "3848d7f27008011f5a500ae731993d861b6c2c2a2cedd070660a9558727fb27c",
    REPO_ROOT / "runs" / "p3_3_summary.json": "28b1f3f6f4c6a501b00c79e702fdfebff3ff5dc032f8b896cff423fa4c9d3c10",
    REPO_ROOT / "runs" / "p3_5_probing_ci.json": "d6c0bc7b0409ff62114075ce39ff0fc3a774b0366784c8b35d4c1a2bd5c25a3a",
    REPO_ROOT / "scripts" / "p3_5_sync_p3_3.py": "b4a77162a9079b6809d99a8c13cfc56298cf0f549fb514081ecfa1fdb42fbb66",
}

TARGET_CHANNELS = ("F7", "F8", "AF7", "AF8", "Fp1", "Fp2", "C3", "C4")


def verify_immutable_governance_files() -> None:
    """Fail fast if any frozen ledger, reservation, or P3 summary artifact changed."""
    for path, expected_sha in IMMUTABLE_SHA256.items():
        if not path.is_file():
            raise FileNotFoundError(f"Immutable governance file missing: {path}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected_sha:
            raise RuntimeError(
                f"Immutable hash mismatch on {path}: expected {expected_sha}, got {observed}"
            )


def _robust_scale_continuous(arr: np.ndarray, clip_value: float = 20.0) -> np.ndarray:
    med = np.median(arr, axis=-1, keepdims=True)
    q75 = np.percentile(arr, 75, axis=-1, keepdims=True)
    q25 = np.percentile(arr, 25, axis=-1, keepdims=True)
    iqr = q75 - q25
    scale = np.where(iqr > 1e-12, iqr, 1.0)
    scaled = (arr - med) / scale
    return np.clip(scaled, -clip_value, clip_value).astype(np.float32, copy=False)


def _bandpass_filter_continuous(
    data_200hz: np.ndarray,
    low_hz: float,
    high_hz: float,
    sfreq: float = TARGET_SFREQ_HZ,
    robust_scale: bool = True,
) -> np.ndarray:
    arr = np.asarray(data_200hz, dtype=np.float64)
    nyq = 0.5 * sfreq
    sos = signal.butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, arr, axis=-1)
    if robust_scale:
        return _robust_scale_continuous(filtered)
    return filtered.astype(np.float32, copy=False)


def _patch_means(diff_1600: np.ndarray) -> np.ndarray:
    """Return 7 patch means over patches 1..7 (samples 100..800 = 0.5-4.0 s)."""
    patches = diff_1600.reshape(16, UBM_PATCH_SIZE_SAMPLES)
    return patches[list(SUSTAINED_MI_TIME_PATCH_INDICES)].mean(axis=1).astype(np.float64)


def _patch_logpow_diff(sig_a_1600: np.ndarray, sig_b_1600: np.ndarray) -> np.ndarray:
    """Return 7 patch log-power differences log(E[a^2]) - log(E[b^2]) over patches 1..7."""
    pa = sig_a_1600.reshape(16, UBM_PATCH_SIZE_SAMPLES)[list(SUSTAINED_MI_TIME_PATCH_INDICES)]
    pb = sig_b_1600.reshape(16, UBM_PATCH_SIZE_SAMPLES)[list(SUSTAINED_MI_TIME_PATCH_INDICES)]
    lpa = np.log(np.mean(pa.astype(np.float64) ** 2, axis=1) + 1e-12)
    lpb = np.log(np.mean(pb.astype(np.float64) ** 2, axis=1) + 1e-12)
    return (lpa - lpb).astype(np.float64)


def compute_b1_eog_baselines(
    shard_manifest_path: Path = DEFAULT_SHARD_MANIFEST,
    folds_json_path: Path = DEFAULT_FOLDS_JSON,
    p3_5_probing_path: Path = DEFAULT_P3_5_PROBING_JSON,
) -> Dict[str, Any]:
    """Compute exact 0-CU B1 lateralized ocular/gaze and central proxies on the locked 5 folds."""
    t0 = time.perf_counter()
    verify_immutable_governance_files()
    sk = require_sklearn()

    shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
    folds_doc = json.loads(folds_json_path.read_text(encoding="utf-8"))
    p3_5_doc = json.loads(p3_5_probing_path.read_text(encoding="utf-8"))
    folds = folds_doc["folds"]

    feature_lists: Dict[str, List[np.ndarray]] = {
        "ubm_f7_minus_f8_mean_1d": [],
        "ubm_f7_minus_f8_patches_7d": [],
        "ubm_af7_minus_af8_mean_1d": [],
        "ubm_af7_minus_af8_patches_7d": [],
        "ubm_fp1_minus_fp2_patches_7d": [],
        "ubm_heog_f7f8_af7af8_14d": [],
        "slow_0p1_4hz_f7_minus_f8_patches_7d": [],
        "slow_0p1_4hz_af7_minus_af8_patches_7d": [],
        "slow_0p1_4hz_c3_minus_c4_patches_7d": [],
        "mubeta_8_30hz_logpow_f7_minus_f8_7d": [],
        "mubeta_8_30hz_logpow_c3_minus_c4_7d": [],
        "ubm_c3_minus_c4_patches_7d": [],
    }
    labels: List[int] = []
    subjects: List[str] = []

    for shard_info in shard_manifest["shards"]:
        npz_path = REPO_ROOT / shard_info["path"]
        with np.load(npz_path, allow_pickle=False) as npz:
            cont_200 = npz["continuous_200hz"].astype(np.float32)
            ch_names = [str(c) for c in npz["channel_names"].tolist()]
            events_raw = json.loads(str(npz["events_json"].item()))

        ch_map = {nm: idx for idx, nm in enumerate(ch_names)}
        sub_indices = [ch_map[nm] for nm in TARGET_CHANNELS]
        sub_pos = {nm: pos for pos, nm in enumerate(TARGET_CHANNELS)}
        sub_cont = cont_200[sub_indices]

        # 1. Exact continuous UBM preprocessing (0.1-75 Hz bandpass, 50/60 Hz notch, robust scale +/-20)
        ubm_cont = preprocess_ubm_eeg(sub_cont, sfreq=TARGET_SFREQ_HZ)
        # 2. Slow ocular/corneo-retinal band (0.1-4.0 Hz bandpass + continuous robust scale)
        slow_cont = _bandpass_filter_continuous(sub_cont, 0.1, 4.0, sfreq=TARGET_SFREQ_HZ, robust_scale=True)
        # 3. Sensorimotor mu/beta band (8.0-30.0 Hz bandpass + continuous robust scale)
        mubeta_cont = _bandpass_filter_continuous(sub_cont, 8.0, 30.0, sfreq=TARGET_SFREQ_HZ, robust_scale=True)

        events = [BidEvent(**ev) for ev in events_raw]
        stacked_cont = np.concatenate([ubm_cont, slow_cont, mubeta_cont], axis=0)
        windows = slice_event_aligned_windows(
            stacked_cont,
            events,
            sfreq=TARGET_SFREQ_HZ,
            window_seconds=WINDOW_SECONDS,
            target_labels=("T1", "T2"),
            exclude_foreign_task_intrusion=True,
        )
        k_ch = len(TARGET_CHANNELS)
        for win in windows:
            wdata = win["data"]
            w_ubm = wdata[:k_ch]
            w_slow = wdata[k_ch : 2 * k_ch]
            w_mb = wdata[2 * k_ch : 3 * k_ch]

            f7_f8_ubm = _patch_means(w_ubm[sub_pos["F7"]] - w_ubm[sub_pos["F8"]])
            af7_af8_ubm = _patch_means(w_ubm[sub_pos["AF7"]] - w_ubm[sub_pos["AF8"]])
            fp1_fp2_ubm = _patch_means(w_ubm[sub_pos["Fp1"]] - w_ubm[sub_pos["Fp2"]])
            c3_c4_ubm = _patch_means(w_ubm[sub_pos["C3"]] - w_ubm[sub_pos["C4"]])

            f7_f8_slow = _patch_means(w_slow[sub_pos["F7"]] - w_slow[sub_pos["F8"]])
            af7_af8_slow = _patch_means(w_slow[sub_pos["AF7"]] - w_slow[sub_pos["AF8"]])
            c3_c4_slow = _patch_means(w_slow[sub_pos["C3"]] - w_slow[sub_pos["C4"]])

            f7_f8_mb_lp = _patch_logpow_diff(w_mb[sub_pos["F7"]], w_mb[sub_pos["F8"]])
            c3_c4_mb_lp = _patch_logpow_diff(w_mb[sub_pos["C3"]], w_mb[sub_pos["C4"]])

            feature_lists["ubm_f7_minus_f8_mean_1d"].append(np.array([np.mean(f7_f8_ubm)], dtype=np.float64))
            feature_lists["ubm_f7_minus_f8_patches_7d"].append(f7_f8_ubm)
            feature_lists["ubm_af7_minus_af8_mean_1d"].append(np.array([np.mean(af7_af8_ubm)], dtype=np.float64))
            feature_lists["ubm_af7_minus_af8_patches_7d"].append(af7_af8_ubm)
            feature_lists["ubm_fp1_minus_fp2_patches_7d"].append(fp1_fp2_ubm)
            feature_lists["ubm_heog_f7f8_af7af8_14d"].append(np.concatenate([f7_f8_ubm, af7_af8_ubm]))
            feature_lists["slow_0p1_4hz_f7_minus_f8_patches_7d"].append(f7_f8_slow)
            feature_lists["slow_0p1_4hz_af7_minus_af8_patches_7d"].append(af7_af8_slow)
            feature_lists["slow_0p1_4hz_c3_minus_c4_patches_7d"].append(c3_c4_slow)
            feature_lists["mubeta_8_30hz_logpow_f7_minus_f8_7d"].append(f7_f8_mb_lp)
            feature_lists["mubeta_8_30hz_logpow_c3_minus_c4_7d"].append(c3_c4_mb_lp)
            feature_lists["ubm_c3_minus_c4_patches_7d"].append(c3_c4_ubm)

            labels.append(1 if win["primary_label"] == "T2" else 0)
            subjects.append(str(shard_info["subject"]))

    y_arr = np.asarray(labels, dtype=np.int32)
    subs_arr = np.asarray(subjects)
    if len(y_arr) != 4450 or int(np.sum(y_arr == 0)) != 2225 or int(np.sum(y_arr == 1)) != 2225:
        raise RuntimeError(f"Unexpected window/label counts: n={len(y_arr)}, T2={int(np.sum(y_arr == 1))}")

    descriptions = {
        "ubm_f7_minus_f8_mean_1d": "UBM-preprocessed (0.1-75 Hz) bipolar F7 - F8 mean over 0.5-4.0 s (1 feature)",
        "ubm_f7_minus_f8_patches_7d": "UBM-preprocessed (0.1-75 Hz) bipolar F7 - F8 half-second patch means over 0.5-4.0 s (7 features)",
        "ubm_af7_minus_af8_mean_1d": "UBM-preprocessed (0.1-75 Hz) bipolar AF7 - AF8 mean over 0.5-4.0 s (1 feature)",
        "ubm_af7_minus_af8_patches_7d": "UBM-preprocessed (0.1-75 Hz) bipolar AF7 - AF8 half-second patch means over 0.5-4.0 s (7 features)",
        "ubm_fp1_minus_fp2_patches_7d": "UBM-preprocessed (0.1-75 Hz) bipolar Fp1 - Fp2 half-second patch means over 0.5-4.0 s (7 features)",
        "ubm_heog_f7f8_af7af8_14d": "UBM-preprocessed (0.1-75 Hz) combined F7 - F8 and AF7 - AF8 patch means over 0.5-4.0 s (14 features)",
        "slow_0p1_4hz_f7_minus_f8_patches_7d": "Slow ocular/corneo-retinal band (0.1-4.0 Hz) bipolar F7 - F8 patch means over 0.5-4.0 s (7 features)",
        "slow_0p1_4hz_af7_minus_af8_patches_7d": "Slow ocular/corneo-retinal band (0.1-4.0 Hz) bipolar AF7 - AF8 patch means over 0.5-4.0 s (7 features)",
        "slow_0p1_4hz_c3_minus_c4_patches_7d": "Slow band (0.1-4.0 Hz) central bipolar C3 - C4 patch means over 0.5-4.0 s (7 features)",
        "mubeta_8_30hz_logpow_f7_minus_f8_7d": "Sensorimotor mu/beta band (8.0-30.0 Hz) F7 vs F8 patch log-power asymmetry over 0.5-4.0 s (7 features)",
        "mubeta_8_30hz_logpow_c3_minus_c4_7d": "Sensorimotor mu/beta band (8.0-30.0 Hz) C3 vs C4 patch log-power asymmetry over 0.5-4.0 s (7 features)",
        "ubm_c3_minus_c4_patches_7d": "UBM-preprocessed (0.1-75 Hz) central bipolar C3 - C4 waveform patch means over 0.5-4.0 s (7 features)",
    }

    proxies_out: Dict[str, Any] = {}
    for key, vec_list in feature_lists.items():
        X_mat = np.vstack(vec_list)
        probe_res = run_cv_linear_probe(
            X=X_mat,
            y=y_arr,
            subject_ids=subs_arr,
            folds=folds,
            c_grid=C_GRID_REDUCED_K,
        )
        ba_ci = subject_bootstrap_ci(probe_res["subject_ba"], seed=BOOTSTRAP_SEED, n_resamples=BOOTSTRAP_RESAMPLES)
        auc_ci = subject_bootstrap_ci(probe_res["subject_auc"], seed=BOOTSTRAP_SEED, n_resamples=BOOTSTRAP_RESAMPLES)
        proxies_out[key] = {
            "description": descriptions[key],
            "n_features": int(X_mat.shape[1]),
            "chosen_cs": [float(c) for c in probe_res["chosen_cs"]],
            "ba_mean": ba_ci["mean"],
            "ba_ci95": ba_ci["ci95"],
            "auc_mean": auc_ci["mean"],
            "auc_ci95": auc_ci["ci95"],
            "pooled_ba": probe_res["pooled_ba"],
            "pred_t2_rate": probe_res["pred_t2_rate"],
        }

    nat64_ref = p3_5_doc["deterministic_conditions"][
        "fsaverage_1005__native_ref__uniform__k64__seednone"
    ]["within_condition_sustained_mi"]
    car64_ref = p3_5_doc["deterministic_conditions"][
        "fsaverage_1005__post_dropout_car_k__uniform__k64__seednone"
    ]["within_condition_sustained_mi"]

    verify_immutable_governance_files()
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_cu_used": 0.0,
        "execution_environment": "local_cpu_only",
        "python_version": sys.version.split()[0],
        "sklearn_version": sk["version"],
        "numpy_version": np.__version__,
        "n_subjects": len(set(subjects)),
        "n_recordings": len(shard_manifest["shards"]),
        "n_windows": int(len(y_arr)),
        "n_t1_windows": int(np.sum(y_arr == 0)),
        "n_t2_windows": int(np.sum(y_arr == 1)),
        "time_window_s": [0.5, 4.0],
        "patch_indices": list(SUSTAINED_MI_TIME_PATCH_INDICES),
        "cv_protocol": {
            "folds_file": "runs/splits/subject_folds_seed42.json",
            "outer_splits": 5,
            "inner_splits": 4,
            "solver": "lbfgs",
            "c_grid": list(C_GRID_REDUCED_K),
            "probe_seed": PROBE_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "ubm_64ch_sustained_reference": {
            "native_ref_64ch": {
                "ba_mean": nat64_ref["ba_mean"],
                "ba_ci95": nat64_ref["ba_ci95"],
                "auc_mean": nat64_ref["auc_mean"],
                "auc_ci95": nat64_ref["auc_ci95"],
            },
            "post_dropout_car_k_64ch": {
                "ba_mean": car64_ref["ba_mean"],
                "ba_ci95": car64_ref["ba_ci95"],
                "auc_mean": car64_ref["auc_mean"],
                "auc_ci95": car64_ref["auc_ci95"],
            },
        },
        "proxies": proxies_out,
        "immutable_hashes_verified": {str(p.relative_to(REPO_ROOT)): h for p, h in IMMUTABLE_SHA256.items()},
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute 0-CU CPU B1 lateralized ocular/gaze proxy baselines.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output JSON path")
    args = parser.parse_args()

    payload = compute_b1_eog_baselines()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    verify_immutable_governance_files()
    print(f"Wrote {args.output} in {payload['elapsed_seconds']}s (0.000000 CU).")
    for k, v in payload["proxies"].items():
        print(
            f"  {k:38s}: BA = {v['ba_mean']:.4f} {v['ba_ci95']}, "
            f"AUC = {v['auc_mean']:.4f} {v['auc_ci95']}"
        )


if __name__ == "__main__":
    main()
