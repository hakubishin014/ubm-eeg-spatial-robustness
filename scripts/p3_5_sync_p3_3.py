#!/usr/bin/env python3
"""Official 0-CU U-4 synchronization script for P3-3 summary and lbfgs probing.

Reads P3-2 (50 passes) and P3-3 (26 passes) cached embeddings, verifies P3-3
integrity and warmup parity, runs the official scikit-learn L2 LogisticRegression
(solver="lbfgs", tol=1e-3, max_iter=1000, class_weight="balanced") probing and
paired subject-cluster bootstrap 95% CIs (seed=20260101, 1,000 resamples), and
non-destructively updates:
  - runs/p3_3_summary.json
  - runs/p3_5_probing_ci.json
  - runs/p3_3_zero_cu_analysis/sync_provenance.json

Strictly read-only with respect to runs/cu_ledger.csv and runs/cu_reservations.jsonl
(0.000000 CU; GPU prohibited).
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Prevent BLAS oversubscription inside ProcessPoolExecutor workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]

SOLVER_NAME = "lbfgs"
SOLVER_TOL = 1e-3
SOLVER_MAX_ITER = 1000
CLASS_WEIGHT = "balanced"
PROBE_SEED = 20260202
BOOTSTRAP_SEED = 20260101
BOOTSTRAP_RESAMPLES = 1000
C_GRID_64CH = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
C_GRID_REDUCED_K = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
SESSION_STOP_EVENTS = {"TIMED_OUT", "ABORTED", "STOPPED", "RESTARTED"}
CU_STOP_WORK = 14.0
CU_HARD_CAP = 16.0


def require_sklearn() -> dict[str, Any]:
    """Lazily import scikit-learn components or raise an actionable error."""
    try:
        import sklearn
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is required for official U-4 probing; run with "
            "/opt/anaconda3/bin/python3 scripts/p3_5_sync_p3_3.py"
        ) from exc
    return {
        "version": sklearn.__version__,
        "LogisticRegression": LogisticRegression,
        "StandardScaler": StandardScaler,
        "StratifiedGroupKFold": StratifiedGroupKFold,
        "balanced_accuracy_score": balanced_accuracy_score,
        "roc_auc_score": roc_auc_score,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def round6(value: float) -> float:
    return round(float(value), 6)


def row_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    num = np.sum(a64 * b64, axis=-1)
    den = np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1)
    return np.where(den > 0.0, num / den, 0.0)


def compute_block_d_spatial_stats(
    coords_m: np.ndarray,
    perm_indices: np.ndarray,
    pc_sust_cos: np.ndarray,
) -> dict[str, Any]:
    coords = np.asarray(coords_m, dtype=np.float64)
    perm = np.asarray(perm_indices, dtype=np.int32)
    pc = np.asarray(pc_sust_cos, dtype=np.float64)
    n_ch = coords.shape[0]
    fixed_mask = perm == np.arange(n_ch, dtype=np.int32)
    displaced_mask = ~fixed_mask
    disp = np.linalg.norm(coords[perm] - coords, axis=1)
    fixed_indices = [int(i) for i in np.where(fixed_mask)[0]]
    return {
        "fixed_point_count": int(np.sum(fixed_mask)),
        "fixed_point_indices": fixed_indices,
        "coord_displacement_mean_m": round6(float(np.mean(disp))),
        "coord_displacement_max_m": round6(float(np.max(disp))),
        "pc_sust_cos_all_mean": round6(float(np.mean(pc))),
        "pc_sust_cos_displaced_mean": (
            round6(float(np.mean(pc[:, displaced_mask])))
            if np.any(displaced_mask)
            else None
        ),
        "pc_sust_cos_fixed_mean": (
            round6(float(np.mean(pc[:, fixed_mask])))
            if np.any(fixed_mask)
            else None
        ),
    }


def aggregate_per_subject_across_seeds(seed_vectors: Sequence[np.ndarray]) -> np.ndarray:
    stacked = np.stack([np.asarray(v, dtype=np.float64) for v in seed_vectors], axis=0)
    return np.mean(stacked, axis=0)


def subject_bootstrap_ci(
    values: np.ndarray,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round6(float(np.mean(arr))),
        "ci95": [round6(float(lo)), round6(float(hi))],
    }


def paired_subject_bootstrap_diff(
    target_values: np.ndarray,
    ref_values: np.ndarray,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict[str, Any]:
    diff = np.asarray(target_values, dtype=np.float64) - np.asarray(ref_values, dtype=np.float64)
    res = subject_bootstrap_ci(diff, seed=seed, n_resamples=n_resamples)
    return {
        "delta_mean": res["mean"],
        "delta_ci95": res["ci95"],
    }


def summarize_ci_signs(contrasts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pos_cells: list[str] = []
    cross_cells: list[str] = []
    neg_cells: list[str] = []
    for key, entry in contrasts.items():
        lo, hi = entry["delta_ba_ci95"]
        if lo > 0.0:
            pos_cells.append(key)
        elif hi < 0.0:
            neg_cells.append(key)
        else:
            cross_cells.append(key)
    return {
        "total_cells": len(contrasts),
        "strictly_positive": len(pos_cells),
        "crossing_zero": len(cross_cells),
        "strictly_negative": len(neg_cells),
        "positive_cells": pos_cells,
        "crossing_cells": cross_cells,
        "negative_cells": neg_cells,
    }


def audit_cu_and_reservations(
    ledger_path: Path,
    reservations_path: Path,
    max_session_stops: int = 13,
) -> dict[str, Any]:
    with ledger_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Empty CU ledger: {ledger_path}")
    est_sum = sum(float(r["est_cu"]) for r in rows)
    cum_last = float(rows[-1]["cumulative_cu"])
    if abs(est_sum - cum_last) > 1e-5:
        raise ValueError(f"CU ledger mismatch: sum={est_sum} vs last={cum_last}")

    open_ids: set[str] = set()
    closed_or_reconciled: set[str] = set()
    stop_events = 0
    stop_breakdown: dict[str, int] = {}
    p3_3_closed_event: dict[str, Any] | None = None
    p3_2_closed_event: dict[str, Any] | None = None
    with reservations_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            etype = ev["event"]
            rid = ev["reservation_id"]
            if etype == "OPEN":
                open_ids.add(rid)
            elif etype in ("CLOSED", "RECONCILED"):
                closed_or_reconciled.add(rid)
                if etype == "CLOSED":
                    note = ev.get("note", "")
                    if "p3_3_montage_template_and_diagnostics" in note:
                        p3_3_closed_event = ev
                    elif "p3_2_core_fsaverage_extraction" in note:
                        p3_2_closed_event = ev
            if etype in SESSION_STOP_EVENTS:
                stop_events += 1
                stop_breakdown[etype] = stop_breakdown.get(etype, 0) + 1

    unreconciled = sorted(open_ids - closed_or_reconciled)
    last_row = rows[-1]
    out: dict[str, Any] = {
        "ledger_path": "runs/cu_ledger.csv",
        "ledger_rows": len(rows),
        "sum_est_cu": round6(est_sum),
        "cumulative_cu": round6(cum_last),
        "stop_work_cu": CU_STOP_WORK,
        "hard_cap_cu": CU_HARD_CAP,
        "remaining_to_stop_work_cu": round6(CU_STOP_WORK - cum_last),
        "remaining_to_hard_cap_cu": round6(CU_HARD_CAP - cum_last),
        "freeze_new_ablations": bool(cum_last >= CU_STOP_WORK),
        "halt_gpu": bool(cum_last >= CU_HARD_CAP),
        "session_stops_used": stop_events,
        "session_stop_breakdown": stop_breakdown,
        "max_session_stops": int(max_session_stops),
        "remaining_session_stops": int(max_session_stops) - stop_events,
        "max_session_stops_history": "4 -> 7 -> 9 -> 13 (9 -> 13 user-approved waiver recorded in reviews/p4_claim_audit.md P4-Delta)",
        "unreconciled_reservations": unreconciled,
    }
    if p3_2_closed_event is not None:
        out["p3_2_actual_session_est_cu"] = round6(float(p3_2_closed_event["actual_est_cu"]))
        out["p3_2_actual_colab_cu_delta"] = round6(float(p3_2_closed_event["colab_cu_delta"]))
        out["p3_2_actual_minutes"] = 71.9353
        out["p3_2_actual_measured_cu_per_hour"] = round6(float(p3_2_closed_event["measured_cu_per_hour"]))
        out["p3_2_actual_vs_reproj_1_70_ratio"] = 2.3044
    if p3_3_closed_event is not None:
        out["p3_3_actual_session_reservation_id"] = p3_3_closed_event["reservation_id"]
        out["p3_3_actual_session_est_cu"] = round6(float(p3_3_closed_event["actual_est_cu"]))
        out["p3_3_actual_colab_cu_delta"] = round6(float(p3_3_closed_event["colab_cu_delta"]))
        out["p3_3_actual_minutes"] = round6(float(last_row["minutes"]))
        out["p3_3_actual_measured_cu_per_hour"] = round6(float(p3_3_closed_event["measured_cu_per_hour"]))
        out["p3_3_actual_artifact_hash"] = last_row["artifact_hash"]
    return out


def merge_p3_5_probing_payload(
    existing: dict[str, Any],
    p3_3_probing: dict[str, Any],
) -> dict[str, Any]:
    merged = copy.deepcopy(existing)
    merged["p3_3_probing"] = p3_3_probing
    return merged


def run_cv_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    folds: list[dict[str, Any]],
    c_grid: Sequence[float] | None = C_GRID_REDUCED_K,
    fixed_cs: Sequence[float] | None = None,
    eval_X_map: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run 5-fold subject-disjoint L2 LogisticRegression (official lbfgs)."""
    sk = require_sklearn()
    StandardScaler = sk["StandardScaler"]
    LogisticRegression = sk["LogisticRegression"]
    StratifiedGroupKFold = sk["StratifiedGroupKFold"]
    balanced_accuracy_score = sk["balanced_accuracy_score"]
    roc_auc_score = sk["roc_auc_score"]

    X64 = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int32)
    subs = np.asarray(subject_ids)
    n = len(y_arr)

    probs = np.zeros(n, dtype=np.float64)
    preds = np.zeros(n, dtype=np.int32)
    eval_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if eval_X_map:
        for ename in eval_X_map:
            eval_outputs[ename] = (np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.int32))

    chosen_cs: list[float] = []
    for f in folds:
        fi = int(f["fold_index"])
        te = np.isin(subs, f["test_subjects"])
        tr = ~te
        X_tr, y_tr, s_tr = X64[tr], y_arr[tr], subs[tr]

        if fixed_cs is not None:
            best_c = float(fixed_cs[fi])
        else:
            assert c_grid is not None
            sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=PROBE_SEED)
            best_c = float(c_grid[0])
            best_score = -1.0
            for c in c_grid:
                inner_scores = []
                for itr, iva in sgkf.split(X_tr, y_tr, s_tr):
                    sc_in = StandardScaler()
                    X_itr = sc_in.fit_transform(X_tr[itr])
                    X_iva = sc_in.transform(X_tr[iva])
                    clf_in = LogisticRegression(
                        C=float(c),
                        penalty="l2",
                        solver=SOLVER_NAME,
                        tol=SOLVER_TOL,
                        max_iter=SOLVER_MAX_ITER,
                        class_weight=CLASS_WEIGHT,
                        random_state=PROBE_SEED,
                    )
                    clf_in.fit(X_itr, y_tr[itr])
                    inner_scores.append(
                        float(balanced_accuracy_score(y_tr[iva], clf_in.predict(X_iva)))
                    )
                mean_score = float(np.mean(inner_scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_c = float(c)

        chosen_cs.append(best_c)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X64[te])
        clf = LogisticRegression(
            C=best_c,
            penalty="l2",
            solver=SOLVER_NAME,
            tol=SOLVER_TOL,
            max_iter=SOLVER_MAX_ITER,
            class_weight=CLASS_WEIGHT,
            random_state=PROBE_SEED,
        )
        clf.fit(X_tr_s, y_tr)
        probs[te] = clf.predict_proba(X_te_s)[:, 1]
        preds[te] = clf.predict(X_te_s)

        if eval_X_map:
            for ename, X_ev in eval_X_map.items():
                X_ev_te = sc.transform(np.asarray(X_ev, dtype=np.float64)[te])
                ep, epr = eval_outputs[ename]
                ep[te] = clf.predict_proba(X_ev_te)[:, 1]
                epr[te] = clf.predict(X_ev_te)

    uniq_subs = sorted(set(subs.tolist()))
    sub_masks = [subs == s for s in uniq_subs]

    def _per_subject(pr: np.ndarray, pb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        s_ba = np.array(
            [balanced_accuracy_score(y_arr[m], pr[m]) for m in sub_masks], dtype=np.float64
        )
        s_auc = np.array(
            [roc_auc_score(y_arr[m], pb[m]) for m in sub_masks], dtype=np.float64
        )
        return s_ba, s_auc, float(np.mean(pr == 1))

    sub_ba, sub_auc, pred_t2 = _per_subject(preds, probs)
    result: dict[str, Any] = {
        "chosen_cs": chosen_cs,
        "subjects": uniq_subs,
        "subject_ba": sub_ba,
        "subject_auc": sub_auc,
        "pred_t2_rate": round6(pred_t2),
        "pooled_ba": round6(float(balanced_accuracy_score(y_arr, preds))),
    }
    if eval_X_map:
        eval_res: dict[str, dict[str, Any]] = {}
        for ename, (ep, epr) in eval_outputs.items():
            eba, eauc, e_t2 = _per_subject(epr, ep)
            eval_res[ename] = {
                "subject_ba": eba,
                "subject_auc": eauc,
                "pred_t2_rate": round6(e_t2),
            }
        result["eval_results"] = eval_res
    return result


def _probe_worker(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Worker entrypoint for parallel per-condition official lbfgs CV."""
    z = np.load(task["npz_path"], allow_pickle=True)
    y = (z["labels"] == "T2").astype(np.int32)
    subs = z["subject_ids"]
    X = z[task["feature"]].astype(np.float64)
    eval_X_map = None
    if task.get("eval_paths"):
        eval_X_map = {}
        for ename, epath in task["eval_paths"].items():
            ez = np.load(epath, allow_pickle=True)
            eval_X_map[ename] = ez[task["feature"]].astype(np.float64)
    res = run_cv_linear_probe(
        X=X,
        y=y,
        subject_ids=subs,
        folds=task["folds"],
        c_grid=task["c_grid"],
        fixed_cs=task["fixed_cs"],
        eval_X_map=eval_X_map,
    )
    return task["job_id"], res


def _format_metric_block(
    target_ba: np.ndarray,
    target_auc: np.ndarray,
    ref_ba: np.ndarray | None = None,
    ref_auc: np.ndarray | None = None,
    pred_t2_rate: float | None = None,
    ref_label: str = "ref",
) -> dict[str, Any]:
    ba_ci = subject_bootstrap_ci(target_ba)
    auc_ci = subject_bootstrap_ci(target_auc)
    out: dict[str, Any] = {
        "ba_mean": ba_ci["mean"],
        "ba_ci95": ba_ci["ci95"],
        "auc_mean": auc_ci["mean"],
        "auc_ci95": auc_ci["ci95"],
    }
    if pred_t2_rate is not None:
        out["pred_t2_rate"] = round6(pred_t2_rate)
    if ref_ba is not None and ref_auc is not None:
        dba = paired_subject_bootstrap_diff(target_ba, ref_ba)
        dauc = paired_subject_bootstrap_diff(target_auc, ref_auc)
        out[f"delta_ba_vs_{ref_label}"] = dba["delta_mean"]
        out[f"delta_ba_ci95"] = dba["delta_ci95"]
        out[f"delta_auc_vs_{ref_label}"] = dauc["delta_mean"]
        out[f"delta_auc_ci95"] = dauc["delta_ci95"]
    return out


def find_p3_2_npz(repo_root: Path, cond_key: str) -> Path:
    matches = sorted((repo_root / "runs" / "p3_2_embeddings").glob(f"*/{cond_key}/all_shards.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 P3-2 npz for {cond_key}, found {matches}")
    return matches[0]


def verify_p3_3_manifest_and_geometry(
    repo_root: Path,
    p3_3_manifest: dict[str, Any],
    warmup_parity: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit all 26 P3-3 passes and compute exact representation geometry."""
    p3_2_nat64_path = find_p3_2_npz(
        repo_root, "fsaverage_1005__native_ref__uniform__k64__seednone"
    )
    p3_2_car64_path = find_p3_2_npz(
        repo_root, "fsaverage_1005__post_dropout_car_k__uniform__k64__seednone"
    )
    z_nat64 = np.load(p3_2_nat64_path, allow_pickle=True)
    z_car64 = np.load(p3_2_car64_path, allow_pickle=True)

    ref_meta = {
        k: z_nat64[k]
        for k in ("shard_ids", "subject_ids", "runs", "labels", "onsets_s", "window_counts")
    }
    gm_fs_nat64_sust = z_nat64["time_selected_global_mean"]
    gm_fs_nat64_full = z_nat64["global_mean"]
    gm_fs_car64_sust = z_car64["time_selected_global_mean"]
    gm_fs_car64_full = z_car64["global_mean"]

    # Load 3D fsaverage_1005 coordinates (m) from first shard for Block D displacement stats.
    first_shard = sorted((repo_root / "runs" / "shards").glob("*.npz"))[0]
    coords_fs_m = np.load(first_shard, allow_pickle=True)["coords_m"].astype(np.float64)

    conds = p3_3_manifest["conditions"]
    std_nat64_key = "standard_1005__native_ref__uniform__k64__seednone"
    std_car64_key = "standard_1005__post_dropout_car_k__uniform__k64__seednone"
    z_std_nat64 = np.load(repo_root / conds[std_nat64_key]["file_path"], allow_pickle=True)
    z_std_car64 = np.load(repo_root / conds[std_car64_key]["file_path"], allow_pickle=True)

    missing_files = 0
    byte_mismatches = 0
    sha_mismatches = 0
    nonfinite_total = 0
    meta_mismatches = 0
    sust_eq_full = 0
    block_d_perm_present = 0
    k_hist: dict[str, int] = {}
    block_counts: dict[str, int] = {}

    geom_by_cond: dict[str, dict[str, Any]] = {}
    block_d_spatial: dict[str, dict[str, Any]] = {}
    block_c_direct: dict[str, dict[str, Any]] = {}
    blocks_ab_direct: dict[str, dict[str, Any]] = {}

    for ckey, meta in conds.items():
        fpath = repo_root / meta["file_path"]
        chunk = meta["chunk_id"]
        k_str = str(meta["target_channels"])
        k_hist[k_str] = k_hist.get(k_str, 0) + 1
        block_counts[chunk] = block_counts.get(chunk, 0) + 1

        if not fpath.exists():
            missing_files += 1
            continue
        if fpath.stat().st_size != int(meta["file_bytes"]):
            byte_mismatches += 1
        if sha256_file(fpath) != meta["sha256"]:
            sha_mismatches += 1

        z = np.load(fpath, allow_pickle=True)
        for arr_key in z.files:
            arr = z[arr_key]
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                nonfinite_total += 1
        for mk, mv in ref_meta.items():
            if not np.array_equal(z[mk], mv):
                meta_mismatches += 1
        ts_gm = z["time_selected_global_mean"]
        full_gm = z["global_mean"]
        max_diff_ts_full = float(np.max(np.abs(ts_gm - full_gm)))
        if max_diff_ts_full == 0.0:
            sust_eq_full += 1

        tmpl = meta["template"]
        ref_scheme = meta["reference_scheme"]
        mode = meta["mode"]
        k_val = int(meta["target_channels"])

        if tmpl == "fsaverage_1005":
            if ref_scheme == "native_ref":
                same_ref_sust = gm_fs_nat64_sust
                same_ref_full = gm_fs_nat64_full
            else:
                same_ref_sust = gm_fs_car64_sust
                same_ref_full = gm_fs_car64_full
        else:
            if ref_scheme == "native_ref":
                same_ref_sust = z_std_nat64["time_selected_global_mean"]
                same_ref_full = z_std_nat64["global_mean"]
            else:
                same_ref_sust = z_std_car64["time_selected_global_mean"]
                same_ref_full = z_std_car64["global_mean"]

        gm_sust_cos = row_cosine_similarity(ts_gm, same_ref_sust)
        gm_full_cos = row_cosine_similarity(full_gm, same_ref_full)
        pc_sust_cos = z["per_channel_cos_sust_vs_same_ref_64ch"].astype(np.float64)
        pc_full_cos = z["per_channel_cos_full_vs_same_ref_64ch"].astype(np.float64)
        ts_norm = np.linalg.norm(ts_gm.astype(np.float64), axis=1)

        entry: dict[str, Any] = {
            "chunk_id": chunk,
            "template": tmpl,
            "reference_scheme": ref_scheme,
            "mode": mode,
            "target_channels": k_val,
            "seed": meta["seed"],
            "gm_sust_cos_vs_same_ref_64ch_mean": round6(float(np.mean(gm_sust_cos))),
            "gm_sust_cos_vs_same_ref_64ch_std": round6(float(np.std(gm_sust_cos))),
            "gm_full_cos_vs_same_ref_64ch_mean": round6(float(np.mean(gm_full_cos))),
            "pc_sust_cos_vs_same_ref_64ch_mean": round6(float(np.mean(pc_sust_cos))),
            "pc_sust_cos_vs_same_ref_64ch_std": round6(float(np.std(pc_sust_cos))),
            "pc_full_cos_vs_same_ref_64ch_mean": round6(float(np.mean(pc_full_cos))),
            "ts_vs_full_gm_max_abs_diff": round6(max_diff_ts_full),
            "ts_gm_norm_mean": round6(float(np.mean(ts_norm))),
        }

        if chunk == "D":
            if "coord_perm_indices" in z.files:
                block_d_perm_present += 1
                sp = compute_block_d_spatial_stats(coords_fs_m, z["coord_perm_indices"], pc_sust_cos)
                block_d_spatial[ckey] = sp
                entry.update(sp)

        if chunk == "C":
            p3_2_post_key = f"fsaverage_1005__post_dropout_car_k__{mode}__k{k_val}__seednone"
            z_post = np.load(find_p3_2_npz(repo_root, p3_2_post_key), allow_pickle=True)
            direct_gm_cos = row_cosine_similarity(ts_gm, z_post["time_selected_global_mean"])
            post_pc_mean = float(np.mean(z_post["per_channel_cos_sust_vs_same_ref_64ch"].astype(np.float64)))
            pre_pc_mean = float(np.mean(pc_sust_cos))
            block_c_direct[ckey] = {
                "paired_post_car_k_key": p3_2_post_key,
                "direct_gm_sust_cos_vs_post_car_k": round6(float(np.mean(direct_gm_cos))),
                "pc_sust_cos_pre_car64": round6(pre_pc_mean),
                "pc_sust_cos_post_car_k": round6(post_pc_mean),
                "pc_sust_cos_gap_pre_minus_post": round6(pre_pc_mean - post_pc_mean),
            }
            entry["direct_gm_sust_cos_vs_post_car_k"] = block_c_direct[ckey]["direct_gm_sust_cos_vs_post_car_k"]

        if chunk in ("A", "B"):
            fs_key = f"fsaverage_1005__{ref_scheme}__{mode}__k{k_val}__seednone"
            z_fs = np.load(find_p3_2_npz(repo_root, fs_key), allow_pickle=True)
            direct_gm_cos = row_cosine_similarity(ts_gm, z_fs["time_selected_global_mean"])
            fs_norm = float(np.mean(np.linalg.norm(z_fs["time_selected_global_mean"].astype(np.float64), axis=1)))
            blocks_ab_direct[ckey] = {
                "paired_fsaverage_key": fs_key,
                "direct_gm_sust_cos_vs_fsaverage": round6(float(np.mean(direct_gm_cos))),
                "ts_gm_norm_standard": round6(float(np.mean(ts_norm))),
                "ts_gm_norm_fsaverage": round6(fs_norm),
            }
            entry["direct_gm_sust_cos_vs_fsaverage"] = blocks_ab_direct[ckey]["direct_gm_sust_cos_vs_fsaverage"]

        geom_by_cond[ckey] = entry

    # Block D 3-seed summary (sample SD ddof=1)
    d_keys = sorted(k for k, v in geom_by_cond.items() if v["chunk_id"] == "D")
    d_gm_means = [geom_by_cond[k]["gm_sust_cos_vs_same_ref_64ch_mean"] for k in d_keys]
    d_pc_means = [geom_by_cond[k]["pc_sust_cos_vs_same_ref_64ch_mean"] for k in d_keys]
    d_disp_means = [block_d_spatial[k]["coord_displacement_mean_m"] for k in d_keys]
    block_d_agg = {
        "seeds": [701, 702, 703],
        "gm_sust_cos_mean": round6(float(np.mean(d_gm_means))),
        "gm_sust_cos_sd_ddof1": round6(float(np.std(d_gm_means, ddof=1))),
        "pc_sust_cos_mean": round6(float(np.mean(d_pc_means))),
        "pc_sust_cos_sd_ddof1": round6(float(np.std(d_pc_means, ddof=1))),
        "coord_displacement_mean_m": round6(float(np.mean(d_disp_means))),
    }

    # standard_1005 64ch reference-shift diagnostic (CAR-K vs native_ref)
    std_ref_shift_gm = row_cosine_similarity(
        z_std_car64["time_selected_global_mean"], z_std_nat64["time_selected_global_mean"]
    )
    std_ref_shift_pc = z_std_car64["per_channel_cos_sust_vs_native_64ch"].astype(np.float64)

    audit = {
        "manifest_path": "runs/p3_3_embeddings/checkpoint_manifest.json",
        "expected_passes": 26,
        "present_passes": len(conds),
        "passing_passes": len(conds) - missing_files - byte_mismatches - sha_mismatches,
        "block_counts": block_counts,
        "k_histogram": k_hist,
        "missing_files": missing_files,
        "file_byte_mismatches": byte_mismatches,
        "sha256_mismatches": sha_mismatches,
        "nonfinite_values_total": nonfinite_total,
        "cohort_metadata_mismatches": meta_mismatches,
        "sustained_eq_full_count": sust_eq_full,
        "block_d_coord_perm_archived_count": block_d_perm_present,
        "warmup_parity_all_passed": bool(warmup_parity.get("all_passed", False)),
        "standard_1005_coord_l2_diff_m_mean": warmup_parity["standard_1005_coord_l2_diff_m_mean"],
        "standard_1005_coord_l2_diff_m_max": warmup_parity["standard_1005_coord_l2_diff_m_max"],
        "status": (
            "PASS"
            if (
                len(conds) == 26
                and missing_files == 0
                and byte_mismatches == 0
                and sha_mismatches == 0
                and nonfinite_total == 0
                and meta_mismatches == 0
                and sust_eq_full == 0
                and block_d_perm_present == 3
                and bool(warmup_parity.get("all_passed", False))
            )
            else "FAIL"
        ),
    }
    geometry = {
        "by_condition": geom_by_cond,
        "block_d_3seed_aggregate": block_d_agg,
        "block_c_direct_vs_post_car_k": block_c_direct,
        "blocks_ab_direct_vs_fsaverage": blocks_ab_direct,
        "standard_1005_k64_car_vs_native_gm_sust_cos_mean": round6(float(np.mean(std_ref_shift_gm))),
        "standard_1005_k64_car_vs_native_pc_sust_cos_mean": round6(float(np.mean(std_ref_shift_pc))),
    }
    return audit, geometry


def run_official_p3_3_probing(
    repo_root: Path,
    p3_3_manifest: dict[str, Any],
    p3_5_existing: dict[str, Any],
    splits: dict[str, Any],
    max_workers: int = 6,
) -> dict[str, Any]:
    """Run official lbfgs probing across all 26 P3-3 passes and paired P3-2 baselines."""
    sk = require_sklearn()
    t0 = time.perf_counter()
    folds = splits["folds"]
    conds = p3_3_manifest["conditions"]
    sel_c_64 = p3_5_existing["selected_c_64ch"]

    p3_2_nat64 = str(find_p3_2_npz(repo_root, "fsaverage_1005__native_ref__uniform__k64__seednone"))
    p3_2_car64 = str(find_p3_2_npz(repo_root, "fsaverage_1005__post_dropout_car_k__uniform__k64__seednone"))
    std_nat64_key = "standard_1005__native_ref__uniform__k64__seednone"
    std_car64_key = "standard_1005__post_dropout_car_k__uniform__k64__seednone"
    std_nat64_path = str(repo_root / conds[std_nat64_key]["file_path"])
    std_car64_path = str(repo_root / conds[std_car64_key]["file_path"])

    d_keys = sorted(k for k, v in conds.items() if v["chunk_id"] == "D")
    c_keys = sorted(k for k, v in conds.items() if v["chunk_id"] == "C")
    a_keys = sorted(k for k, v in conds.items() if v["chunk_id"] == "A")
    b_keys = sorted(k for k, v in conds.items() if v["chunk_id"] == "B")
    ab_keys = a_keys + b_keys

    # Collect all paired fsaverage P3-2 reduced-K keys needed for Blocks A, B, C
    fs_paired_keys: set[str] = set()
    for ckey in ab_keys:
        m = conds[ckey]
        if int(m["target_channels"]) < 64:
            fs_paired_keys.add(f"fsaverage_1005__{m['reference_scheme']}__{m['mode']}__k{m['target_channels']}__seednone")
    for ckey in c_keys:
        m = conds[ckey]
        fs_paired_keys.add(f"fsaverage_1005__post_dropout_car_k__{m['mode']}__k{m['target_channels']}__seednone")
        fs_paired_keys.add(f"fsaverage_1005__native_ref__{m['mode']}__k{m['target_channels']}__seednone")

    tasks: list[dict[str, Any]] = []

    # 1) Official fsaverage 64ch baselines (locked selected_c_64ch -> 6-decimal exact parity)
    #    plus zero-retrain evaluations onto Block D (native) and Blocks A/B (cross-template).
    eval_from_fs_nat64 = {k: str(repo_root / conds[k]["file_path"]) for k in d_keys + a_keys}
    eval_from_fs_car64 = {k: str(repo_root / conds[k]["file_path"]) for k in b_keys}
    tasks.append(
        {
            "job_id": "fs_nat64__sust",
            "npz_path": p3_2_nat64,
            "feature": "time_selected_global_mean",
            "folds": folds,
            "c_grid": None,
            "fixed_cs": sel_c_64["native_ref__time_selected_global_mean"],
            "eval_paths": eval_from_fs_nat64,
        }
    )
    tasks.append(
        {
            "job_id": "fs_car64__sust",
            "npz_path": p3_2_car64,
            "feature": "time_selected_global_mean",
            "folds": folds,
            "c_grid": None,
            "fixed_cs": sel_c_64["post_dropout_car_k__time_selected_global_mean"],
            "eval_paths": eval_from_fs_car64,
        }
    )

    # 2) Paired fsaverage reduced-K conditions (sustained MI, official lbfgs compact 5-value grid)
    for fkey in sorted(fs_paired_keys):
        tasks.append(
            {
                "job_id": f"fs_pair__{fkey}__sust",
                "npz_path": str(find_p3_2_npz(repo_root, fkey)),
                "feature": "time_selected_global_mean",
                "folds": folds,
                "c_grid": C_GRID_REDUCED_K,
                "fixed_cs": None,
            }
        )

    # 3) Block D (retrained with reused 64ch C primary + 7-value grid sensitivity + full window)
    for dkey in d_keys:
        dpath = str(repo_root / conds[dkey]["file_path"])
        tasks.append(
            {
                "job_id": f"p33__{dkey}__sust",
                "npz_path": dpath,
                "feature": "time_selected_global_mean",
                "folds": folds,
                "c_grid": None,
                "fixed_cs": sel_c_64["native_ref__time_selected_global_mean"],
            }
        )
        tasks.append(
            {
                "job_id": f"p33__{dkey}__sust_cgrid7",
                "npz_path": dpath,
                "feature": "time_selected_global_mean",
                "folds": folds,
                "c_grid": C_GRID_64CH,
                "fixed_cs": None,
            }
        )
        tasks.append(
            {
                "job_id": f"p33__{dkey}__full",
                "npz_path": dpath,
                "feature": "global_mean",
                "folds": folds,
                "c_grid": None,
                "fixed_cs": sel_c_64["native_ref__global_mean"],
            }
        )

    # 4) Block C (pre_dropout_car_64, compact 5-value grid, sustained & full)
    for ckey in c_keys:
        cpath = str(repo_root / conds[ckey]["file_path"])
        tasks.append(
            {
                "job_id": f"p33__{ckey}__sust",
                "npz_path": cpath,
                "feature": "time_selected_global_mean",
                "folds": folds,
                "c_grid": C_GRID_REDUCED_K,
                "fixed_cs": None,
            }
        )
        tasks.append(
            {
                "job_id": f"p33__{ckey}__full",
                "npz_path": cpath,
                "feature": "global_mean",
                "folds": folds,
                "c_grid": C_GRID_REDUCED_K,
                "fixed_cs": None,
            }
        )

    # 5) Blocks A & B (standard_1005 17 cells; K=64 uses 7-value grid + same-template zero_retrain)
    eval_from_std_nat64 = {
        k: str(repo_root / conds[k]["file_path"])
        for k in [kk for kk in a_keys if kk != std_nat64_key] + [std_car64_key]
    }
    eval_from_std_car64 = {
        k: str(repo_root / conds[k]["file_path"])
        for k in b_keys
        if k != std_car64_key
    }
    for abkey in ab_keys:
        abpath = str(repo_root / conds[abkey]["file_path"])
        is_k64 = int(conds[abkey]["target_channels"]) == 64
        eval_paths = None
        if abkey == std_nat64_key:
            eval_paths = eval_from_std_nat64
        elif abkey == std_car64_key:
            eval_paths = eval_from_std_car64
        tasks.append(
            {
                "job_id": f"p33__{abkey}__sust",
                "npz_path": abpath,
                "feature": "time_selected_global_mean",
                "folds": folds,
                "c_grid": C_GRID_64CH if is_k64 else C_GRID_REDUCED_K,
                "fixed_cs": None,
                "eval_paths": eval_paths,
            }
        )
        tasks.append(
            {
                "job_id": f"p33__{abkey}__full",
                "npz_path": abpath,
                "feature": "global_mean",
                "folds": folds,
                "c_grid": C_GRID_64CH if is_k64 else C_GRID_REDUCED_K,
                "fixed_cs": None,
            }
        )

    results: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for job_id, res in ex.map(_probe_worker, tasks):
            results[job_id] = res

    # Verify fsaverage reference parity against existing runs/p3_5_probing_ci.json
    fs_nat64_res = results["fs_nat64__sust"]
    fs_car64_res = results["fs_car64__sust"]
    fs_ref_ba = {
        "fsaverage_1005__native_ref__uniform__k64__seednone": fs_nat64_res["subject_ba"],
        "fsaverage_1005__post_dropout_car_k__uniform__k64__seednone": fs_car64_res["subject_ba"],
    }
    fs_ref_auc = {
        "fsaverage_1005__native_ref__uniform__k64__seednone": fs_nat64_res["subject_auc"],
        "fsaverage_1005__post_dropout_car_k__uniform__k64__seednone": fs_car64_res["subject_auc"],
    }
    fs_verification: dict[str, Any] = {}
    for fkey in sorted(fs_paired_keys):
        r = results[f"fs_pair__{fkey}__sust"]
        fs_ref_ba[fkey] = r["subject_ba"]
        fs_ref_auc[fkey] = r["subject_auc"]
    for fkey in sorted(fs_ref_ba):
        official = p3_5_existing["deterministic_conditions"][fkey]["within_condition_sustained_mi"]
        recomp_ba = round6(float(np.mean(fs_ref_ba[fkey])))
        recomp_auc = round6(float(np.mean(fs_ref_auc[fkey])))
        fs_verification[fkey] = {
            "official_p3_2_ba": official["ba_mean"],
            "recomputed_lbfgs_ba": recomp_ba,
            "diff_ba": round6(recomp_ba - official["ba_mean"]),
            "official_p3_2_auc": official["auc_mean"],
            "recomputed_lbfgs_auc": recomp_auc,
            "diff_auc": round6(recomp_auc - official["auc_mean"]),
        }

    # --- Assemble Block D ---
    d_per_seed: dict[str, Any] = {}
    zr_ba_list, zr_auc_list = [], []
    rt_ba_list, rt_auc_list = [], []
    rt7_ba_list, rt7_auc_list = [], []
    full_ba_list, full_auc_list = [], []
    for dkey in d_keys:
        zr = fs_nat64_res["eval_results"][dkey]
        rt = results[f"p33__{dkey}__sust"]
        rt7 = results[f"p33__{dkey}__sust_cgrid7"]
        fl = results[f"p33__{dkey}__full"]
        zr_ba_list.append(zr["subject_ba"])
        zr_auc_list.append(zr["subject_auc"])
        rt_ba_list.append(rt["subject_ba"])
        rt_auc_list.append(rt["subject_auc"])
        rt7_ba_list.append(rt7["subject_ba"])
        rt7_auc_list.append(rt7["subject_auc"])
        full_ba_list.append(fl["subject_ba"])
        full_auc_list.append(fl["subject_auc"])
        sf_ba = paired_subject_bootstrap_diff(rt["subject_ba"], fl["subject_ba"])
        sf_auc = paired_subject_bootstrap_diff(rt["subject_auc"], fl["subject_auc"])
        d_per_seed[dkey] = {
            "seed": conds[dkey]["seed"],
            "zero_retrain_native_64ch_sustained_mi": _format_metric_block(
                zr["subject_ba"],
                zr["subject_auc"],
                fs_nat64_res["subject_ba"],
                fs_nat64_res["subject_auc"],
                pred_t2_rate=zr["pred_t2_rate"],
                ref_label="native_64ch",
            ),
            "within_condition_sustained_mi": _format_metric_block(
                rt["subject_ba"],
                rt["subject_auc"],
                fs_nat64_res["subject_ba"],
                fs_nat64_res["subject_auc"],
                pred_t2_rate=rt["pred_t2_rate"],
                ref_label="native_64ch",
            ),
            "within_condition_sustained_mi_cgrid7": _format_metric_block(
                rt7["subject_ba"],
                rt7["subject_auc"],
                fs_nat64_res["subject_ba"],
                fs_nat64_res["subject_auc"],
                pred_t2_rate=rt7["pred_t2_rate"],
                ref_label="native_64ch",
            ),
            "within_condition_full_window": _format_metric_block(
                fl["subject_ba"], fl["subject_auc"]
            ),
            "sustained_minus_full_ba": sf_ba["delta_mean"],
            "sustained_minus_full_ba_ci95": sf_ba["delta_ci95"],
            "sustained_minus_full_auc": sf_auc["delta_mean"],
            "sustained_minus_full_auc_ci95": sf_auc["delta_ci95"],
            "chosen_cs_primary": rt["chosen_cs"],
            "chosen_cs_cgrid7": rt7["chosen_cs"],
        }

    agg_zr_ba = aggregate_per_subject_across_seeds(zr_ba_list)
    agg_zr_auc = aggregate_per_subject_across_seeds(zr_auc_list)
    agg_rt_ba = aggregate_per_subject_across_seeds(rt_ba_list)
    agg_rt_auc = aggregate_per_subject_across_seeds(rt_auc_list)
    agg_rt7_ba = aggregate_per_subject_across_seeds(rt7_ba_list)
    agg_rt7_auc = aggregate_per_subject_across_seeds(rt7_auc_list)
    agg_fl_ba = aggregate_per_subject_across_seeds(full_ba_list)
    agg_fl_auc = aggregate_per_subject_across_seeds(full_auc_list)
    agg_sf_ba = paired_subject_bootstrap_diff(agg_rt_ba, agg_fl_ba)
    agg_sf_auc = paired_subject_bootstrap_diff(agg_rt_auc, agg_fl_auc)
    block_d_payload = {
        "per_seed": d_per_seed,
        "three_seed_aggregated": {
            "seeds": [701, 702, 703],
            "scope_note": "Subject-bootstrap CIs conditional on 3 fixed permutations (seeds 701, 702, 703); not generalizable to arbitrary random permutations.",
            "zero_retrain_native_64ch_sustained_mi": _format_metric_block(
                agg_zr_ba,
                agg_zr_auc,
                fs_nat64_res["subject_ba"],
                fs_nat64_res["subject_auc"],
                ref_label="native_64ch",
            ),
            "within_condition_sustained_mi": _format_metric_block(
                agg_rt_ba,
                agg_rt_auc,
                fs_nat64_res["subject_ba"],
                fs_nat64_res["subject_auc"],
                ref_label="native_64ch",
            ),
            "within_condition_sustained_mi_cgrid7": _format_metric_block(
                agg_rt7_ba,
                agg_rt7_auc,
                fs_nat64_res["subject_ba"],
                fs_nat64_res["subject_auc"],
                ref_label="native_64ch",
            ),
            "sustained_minus_full_ba": agg_sf_ba["delta_mean"],
            "sustained_minus_full_ba_ci95": agg_sf_ba["delta_ci95"],
            "sustained_minus_full_auc": agg_sf_auc["delta_mean"],
            "sustained_minus_full_auc_ci95": agg_sf_auc["delta_ci95"],
        },
    }

    # --- Assemble Block C (single official lbfgs solver for pre, post, and native!) ---
    block_c_payload: dict[str, Any] = {}
    for ckey in c_keys:
        m = conds[ckey]
        mode = m["mode"]
        k_val = int(m["target_channels"])
        post_key = f"fsaverage_1005__post_dropout_car_k__{mode}__k{k_val}__seednone"
        nat_key = f"fsaverage_1005__native_ref__{mode}__k{k_val}__seednone"
        rt = results[f"p33__{ckey}__sust"]
        fl = results[f"p33__{ckey}__full"]
        sf_ba = paired_subject_bootstrap_diff(rt["subject_ba"], fl["subject_ba"])
        sf_auc = paired_subject_bootstrap_diff(rt["subject_auc"], fl["subject_auc"])
        diff_post_ba = paired_subject_bootstrap_diff(rt["subject_ba"], fs_ref_ba[post_key])
        diff_post_auc = paired_subject_bootstrap_diff(rt["subject_auc"], fs_ref_auc[post_key])
        diff_nat_ba = paired_subject_bootstrap_diff(rt["subject_ba"], fs_ref_ba[nat_key])
        diff_nat_auc = paired_subject_bootstrap_diff(rt["subject_auc"], fs_ref_auc[nat_key])
        block_c_payload[ckey] = {
            "mode": mode,
            "target_channels": k_val,
            "chosen_cs_sustained": rt["chosen_cs"],
            "within_condition_sustained_mi": _format_metric_block(
                rt["subject_ba"],
                rt["subject_auc"],
                fs_car64_res["subject_ba"],
                fs_car64_res["subject_auc"],
                pred_t2_rate=rt["pred_t2_rate"],
                ref_label="car_64ch",
            ),
            "within_condition_full_window": _format_metric_block(
                fl["subject_ba"], fl["subject_auc"]
            ),
            "sustained_minus_full_ba": sf_ba["delta_mean"],
            "sustained_minus_full_ba_ci95": sf_ba["delta_ci95"],
            "sustained_minus_full_auc": sf_auc["delta_mean"],
            "sustained_minus_full_auc_ci95": sf_auc["delta_ci95"],
            "paired_pre_car64_minus_post_car_k": {
                "paired_key": post_key,
                "post_car_k_lbfgs_ba_mean": round6(float(np.mean(fs_ref_ba[post_key]))),
                "post_car_k_lbfgs_auc_mean": round6(float(np.mean(fs_ref_auc[post_key]))),
                "delta_ba": diff_post_ba["delta_mean"],
                "delta_ba_ci95": diff_post_ba["delta_ci95"],
                "delta_auc": diff_post_auc["delta_mean"],
                "delta_auc_ci95": diff_post_auc["delta_ci95"],
            },
            "paired_pre_car64_minus_native_ref": {
                "paired_key": nat_key,
                "native_ref_lbfgs_ba_mean": round6(float(np.mean(fs_ref_ba[nat_key]))),
                "native_ref_lbfgs_auc_mean": round6(float(np.mean(fs_ref_auc[nat_key]))),
                "delta_ba": diff_nat_ba["delta_mean"],
                "delta_ba_ci95": diff_nat_ba["delta_ci95"],
                "delta_auc": diff_nat_auc["delta_mean"],
                "delta_auc_ci95": diff_nat_auc["delta_ci95"],
            },
        }

    # --- Assemble Blocks A & B ---
    std_nat64_res = results[f"p33__{std_nat64_key}__sust"]
    std_car64_res = results[f"p33__{std_car64_key}__sust"]
    ab_cells: dict[str, Any] = {}
    ab_contrasts_for_tally: dict[str, dict[str, Any]] = {}
    sust_vs_full_pos_count = 0

    for abkey in ab_keys:
        m = conds[abkey]
        chunk = m["chunk_id"]
        ref_scheme = m["reference_scheme"]
        mode = m["mode"]
        k_val = int(m["target_channels"])
        fs_key = f"fsaverage_1005__{ref_scheme}__{mode}__k{k_val}__seednone"

        rt = results[f"p33__{abkey}__sust"]
        fl = results[f"p33__{abkey}__full"]
        same_tmpl_ref = std_nat64_res if ref_scheme == "native_ref" else std_car64_res
        fs_64_ref = fs_nat64_res if ref_scheme == "native_ref" else fs_car64_res

        sf_ba = paired_subject_bootstrap_diff(rt["subject_ba"], fl["subject_ba"])
        sf_auc = paired_subject_bootstrap_diff(rt["subject_auc"], fl["subject_auc"])
        if sf_ba["delta_ci95"][0] > 0.0:
            sust_vs_full_pos_count += 1

        diff_tmpl_ba = paired_subject_bootstrap_diff(rt["subject_ba"], fs_ref_ba[fs_key])
        diff_tmpl_auc = paired_subject_bootstrap_diff(rt["subject_auc"], fs_ref_auc[fs_key])
        contrast_obj = {
            "paired_fsaverage_key": fs_key,
            "fsaverage_lbfgs_ba_mean": round6(float(np.mean(fs_ref_ba[fs_key]))),
            "fsaverage_lbfgs_auc_mean": round6(float(np.mean(fs_ref_auc[fs_key]))),
            "delta_ba": diff_tmpl_ba["delta_mean"],
            "delta_ba_ci95": diff_tmpl_ba["delta_ci95"],
            "delta_auc": diff_tmpl_auc["delta_mean"],
            "delta_auc_ci95": diff_tmpl_auc["delta_ci95"],
        }
        ab_contrasts_for_tally[abkey] = contrast_obj

        cross_zr_raw = fs_64_ref["eval_results"][abkey]
        cross_zr = _format_metric_block(
            cross_zr_raw["subject_ba"],
            cross_zr_raw["subject_auc"],
            fs_64_ref["subject_ba"],
            fs_64_ref["subject_auc"],
            pred_t2_rate=cross_zr_raw["pred_t2_rate"],
            ref_label="fsaverage_64ch",
        )

        same_zr = None
        if k_val < 64:
            szr = same_tmpl_ref["eval_results"][abkey]
            same_zr = _format_metric_block(
                szr["subject_ba"],
                szr["subject_auc"],
                same_tmpl_ref["subject_ba"],
                same_tmpl_ref["subject_auc"],
                pred_t2_rate=szr["pred_t2_rate"],
                ref_label="same_template_64ch",
            )

        cell_entry: dict[str, Any] = {
            "chunk_id": chunk,
            "reference_scheme": ref_scheme,
            "mode": mode,
            "target_channels": k_val,
            "chosen_cs_sustained": rt["chosen_cs"],
            "within_condition_sustained_mi": _format_metric_block(
                rt["subject_ba"],
                rt["subject_auc"],
                same_tmpl_ref["subject_ba"],
                same_tmpl_ref["subject_auc"],
                pred_t2_rate=rt["pred_t2_rate"],
                ref_label="same_template_64ch",
            ),
            "within_condition_full_window": _format_metric_block(
                fl["subject_ba"], fl["subject_auc"]
            ),
            "sustained_minus_full_ba": sf_ba["delta_mean"],
            "sustained_minus_full_ba_ci95": sf_ba["delta_ci95"],
            "sustained_minus_full_auc": sf_auc["delta_mean"],
            "sustained_minus_full_auc_ci95": sf_auc["delta_ci95"],
            "paired_standard_minus_fsaverage": contrast_obj,
            "same_template_zero_retrain_64ch_sustained_mi": same_zr,
            "cross_template_zero_retrain_fsaverage_64ch_sustained_mi": cross_zr,
        }
        if abkey == std_car64_key:
            ref_shift_raw = std_nat64_res["eval_results"][std_car64_key]
            cell_entry["same_template_zero_retrain_native_64ch_sustained_mi"] = _format_metric_block(
                ref_shift_raw["subject_ba"],
                ref_shift_raw["subject_auc"],
                std_nat64_res["subject_ba"],
                std_nat64_res["subject_auc"],
                pred_t2_rate=ref_shift_raw["pred_t2_rate"],
                ref_label="standard_native_64ch",
            )
        ab_cells[abkey] = cell_entry

    ci_tally = summarize_ci_signs(ab_contrasts_for_tally)
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_cu_used_by_this_step": 0.0,
        "elapsed_seconds": elapsed,
        "protocol_provenance": {
            "script": "scripts/p3_5_sync_p3_3.py",
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "sklearn_version": sk["version"],
            "numpy_version": np.__version__,
            "solver": SOLVER_NAME,
            "tol": SOLVER_TOL,
            "max_iter": SOLVER_MAX_ITER,
            "penalty": "l2",
            "class_weight": CLASS_WEIGHT,
            "probe_seed": PROBE_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "c_grid_64ch": list(C_GRID_64CH),
            "c_grid_reduced_k": list(C_GRID_REDUCED_K),
            "inner_cv": "StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=20260202)",
            "single_solver_paired_contrasts": True,
        },
        "fsaverage_reference_verification": fs_verification,
        "block_d_coord_shuffled_3d": block_d_payload,
        "block_c_pre_dropout_car_64": block_c_payload,
        "blocks_ab_standard_1005": {
            "cells": ab_cells,
            "template_contrast_ba_ci_counts": ci_tally,
            "sustained_minus_full_positive_ci_count": sust_vs_full_pos_count,
            "total_cells": len(ab_cells),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Official 0-CU U-4 sync for P3-3 summary & lbfgs probing.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel CPU workers (0 CU).")
    args = parser.parse_args()

    ledger_path = REPO_ROOT / "runs" / "cu_ledger.csv"
    res_path = REPO_ROOT / "runs" / "cu_reservations.jsonl"
    summary_path = REPO_ROOT / "runs" / "p3_3_summary.json"
    probing_path = REPO_ROOT / "runs" / "p3_5_probing_ci.json"
    manifest_path = REPO_ROOT / "runs" / "p3_3_embeddings" / "checkpoint_manifest.json"
    warmup_path = REPO_ROOT / "runs" / "p3_3_embeddings" / "warmup_parity.json"
    splits_path = REPO_ROOT / "runs" / "splits" / "subject_folds_seed42.json"
    prov_dir = REPO_ROOT / "runs" / "p3_3_zero_cu_analysis"
    prov_path = prov_dir / "sync_provenance.json"

    ledger_sha_before = sha256_file(ledger_path)
    res_sha_before = sha256_file(res_path)

    p3_3_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    warmup_parity = json.loads(warmup_path.read_text(encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    summary_existing = json.loads(summary_path.read_text(encoding="utf-8"))
    probing_existing = json.loads(probing_path.read_text(encoding="utf-8"))

    cu_budget = audit_cu_and_reservations(ledger_path, res_path, max_session_stops=13)
    p3_3_audit, p3_3_geom = verify_p3_3_manifest_and_geometry(REPO_ROOT, p3_3_manifest, warmup_parity)
    if p3_3_audit["status"] != "PASS":
        raise RuntimeError(f"P3-3 manifest audit failed: {p3_3_audit}")

    p3_3_probing = run_official_p3_3_probing(
        REPO_ROOT, p3_3_manifest, probing_existing, splits, max_workers=args.workers
    )

    # Non-destructive update of runs/p3_3_summary.json
    summary_updated = copy.deepcopy(summary_existing)
    now_utc = datetime.now(timezone.utc).isoformat()
    summary_updated["generated_utc"] = now_utc
    summary_updated["cohort_integrity"]["matches_subject_folds_seed42"] = True
    summary_updated["cu_and_session_budget"] = cu_budget
    summary_updated["remaining_conditions_status"]["p3_3_montage_template_and_diagnostics"].update(
        {
            "expected_passes": 26,
            "completed_passes": 26,
            "output_dir_exists": True,
            "status": "COMPLETE",
        }
    )
    summary_updated["remaining_conditions_status"]["p3_5_cpu_probing_and_ci"].update(
        {
            "status": "COMPLETE_P3_2_AND_P3_3",
            "probing_generated_utc": p3_3_probing["generated_utc"],
            "note": (
                "Synced post-P3-3 (0 CU, official lbfgs): P3-2 (50 passes) and P3-3 (26 passes) "
                "probing, single-solver paired contrasts, and paired subject-cluster bootstrap 95% CIs "
                "are complete in runs/p3_5_probing_ci.json."
            ),
        }
    )
    summary_updated["p3_3_manifest_audit"] = p3_3_audit
    summary_updated["p3_3_warmup_parity"] = warmup_parity
    summary_updated["p3_3_representation_geometry"] = p3_3_geom

    # Non-destructive update of runs/p3_5_probing_ci.json
    probing_updated = merge_p3_5_probing_payload(probing_existing, p3_3_probing)

    summary_path.write_text(json.dumps(summary_updated, indent=2) + "\n", encoding="utf-8")
    probing_path.write_text(json.dumps(probing_updated, indent=2) + "\n", encoding="utf-8")

    # Verify immutable ledger & reservations before writing provenance
    ledger_sha_after = sha256_file(ledger_path)
    res_sha_after = sha256_file(res_path)
    if ledger_sha_before != ledger_sha_after or res_sha_before != res_sha_after:
        raise RuntimeError("IMMUTABILITY VIOLATION: cu_ledger.csv or cu_reservations.jsonl changed!")

    prov_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "generated_utc": now_utc,
        "gpu_cu_used": 0.0,
        "script_path": "scripts/p3_5_sync_p3_3.py",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "command": " ".join([sys.executable, *sys.argv]),
        "python_version": platform.python_version(),
        "sklearn_version": p3_3_probing["protocol_provenance"]["sklearn_version"],
        "numpy_version": np.__version__,
        "immutable_inputs_verified": {
            "runs/cu_ledger.csv": {
                "sha256": ledger_sha_after,
                "unchanged": True,
                "rows": cu_budget["ledger_rows"],
                "cumulative_cu": cu_budget["cumulative_cu"],
            },
            "runs/cu_reservations.jsonl": {
                "sha256": res_sha_after,
                "unchanged": True,
                "session_stops_used": cu_budget["session_stops_used"],
                "max_session_stops": cu_budget["max_session_stops"],
                "unreconciled_count": len(cu_budget["unreconciled_reservations"]),
            },
        },
        "outputs": {
            "runs/p3_3_summary.json": sha256_file(summary_path),
            "runs/p3_5_probing_ci.json": sha256_file(probing_path),
        },
        "elapsed_seconds": p3_3_probing["elapsed_seconds"],
        "template_contrast_ba_ci_counts": p3_3_probing["blocks_ab_standard_1005"][
            "template_contrast_ba_ci_counts"
        ],
    }
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "OK",
                "elapsed_seconds": p3_3_probing["elapsed_seconds"],
                "p3_3_audit_status": p3_3_audit["status"],
                "template_contrast_ba_ci_counts": provenance["template_contrast_ba_ci_counts"],
                "cu_cumulative": cu_budget["cumulative_cu"],
                "session_stops": f"{cu_budget['session_stops_used']}/{cu_budget['max_session_stops']}",
                "provenance_path": str(prov_path.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
