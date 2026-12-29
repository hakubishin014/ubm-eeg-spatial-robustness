"""Deterministic 0-CU generator for P2 Round 2 frozen manifests:
1. configs/channel_sets_manifest.json (M-3 / M-4)
2. runs/splits/subject_folds_seed42.json (M-5 / M-6)

Runs using either .venv Python or stdlib Python (no GPU, 0 CU).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CANONICAL_64_CHANNELS_1010: Tuple[str, ...] = (
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FT8", "T7", "T8", "T9", "T10",
    "TP7", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2", "Iz",
)

PERIPHERAL_EOG_EMG_CHANNELS: Tuple[str, ...] = (
    "Fp1", "Fpz", "Fp2",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "T9", "T10",
    "Iz",
)
MOTOR_ANCHORS: Tuple[str, ...] = ("C3", "C4", "Cz")
OCCIPITAL_ANCHORS: Tuple[str, ...] = ("O1", "O2", "Oz")
CHANNEL_COUNTS: Tuple[int, ...] = (64, 32, 16, 8)
RANDOM_DROPOUT_SEEDS: Tuple[int, ...] = (101, 202, 303, 404, 505)
EXCLUDED_SUBJECTS = frozenset({"sub-088", "sub-092", "sub-100"})
PRIMARY_RUNS: Tuple[int, ...] = (4, 8, 12)
OUTER_SPLIT_SEED = 42
N_SPLITS = 5


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _find_fsaverage_tsv() -> Path:
    try:
        import mne  # type: ignore

        p = Path(mne.__file__).parent / "channels" / "data" / "montages" / "fsaverage_1005.tsv"
        if p.is_file():
            return p
    except Exception:
        pass
    matches = sorted((PROJECT_ROOT / ".venv" / "lib").glob("python*/site-packages/mne/channels/data/montages/fsaverage_1005.tsv"))
    if matches:
        return matches[0]
    raise FileNotFoundError("Could not locate MNE fsaverage_1005.tsv")


def _load_fsaverage_coords_64() -> List[Tuple[float, float, float]]:
    tsv_path = _find_fsaverage_tsv()
    lookup_canon = {ch.lower(): ch for ch in CANONICAL_64_CHANNELS_1010}
    coord_map: Dict[str, Tuple[float, float, float]] = {}
    with tsv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        label_col = "label" if reader.fieldnames and "label" in reader.fieldnames else "name"
        for row in reader:
            raw_lbl = str(row.get(label_col, "")).strip().rstrip(".").strip().lower()
            if raw_lbl in lookup_canon:
                coord_map[lookup_canon[raw_lbl]] = (
                    float(row["x"]),
                    float(row["y"]),
                    float(row["z"]),
                )
    missing = [ch for ch in CANONICAL_64_CHANNELS_1010 if ch not in coord_map]
    if missing:
        raise ValueError(f"Missing canonical channels in fsaverage_1005.tsv: {missing}")
    return [coord_map[ch] for ch in CANONICAL_64_CHANNELS_1010]


def _dist3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _select_indices_pure(
    coords: Sequence[Tuple[float, float, float]],
    target_channels: int,
    mode: str,
    seed: int = 42,
) -> List[int]:
    n_total = len(coords)
    valid = list(range(n_total))
    if target_channels == n_total:
        return valid

    if mode == "random":
        perm = list(valid)
        random.Random(seed).shuffle(perm)
        return sorted(perm[:target_channels])

    if mode == "uniform":
        start_idx = CANONICAL_64_CHANNELS_1010.index("Cz")
        selected = [start_idx]
        min_dists = {i: _dist3(coords[i], coords[start_idx]) for i in valid}
        while len(selected) < target_channels:
            best_idx = max(
                (i for i in valid if i not in selected),
                key=lambda i: (round(min_dists[i], 8), -i),
            )
            selected.append(best_idx)
            for i in valid:
                d = _dist3(coords[i], coords[best_idx])
                if d < min_dists[i]:
                    min_dists[i] = d
        return sorted(selected)

    anchor_coords = [coords[CANONICAL_64_CHANNELS_1010.index(a)] for a in MOTOR_ANCHORS]

    def dist_to_motor(i: int) -> float:
        return min(_dist3(coords[i], a) for a in anchor_coords)

    valid_set = set(valid)
    visited: set[int] = set()
    groups: List[Tuple[float, List[int]]] = []
    ordered = sorted(
        valid,
        key=lambda i: (round(abs(coords[i][0]), 5), round(coords[i][1], 5), round(coords[i][2], 5)),
    )
    for i in ordered:
        if i in visited:
            continue
        x, y, z = coords[i]
        if abs(x) < 0.008:
            visited.add(i)
            groups.append((dist_to_motor(i), [i]))
            continue
        mirror = (-x, y, z)
        best_j = -1
        best_d = 0.025
        for j in valid_set:
            if j == i or j in visited:
                continue
            d = _dist3(coords[j], mirror)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            visited.add(i)
            visited.add(best_j)
            groups.append((0.5 * (dist_to_motor(i) + dist_to_motor(best_j)), sorted([i, best_j])))
        else:
            visited.add(i)
            groups.append((dist_to_motor(i), [i]))

    groups.sort(
        key=lambda item: (
            round(item[0], 6),
            round(sum(abs(coords[k][0]) for k in item[1]) / len(item[1]), 6),
            round(sum(coords[k][1] for k in item[1]) / len(item[1]), 6),
            round(sum(coords[k][2] for k in item[1]) / len(item[1]), 6),
        )
    )
    ordered_groups = groups if mode == "motor_cortex_keep" else list(reversed(groups))

    selected = []
    for _, members in ordered_groups:
        if len(selected) == target_channels:
            break
        need = target_channels - len(selected)
        if len(members) <= need:
            selected.extend(members)
        elif len(members) == 2 and need == 1:
            continue
    if len(selected) < target_channels:
        for _, members in ordered_groups:
            for idx in members:
                if idx not in selected:
                    selected.append(idx)
                if len(selected) == target_channels:
                    break
            if len(selected) == target_channels:
                break
    return sorted(selected)


def generate_channel_sets_manifest(out_path: Path) -> Dict[str, Any]:
    coords = _load_fsaverage_coords_64()
    rounded_coords = [[round(v, 6) for v in row] for row in coords]
    coords_sha256 = hashlib.sha256(
        json.dumps(rounded_coords, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    periph_set = set(PERIPHERAL_EOG_EMG_CHANNELS)
    entries: List[Dict[str, Any]] = []
    lookup_by_key: Dict[Tuple[str, int, Any], List[str]] = {}

    for mode in ("uniform", "motor_cortex_keep", "motor_cortex_drop"):
        for k in CHANNEL_COUNTS:
            kept_idx = _select_indices_pure(coords, k, mode)
            kept_set = set(kept_idx)
            dropped_idx = [i for i in range(64) if i not in kept_set]
            kept_names = [CANONICAL_64_CHANNELS_1010[i] for i in kept_idx]
            periph_kept = [ch for ch in kept_names if ch in periph_set]
            lookup_by_key[(mode, k, None)] = kept_names
            entries.append(
                {
                    "mode": mode,
                    "target_channels": k,
                    "seed": None,
                    "kept_indices": kept_idx,
                    "kept_names": kept_names,
                    "dropped_indices": dropped_idx,
                    "peripheral_eog_emg_kept": periph_kept,
                    "peripheral_eog_emg_count": len(periph_kept),
                    "peripheral_eog_emg_fraction": round(len(periph_kept) / k, 6),
                    "motor_anchors_surviving": [a for a in MOTOR_ANCHORS if a in kept_names],
                    "occipital_anchors_surviving": [a for a in OCCIPITAL_ANCHORS if a in kept_names],
                }
            )

    for seed in RANDOM_DROPOUT_SEEDS:
        for k in CHANNEL_COUNTS:
            kept_idx = _select_indices_pure(coords, k, "random", seed=seed)
            kept_set = set(kept_idx)
            dropped_idx = [i for i in range(64) if i not in kept_set]
            kept_names = [CANONICAL_64_CHANNELS_1010[i] for i in kept_idx]
            periph_kept = [ch for ch in kept_names if ch in periph_set]
            lookup_by_key[("random", k, seed)] = kept_names
            entries.append(
                {
                    "mode": "random",
                    "target_channels": k,
                    "seed": seed,
                    "kept_indices": kept_idx,
                    "kept_names": kept_names,
                    "dropped_indices": dropped_idx,
                    "peripheral_eog_emg_kept": periph_kept,
                    "peripheral_eog_emg_count": len(periph_kept),
                    "peripheral_eog_emg_fraction": round(len(periph_kept) / k, 6),
                    "motor_anchors_surviving": [a for a in MOTOR_ANCHORS if a in kept_names],
                    "occipital_anchors_surviving": [a for a in OCCIPITAL_ANCHORS if a in kept_names],
                }
            )

    # Verify strict nesting for random across all seeds
    for seed in RANDOM_DROPOUT_SEEDS:
        s8 = set(lookup_by_key[("random", 8, seed)])
        s16 = set(lookup_by_key[("random", 16, seed)])
        s32 = set(lookup_by_key[("random", 32, seed)])
        s64 = set(lookup_by_key[("random", 64, seed)])
        assert s8 < s16 < s32 < s64, f"Random nesting violated for seed={seed}"

    def _mode_k_inter(mode: str) -> List[str]:
        inter = set(lookup_by_key[(mode, 64, None)])
        for k in (32, 16, 8):
            inter &= set(lookup_by_key[(mode, k, None)])
        return [ch for ch in CANONICAL_64_CHANNELS_1010 if ch in inter]

    uniform_inter = _mode_k_inter("uniform")
    keep_inter = _mode_k_inter("motor_cortex_keep")
    drop_inter = _mode_k_inter("motor_cortex_drop")

    drop_periph_by_k: Dict[str, Dict[str, Any]] = {}
    for k in CHANNEL_COUNTS:
        names = lookup_by_key[("motor_cortex_drop", k, None)]
        pk = [ch for ch in names if ch in periph_set]
        drop_periph_by_k[str(k)] = {
            "count": len(pk),
            "fraction": round(len(pk) / k, 6),
            "channels": pk,
        }

    body: Dict[str, Any] = {
        "schema_version": "1.1.0",
        "template": "fsaverage_1005",
        "coord_system": "MNI305_fsaverage_RAS",
        "coord_unit": "m",
        "held_identical_across_coordinate_templates": ["fsaverage_1005", "standard_1005"],
        "channel_order": list(CANONICAL_64_CHANNELS_1010),
        "coords_sha256": coords_sha256,
        "random_sampling_strategy": "nested_per_seed_permutation_prefix",
        "random_dropout_seeds": list(RANDOM_DROPOUT_SEEDS),
        "peripheral_eog_emg_channels": list(PERIPHERAL_EOG_EMG_CHANNELS),
        "entries": entries,
        "anchor_survival_summary": {
            "uniform": {
                "within_mode_common_anchors": [a for a in MOTOR_ANCHORS if a in uniform_inter],
                "within_mode_k8_intersection": uniform_inter,
                "motor_anchors_by_k": {
                    str(k): [a for a in MOTOR_ANCHORS if a in lookup_by_key[("uniform", k, None)]]
                    for k in CHANNEL_COUNTS
                },
            },
            "motor_cortex_keep": {
                "within_mode_common_anchors": [a for a in MOTOR_ANCHORS if a in keep_inter],
                "within_mode_k8_intersection": keep_inter,
                "motor_anchors_by_k": {
                    str(k): [a for a in MOTOR_ANCHORS if a in lookup_by_key[("motor_cortex_keep", k, None)]]
                    for k in CHANNEL_COUNTS
                },
            },
            "motor_cortex_drop": {
                "within_mode_common_anchors": [a for a in OCCIPITAL_ANCHORS if a in drop_inter],
                "within_mode_k8_intersection": drop_inter,
                "occipital_anchors_by_k": {
                    str(k): [a for a in OCCIPITAL_ANCHORS if a in lookup_by_key[("motor_cortex_drop", k, None)]]
                    for k in CHANNEL_COUNTS
                },
                "peripheral_eog_emg_summary_by_k": drop_periph_by_k,
            },
            "random": {
                "within_mode_common_anchors": "per_seed_nested_k8_prefix",
                "nested_across_k": True,
                "per_seed_k8_intersection": {
                    str(s): lookup_by_key[("random", 8, s)] for s in RANDOM_DROPOUT_SEEDS
                },
                "per_seed_motor_anchor_intersection_across_k": {
                    str(s): [a for a in MOTOR_ANCHORS if a in lookup_by_key[("random", 8, s)]]
                    for s in RANDOM_DROPOUT_SEEDS
                },
            },
            "cross_mode_k8_intersection_keep_vs_drop": sorted(
                set(lookup_by_key[("motor_cortex_keep", 8, None)])
                & set(lookup_by_key[("motor_cortex_drop", 8, None)])
            ),
        },
    }
    manifest = dict(body)
    manifest["manifest_sha256"] = _canonical_sha256(body)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def _count_subject_run_windows(dataset_dir: Path, subject: str, run: int) -> Dict[str, int]:
    evp = dataset_dir / subject / "eeg" / f"{subject}_task-motion_run-{run}_events.tsv"
    ejp = dataset_dir / subject / "eeg" / f"{subject}_task-motion_run-{run}_eeg.json"
    dur = float(json.loads(ejp.read_text(encoding="utf-8"))["RecordingDuration"])
    with evp.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    evs: List[Tuple[float, float, str]] = []
    for i, row in enumerate(rows):
        on = float(row["onset"])
        d_s = str(row.get("duration", "n/a")).strip().lower()
        if d_s in ("", "n/a", "nan"):
            d = (float(rows[i + 1]["onset"]) - on) if i + 1 < len(rows) else max(0.0, dur - on)
        else:
            d = float(d_s)
        lbl = str(row.get("value", row.get("trial_type", ""))).strip().upper()
        canon = "T1" if lbl.endswith("T1") else ("T2" if lbl.endswith("T2") else ("T0" if lbl.endswith("T0") else lbl))
        evs.append((on, d, canon))

    t1 = 0
    t2 = 0
    for i, (on, d, canon) in enumerate(evs):
        if canon not in ("T1", "T2"):
            continue
        if on + 8.0 > dur + 1e-6:
            continue
        foreign = [
            e
            for j, e in enumerate(evs)
            if j != i and e[2] in ("T1", "T2") and e[0] < on + 8.0 and (e[0] + e[1]) > on
        ]
        if foreign:
            continue
        if canon == "T1":
            t1 += 1
        else:
            t2 += 1
    return {"t1": t1, "t2": t2, "total": t1 + t2}


def generate_subject_folds(dataset_dir: Path, out_path: Path) -> Dict[str, Any]:
    all_subs = sorted(p.name for p in dataset_dir.iterdir() if p.is_dir() and p.name.startswith("sub-"))
    primary_subs = [s for s in all_subs if s not in EXCLUDED_SUBJECTS]
    if len(primary_subs) != 106:
        raise ValueError(f"Expected 106 primary subjects, got {len(primary_subs)}")

    # Deterministic 5-fold subject-disjoint assignment using seed=42
    shuffled = list(primary_subs)
    random.Random(OUTER_SPLIT_SEED).shuffle(shuffled)

    fold_buckets: List[List[str]] = [[] for _ in range(N_SPLITS)]
    for idx, sub in enumerate(shuffled):
        fold_buckets[idx % N_SPLITS].append(sub)
    for bucket in fold_buckets:
        bucket.sort()

    sub_to_fold = {sub: f_idx for f_idx, bucket in enumerate(fold_buckets) for sub in bucket}

    per_subject_counts: Dict[str, Any] = {}
    for sub in primary_subs:
        runs_info = {str(r): _count_subject_run_windows(dataset_dir, sub, r) for r in PRIMARY_RUNS}
        t1 = sum(v["t1"] for v in runs_info.values())
        t2 = sum(v["t2"] for v in runs_info.values())
        per_subject_counts[sub] = {
            "fold": sub_to_fold[sub],
            "t1": t1,
            "t2": t2,
            "total": t1 + t2,
            "runs": runs_info,
        }

    folds: List[Dict[str, Any]] = []
    for f_idx, test_subs in enumerate(fold_buckets):
        test_set = set(test_subs)
        train_subs = [s for s in primary_subs if s not in test_set]
        assert test_set.isdisjoint(train_subs)
        n_t1 = sum(per_subject_counts[s]["t1"] for s in test_subs)
        n_t2 = sum(per_subject_counts[s]["t2"] for s in test_subs)
        folds.append(
            {
                "fold_index": f_idx,
                "n_test_subjects": len(test_subs),
                "n_train_subjects": len(train_subs),
                "n_test_windows": n_t1 + n_t2,
                "n_test_t1": n_t1,
                "n_test_t2": n_t2,
                "test_subjects": test_subs,
                "train_subjects": train_subs,
            }
        )

    total_t1 = sum(v["t1"] for v in per_subject_counts.values())
    total_t2 = sum(v["t2"] for v in per_subject_counts.values())
    total_windows = total_t1 + total_t2

    sub089_w = per_subject_counts["sub-089"]["total"]
    sub104_r8_w = per_subject_counts["sub-104"]["runs"]["8"]["total"]

    body: Dict[str, Any] = {
        "schema_version": "1.1.0",
        "dataset_id": "ds004362",
        "primary_runs": list(PRIMARY_RUNS),
        "excluded_subjects": sorted(EXCLUDED_SUBJECTS),
        "n_subjects": len(primary_subs),
        "n_recordings": len(primary_subs) * len(PRIMARY_RUNS),
        "n_splits": N_SPLITS,
        "outer_split_seed": OUTER_SPLIT_SEED,
        "reuse_for_sensitivity_cohorts": True,
        "total_clean_windows": total_windows,
        "total_t1_windows": total_t1,
        "total_t2_windows": total_t2,
        "per_subject_window_balance_summary": {
            "subjects_with_21_t1_21_t2": sum(
                1 for v in per_subject_counts.values() if (v["t1"], v["t2"]) == (21, 21)
            ),
            "subjects_with_20_t1_20_t2": sum(
                1 for v in per_subject_counts.values() if (v["t1"], v["t2"]) == (20, 20)
            ),
            "non_42_subjects": {
                s: {"t1": v["t1"], "t2": v["t2"], "total": v["total"]}
                for s, v in per_subject_counts.items()
                if v["total"] != 42
            },
        },
        "sensitivity_cohort_totals": {
            "primary_n106_w4450": {
                "n_subjects": 106,
                "n_recordings": 318,
                "n_windows": total_windows,
            },
            "loo_sub089_n105_w4408": {
                "n_subjects": 105,
                "n_recordings": 315,
                "n_windows": total_windows - sub089_w,
            },
            "loo_sub104run8_n106_w4438": {
                "n_subjects": 106,
                "n_recordings": 317,
                "n_windows": total_windows - sub104_r8_w,
            },
            "loo_both_n105_w4396": {
                "n_subjects": 105,
                "n_recordings": 314,
                "n_windows": total_windows - sub089_w - sub104_r8_w,
            },
        },
        "folds": folds,
        "per_subject_counts": per_subject_counts,
    }
    split_obj = dict(body)
    split_obj["split_sha256"] = _canonical_sha256(body)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return split_obj


def main() -> int:
    ch_manifest = generate_channel_sets_manifest(PROJECT_ROOT / "configs" / "channel_sets_manifest.json")
    split_obj = generate_subject_folds(
        PROJECT_ROOT / "data" / "raw" / "ds004362",
        PROJECT_ROOT / "runs" / "splits" / "subject_folds_seed42.json",
    )
    print(
        json.dumps(
            {
                "channel_manifest_sha256": ch_manifest["manifest_sha256"],
                "channel_manifest_entries": len(ch_manifest["entries"]),
                "subject_folds_sha256": split_obj["split_sha256"],
                "total_clean_windows": split_obj["total_clean_windows"],
                "sensitivity_cohort_totals": split_obj["sensitivity_cohort_totals"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
