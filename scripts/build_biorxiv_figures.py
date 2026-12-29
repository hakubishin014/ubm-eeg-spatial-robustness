#!/usr/bin/env python3
"""Zero-CU publication figure generator for Figure 1 and Figure 2 from official JSON artifacts.

Reads:
  - runs/p3_3_summary.json   -> Figure 1 (Panels A, B, C, D: Representation Geometry)
  - runs/p3_5_probing_ci.json -> Figure 2 (Panels A, B, C: Linear Probing & Pooling Gains)

Outputs (under paper/figures/):
  - figure1.svg, figure1.png (384 DPI full-width bioRxiv raster via local headless Chrome, --disable-gpu)
  - figure2.svg, figure2.png (384 DPI full-width bioRxiv raster via local headless Chrome, --disable-gpu)

Follows academic-figures / SciencePlots conventions:
  - 4-spine framed axes with inward tick marks on all four sides
  - Okabe-Ito colorblind-safe palette paired with distinct marker shapes & solid/dashed reference lines
  - Full printable bioRxiv width (7.74 in = 744 CSS px; >= 7.5-9.5 pt typography, zero label overlap)
  - Strict SHA-256 verification of protected manuscript and CU governance files
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_JSON = REPO_ROOT / "runs" / "p3_3_summary.json"
DEFAULT_PROBING_JSON = REPO_ROOT / "runs" / "p3_5_probing_ci.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "paper" / "figures"

PROTECTED_SHA256: Dict[Path, str] = {
    REPO_ROOT / "paper" / "draft.md": "1ec6bf5b202b578bd2a468633ff0152378f36b14e17bb7745395d79d6a082ac6",
    REPO_ROOT / "runs" / "cu_ledger.csv": "985579dfb27cba0a435c5e0fdf2c43a2230bb66182e1093b5c7a08a690a126ad",
    REPO_ROOT / "runs" / "cu_reservations.jsonl": "3848d7f27008011f5a500ae731993d861b6c2c2a2cedd070660a9558727fb27c",
}

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
)

# Okabe-Ito colorblind-safe mode palette + marker shapes
MODES_ORDER = ("uniform", "random", "motor_cortex_keep", "motor_cortex_drop")
MODE_COLOR: Dict[str, str] = {
    "uniform": "#0072B2",            # Blue
    "random": "#009E73",             # Bluish-Green
    "motor_cortex_keep": "#D55E00",  # Vermilion
    "motor_cortex_drop": "#CC79A7",  # Reddish-Purple
}
MODE_MARKER: Dict[str, str] = {
    "uniform": "circle",
    "random": "square",
    "motor_cortex_keep": "triangle",
    "motor_cortex_drop": "diamond",
}
MODE_X_JITTER: Dict[Tuple[str, str], float] = {
    ("uniform", "native_ref"): -7.5,
    ("uniform", "post_dropout_car_k"): -5.0,
    ("random", "native_ref"): -2.5,
    ("random", "post_dropout_car_k"): 0.0,
    ("motor_cortex_keep", "native_ref"): 2.5,
    ("motor_cortex_keep", "post_dropout_car_k"): 5.0,
    ("motor_cortex_drop", "native_ref"): 7.5,
    ("motor_cortex_drop", "post_dropout_car_k"): 10.0,
}

K_VALUES = (64, 32, 16, 8)
FONT_SANS = '"Helvetica Neue", Helvetica, Arial, sans-serif'


def verify_protected_files() -> None:
    """Ensure protected manuscript and CU governance files remain bitwise unchanged."""
    for path, expected_sha in PROTECTED_SHA256.items():
        if not path.is_file():
            raise FileNotFoundError(f"Protected file missing: {path}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch on {path}: expected {expected_sha}, got {observed}")


def _resolve_chrome() -> str:
    for candidate in CHROME_CANDIDATES:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(f"Headless Chrome binary not found; checked {CHROME_CANDIDATES}")


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _sample_sd(values: Sequence[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def _svg_marker(
    shape: str,
    cx: float,
    cy: float,
    color: str,
    filled: bool,
    size: float = 3.4,
    stroke_width: float = 1.35,
) -> str:
    fill = color if filled else "#ffffff"
    if shape == "circle":
        return (
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{size:.2f}" '
            f'fill="{fill}" stroke="{color}" stroke-width="{stroke_width:.2f}"/>'
        )
    if shape == "square":
        s = size * 0.92
        return (
            f'<rect x="{cx - s:.2f}" y="{cy - s:.2f}" width="{2 * s:.2f}" height="{2 * s:.2f}" '
            f'fill="{fill}" stroke="{color}" stroke-width="{stroke_width:.2f}"/>'
        )
    if shape == "triangle":
        r = size * 1.18
        pts = f"{cx:.2f},{cy - r:.2f} {cx - 0.95 * r:.2f},{cy + 0.78 * r:.2f} {cx + 0.95 * r:.2f},{cy + 0.78 * r:.2f}"
        return (
            f'<polygon points="{pts}" fill="{fill}" stroke="{color}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round"/>'
        )
    if shape == "diamond":
        r = size * 1.18
        pts = f"{cx:.2f},{cy - r:.2f} {cx + r:.2f},{cy:.2f} {cx:.2f},{cy + r:.2f} {cx - r:.2f},{cy:.2f}"
        return (
            f'<polygon points="{pts}" fill="{fill}" stroke="{color}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round"/>'
        )
    raise ValueError(f"Unsupported marker shape: {shape}")


def _draw_science_axes(
    elems: List[str],
    x0: float,
    y0: float,
    w: float,
    h: float,
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    y_fmt: str,
    x_ticks: Sequence[Tuple[float, str]],
    title: str,
    y_label: str,
    x_label: str,
    subtitle: str = "",
) -> None:
    """Render SciencePlots-style 4-spine panel box with inward ticks and subtle horizontal gridlines."""
    elems.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" fill="#ffffff" stroke="none"/>')

    def y_to_px(val: float) -> float:
        return y0 + h - ((val - y_min) / (y_max - y_min)) * h

    for yt in y_ticks:
        py = y_to_px(yt)
        if y0 + 1.0 < py < y0 + h - 1.0:
            elems.append(
                f'<line x1="{x0:.2f}" y1="{py:.2f}" x2="{x0 + w:.2f}" y2="{py:.2f}" '
                f'stroke="#e2e8f0" stroke-width="0.65"/>'
            )
        elems.append(
            f'<line x1="{x0:.2f}" y1="{py:.2f}" x2="{x0 + 4.0:.2f}" y2="{py:.2f}" '
            f'stroke="#0f172a" stroke-width="0.85"/>'
        )
        elems.append(
            f'<line x1="{x0 + w - 4.0:.2f}" y1="{py:.2f}" x2="{x0 + w:.2f}" y2="{py:.2f}" '
            f'stroke="#0f172a" stroke-width="0.85"/>'
        )
        label_str = format(yt, y_fmt)
        elems.append(
            f'<text x="{x0 - 5.5:.2f}" y="{py + 3.0:.2f}" text-anchor="end" '
            f'font-family=\'{FONT_SANS}\' font-size="8.2" fill="#1e293b">{_esc(label_str)}</text>'
        )

    for px, x_str in x_ticks:
        elems.append(
            f'<line x1="{px:.2f}" y1="{y0 + h - 4.0:.2f}" x2="{px:.2f}" y2="{y0 + h:.2f}" '
            f'stroke="#0f172a" stroke-width="0.85"/>'
        )
        elems.append(
            f'<line x1="{px:.2f}" y1="{y0:.2f}" x2="{px:.2f}" y2="{y0 + 4.0:.2f}" '
            f'stroke="#0f172a" stroke-width="0.85"/>'
        )
        if x_str:
            elems.append(
                f'<text x="{px:.2f}" y="{y0 + h + 12.5:.2f}" text-anchor="middle" '
                f'font-family=\'{FONT_SANS}\' font-size="8.2" fill="#1e293b">{_esc(x_str)}</text>'
            )

    elems.append(
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'fill="none" stroke="#0f172a" stroke-width="0.95"/>'
    )

    title_y = y0 - 15.0 if subtitle else y0 - 7.0
    elems.append(
        f'<text x="{x0:.2f}" y="{title_y:.2f}" text-anchor="start" '
        f'font-family=\'{FONT_SANS}\' font-size="9.3" font-weight="700" fill="#0f172a">{_esc(title)}</text>'
    )
    if subtitle:
        elems.append(
            f'<text x="{x0:.2f}" y="{y0 - 4.8:.2f}" text-anchor="start" '
            f'font-family=\'{FONT_SANS}\' font-size="7.7" fill="#475569">{_esc(subtitle)}</text>'
        )

    if x_label:
        elems.append(
            f'<text x="{x0 + w / 2:.2f}" y="{y0 + h + 26.0:.2f}" text-anchor="middle" '
            f'font-family=\'{FONT_SANS}\' font-size="8.5" font-weight="600" fill="#0f172a">{_esc(x_label)}</text>'
        )
    if y_label:
        yc = y0 + h / 2
        xc = x0 - 38.0
        elems.append(
            f'<text x="{xc:.2f}" y="{yc:.2f}" text-anchor="middle" '
            f'transform="rotate(-90 {xc:.2f} {yc:.2f})" '
            f'font-family=\'{FONT_SANS}\' font-size="8.5" font-weight="600" fill="#0f172a">{_esc(y_label)}</text>'
        )


def _draw_error_bar(
    elems: List[str],
    px: float,
    py_low: float,
    py_high: float,
    color: str,
    cap: float = 2.6,
    stroke_width: float = 1.05,
) -> None:
    if abs(py_high - py_low) < 0.3:
        return
    elems.append(
        f'<line x1="{px:.2f}" y1="{py_low:.2f}" x2="{px:.2f}" y2="{py_high:.2f}" '
        f'stroke="{color}" stroke-width="{stroke_width:.2f}" opacity="0.88"/>'
    )
    elems.append(
        f'<line x1="{px - cap:.2f}" y1="{py_low:.2f}" x2="{px + cap:.2f}" y2="{py_low:.2f}" '
        f'stroke="{color}" stroke-width="{stroke_width:.2f}" opacity="0.88"/>'
    )
    elems.append(
        f'<line x1="{px - cap:.2f}" y1="{py_high:.2f}" x2="{px + cap:.2f}" y2="{py_high:.2f}" '
        f'stroke="{color}" stroke-width="{stroke_width:.2f}" opacity="0.88"/>'
    )


def _draw_shared_legend(elems: List[str], width: float, random_label: str, ref_note: str) -> None:
    """Draw a compact top legend bar encoding the 4 Okabe-Ito dropout modes and 2 reference styles."""
    elems.append(
        f'<rect x="10" y="6" width="{width - 20:.2f}" height="38" rx="3" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.8"/>'
    )
    mode_items = [
        ("uniform", "uniform", 22.0),
        ("random", random_label, 145.0),
        ("motor_cortex_keep", "motor_cortex_keep", 352.0),
        ("motor_cortex_drop", "motor_cortex_drop", 535.0),
    ]
    for mode_key, label_txt, lx in mode_items:
        col = MODE_COLOR[mode_key]
        shp = MODE_MARKER[mode_key]
        elems.append(f'<line x1="{lx:.1f}" y1="16.5" x2="{lx + 18:.1f}" y2="16.5" stroke="{col}" stroke-width="1.7"/>')
        elems.append(_svg_marker(shp, lx + 9.0, 16.5, col, True, size=3.2))
        elems.append(
            f'<text x="{lx + 23:.1f}" y="19.5" font-family=\'{FONT_SANS}\' '
            f'font-size="8.2" font-weight="600" fill="#0f172a">{_esc(label_txt)}</text>'
        )

    elems.append('<line x1="22" y1="33.5" x2="46" y2="33.5" stroke="#334155" stroke-width="1.7"/>')
    elems.append(_svg_marker("circle", 34.0, 33.5, "#334155", True, size=3.0))
    elems.append(
        f'<text x="51" y="36.5" font-family=\'{FONT_SANS}\' font-size="8.0" fill="#1e293b">'
        f'Solid / filled: native_ref</text>'
    )

    elems.append(
        '<line x1="185" y1="33.5" x2="209" y2="33.5" stroke="#334155" '
        'stroke-width="1.7" stroke-dasharray="4.2,2.6"/>'
    )
    elems.append(_svg_marker("circle", 197.0, 33.5, "#334155", False, size=3.0))
    elems.append(
        f'<text x="214" y="36.5" font-family=\'{FONT_SANS}\' font-size="8.0" fill="#1e293b">'
        f'Dashed / open: post_dropout_car_k (CAR-K)</text>'
    )

    elems.append(
        f'<text x="435" y="36.5" font-family=\'{FONT_SANS}\' font-size="7.8" fill="#475569">'
        f'{_esc(ref_note)}</text>'
    )


def generate_figure1_svg(summary_data: Dict[str, Any]) -> str:
    """Build Figure 1 SVG (Panels A-D) directly from runs/p3_3_summary.json."""
    by_cond = summary_data["representation_geometry_summary_by_condition"]
    rand_agg = summary_data["representation_geometry_random_5seed_agg"]

    width, height = 744.0, 514.0
    elems: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}">',
        f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>',
    ]

    _draw_shared_legend(
        elems,
        width=width,
        random_label="random (5-seed mean ± SD)",
        ref_note="Template: fsaverage_1005 | Sustained MI (0.5–4.0 s, 50 passes)",
    )

    panel_w, panel_h = 296.0, 166.0
    col_x = (58.0, 428.0)
    row_y = (76.0, 304.0)

    def _x_positions(x0: float) -> Dict[int, float]:
        pad = 26.0
        usable = panel_w - 2 * pad
        return {k: x0 + pad + idx * (usable / 3.0) for idx, k in enumerate(K_VALUES)}

    def _get_series(metric_kind: str, mode: str, ref: str) -> List[Tuple[int, float, float, float]]:
        pts: List[Tuple[int, float, float, float]] = []
        base_64 = by_cond[f"fsaverage_1005__{ref}__uniform__k64__seednone"]
        if metric_kind == "panel_a":
            v64 = float(base_64["gm_sust_cos_vs_same_ref_64ch_mean"])
        elif metric_kind == "panel_b":
            v64 = float(base_64["pc_sust_cos_vs_same_ref_64ch_mean"])
        elif metric_kind == "panel_c":
            v64 = float(base_64["gm_sust_cos_vs_native_64ch_mean"])
        elif metric_kind == "panel_d":
            v64 = float(base_64["ts_gm_norm_mean"])
        else:
            raise ValueError(metric_kind)
        pts.append((64, v64, v64, v64))

        for k in (32, 16, 8):
            if mode == "random":
                agg = rand_agg[f"{ref}__random__k{k}"]
                seed_rows = [
                    by_cond[f"fsaverage_1005__{ref}__random__k{k}__seed{sd}"]
                    for sd in (101, 202, 303, 404, 505)
                ]
                if metric_kind == "panel_a":
                    m = float(agg["gm_sust_cos_vs_same_ref_64ch_mean_across_seeds"])
                    sd = float(agg["gm_sust_cos_vs_same_ref_64ch_sd_across_seeds"])
                    pts.append((k, m, m - sd, m + sd))
                elif metric_kind == "panel_b":
                    m = float(agg["pc_sust_cos_vs_same_ref_64ch_mean_across_seeds"])
                    sd = float(agg["pc_sust_cos_vs_same_ref_64ch_sd_across_seeds"])
                    pts.append((k, m, m - sd, m + sd))
                elif metric_kind == "panel_c":
                    m = float(agg["gm_sust_cos_vs_native_64ch_mean_across_seeds"])
                    sd = _sample_sd([float(r["gm_sust_cos_vs_native_64ch_mean"]) for r in seed_rows])
                    pts.append((k, m, m - sd, m + sd))
                elif metric_kind == "panel_d":
                    norms = [float(r["ts_gm_norm_mean"]) for r in seed_rows]
                    m = sum(norms) / len(norms)
                    pts.append((k, m, min(norms), max(norms)))
            else:
                row = by_cond[f"fsaverage_1005__{ref}__{mode}__k{k}__seednone"]
                if metric_kind == "panel_a":
                    v = float(row["gm_sust_cos_vs_same_ref_64ch_mean"])
                elif metric_kind == "panel_b":
                    v = float(row["pc_sust_cos_vs_same_ref_64ch_mean"])
                elif metric_kind == "panel_c":
                    v = float(row["gm_sust_cos_vs_native_64ch_mean"])
                elif metric_kind == "panel_d":
                    v = float(row["ts_gm_norm_mean"])
                pts.append((k, v, v, v))
        return pts

    panel_specs = [
        (
            "panel_a",
            col_x[0],
            row_y[0],
            0.78,
            1.01,
            (0.80, 0.85, 0.90, 0.95, 1.00),
            ".2f",
            "Panel A: Same-Ref Global-Mean Cosine vs K = 64",
            "Sustained-MI global_mean orientation stability",
            "Global-Mean Cosine",
        ),
        (
            "panel_b",
            col_x[1],
            row_y[0],
            0.73,
            1.01,
            (0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
            ".2f",
            "Panel B: Per-Channel Surviving-Token Cosine vs K = 64",
            "Context-shrinkage drift on surviving sensor tokens",
            "Per-Channel Cosine",
        ),
        (
            "panel_c",
            col_x[0],
            row_y[1],
            0.74,
            1.01,
            (0.75, 0.80, 0.85, 0.90, 0.95, 1.00),
            ".2f",
            "Panel C: Combined Ref + Dropout Cosine vs native_ref 64",
            "Cross-reference rotation against native_ref K = 64",
            "Cosine vs native_ref 64ch",
        ),
        (
            "panel_d",
            col_x[1],
            row_y[1],
            14.95,
            17.85,
            (15.0, 15.5, 16.0, 16.5, 17.0, 17.5),
            ".1f",
            "Panel D: Sustained-Interval Embedding L2-Norm Trajectories",
            "Mean L2 norm across K (random: 5-seed min–max range)",
            "Mean L2 Norm",
        ),
    ]

    for p_kind, x0, y0, ymin, ymax, yticks, yfmt, title, subtitle, ylabel in panel_specs:
        x_map = _x_positions(x0)
        x_ticks = [(x_map[k], f"{k}") for k in K_VALUES]
        _draw_science_axes(
            elems,
            x0=x0,
            y0=y0,
            w=panel_w,
            h=panel_h,
            y_min=ymin,
            y_max=ymax,
            y_ticks=yticks,
            y_fmt=yfmt,
            x_ticks=x_ticks,
            title=title,
            y_label=ylabel,
            x_label="Retained Electrode Count (K)",
            subtitle=subtitle,
        )

        def y_px(val: float) -> float:
            return y0 + panel_h - ((val - ymin) / (ymax - ymin)) * panel_h

        if p_kind == "panel_a":
            py93 = y_px(0.93)
            elems.append(
                f'<line x1="{x0:.2f}" y1="{py93:.2f}" x2="{x0 + panel_w:.2f}" y2="{py93:.2f}" '
                f'stroke="#94a3b8" stroke-width="0.8" stroke-dasharray="2.5,2.5"/>'
            )
            elems.append(
                f'<text x="{x0 + 6:.2f}" y="{py93 - 3.5:.2f}" font-family=\'{FONT_SANS}\' '
                f'font-size="7.3" fill="#64748b">native_ref &gt; 0.93 through K = 16</text>'
            )

        for mode in MODES_ORDER:
            for ref in ("native_ref", "post_dropout_car_k"):
                series = _get_series(p_kind, mode, ref)
                col = MODE_COLOR[mode]
                dash = "" if ref == "native_ref" else ' stroke-dasharray="4.5,2.8"'
                coords: List[Tuple[float, float, float, float]] = []
                for k, m_val, lo_val, hi_val in series:
                    jit = 0.0 if k == 64 else MODE_X_JITTER[(mode, ref)] * 0.48
                    px = x_map[k] + jit
                    coords.append((px, y_px(m_val), y_px(lo_val), y_px(hi_val)))
                path_d = " ".join(
                    f"{'M' if idx == 0 else 'L'}{cx:.2f},{cy:.2f}"
                    for idx, (cx, cy, _, _) in enumerate(coords)
                )
                elems.append(
                    f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="1.55"{dash}/>'
                )
                for cx, cy, clo, chi in coords:
                    _draw_error_bar(elems, cx, chi, clo, col)
                    elems.append(
                        _svg_marker(
                            MODE_MARKER[mode],
                            cx,
                            cy,
                            col,
                            filled=(ref == "native_ref"),
                            size=3.1,
                        )
                    )

        # Panel C explicit annotation placed in open lower-left white space (below all K=64..16 curves)
        if p_kind == "panel_c":
            car64_val = float(
                by_cond["fsaverage_1005__post_dropout_car_k__uniform__k64__seednone"][
                    "gm_sust_cos_vs_native_64ch_mean"
                ]
            )
            px64 = x_map[64]
            py64 = y_px(car64_val)
            box_x, box_y = x0 + 10.0, y_px(0.818)
            elems.append(
                f'<line x1="{px64 + 1.0:.2f}" y1="{py64 + 5.0:.2f}" x2="{box_x + 22.0:.2f}" y2="{box_y:.2f}" '
                f'stroke="#92400e" stroke-width="0.95"/>'
            )
            elems.append(
                f'<rect x="{box_x:.2f}" y="{box_y:.2f}" width="136" height="17" rx="2.5" '
                f'fill="#fffbeb" stroke="#d97706" stroke-width="0.8"/>'
            )
            elems.append(
                f'<text x="{box_x + 5:.2f}" y="{box_y + 11.4:.2f}" font-family=\'{FONT_SANS}\' '
                f'font-size="7.5" font-weight="700" fill="#92400e">'
                f'K = 64 CAR shift alone: {car64_val:.4f}</text>'
            )

    elems.append("</svg>")
    return "\n".join(elems)


def generate_figure2_svg(probing_data: Dict[str, Any]) -> str:
    """Build Figure 2 SVG (Panels A-C) directly from runs/p3_5_probing_ci.json."""
    det = probing_data["deterministic_conditions"]
    rand = probing_data["random_5seed_aggregated"]
    null_native_p95 = float(probing_data["permutation_null_64ch"]["native_ref"]["null_p95"])
    null_car_p95 = float(probing_data["permutation_null_64ch"]["post_dropout_car_k"]["null_p95"])

    width, height = 744.0, 598.0
    elems: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}">',
        f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#ffffff"/>',
    ]

    _draw_shared_legend(
        elems,
        width=width,
        random_label="random (5-seed subject avg)",
        ref_note="N = 106 | 5-fold subject-disjoint CV | 95% subject-cluster bootstrap CIs",
    )

    # ---------------- Panel A (Top-Left) ----------------
    pa_x0, pa_y0, pa_w, pa_h = 58.0, 76.0, 296.0, 182.0
    pa_ymin, pa_ymax = 0.49, 0.68
    pa_xmap = {k: pa_x0 + 26.0 + idx * ((pa_w - 52.0) / 3.0) for idx, k in enumerate(K_VALUES)}
    _draw_science_axes(
        elems,
        x0=pa_x0,
        y0=pa_y0,
        w=pa_w,
        h=pa_h,
        y_min=pa_ymin,
        y_max=pa_ymax,
        y_ticks=(0.50, 0.54, 0.58, 0.62, 0.66),
        y_fmt=".2f",
        x_ticks=[(pa_xmap[k], f"{k}") for k in K_VALUES],
        title="Panel A: Retrained BA Across K & Reference",
        subtitle="within_condition_retrained BA (95% bootstrap CIs)",
        y_label="Balanced Accuracy (BA)",
        x_label="Retained Electrode Count (K)",
    )

    def pa_y(val: float) -> float:
        return pa_y0 + pa_h - ((val - pa_ymin) / (pa_ymax - pa_ymin)) * pa_h

    elems.append(
        f'<rect x="{pa_x0 + 1:.2f}" y="{pa_y(null_car_p95):.2f}" width="{pa_w - 2:.2f}" '
        f'height="{pa_y(0.50) - pa_y(null_car_p95):.2f}" fill="#f1f5f9" opacity="0.85"/>'
    )
    elems.append(
        f'<line x1="{pa_x0:.2f}" y1="{pa_y(0.50):.2f}" x2="{pa_x0 + pa_w:.2f}" y2="{pa_y(0.50):.2f}" '
        f'stroke="#64748b" stroke-width="0.9" stroke-dasharray="2.5,2.5"/>'
    )
    elems.append(
        f'<line x1="{pa_x0:.2f}" y1="{pa_y(null_native_p95):.2f}" x2="{pa_x0 + pa_w:.2f}" '
        f'y2="{pa_y(null_native_p95):.2f}" stroke="#94a3b8" stroke-width="0.75" stroke-dasharray="4,3"/>'
    )
    elems.append(
        f'<text x="{pa_x0 + 5:.2f}" y="{pa_y(null_car_p95) - 2.5:.2f}" font-family=\'{FONT_SANS}\' '
        f'font-size="7.1" fill="#64748b">64ch null p95 (0.5137–0.5162) / chance (0.5000)</text>'
    )

    def _get_probe_entry(mode: str, ref: str, k: int) -> Dict[str, Any]:
        if k == 64:
            return det[f"fsaverage_1005__{ref}__uniform__k64__seednone"]
        if mode == "random":
            return rand[f"{ref}__random__k{k}"]
        return det[f"fsaverage_1005__{ref}__{mode}__k{k}__seednone"]

    for mode in MODES_ORDER:
        for ref in ("native_ref", "post_dropout_car_k"):
            col = MODE_COLOR[mode]
            dash = "" if ref == "native_ref" else ' stroke-dasharray="4.5,2.8"'
            pts: List[Tuple[float, float, float, float]] = []
            for k in K_VALUES:
                entry = _get_probe_entry(mode, ref, k)["within_condition_sustained_mi"]
                m = float(entry["ba_mean"])
                lo, hi = float(entry["ba_ci95"][0]), float(entry["ba_ci95"][1])
                jit = (-2.0 if ref == "native_ref" else 2.0) if k == 64 else MODE_X_JITTER[(mode, ref)] * 0.55
                pts.append((pa_xmap[k] + jit, pa_y(m), pa_y(lo), pa_y(hi)))
            d_str = " ".join(f"{'M' if i == 0 else 'L'}{x:.2f},{y:.2f}" for i, (x, y, _, _) in enumerate(pts))
            elems.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="1.5"{dash}/>')
            for cx, cy, clo, chi in pts:
                _draw_error_bar(elems, cx, chi, clo, col, cap=2.2, stroke_width=0.95)
                elems.append(_svg_marker(MODE_MARKER[mode], cx, cy, col, filled=(ref == "native_ref"), size=3.0))

    drop_nat_k8 = float(det["fsaverage_1005__native_ref__motor_cortex_drop__k8__seednone"]["within_condition_sustained_mi"]["ba_mean"])
    drop_car_k8 = float(det["fsaverage_1005__post_dropout_car_k__motor_cortex_drop__k8__seednone"]["within_condition_sustained_mi"]["ba_mean"])
    bx = pa_xmap[8] + 10.5
    elems.append(
        f'<line x1="{bx:.2f}" y1="{pa_y(drop_nat_k8):.2f}" x2="{bx:.2f}" y2="{pa_y(drop_car_k8):.2f}" '
        f'stroke="#9d174d" stroke-width="1.15"/>'
    )
    elems.append(
        f'<rect x="{pa_x0 + 54:.2f}" y="{pa_y(0.548):.2f}" width="154" height="16.5" rx="2.5" '
        f'fill="#fdf2f8" stroke="#be185d" stroke-width="0.75"/>'
    )
    elems.append(
        f'<text x="{pa_x0 + 59:.2f}" y="{pa_y(0.548) + 11.2:.2f}" font-family=\'{FONT_SANS}\' '
        f'font-size="7.3" font-weight="700" fill="#831843">'
        f'drop K=8: {drop_nat_k8:.4f} (nat) vs {drop_car_k8:.4f} (CAR)</text>'
    )

    # ---------------- Panel B (Top-Right) ----------------
    pb_x0, pb_y0, pb_w, pb_h = 428.0, 76.0, 296.0, 182.0
    pb_ymin, pb_ymax = 0.49, 0.785
    pb_xmap = {k: pb_x0 + 26.0 + idx * ((pb_w - 52.0) / 3.0) for idx, k in enumerate(K_VALUES)}
    _draw_science_axes(
        elems,
        x0=pb_x0,
        y0=pb_y0,
        w=pb_w,
        h=pb_h,
        y_min=pb_ymin,
        y_max=pb_ymax,
        y_ticks=(0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
        y_fmt=".2f",
        x_ticks=[(pb_xmap[k], f"{k}") for k in K_VALUES],
        title="Panel B: Retrained BA vs Zero-Retrain BA & AUC",
        subtitle="Same-ref 64ch transfer (CAR-K modes; keep K=16 collapse)",
        y_label="Score (BA or ROC-AUC)",
        x_label="Retained Electrode Count (K)",
    )

    def pb_y(val: float) -> float:
        return pb_y0 + pb_h - ((val - pb_ymin) / (pb_ymax - pb_ymin)) * pb_h

    elems.append(
        f'<line x1="{pb_x0:.2f}" y1="{pb_y(0.50):.2f}" x2="{pb_x0 + pb_w:.2f}" y2="{pb_y(0.50):.2f}" '
        f'stroke="#64748b" stroke-width="0.9" stroke-dasharray="2.5,2.5"/>'
    )

    for mode in ("uniform", "random", "motor_cortex_drop", "motor_cortex_keep"):
        col = MODE_COLOR[mode]
        is_keep = mode == "motor_cortex_keep"
        alpha = "1.0" if is_keep else "0.34"
        lw = 1.75 if is_keep else 1.05

        retr_ba_pts = []
        zero_auc_pts = []
        zero_ba_pts = []
        for k in K_VALUES:
            ent = _get_probe_entry(mode, "post_dropout_car_k", k)
            w_ent = ent["within_condition_sustained_mi"]
            retr_ba_pts.append((k, float(w_ent["ba_mean"]), float(w_ent["ba_ci95"][0]), float(w_ent["ba_ci95"][1])))
            if k == 64:
                zero_auc_pts.append((64, float(w_ent["auc_mean"]), float(w_ent["auc_ci95"][0]), float(w_ent["auc_ci95"][1])))
                zero_ba_pts.append((64, float(w_ent["ba_mean"]), float(w_ent["ba_ci95"][0]), float(w_ent["ba_ci95"][1])))
            else:
                z_ent = ent["zero_retrain_same_ref_64ch_sustained_mi"]
                zero_auc_pts.append((k, float(z_ent["auc_mean"]), float(z_ent["auc_ci95"][0]), float(z_ent["auc_ci95"][1])))
                zero_ba_pts.append((k, float(z_ent["ba_mean"]), float(z_ent["ba_ci95"][0]), float(z_ent["ba_ci95"][1])))

        d_auc = " ".join(
            f"{'M' if i == 0 else 'L'}{pb_xmap[k]:.2f},{pb_y(m):.2f}"
            for i, (k, m, _, _) in enumerate(zero_auc_pts)
        )
        elems.append(
            f'<path d="{d_auc}" fill="none" stroke="{col}" stroke-width="{lw:.2f}" '
            f'stroke-dasharray="6,2.2,1.6,2.2" opacity="{alpha}"/>'
        )
        d_rba = " ".join(
            f"{'M' if i == 0 else 'L'}{pb_xmap[k]:.2f},{pb_y(m):.2f}"
            for i, (k, m, _, _) in enumerate(retr_ba_pts)
        )
        elems.append(
            f'<path d="{d_rba}" fill="none" stroke="{col}" stroke-width="{lw:.2f}" opacity="{alpha}"/>'
        )
        d_zba = " ".join(
            f"{'M' if i == 0 else 'L'}{pb_xmap[k]:.2f},{pb_y(m):.2f}"
            for i, (k, m, _, _) in enumerate(zero_ba_pts)
        )
        elems.append(
            f'<path d="{d_zba}" fill="none" stroke="{col}" stroke-width="{lw:.2f}" '
            f'stroke-dasharray="3.2,2.4" opacity="{alpha}"/>'
        )

        if is_keep:
            for (k, m, lo, hi) in zero_auc_pts:
                px = pb_xmap[k] + 2.0
                _draw_error_bar(elems, px, pb_y(hi), pb_y(lo), "#1d4ed8", cap=2.2, stroke_width=0.95)
                elems.append(_svg_marker("diamond", px, pb_y(m), "#1d4ed8", False, size=3.1))
            for (k, m, lo, hi) in retr_ba_pts:
                px = pb_xmap[k] - 2.0
                _draw_error_bar(elems, px, pb_y(hi), pb_y(lo), col, cap=2.2, stroke_width=0.95)
                elems.append(_svg_marker("triangle", px, pb_y(m), col, True, size=3.1))
            for (k, m, lo, hi) in zero_ba_pts:
                px = pb_xmap[k]
                _draw_error_bar(elems, px, pb_y(hi), pb_y(lo), "#0f172a", cap=2.2, stroke_width=0.95)
                elems.append(_svg_marker("circle", px, pb_y(m), col, False, size=3.0))

    # Mini-legend placed in open top-right white space (above K=16..8 curves)
    leg_x = pb_x0 + pb_w - 158.0
    leg_y = pb_y0 + 4.5
    elems.append(
        f'<rect x="{leg_x:.2f}" y="{leg_y:.2f}" width="153" height="37" rx="2.5" '
        f'fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="0.7"/>'
    )
    elems.append(
        f'<line x1="{leg_x + 5:.2f}" y1="{leg_y + 8:.2f}" x2="{leg_x + 21:.2f}" y2="{leg_y + 8:.2f}" '
        f'stroke="#D55E00" stroke-width="1.6" stroke-dasharray="6,2,1.5,2"/>'
    )
    elems.append(_svg_marker("diamond", leg_x + 13, leg_y + 8, "#1d4ed8", False, size=2.5))
    elems.append(
        f'<text x="{leg_x + 25:.2f}" y="{leg_y + 10.6:.2f}" font-family=\'{FONT_SANS}\' font-size="7.1" fill="#0f172a">'
        f'zero_retrain_same_ref ROC-AUC</text>'
    )
    elems.append(
        f'<line x1="{leg_x + 5:.2f}" y1="{leg_y + 19:.2f}" x2="{leg_x + 21:.2f}" y2="{leg_y + 19:.2f}" '
        f'stroke="#D55E00" stroke-width="1.6"/>'
    )
    elems.append(_svg_marker("triangle", leg_x + 13, leg_y + 19, "#D55E00", True, size=2.5))
    elems.append(
        f'<text x="{leg_x + 25:.2f}" y="{leg_y + 21.6:.2f}" font-family=\'{FONT_SANS}\' font-size="7.1" fill="#0f172a">'
        f'within_condition_retrained BA</text>'
    )
    elems.append(
        f'<line x1="{leg_x + 5:.2f}" y1="{leg_y + 30:.2f}" x2="{leg_x + 21:.2f}" y2="{leg_y + 30:.2f}" '
        f'stroke="#D55E00" stroke-width="1.6" stroke-dasharray="3.2,2.2"/>'
    )
    elems.append(_svg_marker("circle", leg_x + 13, leg_y + 30, "#D55E00", False, size=2.5))
    elems.append(
        f'<text x="{leg_x + 25:.2f}" y="{leg_y + 32.6:.2f}" font-family=\'{FONT_SANS}\' font-size="7.1" fill="#0f172a">'
        f'zero_retrain_same_ref BA</text>'
    )

    keep16_z = det["fsaverage_1005__post_dropout_car_k__motor_cortex_keep__k16__seednone"]["zero_retrain_same_ref_64ch_sustained_mi"]
    z_ba16 = float(keep16_z["ba_mean"])
    z_auc16 = float(keep16_z["auc_mean"])
    kx16 = pb_xmap[16]
    elems.append(
        f'<line x1="{kx16:.2f}" y1="{pb_y(z_auc16) + 5:.2f}" x2="{kx16:.2f}" y2="{pb_y(z_ba16) - 5:.2f}" '
        f'stroke="#991b1b" stroke-width="1.15" stroke-dasharray="2,2"/>'
    )
    cbox_x = kx16 - 58.0
    cbox_y = pb_y(0.576)
    elems.append(
        f'<rect x="{cbox_x:.2f}" y="{cbox_y:.2f}" width="128" height="24" rx="2.5" '
        f'fill="#fef2f2" stroke="#dc2626" stroke-width="0.8"/>'
    )
    elems.append(
        f'<text x="{cbox_x + 5:.2f}" y="{cbox_y + 9.8:.2f}" font-family=\'{FONT_SANS}\' '
        f'font-size="7.1" font-weight="700" fill="#991b1b">keep CAR-K K = 16:</text>'
    )
    elems.append(
        f'<text x="{cbox_x + 5:.2f}" y="{cbox_y + 19.6:.2f}" font-family=\'{FONT_SANS}\' '
        f'font-size="7.1" font-weight="700" fill="#991b1b">'
        f'BA = {z_ba16:.4f} vs AUC = {z_auc16:.4f}</text>'
    )

    # ---------------- Panel C (Bottom Full-Width: All 26 Aggregations) ----------------
    pc_x0, pc_y0, pc_w, pc_h = 58.0, 322.0, 666.0, 214.0
    pc_ymin, pc_ymax = -0.006, 0.128

    agg26: List[Tuple[str, str, int, float, float, float, str]] = []
    for ref in ("native_ref", "post_dropout_car_k"):
        row = det[f"fsaverage_1005__{ref}__uniform__k64__seednone"]
        d = float(row["sustained_minus_full_ba"])
        lo, hi = float(row["sustained_minus_full_ba_ci95"][0]), float(row["sustained_minus_full_ba_ci95"][1])
        agg26.append(("uniform", ref, 64, d, lo, hi, "64ch"))

    for mode, grp_lbl in (
        ("uniform", "uniform"),
        ("motor_cortex_keep", "motor_cortex_keep"),
        ("motor_cortex_drop", "motor_cortex_drop"),
        ("random", "random (5-seed)"),
    ):
        for k in (32, 16, 8):
            for ref in ("native_ref", "post_dropout_car_k"):
                row = _get_probe_entry(mode, ref, k)
                d = float(row["sustained_minus_full_ba"])
                lo, hi = float(row["sustained_minus_full_ba_ci95"][0]), float(row["sustained_minus_full_ba_ci95"][1])
                agg26.append((mode, ref, k, d, lo, hi, grp_lbl))

    assert len(agg26) == 26, f"Expected 26 aggregations, got {len(agg26)}"

    step_x = (pc_w - 36.0) / 25.0
    x_coords = [pc_x0 + 18.0 + idx * step_x for idx in range(26)]
    x_ticks_26 = [
        (x_coords[idx], f"{'N' if ref == 'native_ref' else 'C'}{k}")
        for idx, (_, ref, k, _, _, _, _) in enumerate(agg26)
    ]

    _draw_science_axes(
        elems,
        x0=pc_x0,
        y0=pc_y0,
        w=pc_w,
        h=pc_h,
        y_min=pc_ymin,
        y_max=pc_ymax,
        y_ticks=(0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12),
        y_fmt="+.2f",
        x_ticks=x_ticks_26,
        title="Panel C: Sustained-MI (0.5–4.0 s) Minus Full-Window (0.0–8.0 s) ΔBA Across All 26 Aggregations",
        subtitle="95% subject-cluster bootstrap CIs > 0 in 26/26 fsaverage_1005 conditions (N<K> = native_ref, C<K> = post_dropout_car_k)",
        y_label="Sustained − Full ΔBA",
        x_label="26 fsaverage_1005 Aggregations Grouped by Dropout Mode & Electrode Count K",
    )

    def pc_y(val: float) -> float:
        return pc_y0 + pc_h - ((val - pc_ymin) / (pc_ymax - pc_ymin)) * pc_h

    y_zero = pc_y(0.0)
    elems.append(
        f'<line x1="{pc_x0:.2f}" y1="{y_zero:.2f}" x2="{pc_x0 + pc_w:.2f}" y2="{y_zero:.2f}" '
        f'stroke="#0f172a" stroke-width="0.95" stroke-dasharray="3.5,2.5"/>'
    )

    group_ranges = [
        (0, 1, "64ch Base"),
        (2, 7, "uniform"),
        (8, 13, "motor_cortex_keep"),
        (14, 19, "motor_cortex_drop"),
        (20, 25, "random (5-seed)"),
    ]
    for g_idx, (i_start, i_end, g_name) in enumerate(group_ranges):
        if g_idx > 0:
            sep_x = 0.5 * (x_coords[i_start - 1] + x_coords[i_start])
            elems.append(
                f'<line x1="{sep_x:.2f}" y1="{pc_y0:.2f}" x2="{sep_x:.2f}" y2="{pc_y0 + pc_h:.2f}" '
                f'stroke="#cbd5e1" stroke-width="0.85" stroke-dasharray="3,2.5"/>'
            )
        mid_x = 0.5 * (x_coords[i_start] + x_coords[i_end])
        elems.append(
            f'<text x="{mid_x:.2f}" y="{pc_y0 + 12.5:.2f}" text-anchor="middle" '
            f'font-family=\'{FONT_SANS}\' font-size="7.8" font-weight="700" fill="#334155">{_esc(g_name)}</text>'
        )

    min_idx = min(range(26), key=lambda i: agg26[i][3])
    max_idx = max(range(26), key=lambda i: agg26[i][3])
    for idx, (mode, ref, k, d_val, lo_val, hi_val, _) in enumerate(agg26):
        px = x_coords[idx]
        col = MODE_COLOR[mode]
        _draw_error_bar(elems, px, pc_y(hi_val), pc_y(lo_val), col, cap=3.0, stroke_width=1.25)
        elems.append(
            _svg_marker(
                MODE_MARKER[mode],
                px,
                pc_y(d_val),
                col,
                filled=(ref == "native_ref"),
                size=3.3,
            )
        )

    # Max (+0.0915 at keep C8): place callout box to the LEFT inside motor_cortex_keep upper white space
    max_px, max_d, max_hi = x_coords[max_idx], agg26[max_idx][3], agg26[max_idx][5]
    max_box_x = x_coords[8] - 4.0
    max_box_y = pc_y(0.114)
    elems.append(
        f'<line x1="{max_box_x + 118:.2f}" y1="{max_box_y + 8:.2f}" x2="{max_px - 4:.2f}" y2="{pc_y(max_hi) + 2:.2f}" '
        f'stroke="#9a3412" stroke-width="0.9"/>'
    )
    elems.append(
        f'<rect x="{max_box_x:.2f}" y="{max_box_y:.2f}" width="118" height="15.5" rx="2.2" '
        f'fill="#fff7ed" stroke="#ea580c" stroke-width="0.75"/>'
    )
    elems.append(
        f'<text x="{max_box_x + 4.5:.2f}" y="{max_box_y + 10.6:.2f}" font-family=\'{FONT_SANS}\' '
        f'font-size="7.2" font-weight="700" fill="#9a3412">'
        f'Max: {max_d:+.4f} (keep CAR-K K=8)</text>'
    )

    # Min (+0.0196 at drop C8): place callout box in open upper band of motor_cortex_drop column
    min_px, min_d, min_hi = x_coords[min_idx], agg26[min_idx][3], agg26[min_idx][5]
    min_box_x = x_coords[14] + 4.0
    min_box_y = pc_y(0.088)
    elems.append(
        f'<line x1="{min_px:.2f}" y1="{min_box_y + 15.5:.2f}" x2="{min_px:.2f}" y2="{pc_y(min_hi) - 3:.2f}" '
        f'stroke="#831843" stroke-width="0.9"/>'
    )
    elems.append(
        f'<rect x="{min_box_x:.2f}" y="{min_box_y:.2f}" width="118" height="15.5" rx="2.2" '
        f'fill="#fdf2f8" stroke="#be185d" stroke-width="0.75"/>'
    )
    elems.append(
        f'<text x="{min_box_x + 4.5:.2f}" y="{min_box_y + 10.6:.2f}" font-family=\'{FONT_SANS}\' '
        f'font-size="7.2" font-weight="700" fill="#831843">'
        f'Min: {min_d:+.4f} (drop CAR-K K=8)</text>'
    )

    elems.append("</svg>")
    return "\n".join(elems)


def _crop_png_top_left(png_path: Path, target_w: int, target_h: int) -> None:
    """Deterministically crop an 8-bit RGB/RGBA PNG from top-left (0, 0) to (target_w, target_h)."""
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {png_path}")

    pos = 8
    ihdr_data = b""
    idat_chunks: List[bytes] = []
    other_pre_idat: List[Tuple[bytes, bytes]] = []
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            ihdr_data = cdata
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break
        elif not idat_chunks:
            other_pre_idat.append((ctype, cdata))

    width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", ihdr_data)
    if width == target_w and height == target_h:
        return
    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        return

    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    target_stride = target_w * bpp
    decompressed = zlib.decompress(b"".join(idat_chunks))

    # Reconstruct scanlines (undo PNG filter types 0..4) then slice top-left target_h x target_w
    recon_rows: List[bytearray] = []
    offset = 0
    prev_row = bytearray(stride)
    for _ in range(min(height, target_h)):
        ftype = decompressed[offset]
        row = bytearray(decompressed[offset + 1 : offset + 1 + stride])
        offset += 1 + stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev_row[i]
                c = prev_row[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        prev_row = row
        recon_rows.append(row[:target_stride])

    out_raw = bytearray()
    for r in recon_rows:
        out_raw.append(0)  # Filter type 0 (None)
        out_raw.extend(r)

    def _pack_chunk(ctype: bytes, cdata: bytes) -> bytes:
        crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        return struct.pack(">I", len(cdata)) + ctype + cdata + struct.pack(">I", crc)

    new_ihdr = struct.pack(">IIBBBBB", target_w, len(recon_rows), bit_depth, color_type, comp, filt, interlace)
    out_png = bytearray(b"\x89PNG\r\n\x1a\n")
    out_png.extend(_pack_chunk(b"IHDR", new_ihdr))
    for ctype, cdata in other_pre_idat:
        out_png.extend(_pack_chunk(ctype, cdata))
    out_png.extend(_pack_chunk(b"IDAT", zlib.compress(bytes(out_raw), level=9)))
    out_png.extend(_pack_chunk(b"IEND", b""))
    png_path.write_bytes(bytes(out_png))


def _rasterize_svg_to_png_headless(
    svg_path: Path,
    png_path: Path,
    width_css_px: int,
    height_css_px: int,
    scale_factor: int = 4,
) -> None:
    """Render SVG to exact high-DPI PNG (4x = 384 DPI at 96 CSS px/in) offline via headless Chrome (0 CU)."""
    chrome_bin = _resolve_chrome()
    svg_markup = svg_path.read_text(encoding="utf-8")
    wrapper_html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>"
        f"html,body{{margin:0;padding:0;width:{width_css_px}px;height:{height_css_px}px;"
        "overflow:hidden;background:#ffffff;}"
        f"svg{{display:block;width:{width_css_px}px;height:{height_css_px}px;}}"
        "</style></head><body>"
        f"{svg_markup}"
        "</body></html>"
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agy_fig_raster_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        html_file = tmp_root / "fig.html"
        profile_dir = tmp_root / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_file.write_text(wrapper_html, encoding="utf-8")

        env = os.environ.copy()
        env["HOME"] = str(tmp_root)
        env["TMPDIR"] = str(tmp_root)

        # Extra window height accounts for macOS headless window chrome bar before exact top-left crop
        cmd = [
            chrome_bin,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--hide-scrollbars",
            f"--user-data-dir={profile_dir}",
            f"--window-size={width_css_px},{height_css_px + 240}",
            f"--force-device-scale-factor={scale_factor}",
            f"--screenshot={png_path}",
            html_file.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)

    if not png_path.is_file() or png_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to rasterize PNG at {png_path}")

    _crop_png_top_left(png_path, target_w=width_css_px * scale_factor, target_h=height_css_px * scale_factor)


def build_all_figures(
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    probing_json: Path = DEFAULT_PROBING_JSON,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, str]:
    """Generate Figure 1 & Figure 2 SVG + high-DPI PNG assets from official JSONs (0 CU)."""
    verify_protected_files()
    summary_data = json.loads(summary_json.read_text(encoding="utf-8"))
    probing_data = json.loads(probing_json.read_text(encoding="utf-8"))

    output_dir.mkdir(parents=True, exist_ok=True)
    fig1_svg = output_dir / "figure1.svg"
    fig1_png = output_dir / "figure1.png"
    fig2_svg = output_dir / "figure2.svg"
    fig2_png = output_dir / "figure2.png"

    fig1_svg.write_text(generate_figure1_svg(summary_data), encoding="utf-8")
    fig2_svg.write_text(generate_figure2_svg(probing_data), encoding="utf-8")

    _rasterize_svg_to_png_headless(fig1_svg, fig1_png, width_css_px=744, height_css_px=514, scale_factor=4)
    _rasterize_svg_to_png_headless(fig2_svg, fig2_png, width_css_px=744, height_css_px=598, scale_factor=4)

    verify_protected_files()
    return {
        "figure1_svg": str(fig1_svg),
        "figure1_png": str(fig1_png),
        "figure2_svg": str(fig2_svg),
        "figure2_png": str(fig2_png),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate zero-CU bioRxiv Figure 1 and Figure 2.")
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--probing-json", type=Path, default=DEFAULT_PROBING_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    outputs = build_all_figures(
        summary_json=args.summary_json,
        probing_json=args.probing_json,
        output_dir=args.output_dir,
    )
    for key, val in outputs.items():
        print(f"{key}: {val} ({Path(val).stat().st_size} bytes)")


if __name__ == "__main__":
    main()
