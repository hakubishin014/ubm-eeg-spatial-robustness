# Spatial Representation Robustness of the Universal Brain Model under Electrode Reduction and Montage Shifts

Clean GitHub / Zenodo reproducibility package accompanying the preprint:

> **Spatial Representation Robustness of the Universal Brain Model under Electrode Reduction and Montage Shifts: A Controlled Evaluation on Cue-Confounded 64-Channel Motor Imagery EEG**
> Sora Kato¹ ([ORCID: 0009-0006-7824-3266](https://orcid.org/0009-0006-7824-3266)), Shoji Nishimura²\* ([ORCID: 0000-0001-5975-2002](https://orcid.org/0000-0001-5975-2002))
> ¹ Graduate School of Human Sciences, Waseda University, Japan
> ² Faculty of Human Sciences, Waseda University, Japan (\* Corresponding author: `kickaha@waseda.jp`)

---

## Scope & Scientific Caveats
- **Model audited:** Frozen `facebook/universal-brain-base` (`@v0.1`, 85M encoder parameters, 768-dim tokens) across **76** deterministic and multi-seed inference passes (`64`, `32`, `16`, and `8` channels; `uniform`, `random`, `motor_cortex_keep`, and `motor_cortex_drop`; `native_ref` vs. `post_dropout_car_k`; plus fixed 3D coordinate permutations, `pre_dropout_car_64`, and `standard_1005` template shifts).
- **Dataset & cohort:** OpenNeuro `ds004362` v1.0.1 (PhysioNet EEGMMIDB `TASK2`, Runs `4/8/12`; `106` subjects, `318` recordings originally sampled at `160 Hz` with unilateral earlobe referencing, `4,450` clean `8 s` windows resampled to `200 Hz`, after excluding `sub-088`, `sub-092`, and `sub-100` on pre-specified signal-contract grounds).
- **Pretraining exposure boundary:** Because `Schalk2004Bci2000` appears in `universal_brain/configs/eeg.yaml::datasets.extended`, all results characterize **within-dataset spatial robustness** rather than unseen-dataset generalization.
- **Ocular cue confound boundary:** Because `TASK2` uses continuous lateralized left/right visual cues with zero EOG channels—where two-channel horizontal ocular/gaze proxies (`F7 − F8`, `0.5–4.0 s`) alone achieve subject-cluster balanced accuracy `0.7507`—all probing scores measure **cue-confounded task-label discriminability** rather than isolated cortical motor decoding.

---

## Licensing & Attribution Separation

This archive separates licensing cleanly across asset types (see `LICENSE`, `paper/LICENSE_MANUSCRIPT.txt`, and `THIRD_PARTY_LICENSES.md`):

| Component | Path(s) | License |
| :--- | :--- | :--- |
| **Custom analysis code, scripts, tests, configs & summary JSONs** | `src/`, `scripts/`, `tests/`, `configs/`, `runs/`, `paper/biorxiv.css` | **MIT License** (`LICENSE`) |
| **Manuscript text, tables, and figures** | `paper/draft.md`, `paper/draft_biorxiv.pdf`, `paper/figures/*` | **CC BY-NC-ND 4.0** (`paper/LICENSE_MANUSCRIPT.txt`) |
| **OpenNeuro `ds004362` v1.0.1 (external, not bundled)** | DOI: `10.18112/openneuro.ds004362.v1.0.1` | **CC0** |
| **PhysioNet EEGMMIDB v1.0.0 (upstream source, not bundled)** | DOI: `10.13026/C28G6P` | **ODC-By v1.0** |
| **UBM source code (external dependency)** | `facebookresearch/universal-brain` | **MIT License** |
| **UBM `@v0.1` pretrained weights (external, not bundled)** | `huggingface.co/facebook/universal-brain-base` | **CC BY-NC 4.0** |

---

## Repository Contents

```text
.
├── README.md                                     # This guide
├── LICENSE                                       # MIT License (custom analysis code)
├── THIRD_PARTY_LICENSES.md                       # Upstream dataset & model license attributions
├── CITATION.cff                                  # Citation File Format 1.2.0 metadata
├── .zenodo.json                                  # Zenodo deposit metadata draft
├── requirements.txt                              # Python dependencies
├── manifest.json                                 # Provenance, license, sanitization & inventory manifest
├── SHA256SUMS                                    # SHA-256 checksums for all archive files
├── configs/
│   ├── exp_matrix.yaml                           # Locked experimental matrix & seed registry
│   └── channel_sets_manifest.json                # Locked nested channel subsets & MNI305 coords
├── paper/
│   ├── LICENSE_MANUSCRIPT.txt                    # CC BY-NC-ND 4.0 license for manuscript & figures
│   ├── draft.md                                  # Preprint manuscript source (Markdown)
│   ├── draft_biorxiv.pdf                         # Compiled preprint PDF
│   ├── biorxiv.css                               # Print/PDF stylesheet
│   └── figures/                                  # Publication figures (PNG + SVG)
├── runs/
│   ├── p3_3_summary.json                         # Representation geometry & pass summaries (76 passes)
│   ├── p3_5_probing_ci.json                      # Linear probing, bootstrap 95% CIs & null tests
│   ├── p5_b1_eog_baseline.json                   # Same-fold lateralized ocular/gaze & central proxies
│   ├── p3_3_embeddings/warmup_parity.json        # Cross-session GPU determinism parity verification
│   ├── p3_3_zero_cu_analysis/sync_provenance.json# Synchronized probing provenance & version record
│   ├── splits/subject_folds_seed42.json          # Subject-disjoint 5-fold CV split definition
│   ├── shards/shard_verification_318.json        # SHA-256 verification summary of 318 target shards
│   ├── cu_ledger.csv                             # Compute-unit accounting ledger (10.643075 CU total)
│   └── cu_ledger_policy.json                     # Compute budget policy definition
├── src/                                          # Core adapter, config loader, shard & runner modules
├── scripts/                                      # Sharding, GPU extraction, probing, ocular & build scripts
└── tests/                                        # Unit and governance test suite
```

### Excluded Large / Private Artifacts
Raw BIDS EEG recordings (`ds004362`, ~1.8 GB), waveform `.npz` shards (~1.6 GB), UBM embedding `.npz` caches (~4.0 GB), temporary transfer archives (~3.3 GB), third-party copyrighted PDFs, internal review logs, and machine-local logs containing absolute paths or private Colab account balances are intentionally excluded. Full exclusion accounting is recorded in `manifest.json`.

---

## Verification & Zero-GPU Reproduction

### 1. Verify Archive Integrity (No Dependencies Beyond `shasum` / `sha256sum`)
```bash
shasum -a 256 -c SHA256SUMS
# On Linux:
# sha256sum -c SHA256SUMS
```

### 2. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Regenerate Publication Figures & Preprint PDF (CPU-Only)
Using the bundled official summary JSON files in `runs/`:
```bash
python scripts/build_biorxiv_figures.py
python scripts/build_biorxiv_pdf.py
```
> Note: `scripts/build_biorxiv_pdf.py` enforces full-workspace governance checks against internal session logs that are excluded from this public archive; use the bundled `paper/draft_biorxiv.pdf` directly or run `scripts/build_biorxiv_figures.py` to regenerate `paper/figures/` standalone.

### 4. Full End-to-End Pipeline Reproduction (Requires External Data & GPU)
1. Download OpenNeuro `ds004362` (Version 1.0.1, `CC0`) from `https://doi.org/10.18112/openneuro.ds004362.v1.0.1` into `data/raw/ds004362/`.
2. Install Meta FAIR's `universal-brain` package and obtain access to `facebook/universal-brain-base` (`@v0.1`, **CC BY-NC 4.0**).
3. Build deterministic `200 Hz` continuous shards:
   ```bash
   python scripts/build_p3_shards.py
   ```
4. Run ocular/gaze and central signal-proxy baselines (CPU-only):
   ```bash
   python scripts/p5_b1_eog_baseline.py
   ```
5. Run frozen UBM embedding extraction (`scripts/p3_2_run_l4.py`, `scripts/p3_3_run_l4.py`; set `COLAB_BIN` if using Colab CLI or adapt the embedded forward-pass worker to a local CUDA GPU) followed by synchronized linear probing and bootstrap CI estimation (`scripts/p3_5_sync_p3_3.py`).

---

## Citation

If you use this codebase or reference the manuscript, please cite using `CITATION.cff` or:

```bibtex
@misc{kato2026ubm_spatial_robustness,
  author       = {Kato, Sora and Nishimura, Shoji},
  title        = {Spatial Representation Robustness of the Universal Brain Model under Electrode Reduction and Montage Shifts: A Controlled Evaluation on Cue-Confounded 64-Channel Motor Imagery EEG},
  year         = {2026},
  version      = {0.1.0},
  note         = {Code licensed under MIT; manuscript and figures licensed under CC BY-NC-ND 4.0}
}
```
