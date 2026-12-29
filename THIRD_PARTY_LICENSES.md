# License Separation and Third-Party Attribution

To avoid license conflation across code, manuscript prose/figures, public EEG datasets, and pretrained neural weights, every asset class in or referenced by this release is governed strictly by its own license listed below.

| Asset | Scope / Distribution Status | License | Source / Persistent Identifier |
| :--- | :--- | :--- | :--- |
| **Custom Analysis Code & Reproducibility Artifacts** | Included (`src/`, `scripts/`, `tests/`, `configs/`, `paper/biorxiv.css`, aggregated JSON/CSV artifacts) | **MIT License** | This repository (`LICENSE`), © 2026 Sora Kato & Shoji Nishimura |
| **Preprint Manuscript & Figures** | Included (`paper/draft.md`, `paper/draft_biorxiv.pdf`, `paper/figures/*`) | **CC BY-NC-ND 4.0** | `paper/LICENSE_MANUSCRIPT.txt` ([creativecommons.org/licenses/by-nc-nd/4.0/](https://creativecommons.org/licenses/by-nc-nd/4.0/)) |
| **OpenNeuro `ds004362` (Version 1.0.1)** | **Not redistributed** (BIDS EEG waveforms fetched externally) | **CC0** | OpenNeuro / NEMAR (2022), DOI: [10.18112/openneuro.ds004362.v1.0.1](https://doi.org/10.18112/openneuro.ds004362.v1.0.1) |
| **PhysioNet EEG Motor Movement/Imagery Database (Version 1.0.0)** | **Not redistributed** (upstream source of `ds004362`) | **ODC-By v1.0** | Schalk et al. (2009), DOI: [10.13026/C28G6P](https://doi.org/10.13026/C28G6P); BCI2000 lineage: Schalk et al. (2004), DOI: [10.1109/TBME.2004.827072](https://doi.org/10.1109/TBME.2004.827072) |
| **Universal Brain Model (UBM) Source Code** | **Not redistributed** (external Python package dependency) | **MIT License** | Meta FAIR, [github.com/facebookresearch/universal-brain](https://github.com/facebookresearch/universal-brain) |
| **Pretrained `facebook/universal-brain-base` (`@v0.1`) Weights** | **Not redistributed** (85M-parameter checkpoint downloaded externally; raw embedding `.npz` caches excluded from this archive) | **CC BY-NC 4.0** | Meta FAIR / Hugging Face, [huggingface.co/facebook/universal-brain-base](https://huggingface.co/facebook/universal-brain-base) |

## Attribution & Non-Conflation Notes
1. **No Raw EEG Redistribution:** Raw BIDS waveforms (`ds004362`) and preprocessed `.npz` waveform shards are excluded from this package. Users reproducing the GPU extraction stage should download `ds004362` Version 1.0.1 directly from OpenNeuro (`CC0`) while retaining attribution to the original PhysioNet EEGMMIDB release (`ODC-By v1.0`; Schalk et al., 2004, 2009).
2. **No Pretrained Weight or Embedding Cache Redistribution:** Neither the Meta FAIR `facebook/universal-brain-base` (`@v0.1`) checkpoint nor multi-gigabyte intermediate `.npz` embedding tensors are bundled in this archive. Users invoking UBM inference must comply with Meta FAIR's **CC BY-NC 4.0** license for the `@v0.1` weights.
3. **Aggregated Summary Metrics:** The compact JSON summary files in `runs/` (`p3_3_summary.json`, `p3_5_probing_ci.json`, `p5_b1_eog_baseline.json`, `warmup_parity.json`, `sync_provenance.json`, `subject_folds_seed42.json`, `shard_verification_318.json`) contain aggregate descriptive metrics, bootstrap confidence intervals, and checksums sufficient to audit tables and regenerate manuscript figures and PDF without GPU execution.
