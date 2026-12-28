# ESM-2 Compositional Linear Probe Audit

A leakage-controlled, four-quadrant linear probing audit of frozen **ESM-2** representations across four curated UniProtKB/Swiss-Prot protein feature pairs (`TM_x_SP` primary pair; `ActSite_x_SP`, `Disulfid_x_TM`, and `ZnBind_x_TM` exploratory pairs).

> **Bottom-line takeaway (after Wave 5 external audit):**  
> Engineering hygiene (MD5 deduplication, pure 30%-cluster splits, frozen Layer 8, one-shot `final_eval.py`) is intact, and single-feature linear decodability reproduces on `AB` vs `Neither` (A `0.9822`, B `0.9810`). However, **cross-feature specificity is substantially lower** (`AB vs B_only`, `AB vs A_only`, and false-positive bleed on `B_only/A_only vs Neither`), **a 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) matches or exceeds ESM-2 650M on `TM` (`0.9860`) and tracks `SP` (`0.9707`)**, and **ESM-2 `8M` L2 outperforms `650M` L8 on `TM`**. See [paper/manuscript.md](paper/manuscript.md) for the full, candid report.

## Repository Structure

| Path | Description |
| --- | --- |
| `config.py` | Single frozen configuration entry point (pinned HF commits, seeds, grids, thresholds) |
| `data.py` | UniProtKB/Swiss-Prot `release=2026_04` streaming downloader, filtering, MMseqs2 30% clustering, matching, and splitting |
| `embed.py` | Pinned fp32 ESM-2 embedding extraction and masked mean/alt pooling |
| `experiment.py` | Unified `run_probe()`, baselines `B0–B7`, 200-perm `B6`, cluster bootstrap, and Stage 5.5 sequence surgery |
| `final_eval.py` | One-shot Stage 6 evaluator (`tag: final-eval-2026-12-23`, append-only `results/final/`) |
| `scripts/prep_b3.py` | Composition-preserving sequence shuffler for `B3` (relative path fixed in Wave 5) |
| `stage7_extract.py` / `stage7_robustness.py` / `stage7b_extra_pairs.py` | Exploratory Stage 7 robustness and additional feature-pair scripts |
| `stage8_wave1_diagnostics.py` | Wave 1: `B8_hydro_window`, `ECO:0000269` audit, `1:1` re-matching, `-s 7.5 qcov>=0.5` NN audit |
| `stage8_wave2_controls.py` | Wave 2: validation-only surgery controls (`B_v1_pos_sham`, `Met1`, `GS`, shuffled V2 donors) |
| `stage8_wave5_specificity.py` | Wave 5A: cross-feature specificity, `1:1` matched `50/50` metrics, full `B3` cosine check |
| `stage8_wave5_ab_ablation.py` | Wave 5B: dual-feature `GS` excision directly on `AB` proteins (`excise_SP`, `excise_TM`, `excise_BOTH`, `sham`) |
| `check_integrity.py` | Automated integrity & `test_AB` isolation checker |
| `paper/` | `build_paper.py` (single source of truth), `make_figures_v2.py`, `make_fig_error_cases.py`, `verify_paper.py`, `refs.bib`, `vancouver.csl`, `figures/`, `main.pdf`, `Additional_file_1.pdf`, `manuscript.docx` |
| `results/final/run_20261223_104715/` | Immutable Stage 6 outputs (tag `final-eval-2026-12-23`) |
| `results/stage7_robustness/` | Stage 7A/7B outputs + `SHA256SUMS.txt` |
| `results/stage8_revision/` | All Wave 1, Wave 2, and Wave 5 revision CSV/JSON outputs |
| `data/RAW_DATA_SHA256SUMS.txt` | SHA-256 checksums for gitignored raw Swiss-Prot data & generated tables |

## Chinese-to-English Governance File Map

| Repo Filename | English Equivalent | Purpose |
| --- | --- | --- |
| `预注册.md` | `preregistration.md` | Timestamped internal protocol (local Git commit `a01d15a`; **no external OSF/AsPredicted timestamp**) |
| `偏离记录.md` | `deviations.md` | Append-only deviation log (incl. Wave 5 retraction of mistaken `final_eval.py:346` note) |
| `泄漏审查.md` | `leakage_audit.md` | Read-only AI-subagent code audit report |
| `泄漏自查表.md` | `model_info_sheet.md` | 21-item leakage checklist |
| `进度.md` | `progress.md` | Stage-by-stage progress log |

## Raw Data & Reproduction

Raw Swiss-Prot dumps (`*.tsv.gz`, `*.fasta`, `groups.tsv`) and HDF5 embedding caches (`cache/`) are gitignored due to size.

1. **Software environment (local):** Python `3.12.13`, NumPy `2.4.6`, pandas `2.2.3`, scikit-learn `1.10.0`, PyTorch `2.14.1`, transformers `5.24.1`, h5py `3.14.0`, MMseqs2 `18-8cc5c`. (Stage 7 remote A10 extraction used PyTorch `2.13.0+cu130`, transformers `5.16.1`, scikit-learn `1.10.0`.)
2. **Download raw UniProtKB/Swiss-Prot `release=2026_04`:**
   - Query: reviewed, non-fragment, length `50–1022` from `https://rest.uniprot.org/uniprotkb/stream` (release `2026_04`, `X-Total-Results = 538,507`), or reproduce via `data.py`.
   - Verify checksums against `data/RAW_DATA_SHA256SUMS.txt` (key hash: `swissprot_2026_04.tsv.gz` = `7ff92483d9628cc9de22270ee05bf0bcf0ebf8d8b16d04fce16d60092f1502b1`; `splits.json` internal split hash `splits_sha256` = `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`).
3. **Run checks & regenerate paper:**
   ```bash
   .venv/bin/python check_integrity.py
   .venv/bin/python scripts/revision_p1p2_presentation_stats.py
   .venv/bin/python paper/make_figures_v2.py fig1 fig2 fig3 fig4 s1 s2 s3
   .venv/bin/python paper/make_fig_error_cases.py
   .venv/bin/python paper/build_paper.py
   (cd paper && tectonic main.tex && tectonic supplementary.tex)
   .venv/bin/python paper/verify_paper.py
   ```
4. **Full Wave 5 analyses:**
   ```bash
   .venv/bin/python stage8_wave5_specificity.py
   PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 .venv/bin/python stage8_wave5_ab_ablation.py
   ```

## License & Status

- Uses public UniProtKB/Swiss-Prot data (CC BY 4.0).
- Repository status: **public**.
- **Archived release (code, frozen results, manuscript PDFs):** Zenodo DOI [10.5281/zenodo.25717751](https://doi.org/10.5281/zenodo.25717751) Preregistrations are publicly accessible on OSF: [OSF v1](https://osf.io/kxhsp/overview) (feature-locality gradient and layer-8 LEACE erasure) and [OSF v2](https://osf.io/8tbes/overview) (independent OPM / experimental signal-peptide validation).
- Frozen original OSF preregistration markdown files (`osf_preregistration_*.md`) are retained byte-for-byte so their SHA-256 matches OSF registered metadata; registration-time draft status lines in their headers are historical provenance.
- Legacy `paper/make_figures.py` is retained for historical provenance and is **not** the generator of the current PDFs; use `make_figures_v2.py` and `make_fig_error_cases.py` as shown above.
