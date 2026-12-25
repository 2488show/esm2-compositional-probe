---
title: "Supplementary Information: High Linear-Probe Accuracy Overstates Compositional Representations in ESM-2: Baselines, Locality Gradients, and Layer-8 Concept Erasure"
author: "Mamutijiang Saimaiti (Freie Universität Berlin; ORCID: 0009-0002-6208-058X)"
date: "December 25, 2026"
bibliography: refs.bib
---

## S1. Protocol Provenance, Complete 7-Item Deviation Ledger, and Parity

- **Timestamp provenance:** Act I (`TM × SP`) hypotheses and primary `B3` baseline rules were recorded in an internal analysis plan (local Git commit `a01d15a`) before embedding caching. Acts II–III (`CARBOHYD_Nlinked × SP`, `COILED × TM`, and Layer-8 LEACE erasure) were prospectively registered using the van den Akker et al. 25-question template [@vandenakker2021prereg] on OSF at `https://osf.io/kxhsp/overview` (`2026-12-25T14:24:00Z`).
- **Complete 7-item deviation ledger:** (1) Act I `B/V1_excision` (`Δ_real = +0.1760` [`+0.1529`, `+0.2015`]) fell below the internal `0.20` CI-low gate and was manually overridden; `A/V1_excision` (`0.2314`, `n = 413`) lay in `[0.20, 0.25]`. (2) Earlier internal note misdiagnosing `final_eval.py:346` (`delta_ci_low > -0.10 or delta_ci_high >= 0`) was retracted because it is logically equivalent to `(low <= 0 <= high) or (low > -0.10)`. (3) `B7_no_loc_confounders`, `B8_hydro_window`, cross-feature specificity, and dual-feature `AB` excision were added post-hoc without multiplicity correction. (4) `oracle_span` pooling was omitted from scaling/pooling runs. (5) Scaling and extra-pair extraction moved from Colab T4 (HTTP 503) to ModelScope NVIDIA A10 (`PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `scikit-learn 1.10.0`). (6) In Act II (`CARBOHYD_Nlinked`), the pre-representative Step 1 audit counted `398` `ECO:0000269` pure-cluster `AB` proteins (taking first row per cluster); applying the frozen OSF Q9 representative rule (`accession == cluster_id`, else lexicographically first) retained **`245` matched `ECO:0000269` pairs** (`245/245`). All manuscript claims use **`245`**. (7) In Act III (Gate 4.2), both `TM` (`w_mean` token AUROC `0.6371`, `cos = 0.0268`) and `SP` (`0.8640`, `cos = 0.0206`) failed the `AUROC >= 0.75` and `cos >= 0.50` criteria and auto-switched to `w_res` per OSF Q19–Q20.
- **Hashes & software environments:** Act I `splits_sha256` = `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`; Extension raw download `swissprot_2026_04_ext_coiled_carbohyd.tsv.gz` SHA-256 = `88103eeafa009aafdfaa9d7e8f4290deada0e99154851c4402db8706ac11475d`; `data/ext_splits.json` SHA-256 = `85ec7cd9c30aca077a64e54bfa4dcd9b160bba13d44d35ab46517dac8d0cf75a`. Local environment: `Python 3.12.13`, `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.10.0`, `PyTorch 2.14.1`, `transformers 5.24.1`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`.
- **Cross-machine parity:** Act III Colab T4 (`torch 2.14.1+cu130`, `transformers 5.24.1`, `scikit-learn 1.10.0`) vs local M2 MPS on Gate 4.2: exact **`Δ = +0.0000`** across all metrics for both `TM` and `SP`. Split-forward logits (`L0`—`L8` then `L9`—`L33`) matched full forward with `max_abs_diff = 0.000e+00`. ModelScope A10 vs T4 (`650M`, 10 sequences): L8 `max_abs_diff = 3.815e-05`, `min_cos_sim = 0.99999982`; L33 `max_abs_diff = 3.815e-06`.

## S2. Exact Baseline Specifications, ECO Audit, and Matching Stability

- **`B8_hydro_window` (10-D, zero tuning):** `[kd19_max, kd19_top3_nonoverlap, n_nonoverlap_windows_gt_1p6, rel_pos_max_w19, nt30_mean_kd, nt35_max_hcore9, nt10_KR_frac, c15_35_AGST_frac, nt30_minus_rest_kd, log_len]`, fit via 5-fold cluster-grouped CV (`alpha = 0.01`).
- **Extension 4-tier ladder:** `Floor` = 20-D amino-acid frequencies; `Motif` = sequon count/density + N-X-T ratio (`CARBOHYD_Nlinked`), heptad `a/d` hydrophobic window (`COILED`), KD window (`TM`/`SP`); `Context` = `Motif` + positional/charge/length statistics (37-D for `CARBOHYD_Nlinked`, strictly excluding SP/TM/localization annotations; 28-D with 3.5-period Fourier harmonics for `COILED`); `Skyline` = annotation-keyword upper ceiling (reference only).
- **Step 1 ECO audit & N-linked filter:** Clean `452,500`-protein rates (`ECO:0000255` predicted / `ECO:0000269` experimental): `COILED` `95.84% / 0.80%` (`97.07% / 1.22%` in pure AB, triggering Gate 1.1 demotion); `CARBOHYD_Nlinked` `92.91% / 8.40%` (raw `28,329 → 27,311`, clean `27,533 → 26,584`); `TM` `91.84% / 0.99%`; `SP` `78.49% / 9.24%`. Mixed-cluster exclusions removed `21.62%` (`TM × SP`), `35.54%` (`COILED × TM`), and `45.20%` (`CARBOHYD_Nlinked × SP`) of clean `AB` proteins.
- **Act I `B3` cosine & 20-order greedy matching stability:** Full-set `B3` cosine L8 (`trainval` `n = 7,500`: `mean = 0.9617`, `>0.99 = 1.31%`; `test_AB` `n = 2,158`: `mean = 0.9586`). 20-order random greedy caliper matching: `AB vs Neither` `n = 443`—`446`, `A = 0.9818 ± 0.0006`, `B = 0.9756 ± 0.0014`; `AB vs B_only` `A = 0.8961 ± 0.0044`; `AB vs A_only` `B = 0.8617 ± 0.0042`.
- **Randomization & convergence:** Label-shuffled `B6` (200 draws) averaged `0.5003` (A) and `0.5010` (B); Hewitt & Liang selectivity `0.4831` (A) and `0.4842` (B). `TM × SP` full `AB vs Neither` MCC at frozen thresholds: `A = 0.9049`, `B = 0.7757`.

## S3. LEACE Erasure Formulation and Extension Controls

Closed-form **LEACE** [@belrose2023leace] constructs the minimal-distortion oblique projection $P$ zeroing the cross-covariance $\Sigma_{XZ}$ between layer-8 token representations $X \in \mathbb{R}^{1280}$ and binary residue labels $Z \in \{0,1\}$. Post-erasure cross-covariance norm equaled `0.0` for both `TM` (`9,566` train / `7,164` val tokens) and `SP` (`9,452` train / `7,072` val tokens). Dose scaling applies $X' = X + \alpha(P(X) - X)$ at layer 8 across $\alpha \in \{0, 0.5, 1.0, 1.5, 2.0\}$. Complete dose–response and random-direction null distributions appear in Table S8; complete Step 3 confounding controls (`span_frac`, residue-level probes, online MDL, 5-seed stability, `5-fold` CV) appear in Table S7.

- **Extension code-audit verification (`ext_step3_gradient.py`, `ext_step4_erasure.py`):** In `ext_step3_gradient.py`, `MAIN` and all four baseline tiers share identical `exp.run_probe()` 5-fold StratifiedGroupKFold selection and paired cluster-bootstrap draws; `CARBOHYD_Nlinked` `Context` (37-D) strictly excludes SP, TM, and localization annotations. In the secondary `COILED × TM` 5-fold CV sensitivity check, `alpha` was fixed at `100.0` (ESM-2) and `1.0` (`Context`), and `span_frac_adjusted_probe` adds the annotated `span_frac` strictly as a diagnostic dilution covariate rather than a predictive baseline. In `ext_step4_erasure.py`, closed-form binary LEACE (`fit_leace_binary`) and all direction vectors (`w_res`, `w_hydro`, `w_perm`, `w_resid`) are fit strictly on `trainval` tokens (`400` proteins; zero cluster overlap with `val_holdout`), while Phase 4B erasure evaluates strictly on held-out `val_holdout` clusters (`n = 500` `TM` / `n = 495` `SP`); saved checkpoints (`checkpoint_TM.csv`: `27,500` rows; `checkpoint_SP.csv`: `27,225` rows) reproduce `erasure_summary.csv`, `erasure_dose_response.csv`, and `erasure_random_controls.csv` identically (`0.00e+00` discrepancy).

## S4. Stage 9 Cross-Family Replication: ProtT5-XL-U50 Protocol and Verification

- **Temporal freeze & protocol (`stage9_prereg_t5.md`):** This Stage 9 run is a **locally timestamped pre-specified-endpoint replication** (no external OSF timestamp prior to analysis; any subsequent OSF upload is a post-analysis archive). Prior to downloading or extracting ProtT5-XL weights, `stage9_prereg_t5.md` was committed (`a7958dc`); pipeline code and T1–T5 tests were committed (`e5da533`); `main.trainval` layer selection froze **`A = L6/24` (`alpha = 1000`, CV `0.980324`) and `B = L6/24` (`alpha = 100`, CV `0.986432`)** and was committed (`6bce634`) strictly before `test_AB` evaluation.
- **Tokenizer & T1–T5 verification (`results/stage9_t5/tests.txt`):** `T5Tokenizer(legacy=True)` with `[UZOB] -> X`, space-separated residues, trailing `</s>` only (`sentencepiece==0.2.3`, `protobuf==7.37.1`, Deviation #8). T1 (`100/100` exact IDs), T2 (`max_abs_err = 0.000e+00`), T3 (CPU vs MPS `fp32`: `max_abs_diff <= 1.221e-04`, `min_cos >= 0.99999988`; truncation `L6`/`L12`/`L24` exact `0.000e+00`), and T4 (zero NaN/all-zero, `1024`-D, `load_h5_aligned` exact) passed. T5 (ESM-2 20-seq local Apple M2 CPU fp32 vs Colab T4 CUDA fp32 reference cache) **failed** the strict `atol=1e-5` assertion on `L8`—`L33` (`max_abs_diff = 1.192e-05` to `1.984e-04`; passing only at `L0 = 1.490e-08`) due to cross-device fp32 kernel rounding, and was **explicitly accepted (not passed)** after verifying `min_cos >= 0.99999964` (Deviation #9); future cross-device regression protocols should pre-specify `1e-3` or cosine tolerances.
- **Colab T4 `fp16 -> fp32` safety fallback (`parity_t4_vs_mps_fp32.json`):** Running `float16` on Tesla T4 triggered `NaN/Inf` overflow on unnormalized intermediate layers `L12` and `L18` (while `L24` post-norm stayed finite); our automated gate immediately fell back to `float32` (`max_abs_diff = 2.980e-08` `L0`, `7.629e-06` `L6`, `6.104e-05` `L12`, `1.221e-04` `L18`, `2.291e-07` `L24`; `min_cos >= 0.99999988` vs local M2 MPS `fp32`).
- **Scope of `FULL_REPLICATION`, matched `alpha` grid & post-hoc 5-seed stability:** See Table S9 (`E1`—`E4`, bleed, `cos(w_A, w_B) = 0.3283`, exploratory ESM-2 expanded `alpha` grid). The pre-specified `FULL_REPLICATION` rule checks only `E2` and `E4` (confirming the audit findings, including `90.2%` Probe A bleed). Under the matched expanded `alpha` grid (`{0.01..10000}`), ESM-2 (`0.9357` TM, `0.8808` SP) outperforms ProtT5-XL (`0.8990` TM, `0.8712` SP). **Post-hoc** 5-seed `test_AB` stability (not part of the pre-specified §5 decision rule): Probe A `E3` `0.9867`—`0.9873` (`SD = 0.0003`) / `E1` `0.8687`—`0.8897` (`SD = 0.0076`); Probe B `E3` `0.9775`—`0.9818` (`SD = 0.0019`) / `E1` `0.9059`—`0.9146` (`SD = 0.0034`). Direct `GS`-edit artifact AUROC on `Neither` alone was `0.5362`/`0.4800` (A) and `0.3300`/`0.3817` (B), confirming no positive `GS`-artifact inflation.

![Figure S1. Act I leakage and confounder controls: doubly-filtered NN at -s 7.5 with qcov >= 0.5 (A), full test_AB vs optimal 1:1 50/50 matched subset n=462 (B), and split comparison annotating the failed < 0.02 gap rule (C).](figures/fig2_leakage_controls.png)

![Figure S2. Exploratory ESM-2 scaling (8M beats 650M on TM; Panel A), 650M layer profile (Panel B), and L8 pooling alternatives plus untuned MLP-128 reference (Panel C).](figures/fig3_robustness_scaling_layers_poolings.png)

![Figure S3. Exploratory B8 comparison across heterogeneous pairs (Panel A; ZnBind B8=0.331 marked as inverted-sign 0.669 and transfer FAIL) and trainval CV depth ordering without CIs (Panel B).](figures/fig4_extra_feature_pairs.png)

**Table S1.** Complete TM × SP baseline panel on matched val_holdout (500 vs 500, prev.=0.50) and full unseen test_AB (1,658 vs 500, prev.=0.768; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization).

| Split | Probe | Model / Baseline | AUROC [95% CI] | AUPRC | TPR@1%FPR | MAIN − Base [95% CI] | alpha |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| val | A | B0_random | 0.5017 [0.4657, 0.5377] | 0.4965 | 0.0000 | +0.4821 [+0.4442, +0.5175] | — |
| val | A | MAIN_esm2_650M | 0.9834 [0.9764, 0.9896] | 0.9817 | 0.7060 | — | 100 |
| val | A | B1_length | 0.5459 [0.5102, 0.5814] | 0.5304 | 0.0160 | +0.4375 [+0.4008, +0.4727] | 0.01 |
| val | A | B2_composition | 0.8656 [0.8422, 0.8873] | 0.8794 | 0.3860 | +0.1179 [+0.0967, +0.1401] | 100 |
| val | A | B3_shuffle_esm2 | 0.8802 [0.8596, 0.9008] | 0.8945 | 0.3720 | +0.1031 [+0.0841, +0.1232] | 100 |
| val | A | B4_3mer | 0.8719 [0.8510, 0.8933] | 0.8721 | 0.3080 | +0.1113 [+0.0903, +0.1316] | 100 |
| val | A | B5_random_init_esm2 | 0.8928 [0.8738, 0.9123] | 0.9032 | 0.3940 | +0.0905 [+0.0727, +0.1086] | 10 |
| val | A | B7_confounders | 0.9940 [0.9895, 0.9975] | 0.9925 | 0.7920 | -0.0107 [-0.0184, -0.0038] | 10 |
| val | B | B0_random | 0.4904 [0.4534, 0.5266] | 0.4864 | 0.0120 | +0.4942 [+0.4573, +0.5325] | — |
| val | B | MAIN_esm2_650M | 0.9852 [0.9777, 0.9915] | 0.9850 | 0.7060 | — | 100 |
| val | B | B1_length | 0.5449 [0.5076, 0.5794] | 0.5420 | 0.0200 | +0.4408 [+0.4054, +0.4776] | 0.1 |
| val | B | B2_composition | 0.7906 [0.7623, 0.8185] | 0.7795 | 0.0320 | +0.1945 [+0.1670, +0.2234] | 1 |
| val | B | B3_shuffle_esm2 | 0.8453 [0.8221, 0.8701] | 0.8504 | 0.2280 | +0.1396 [+0.1156, +0.1624] | 100 |
| val | B | B4_3mer | 0.8065 [0.7797, 0.8330] | 0.7979 | 0.0900 | +0.1785 [+0.1539, +0.2043] | 100 |
| val | B | B5_random_init_esm2 | 0.8800 [0.8584, 0.9011] | 0.8880 | 0.2800 | +0.1051 [+0.0838, +0.1256] | 1 |
| val | B | B7_confounders | 0.9550 [0.9418, 0.9677] | 0.9514 | 0.4800 | +0.0301 [+0.0168, +0.0440] | 10 |
| val | A | B8_hydro_window | 0.9749 [0.9650, 0.9832] | 0.9648 | 0.5940 | +0.0084 [+0.0017, +0.0158] | 0.01 |
| val | B | B8_hydro_window | 0.9693 [0.9572, 0.9796] | 0.9646 | 0.3360 | +0.0159 [+0.0066, +0.0258] | 0.01 |
| test_AB | A | MAIN_esm2_650M | 0.9822 [0.9727, 0.9906] | 0.9888 | 0.3667 | — | — |
| test_AB | A | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | +0.4459 [+0.4150, +0.4767] | — |
| test_AB | A | B1_length | 0.6304 [0.6006, 0.6602] | 0.8293 | 0.0338 | +0.3516 [+0.3194, +0.3846] | — |
| test_AB | A | B2_composition | 0.7932 [0.7712, 0.8136] | 0.9223 | 0.1906 | +0.1892 [+0.1679, +0.2107] | — |
| test_AB | A | B3_shuffle_esm2 | 0.8204 [0.7992, 0.8403] | 0.9327 | 0.2014 | +0.1618 [+0.1418, +0.1824] | — |
| test_AB | A | B4_3mer | 0.7871 [0.7635, 0.8101] | 0.9107 | 0.0380 | +0.1956 [+0.1724, +0.2172] | — |
| test_AB | A | B5_random_init_esm2 | 0.8223 [0.8029, 0.8411] | 0.9337 | 0.2322 | +0.1598 [+0.1405, +0.1792] | — |
| test_AB | A | B7_confounders | 0.9916 [0.9864, 0.9956] | 0.9967 | 0.7334 | -0.0094 [-0.0194, +0.0004] | — |
| test_AB | A | B7_no_loc_confounders | 0.8081 [0.7867, 0.8282] | 0.9280 | 0.1604 | +0.1745 [+0.1543, +0.1945] | — |
| test_AB | B | MAIN_esm2_650M | 0.9810 [0.9736, 0.9873] | 0.9930 | 0.5694 | — | — |
| test_AB | B | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | +0.4447 [+0.4138, +0.4757] | — |
| test_AB | B | B1_length | 0.3221 [0.2961, 0.3506] | 0.6679 | 0.0012 | +0.6589 [+0.6306, +0.6863] | — |
| test_AB | B | B2_composition | 0.7808 [0.7544, 0.8037] | 0.8980 | 0.0368 | +0.2006 [+0.1774, +0.2256] | — |
| test_AB | B | B3_shuffle_esm2 | 0.7428 [0.7182, 0.7665] | 0.8963 | 0.1007 | +0.2383 [+0.2147, +0.2629] | — |
| test_AB | B | B4_3mer | 0.7919 [0.7667, 0.8162] | 0.9000 | 0.0139 | +0.1895 [+0.1669, +0.2136] | — |
| test_AB | B | B5_random_init_esm2 | 0.8044 [0.7818, 0.8266] | 0.9144 | 0.0283 | +0.1767 [+0.1556, +0.1977] | — |
| test_AB | B | B7_confounders | 0.9528 [0.9397, 0.9654] | 0.9789 | 0.1779 | +0.0283 [+0.0144, +0.0418] | — |
| test_AB | B | B7_no_loc_confounders | 0.7772 [0.7514, 0.8004] | 0.8960 | 0.0193 | +0.2043 [+0.1806, +0.2286] | — |
| test_AB | A | B8_hydro_window | 0.9860 [0.9800, 0.9910] | 0.9950 | 0.7352 | -0.0038 [-0.0112, +0.0032] | 0.01 |
| test_AB | B | B8_hydro_window | 0.9707 [0.9610, 0.9790] | 0.9888 | 0.4361 | +0.0104 [+0.0040, +0.0173] | 0.01 |

**Table S2.** Validation-only single-feature sequence interventions (V1–V4) and post-hoc filler/donor controls on TM × SP (truncated L8 650M). *B/V1_excision failed the internal 0.20 CI-low stop rule (0.1529) and was manually overridden; A/V1_excision (0.2314, n=413) fell inside [0.20, 0.25]. Shuffled V2 TM donors reproduced 100% of intact insertion boost (Δ=−0.0032); shuffled SP donors retained ~70% (Δ=+0.1341).

| Probe | Intervention / Control | Orig / Ref | Edited AUROC | Sham AUROC | Effect [95% CI] | Δ_sham [95% CI] | n | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | Init. V4_unseen_clusters | — | 0.9834 | — | AUROC 0.9834 [0.9764, 0.9896] | — | 500 | Pass |
| A | Init. V3_shuffle | 0.9834 | 0.8155 | — | Δ=+0.1678 [+0.1431, +0.1937] | — | 500 | Pass |
| A | Init. V1_excision | 0.9810 | 0.7190 | 0.9866 | Δ=+0.2621 [+0.2314, +0.2925] | -0.0056 [-0.0081, -0.0035] | 413 | Pass (borderline) |
| A | Init. V2_insertion | 0.5000 (ref.) | 0.8358 | 0.5364 | AUC−0.5=+0.3358 [+0.3165, +0.3555] | +0.0364 [+0.0271, +0.0478] | 497 | Pass |
| B | Init. V4_unseen_clusters | — | 0.9852 | — | AUROC 0.9852 [0.9777, 0.9915] | — | 500 | Pass |
| B | Init. V3_shuffle | 0.9852 | 0.7559 | — | Δ=+0.2285 [+0.1993, +0.2597] | — | 500 | Pass |
| B | Init. V1_excision | 0.9859 | 0.8099 | 0.9823 | Δ=+0.1760 [+0.1529, +0.2015] | +0.0036 [+0.0013, +0.0066] | 496 | FAIL* |
| B | Init. V2_insertion | 0.5000 (ref.) | 0.9487 | 0.5211 | AUC−0.5=+0.4487 [+0.4365, +0.4612] | +0.0211 [+0.0084, +0.0354] | 497 | Pass |
| B | Ctrl. B V1 N-term pos-sham (Neither) | 0.9852 | 0.9926 | — | Δ=-0.0074 [-0.0125, -0.0035]; art=0.4637 | — | 500 | post-hoc |
| B | Ctrl. B V1 Met1 only (M→D) | 0.9859 | 0.9812 | — | Δ=+0.0047 [+0.0027, +0.0071] | — | 496 | post-hoc |
| A | Ctrl. A V1 GS filler (real) | 0.9810 | 0.6715 | — | Δ=+0.3096 [+0.2773, +0.3421] | — | 413 | post-hoc |
| A | Ctrl. A V1 GS filler (sham) | 0.9810 | 0.9863 | — | Δ=-0.0053 [-0.0083, -0.0027] | — | 413 | post-hoc |
| B | Ctrl. B V1 GS filler (real) | 0.9859 | 0.8761 | — | Δ=+0.1097 [+0.0915, +0.1287] | — | 496 | post-hoc |
| B | Ctrl. B V1 GS filler (sham) | 0.9859 | 0.9853 | — | Δ=+0.0006 [-0.0011, +0.0023] | — | 496 | post-hoc |
| A | Ctrl. A V2 shuffled donor | 0.8358 (intact) | 0.8391 | — | AUC−0.5=+0.3391 [+0.3192, +0.3593]; vs intact Δ=-0.0032 | — | 497 | post-hoc |
| B | Ctrl. B V2 shuffled donor | 0.9487 (intact) | 0.8146 | — | AUC−0.5=+0.3146 [+0.2966, +0.3340]; vs intact Δ=+0.1341 | — | 497 | post-hoc |

**Table S3.** Five-seed stability evaluated on unseen TM × SP test_AB (frozen layer 8). Each seed's internal val_holdout overlaps main.trainval (layer-selection set) by 1,184–1,218 of 1,500 sequences (78.9%–81.2%), so only test_AB seed scores are independent of layer selection.

| Probe | Model | AUROC Mean ± SD | TPR@1% Mean ± SD (range) | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9824 ± 0.0007 | 0.3123 ± 0.0548 (0.265–0.384) | 0.9812 | 0.9825 | 0.9832 | 0.9826 | 0.9824 |
| A | B3_shuffle_esm2 | 0.8192 ± 0.0063 | 0.2063 ± 0.0166 (0.183–0.224) | 0.8170 | 0.8213 | 0.8169 | 0.8119 | 0.8287 |
| B | MAIN_esm2_650M | 0.9832 ± 0.0011 | 0.6283 ± 0.0407 (0.576–0.690) | 0.9843 | 0.9814 | 0.9840 | 0.9832 | 0.9831 |
| B | B3_shuffle_esm2 | 0.7518 ± 0.0075 | 0.0780 ± 0.0171 (0.058–0.103) | 0.7604 | 0.7448 | 0.7531 | 0.7435 | 0.7573 |

**Table S4.** Complete homology, creation-date, split-scheme, and ECO:0000269 experimental-evidence diagnostics on TM × SP test_AB. UniRef50 membership query found 100/100 sampled AB proteins present.

| Diagnostic | Probe | Subset / Scheme | n_AB / n_Neg | AUROC [95% CI] | Key Metric / Note |
| --- | --- | --- | ---: | ---: | --- |
| NN (-s 7.5, qcov≥0.5) | A | both_no_hit_qcov50 | 1401 / 359 | 0.9800 [0.9670, 0.9909] | TPR@1%=0.1406 |
| NN (-s 7.5, qcov≥0.5) | A | both_le_0.30_qcov50 | 1582 / 443 | 0.9810 [0.9698, 0.9902] | TPR@1%=0.2642 |
| NN (-s 7.5, qcov≥0.5) | A | both_gt_0.30_qcov50 | 76 / 57 | 0.9922 [0.9781, 0.9996] | TPR@1%=0.7105 |
| NN (-s 7.5, qcov≥0.5) | B | both_no_hit_qcov50 | 1401 / 359 | 0.9824 [0.9741, 0.9890] | TPR@1%=0.5517 |
| NN (-s 7.5, qcov≥0.5) | B | both_le_0.30_qcov50 | 1582 / 443 | 0.9817 [0.9745, 0.9877] | TPR@1%=0.5702 |
| NN (-s 7.5, qcov≥0.5) | B | both_gt_0.30_qcov50 | 76 / 57 | 0.9725 [0.9373, 0.9957] | TPR@1%=0.2500 |
| Creation date | A | created_lt_2022 | 1564 / 500 | 0.9819 [0.9727, 0.9902] | Rec=96.55% (shared Neg) |
| Creation date | A | created_ge_2022 | 94 / 500 | 0.9857 [0.9768, 0.9934] | Rec=95.74% (shared Neg) |
| Creation date | A | created_ge_2023 | 68 / 500 | 0.9844 [0.9747, 0.9926] | Rec=95.59% (shared Neg) |
| Creation date | B | created_lt_2022 | 1564 / 500 | 0.9813 [0.9739, 0.9873] | Rec=88.55% (shared Neg) |
| Creation date | B | created_ge_2022 | 94 / 500 | 0.9763 [0.9634, 0.9866] | Rec=82.98% (shared Neg) |
| Creation date | B | created_ge_2023 | 68 / 500 | 0.9798 [0.9653, 0.9912] | Rec=88.24% (shared Neg) |
| Split scheme | A | cluster_30pct_main | 1658 / 500 | 0.9822 [0.9727, 0.9906] | Overlap=0.0% |
| Split scheme | B | cluster_30pct_main | 1658 / 500 | 0.9810 [0.9736, 0.9873] | Overlap=0.0% |
| Split scheme | A | split_40pct | 1000 / 500 | 0.9795 [0.9696, 0.9882] | Overlap=0.0% |
| Split scheme | B | split_40pct | 1000 / 500 | 0.9844 [0.9762, 0.9910] | Overlap=0.0% |
| Split scheme | A | split_random_homolog | 1000 / 500 | 0.9944 [0.9891, 0.9983] | Overlap=4.1%; gap=0.0122 (<0.02) |
| Split scheme | B | split_random_homolog | 1000 / 500 | 0.9923 [0.9876, 0.9959] | Overlap=4.1%; gap=0.0113 (<0.02) |
| ECO:0000269 audit | A | TM_exp_269 | 14 / 500 | 0.9813 [0.9674, 0.9927] | Rec=85.71% |
| ECO:0000269 audit | A | SP_exp_269 | 78 / 500 | 0.9813 [0.9703, 0.9908] | Rec=96.15% |
| ECO:0000269 audit | A | either_exp_269 | 87 / 500 | 0.9811 [0.9700, 0.9905] | Rec=94.25% |
| ECO:0000269 audit | A | both_exp_269 | 5 / 500 | 0.9860 [0.9742, 0.9954] | Rec=100.00% |
| ECO:0000269 audit | A | neither_exp_non269 | 1571 / 500 | 0.9822 [0.9725, 0.9906] | Rec=96.63% |
| ECO:0000269 audit | B | TM_exp_269 | 14 / 500 | 0.9896 [0.9807, 0.9968] | Rec=92.86% |
| ECO:0000269 audit | B | SP_exp_269 | 78 / 500 | 0.9825 [0.9640, 0.9950] | Rec=97.44% |
| ECO:0000269 audit | B | either_exp_269 | 87 / 500 | 0.9831 [0.9659, 0.9947] | Rec=96.55% |
| ECO:0000269 audit | B | both_exp_269 | 5 / 500 | 0.9928 [0.9821, 1.0000] | Rec=100.00% |
| ECO:0000269 audit | B | neither_exp_non269 | 1571 / 500 | 0.9809 [0.9738, 0.9872] | Rec=87.78% |

**Table S5.** Exploratory ESM-2 scaling (8M–650M), 650M layer scan (L0–L33), L8 pooling alternatives, and single untuned MLP-128 reference on TM × SP.

| Analysis | Probe | Setting | val AUROC | test_AB AUROC [95% CI] | TPR@1%FPR / Δ |
| --- | --- | --- | ---: | ---: | ---: |
| Model size | A | 650M (L8) | 0.9834 | 0.9822 [0.9727, 0.9906] | TPR@1%=0.3667; cos=0.362 |
| Model size | B | 650M (L8) | 0.9852 | 0.9810 [0.9736, 0.9873] | TPR@1%=0.5694; cos=0.362 |
| Model size | A | 8M (L2) | 0.9826 | 0.9891 [0.9823, 0.9944] | TPR@1%=0.7690; cos=0.416 |
| Model size | B | 8M (L2) | 0.9865 | 0.9763 [0.9679, 0.9833] | TPR@1%=0.6671; cos=0.416 |
| Model size | A | 35M (L3) | 0.9826 | 0.9863 [0.9797, 0.9919] | TPR@1%=0.6321; cos=0.427 |
| Model size | B | 35M (L3) | 0.9891 | 0.9812 [0.9734, 0.9877] | TPR@1%=0.6538; cos=0.427 |
| Model size | A | 150M (L8) | 0.9858 | 0.9829 [0.9744, 0.9899] | TPR@1%=0.4125; cos=0.440 |
| Model size | B | 150M (L8) | 0.9887 | 0.9789 [0.9709, 0.9862] | TPR@1%=0.6707; cos=0.440 |
| Layer scan | A | 650M L0 | 0.8580 | 0.7491 [0.7255, 0.7716] | TPR@1%=0.0899 |
| Layer scan | A | 650M L8 | 0.9834 | 0.9822 [0.9727, 0.9906] | TPR@1%=0.3667 |
| Layer scan | A | 650M L16 | 0.9804 | 0.9744 [0.9640, 0.9835] | TPR@1%=0.3179 |
| Layer scan | A | 650M L25 | 0.9780 | 0.9769 [0.9667, 0.9852] | TPR@1%=0.3233 |
| Layer scan | A | 650M L33 | 0.9819 | 0.9831 [0.9739, 0.9907] | TPR@1%=0.4077 |
| Layer scan | B | 650M L0 | 0.7905 | 0.7832 [0.7570, 0.8060] | TPR@1%=0.0386 |
| Layer scan | B | 650M L8 | 0.9852 | 0.9810 [0.9736, 0.9873] | TPR@1%=0.5694 |
| Layer scan | B | 650M L16 | 0.9862 | 0.9667 [0.9551, 0.9771] | TPR@1%=0.2304 |
| Layer scan | B | 650M L25 | 0.9816 | 0.9571 [0.9430, 0.9693] | TPR@1%=0.1840 |
| Layer scan | B | 650M L33 | 0.9849 | 0.9681 [0.9574, 0.9768] | TPR@1%=0.3510 |
| Pooling (L8) | A | mean_main | 0.9834 | 0.9822 [0.9727, 0.9906] | Δ=+0.0000 (main) |
| Pooling (L8) | A | cls | 0.9839 | 0.9850 [0.9779, 0.9909] | Δ=+0.0027 (not rec.) |
| Pooling (L8) | A | n_term_70 | 0.9843 | 0.9805 [0.9725, 0.9876] | Δ=-0.0017 (alt) |
| Pooling (L8) | A | max | 0.9793 | 0.9721 [0.9643, 0.9794] | Δ=-0.0101 (alt) |
| Pooling (L8) | B | mean_main | 0.9852 | 0.9810 [0.9736, 0.9873] | Δ=+0.0000 (main) |
| Pooling (L8) | B | cls | 0.9898 | 0.9863 [0.9790, 0.9917] | Δ=+0.0052 (not rec.) |
| Pooling (L8) | B | n_term_70 | 0.9893 | 0.9841 [0.9775, 0.9896] | Δ=+0.0031 (alt) |
| Pooling (L8) | B | max | 0.9816 | 0.9725 [0.9644, 0.9795] | Δ=-0.0085 (alt) |
| Untuned MLP ref. | A | MLP-128 (L8) | 0.9816 | 0.9824 [0.9732, 0.9903] | MLP−lin=+0.0003 [-0.0020, +0.0027] |
| Untuned MLP ref. | B | MLP-128 (L8) | 0.9876 | 0.9754 [0.9673, 0.9826] | MLP−lin=-0.0056 [-0.0082, -0.0031] |

**Table S6.** Exploratory evaluation of three additional pure-30%-cluster feature pairs (500 matched Neither controls each). *ZnBind_x_TM Probe A failed the internal transfer-delta criterion (Δ=−0.0710). †ZnBind B8=0.3307 reflects inverted sign under distribution shift (1−AUROC=0.6693, gap +0.2145). Cross-pair B8 gaps are unpaired exploratory comparisons.

| Pair (OR; n_AB) | Probe | L | MAIN [95% CI] | Δ_single | B8 (MAIN−B8) | ECO269 | Status |
| --- | :---: | --- | ---: | ---: | --- | ---: | --- |
| ActSite_x_SP (1.106; 1021) | A | L16 | 0.9218 [0.9054, 0.9360] | -0.0011 | 0.6393 (+0.2825) | 49 (4.8%) | Pass (expl.) |
| ActSite_x_SP (1.106; 1021) | B | L8 | 0.9763 [0.9673, 0.9845] | -0.0058 | 0.9349 (+0.0414) | 131 (12.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113) | A | L33 | 0.9389 [0.9257, 0.9514] | -0.0199 | 0.8044 (+0.1345) | 154 (13.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113) | B | L8 | 0.9770 [0.9673, 0.9854] | +0.0076 | 0.9745 (+0.0025) | 17 (1.5%) | Pass (expl.) |
| ZnBind_x_TM (0.351; 151) | A | L25 | 0.8837 [0.8508, 0.9146] | -0.0710 | 0.3307† (inv=0.6693) | 10 (6.6%) | FAIL Δ* |
| ZnBind_x_TM (0.351; 151) | B | L8 | 0.9681 [0.9533, 0.9799] | -0.0006 | 0.9569 (+0.0112) | 4 (2.6%) | FAIL Δ* |

**Table S7.** Complete OSF-registered Step 3 confounding controls and sensitivity analyses across CARBOHYD_Nlinked × SP (primary) and COILED × TM (secondary): ECO:0000269 directional subset (n=245/side under frozen representative rule), span_frac adjustment, residue-level L8 probe, 200-permutation selectivity, 5-seed stability, online MDL (bits vs Context), and unconditional 5-fold cluster CV for COILED × TM.

| Pair | Probe | Control / Sensitivity | Value | Ref / Context | Δ / Diff | Details |
| --- | :---: | --- | ---: | ---: | ---: | --- |
| CARBOHYD_Nlinked_x_SP | A | ECO269_high_conf_directional_only | 0.9646 | 0.8251 | +0.1396 | n=245/side; sign_match=True (NO TOST 0.01 claim) |
| CARBOHYD_Nlinked_x_SP | A | span_frac_adjusted_probe | 0.9807 | 0.9495 | +0.0311 | mean_span_frac_pos_tr=0.0073 |
| CARBOHYD_Nlinked_x_SP | A | residue_level_L8_probe | 0.9989 | 0.9495 | +0.0494 | CI=[0.9966,1.0000], n_tok_te=1178 |
| CARBOHYD_Nlinked_x_SP | A | perm200_selectivity | 0.4487 | 0.5213 | +0.0297 | val_true=0.9699, perm_max=0.5889 |
| CARBOHYD_Nlinked_x_SP | A | five_seed_test_AB | 0.9533 | 0.0037 | +0.0077 | seeds=0.9497,0.9568,0.9534,0.9572,0.9495 |
| CARBOHYD_Nlinked_x_SP | A | MDL_online_bits_vs_Context | 1102.2800 | 2564.6900 | -1462.4100 | ratio=0.430 (<1 = ESM-2 simpler/better) |
| CARBOHYD_Nlinked_x_SP | B | ECO269_high_conf_directional_only | 0.9921 | 0.9729 | +0.0192 | n=245/side; sign_match=True (NO TOST 0.01 claim) |
| CARBOHYD_Nlinked_x_SP | B | span_frac_adjusted_probe | 0.9948 | 0.9908 | +0.0040 | mean_span_frac_pos_tr=0.1435 |
| CARBOHYD_Nlinked_x_SP | B | residue_level_L8_probe | 0.9984 | 0.9908 | +0.0076 | CI=[0.9968,0.9995], n_tok_te=6200 |
| CARBOHYD_Nlinked_x_SP | B | perm200_selectivity | 0.4803 | 0.4985 | +0.0290 | val_true=0.9788, perm_max=0.5683 |
| CARBOHYD_Nlinked_x_SP | B | five_seed_test_AB | 0.9908 | 0.0007 | +0.0017 | seeds=0.9903,0.9912,0.9912,0.9915,0.9899 |
| CARBOHYD_Nlinked_x_SP | B | MDL_online_bits_vs_Context | 1150.8200 | 1690.0200 | -539.2000 | ratio=0.681 (<1 = ESM-2 simpler/better) |
| COILED_x_TM | A | span_frac_adjusted_probe | 0.9276 | 0.8901 | +0.0374 | mean_span_frac_pos_tr=0.2292 |
| COILED_x_TM | A | residue_level_L8_probe | 0.9585 | 0.8901 | +0.0684 | CI=[0.9490,0.9670], n_tok_te=7172 |
| COILED_x_TM | A | perm200_selectivity | 0.4434 | 0.4980 | +0.0282 | val_true=0.9414, perm_max=0.5798 |
| COILED_x_TM | A | five_seed_test_AB | 0.9016 | 0.0087 | +0.0204 | seeds=0.8913,0.8949,0.9117,0.9089,0.9012 |
| COILED_x_TM | A | MDL_online_bits_vs_Context | 1967.3200 | 2269.3200 | -302.0000 | ratio=0.867 (<1 = ESM-2 simpler/better) |
| COILED_x_TM | B | span_frac_adjusted_probe | 0.9858 | 0.9824 | +0.0034 | mean_span_frac_pos_tr=0.2736 |
| COILED_x_TM | B | residue_level_L8_probe | 0.9827 | 0.9824 | +0.0003 | CI=[0.9764,0.9881], n_tok_te=6578 |
| COILED_x_TM | B | perm200_selectivity | 0.4873 | 0.4988 | +0.0279 | val_true=0.9860, perm_max=0.5825 |
| COILED_x_TM | B | five_seed_test_AB | 0.9807 | 0.0008 | +0.0021 | seeds=0.9799,0.9801,0.9807,0.9820,0.9808 |
| COILED_x_TM | B | MDL_online_bits_vs_Context | 1086.7400 | 1398.3300 | -311.5900 | ratio=0.777 (<1 = ESM-2 simpler/better) |
| COILED_x_TM | A | CV5_cluster_sensitivity_AB_vs_Neither | 0.8931 | 0.8047 | +0.0884 | n_AB=409, n_N=2909 (unconditional sensitivity) |
| COILED_x_TM | B | CV5_cluster_sensitivity_AB_vs_Neither | 0.9756 | 0.9334 | +0.0422 | n_AB=409, n_N=2909 (unconditional sensitivity) |

**Table S8.** Complete OSF-registered Step 4 dose-response table (α ∈ {0.5, 1.0, 1.5, 2.0}) and random-direction control distributions (20 norm-matched isotropic + 20 orthogonal directions per feature; Colab T4 execution, exact +0.0000 parity with local M2 MPS on Gate 4.2).

| Feature | Method / Control | α / n | Mean ΔΔlogp | 95% CI | 90% CI | Note |
| --- | --- | --- | ---: | ---: | ---: | --- |
| SP | Dose: leace | 0.5 (n=495) | -0.00149 | [-0.00466, +0.00185] | [-0.00403, +0.00127] | bystander ≤±0.03 |
| SP | Dose: leace | 1.0 (n=495) | -0.01010 | [-0.01658, -0.00399] | [-0.01547, -0.00492] | bystander ≤±0.03 |
| SP | Dose: leace | 1.5 (n=495) | -0.02905 | [-0.04271, -0.01652] | [-0.04044, -0.01815] | bystander ≤±0.03 |
| SP | Dose: leace | 2.0 (n=495) | -0.06218 | [-0.08049, -0.04470] | [-0.07750, -0.04729] | exceeds ±0.03 |
| SP | Dose: rank1 | 0.5 (n=495) | +0.00071 | [-0.00002, +0.00139] | [+0.00013, +0.00129] | bystander ≤±0.03 |
| SP | Dose: rank1 | 1.0 (n=495) | +0.00111 | [-0.00035, +0.00253] | [-0.00013, +0.00230] | bystander ≤±0.03 |
| SP | Dose: rank1 | 1.5 (n=495) | +0.00134 | [-0.00104, +0.00382] | [-0.00063, +0.00342] | bystander ≤±0.03 |
| SP | Dose: rank1 | 2.0 (n=495) | +0.00112 | [-0.00216, +0.00462] | [-0.00156, +0.00392] | bystander ≤±0.03 |
| TM | Dose: leace | 0.5 (n=500) | +0.00125 | [-0.00088, +0.00335] | [-0.00056, +0.00298] | bystander ≤±0.03 |
| TM | Dose: leace | 1.0 (n=500) | +0.00149 | [-0.00281, +0.00563] | [-0.00215, +0.00508] | bystander ≤±0.03 |
| TM | Dose: leace | 1.5 (n=500) | +0.00063 | [-0.00594, +0.00761] | [-0.00493, +0.00627] | bystander ≤±0.03 |
| TM | Dose: leace | 2.0 (n=500) | -0.00397 | [-0.01412, +0.00547] | [-0.01216, +0.00419] | bystander ≤±0.03 |
| TM | Dose: rank1 | 0.5 (n=500) | +0.00015 | [-0.00025, +0.00055] | [-0.00019, +0.00049] | bystander ≤±0.03 |
| TM | Dose: rank1 | 1.0 (n=500) | +0.00023 | [-0.00052, +0.00103] | [-0.00041, +0.00091] | bystander ≤±0.03 |
| TM | Dose: rank1 | 1.5 (n=500) | +0.00020 | [-0.00095, +0.00139] | [-0.00079, +0.00120] | bystander ≤±0.03 |
| TM | Dose: rank1 | 2.0 (n=500) | +0.00011 | [-0.00142, +0.00163] | [-0.00120, +0.00143] | bystander ≤±0.03 |
| SP | Control: rand_iso | 20 dirs | -0.00004 | min=-0.00083, max=+0.00057 | P95(|x|)=0.00059 | random direction null |
| SP | Control: rand_orth | 20 dirs | +0.00004 | min=-0.00067, max=+0.00044 | P95(|x|)=0.00045 | random direction null |
| TM | Control: rand_iso | 20 dirs | -0.00005 | min=-0.00100, max=+0.00053 | P95(|x|)=0.00100 | random direction null |
| TM | Control: rand_orth | 20 dirs | -0.00001 | min=-0.00073, max=+0.00044 | P95(|x|)=0.00054 | random direction null |

**Table S9.** Complete ProtT5-XL-U50 cross-family replication summary (Rostlab/prot_t5_xl_half_uniref50-enc @ 94a6abc0, Colab T4 float32 after fp16 L12/L18 overflow fallback; frozen A=L6, B=L6; pre-specified verdict: FULL_REPLICATION) plus exploratory ESM-2 L8 expanded alpha-grid sensitivity.

| Analysis | Probe | Endpoint / Condition | n_pos / n_neg | AUROC [95% CI] | Δ / Note |
| --- | :---: | --- | ---: | ---: | --- |
| Layer scan | A | L0, α=100 | 4000 | 0.8541 (CV) | 5-fold trainval |
| Layer scan | A | L6 (frozen), α=1000 | 4000 | 0.9803 (CV) | 5-fold trainval |
| Layer scan | A | L12, α=100 | 4000 | 0.9786 (CV) | 5-fold trainval |
| Layer scan | A | L18, α=1000 | 4000 | 0.9769 (CV) | 5-fold trainval |
| Layer scan | A | L24, α=100 | 4000 | 0.9775 (CV) | 5-fold trainval |
| Layer scan | B | L0, α=0.01 | 4000 | 0.7681 (CV) | 5-fold trainval |
| Layer scan | B | L6 (frozen), α=100 | 4000 | 0.9864 (CV) | 5-fold trainval |
| Layer scan | B | L12, α=100 | 4000 | 0.9855 (CV) | 5-fold trainval |
| Layer scan | B | L18, α=100 | 4000 | 0.9829 (CV) | 5-fold trainval |
| Layer scan | B | L24, α=100 | 4000 | 0.9815 (CV) | 5-fold trainval |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (MAIN_prott5) | 449 / 449 | 0.8990 [0.8774, 0.9200] | — |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (B8_hydro_window) | 449 / 449 | 0.8156 [0.7874, 0.8440] | MAIN−base=+0.0834 [+0.0601, +0.1061] |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (B2_composition) | 449 / 449 | 0.7207 [0.6877, 0.7515] | MAIN−base=+0.1783 [+0.1415, +0.2154] |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (B3_shuffle_T5) | 449 / 449 | 0.7165 [0.6818, 0.7492] | MAIN−base=+0.1825 [+0.1469, +0.2211] |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (MAIN_prott5) | 456 / 456 | 0.8712 [0.8468, 0.8943] | — |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (B8_hydro_window) | 456 / 456 | 0.7629 [0.7319, 0.7947] | MAIN−base=+0.1083 [+0.0778, +0.1401] |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (B2_composition) | 456 / 456 | 0.5519 [0.5153, 0.5870] | MAIN−base=+0.3192 [+0.2738, +0.3636] |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (B3_shuffle_T5) | 456 / 456 | 0.6799 [0.6453, 0.7147] | MAIN−base=+0.1913 [+0.1551, +0.2297] |
| E3 AB vs Nte | A | full (MAIN_prott5) | 1658 / 500 | 0.9869 [0.9792, 0.9932] | — |
| E3 AB vs Nte | A | full (B8_hydro_window) | 1658 / 500 | 0.9860 [0.9800, 0.9910] | MAIN−B8=+0.0009 [-0.0040, +0.0053] |
| E3 bleed | A | other 1-feat vs Nval | 500 / 500 | 0.9486 [0.9323, 0.9641] | >thr=90.2% |
| E3 AB vs Nte | B | full (MAIN_prott5) | 1658 / 500 | 0.9793 [0.9713, 0.9863] | — |
| E3 AB vs Nte | B | full (B8_hydro_window) | 1658 / 500 | 0.9707 [0.9610, 0.9790] | MAIN−B8=+0.0086 [+0.0009, +0.0172] |
| E3 bleed | B | other 1-feat vs Nval | 500 / 500 | 0.7578 [0.7279, 0.7872] | >thr=20.8% |
| E4 GS excision | A | orig_AB vs B_only_val | 1631 / 500 | 0.8899 [0.8737, 0.9058] | drop=+0.0000 [+0.0000, +0.0000] |
| E4 GS excision | A | sham_ab_gs vs B_only_val | 1631 / 500 | 0.8943 [0.8780, 0.9101] | drop=-0.0044 [-0.0061, -0.0027] |
| E4 GS excision | A | excise_SP_gs vs B_only_val | 1631 / 500 | 0.7557 [0.7314, 0.7806] | drop=+0.1342 [+0.1225, +0.1455] |
| E4 GS excision | A | excise_TM_gs vs B_only_val | 1631 / 500 | 0.4267 [0.3970, 0.4582] | drop=+0.4632 [+0.4391, +0.4870] |
| E4 GS excision | A | excise_BOTH_gs vs B_only_val | 1631 / 500 | 0.1169 [0.1003, 0.1335] | drop=+0.7730 [+0.7531, +0.7917] |
| E4 GS excision | A | excise_BOTH_gs vs Neither_gs_both_len | 1631 / 500 | 0.7831 [0.7592, 0.8049] | drop=+0.2123 [+0.1911, +0.2358] |
| E4 GS excision | B | orig_AB vs A_only_val | 1631 / 500 | 0.9135 [0.8966, 0.9283] | drop=+0.0000 [+0.0000, +0.0000] |
| E4 GS excision | B | sham_ab_gs vs A_only_val | 1631 / 500 | 0.9246 [0.9092, 0.9384] | drop=-0.0111 [-0.0138, -0.0087] |
| E4 GS excision | B | excise_SP_gs vs A_only_val | 1631 / 500 | 0.6038 [0.5740, 0.6320] | drop=+0.3097 [+0.2893, +0.3304] |
| E4 GS excision | B | excise_TM_gs vs A_only_val | 1631 / 500 | 0.9330 [0.9182, 0.9461] | drop=-0.0195 [-0.0251, -0.0145] |
| E4 GS excision | B | excise_BOTH_gs vs A_only_val | 1631 / 500 | 0.5170 [0.4875, 0.5449] | drop=+0.3965 [+0.3738, +0.4185] |
| E4 GS excision | B | excise_BOTH_gs vs Neither_gs_both_len | 1631 / 500 | 0.8220 [0.8015, 0.8407] | drop=+0.1701 [+0.1526, +0.1895] |
| ESM-2 α sens. | A | orig_0.01_100 (α*=100) | opp 449 | 0.9822 (E3) | opp=0.9016 |
| ESM-2 α sens. | A | expanded_0.01_10000 (α*=1000) | opp 449 | 0.9840 (E3) | opp=0.9357 |
| ESM-2 α sens. | B | orig_0.01_100 (α*=100) | opp 456 | 0.9810 (E3) | opp=0.8549 |
| ESM-2 α sens. | B | expanded_0.01_10000 (α*=1000) | opp 456 | 0.9840 (E3) | opp=0.8808 |

## References
