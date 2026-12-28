---
title: "Additional file 1 (Supplementary Information): High linear-probe accuracy overstates compositional representations in protein language models: baselines, concept erasure, and structural validation of mean-pooled background-trained probes"
author: "Mamutijiang Saimaiti, Freie Universität Berlin, Fachbereich Biologie, Chemie, Pharmazie, Takustrasse 6, 14195 Berlin, Germany (Corresponding author: Mamutijiang Saimaiti; ORCID: 0009-0002-6208-058X; mamutijias02@zedat.fu-berlin.de)"
date: "December 28, 2026"
bibliography: refs.bib
csl: vancouver.csl
---

**Contents.** Notes S1–S6 (protocol provenance, deviations, baseline and LEACE specifications, cross-family replication, and OSF v2 checksums) are presented first, followed by Figures S1–S4; Tables S1–S19 (including the former main-text locality-gradient, LEACE, and evidence-hierarchy tables as Tables S15–S17, the complete 142-row enrichment table as Table S18, and the OSF-field traceability map (covering OSF v1 and OSF v2 fields plus v1 H1c and v2 meaningful-advantage items) as Table S19). All notes are grouped first (Note S1-S6), then figures (Figure S1-S4), then tables (Table S1-S19 in strict numeric order).

## Note S1. Protocol Provenance, Deviations 1–7, and Cross-Device Parity

- **Timestamp provenance:** Primary TM × SP hypotheses and primary B3 baseline rules were recorded in an internal analysis plan (local Git commit a01d15a) before embedding caching. The feature-locality gradient (CARBOHYD_Nlinked × SP, COILED × TM) and Layer-8 LEACE erasure were prospectively registered using the van den Akker et al. 25-question template [@vandenakker2021prereg] on OSF ([@osfV1Prereg]; timestamp 2026-12-25T14:24:20Z, matching OSF API date_registered to the second); public reachability was verified anonymously on 2026-12-28 (public=True, withdrawn=False, schema responses HTTP 200, and pre-registration markdown attachment download HTTP 200 with SHA-256 identical to OSF registered metadata). Full local Git commit SHAs: `a01d15a0c917554f0a19b70424a2a99edf793a21` (initial preregistration/config freeze), `166a18e986aeb5b607f216098e8573df41538f36` (TM × SP layer freeze), `54df6c4622bb57303a527dc8ef8418027182ea50` (exploratory robustness), `6bce634398b52d8a4c4aeb1af6c297ebcb4dd428` (ProtT5-XL layer freeze), and `d0375400926403e1cd6ac1d140c916c8513af549` (Ankh-base layer freeze).
- **Deviation numbering map (17 historical ledger rows ↔ 16 numbered deviations #1–#16):** numbered deviations #1–#12 map to historical rows 1–12 of the project deviation log file (historical rows retained verbatim, pre-registration not rewritten); numbered deviation #13 combines the two 2026-12-26 OSF v2 Track B historical rows (row 13: 7,580-sequence extraction scope; row 14: local Apple M2 MPS float32 platform); and deviations #14–#16, appended on 2026-12-28, are rows 15–17 covering BH-FDR non-execution, OPM-only label sourcing, and SmallCNN non-parameter-matching. Thus the historical table has 17 rows while the manuscript and SI consistently cite 16 numbered deviations.
- **Deviations #1–#7 (see Note S6 for Deviations #8–#16 of the 16-item ledger):** (1) Primary B/V1_excision (Δ_real = +0.1760 [+0.1529, +0.2015]) fell below the internal 0.20 CI-low gate and was manually overridden; A/V1_excision (CI-low 0.2314, n = 413) lay in [0.20, 0.25]. (2) Earlier internal note misdiagnosing `final_eval.py:346` (`delta_ci_low > -0.10 or delta_ci_high >= 0`) was retracted because it is logically equivalent to `(low <= 0 <= high) or (low > -0.10)`. (3) B7_no_loc_confounders, B8_hydro_window, cross-feature specificity, and dual-feature AB excision were added post-hoc without multiplicity correction. (4) oracle_span pooling was omitted from scaling/pooling runs. (5) Scaling and extra-pair extraction moved from Colab T4 (HTTP 503) to ModelScope NVIDIA A10 (PyTorch 2.13.0+cu130, transformers 5.16.1, scikit-learn 1.10.0). (6) In the locality-gradient audit (CARBOHYD_Nlinked), the pre-representative evidence audit counted 398 ECO:0000269 pure-cluster AB proteins (taking first row per cluster); applying the frozen OSF Q9 representative rule (accession == cluster_id, else lexicographically first) retained **245 matched ECO:0000269 pairs** (245/245). All manuscript claims use **245** and report both denominators alongside this provenance. **Addendum (2026-12-28 audit follow-up to Deviation #6):** while the ΔAUROC sign endpoint was verified on the realized 245/245 pairs (both probes positive vs Context), the second pre-registered H1c sub-endpoint — **bleed-tier consistency on the ECO:0000269 subset** — was NOT computed in `ext_step3_gradient.py` (the frozen code computes only AB vs Neither subset AUROC, Context AUROC, Δ, and sign_match, and writes no subset bleed row in `gradient_bleed_and_conditional.csv`). No subset bleed tier or δ = 0.01 TOST is claimed; the missing sub-endpoint is recorded here and in Table S19 and all subset results are unadjusted Q18 secondary analyses (see #14 addendum). (7) In Layer-8 LEACE direction validation, both TM (w_mean token AUROC 0.6371, cos = 0.0268) and SP (0.8640, cos = 0.0206) failed the AUROC >= 0.75 and cos >= 0.50 criteria and auto-switched to within-protein AA-matched w_res_within per OSF Q19–Q20.
- **Hashes & software environments:** Primary TM × SP splits_sha256 = `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`; Extension raw download `swissprot_2026_04_ext_coiled_carbohyd.tsv.gz` SHA-256 = `88103eeafa009aafdfaa9d7e8f4290deada0e99154851c4402db8706ac11475d`; `data/ext_splits.json` SHA-256 = `85ec7cd9c30aca077a64e54bfa4dcd9b160bba13d44d35ab46517dac8d0cf75a`. Local environment: Python 3.12.13, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.10.0, PyTorch 2.14.1, transformers 5.24.1, h5py 3.14.0, MMseqs2 18-8cc5c.
- **Cross-machine parity:** Layer-8 LEACE Colab T4 (torch 2.14.1+cu130, transformers 5.24.1, scikit-learn 1.10.0) vs local M2 MPS on direction validation: exact **Δ = +0.0000** across all metrics for both TM and SP. Split-forward logits (L0–L8 then L9–L33) matched full forward with max_abs_diff = 0.000e+00. ModelScope A10 vs T4 (650M, 10 sequences): L8 max_abs_diff = 3.815e-05, min_cos_sim = 0.99999982; L33 max_abs_diff = 3.815e-06.

## Note S2. Exact Baseline Specifications, ECO Audit, and Matching Stability

- **B8_hydro_window (10-D, post-hoc; frozen before its own held-out evaluation):** [kd19_max, kd19_top3_nonoverlap, n_nonoverlap_windows_gt_1p6, rel_pos_max_w19, nt30_mean_kd, nt35_max_hcore9, nt10_KR_frac, c15_35_AGST_frac, nt30_minus_rest_kd, log_len], fit via 5-fold cluster-grouped CV (alpha = 0.01).
- **Extension 4-tier ladder:** Floor = 20-D amino-acid frequencies; Motif = sequon count/density + N-X-T ratio (CARBOHYD_Nlinked), heptad a/d hydrophobic window (COILED), KD window (TM/SP); Context = Motif + positional/charge/length statistics (37-D for CARBOHYD_Nlinked, strictly excluding SP/TM/localization annotations; 28-D with 3.5-period Fourier harmonics for COILED); Skyline = annotation-keyword upper ceiling (reference only).
- **Evidence-code audit & N-linked filter:** Clean 452,500-protein rates (ECO:0000255 predicted / ECO:0000269 experimental): for COILED, 11,555/12,057 (95.84%) and 97/12,057 (0.80%) among denominator n = 12,057 clean coiled-coil positive proteins within the 452,500 clean Swiss-Prot universe (denominator = 12,057 coiled positives, not all 452,500); in pure-cluster coiled-coil AB positive proteins, 397/409 (97.07%) and 5/409 (1.22%) with denominator n = 409 positive proteins (triggering evidence-gate demotion). For the other clean-cohort rates (all denominators are clean feature-positive proteins within the 452,500 clean Swiss-Prot universe): CARBOHYD_Nlinked 92.91% / 8.40% (24,698/26,584 ECO:0000255 and 2,233/26,584 ECO:0000269 among denominator n = 26,584 clean CARBOHYD_Nlinked-positive proteins; raw 28,329 → 27,311, clean 27,533 → 26,584); TM 91.84% / 0.99% (58,917/64,152 and 637/64,152, denominator n = 64,152 clean TM-positive proteins); SP 78.49% / 9.24% (30,916/39,390 and 3,639/39,390, denominator n = 39,390 clean SP-positive proteins). Separately, within the 1,658-protein pure-cluster TM × SP AB test cohort (denominator n = 1,658 proteins per feature annotation): TM annotations lacked experimental ECO:0000269 in 1,644/1,658 (99.2% / 99.16%) and SP annotations in 1,580/1,658 (95.3% / 95.30%), whereas the non-ECO:0000269 lack must not be conflated with ECO:0000255 predicted evidence, which numbered 1,606/1,658 (96.86%) for TM and 1,468/1,658 (88.54%) for SP. Annotations carrying ECO:0000269 were 14/1,658 (0.84%) for TM and 78/1,658 (4.70%) for SP; a single annotation can carry multiple ECO codes, so ECO:0000255 and ECO:0000269 fractions are non-exclusive and do not sum to 100%. These denominators must not be merged with the clean-cohort or coiled-coil AB rates. Mixed-cluster exclusions removed 21.62% (TM × SP), 35.54% (COILED × TM), and 45.20% (CARBOHYD_Nlinked × SP) of clean AB proteins.
- **Primary TM × SP B3 cosine & 20-order greedy matching stability:** Full-set B3 cosine L8 (trainval n = 7,500: mean = 0.9617, >0.99 = 1.31%; test_AB n = 2,158: mean = 0.9586). 20-order random greedy caliper matching: AB vs Neither n = 443–446, A = 0.9818 ± 0.0006, B = 0.9756 ± 0.0014; AB vs B_only A = 0.8961 ± 0.0044; AB vs A_only B = 0.8617 ± 0.0042.
- **Randomization & convergence:** Label-shuffled B6 (200 draws) averaged 0.5003 (A) and 0.5010 (B); Hewitt & Liang full-pipeline cluster label-shuffle B6 selectivity 0.4831 (A) and 0.4842 (B; mean permuted AUROCs 0.5003/0.5010). Separately, Table S7 locality perm200_selectivity rows come from `ext_step3_gradient.py` with sequence-level permutation of training labels at frozen alpha and max_iter=300 (no convergence check logged) scored on val_holdout; for CARBOHYD A the mean permuted AUROC was 0.5213 (SD 0.0297), an unresolved null-distribution anomaly flagged in Table S7 whose 0.4487 difference is treated as descriptive QC only. TM × SP full AB vs Neither MCC at frozen thresholds: A = 0.9049, B = 0.7757.

## Note S3. LEACE Erasure Formulation and Extension Controls

Closed-form **LEACE** [@belrose2023leace] constructs the minimal-distortion oblique projection $P$ zeroing the cross-covariance $\Sigma_{XZ}$ between layer-8 token representations $X \in \mathbb{R}^{1280}$ and binary residue labels $Z \in \{0,1\}$. Post-erasure cross-covariance norm equaled 0.0 for both TM (9,566 train / 7,164 val tokens) and SP (9,452 train / 7,072 val tokens). Dose scaling applies $X' = X + \alpha(P(X) - X)$ at layer 8 across $\alpha \in \{0, 0.5, 1.0, 1.5, 2.0\}$. Complete dose–response and random-direction null distributions appear in Table S8. **The canonical α=1.0 interval is the `erasure_summary.csv` interval reported in Table S16 and Fig. 3b error bars; the `erasure_dose_response.csv` interval in Table S8 (α=1.0 LEACE rows marked sens. CI) and Fig. 3a shaded bands is a sensitivity interval, not an independent bootstrap.** Point estimates are identical, but the intervals are NOT independent: they are sensitivity intervals drawn later/earlier in the same shared bootstrap RNG stream. Both outputs come from `ext_step4_erasure.py::summarize_erasure` with one shared np.random.default_rng(742) stream (seed = 742 = MAIN_SEED 42 + 700, n = 2,000 paired cluster-bootstrap draws) advancing through feature and method/dose loops in fixed order: features iterate in sorted order (SP then TM); within each feature, methods iterate in fixed order (LEACE first, then Rank-1): for each method, the dose loop over ALPHAS[1:] = [0.5, 1.0, 1.5, 2.0] consumes 4 draws and that method's summary α=1.0 endpoint draw immediately follows as the 5th bootstrap call of that method block (so the LEACE summary draw precedes all four Rank-1 dose draws; prior-feature draws also advance the stream). Consequently, within the same method block, the α=1.0 dose-loop row (2nd draw of the block) and the α=1.0 summary endpoint (5th draw of the block) receive distinct sequential Monte Carlo draws. Exact α=1.0 endpoint comparison (mean; canonical 95% CI vs sensitivity 95% CI): SP w_res mean -0.01010, canonical [-0.01627, -0.00363] vs sensitivity [-0.01658, -0.00399]; TM mean 0.00149, canonical [-0.00286, 0.00599] vs sensitivity [-0.00281, 0.00563]. Input files are `checkpoint_TM.csv` (SHA-256 `59e85c9c67a0aad77093668fb345c4c3d4b25668d4ca7a6d629fd5eed3705d20`) and `checkpoint_SP.csv` (SHA-256 `5ccd2645acbd9f880d719c1cd294221a4d586e69e737085da6358192a1364c8f`), script `ext_step4_erasure.py` (SHA-256 `756e6ed131d4072449fd1b0267bbe94943a02846e4a9ea50915095b2fe860a50`), and git archive commit `9101dee6e0244a51364d42eff07a968047d71501`. The original script recorded no run_id field in outputs, so ERASE-SENS-742-bca038d1004c is a deterministic post-hoc provenance locator computed from script hash + checkpoint hashes + seed 742 + draw order, not an original logged run ID. Complete locality-gradient confounding controls (span_frac, residue-level probes, online MDL, 5-seed stability, 5-fold CV) appear in Table S7.

- **Extension code-audit verification (`ext_step3_gradient.py`, `ext_step4_erasure.py`):** In `ext_step3_gradient.py`, MAIN and all four baseline tiers share identical `exp.run_probe()` 5-fold StratifiedGroupKFold selection and paired cluster-bootstrap draws; CARBOHYD_Nlinked Context (37-D) strictly excludes SP, TM, and localization annotations. In the secondary COILED × TM 5-fold CV sensitivity check, alpha was fixed at 100.0 (ESM-2) and 1.0 (Context), and span_frac_adjusted_probe adds the annotated span_frac strictly as a diagnostic dilution covariate rather than a predictive baseline. In `ext_step4_erasure.py`, closed-form binary LEACE (`fit_leace_binary`) and all direction vectors (w_res_within, w_hydro, w_perm, w_resid) are fit strictly on trainval tokens (400 proteins; zero cluster overlap with val_holdout), while erasure evaluation runs strictly on held-out val_holdout clusters (n = 500 TM / n = 495 SP); saved checkpoints (`checkpoint_TM.csv`: 27,500 rows; `checkpoint_SP.csv`: 27,225 rows) reproduce `erasure_summary.csv`, `erasure_dose_response.csv`, and `erasure_random_controls.csv` identically (0.00e+00 discrepancy).

## Note S4. Cross-Family Replication: ProtT5-XL-U50 Protocol and Verification

- **Temporal freeze & protocol (`stage9_prereg_t5.md`):** This ProtT5-XL-U50 replication uses **locally timestamped pre-specified endpoints** (no external OSF timestamp prior to analysis; any subsequent OSF upload is a post-analysis archive). Prior to downloading or extracting ProtT5-XL weights, `stage9_prereg_t5.md` was committed (a7958dc); pipeline code and T1–T5 tests were committed (e5da533); main.trainval layer selection froze **A = L6/24 (alpha = 1000, CV 0.9803) and B = L6/24 (alpha = 100, CV 0.9864)** and was committed (6bce634) strictly before test_AB evaluation.
- **Tokenizer & T1–T5 verification (`results/stage9_t5/tests.txt`):** `T5Tokenizer(legacy=True)` with [UZOB] -> X, space-separated residues, trailing </s> only (`sentencepiece==0.2.3`, `protobuf==7.37.1`, Deviation #8). T1 (100/100 exact IDs), T2 (max_abs_err = 0.000e+00), T3 (CPU vs MPS fp32: max_abs_diff <= 1.221e-04, min_cos >= 0.99999988; truncation L6/L12/L24 exact 0.000e+00), and T4 (zero NaN/all-zero, 1024-D, `load_h5_aligned` exact) passed. T5 (ESM-2 20-seq local Apple M2 CPU fp32 vs Colab T4 CUDA fp32 reference cache) **failed** the strict atol=1e-5 assertion on L8–L33 (max_abs_diff = 1.192e-05 to 1.984e-04; passing only at L0 = 1.490e-08) due to cross-device fp32 kernel rounding, and was **explicitly accepted (not passed)** after verifying min_cos >= 0.99999964 (Deviation #9); future cross-device regression protocols should pre-specify 1e-3 or cosine tolerances.
- **Colab T4 fp16 -> fp32 safety fallback (`parity_t4_vs_mps_fp32.json`):** Running float16 on Tesla T4 triggered NaN/Inf overflow on unnormalized intermediate layers L12 and L18 (while L24 post-norm stayed finite); our automated gate immediately fell back to float32 (max_abs_diff = 2.980e-08 L0, 7.629e-06 L6, 6.104e-05 L12, 1.221e-04 L18, 2.291e-07 L24; min_cos >= 0.99999988 vs local M2 MPS fp32).
- **Scope of FULL_REPLICATION, matched alpha grid & post-hoc 5-seed stability:** See Table S9 (E1–E4, bleed, cos(w_A, w_B) = 0.3283, exploratory ESM-2 expanded alpha grid). The pre-specified FULL_REPLICATION rule checks only E2 and E4 (confirming the audit findings, including 90.2% Probe A bleed). Under the matched expanded alpha grid ({0.01..10000}), ESM-2 (0.9357 TM, 0.8808 SP) outperforms ProtT5-XL (0.8990 TM, 0.8712 SP). **Post-hoc** 5-seed test_AB stability (not part of the pre-specified §5 decision rule): Probe A E3 0.9867–0.9873 (SD = 0.0003) / E1 0.8687–0.8897 (SD = 0.0076); Probe B E3 0.9775–0.9818 (SD = 0.0019) / E1 0.9059–0.9146 (SD = 0.0034). Direct GS-edit artifact AUROC on Neither alone was 0.5362/0.4800 (A) and 0.3300/0.3817 (B), confirming no positive GS-artifact inflation.

## Note S5. Additional Model Family (Ankh-base), SmallCNN, Residue Readout, and Failure Modes

- **Ankh-base (`ElnaggarLab/ankh-base` @ d99cb6b9 [@elnaggar2023ankh]):** Loaded via `PreTrainedTokenizerFast` using `tokenizer.json` to prevent synthetic <unk> injection in transformers 5.24.1. Because unnormalized L36 hits 406,842 (> fp16 max 65,504), full extraction ran in float32 on Colab T4 (rel_diff <= 2.78e-6, min_cos >= 0.99999982 vs M2 MPS). Local Git commits froze prereg (2a1ca5b), tokenizer tests (cb5b6b0), and main.trainval-selected layers (d037540: A = L12/48, B = L24/48). Post-hoc 5-seed SD: A E3 = 0.0008 / E1 = 0.0039; B E3 = 0.0009 / E1 = 0.0088. Full metrics in Table S10.
- **SmallCNN, Residue Readout, Cross-Direction LEACE, and Error Analysis:** All four post-hoc analyses targeted TM × SP with strict main.trainval fitting and zero tuning on test_AB (Tables S11–S13, Figure S4). On SmallCNN (3,065 params), deterministic seed-42 refit parity matched across runs (0.9894 / 0.9899 point estimates; distinct from the five-seed mean ± SD 0.9889 ± 0.0008 / 0.9897 ± 0.0005 reported in Table S11); C denotes `Conv1d` output channel width (C = 8 selected on trainval OOF AUROC over C ∈ {4, 8}, not a regularization parameter), and the archived `run_record.json` note string (parameter-matched from the pre-execution plan) is a legacy pre-run label retained unaltered in frozen metadata and superseded by Deviation #16 (see Note S6 and Table S19). Cross-direction LEACE in Table S12 applied full erasure dose α_erasure = 1.0 with cross-direction probe regularization α_reg = 100 or 1,000 (a100/a1000 grid keys). Residue-level L8 extraction verified exact 0.000e+00 truncation parity (38,095 TM / 31,576 SP tokens; cross-protein cos(w_mean, w_res_cross) = 0.2659 / 0.2506, distinct from within-protein AA-matched cos(w_mean, w_res_within) = 0.0268 / 0.0206). Sequence-level cross-direction LEACE drove post-erasure cross-covariance to <= 9.5e-15.

## Note S6. OSF v2 Track B Protocol, Checksums, and Extended Deviation Ledger (Nos. 8–16)

- **Public registration:** OSF v2 [@osfV2Prereg] (2026-12-26T09:10:36Z; anonymous registrations API public=True and schema responses HTTP 200, verified 2026-12-28). `indep_sequences.tsv` SHA-256 = `39331558fc21eb9806af70348551fd12ac427b3b47b3ad285144104bacd430d1`; `indep_cohorts.json` SHA-256 = `570e6d03b5670ab331a4a6f731c072da38a99356286333265ff4743405a5a673`; raw UniProt-PDB TSV SHA-256 = `78dec560dc5c8bc7a9c0b28710127f44f92ec75f80c130946d7c1887a160010e`.
- **Deviations #8–#16 summary (mapping to 17 historical ledger rows):** numbered #8–#12 map to historical rows 8–12; #13 merges historical rows 13 and 14 (the 7,580-sequence extraction scope and local Apple M2 MPS platform rows from 2026-12-26); and #14–#16 are new rows 15–17 appended on 2026-12-28 (see Note S1 for the complete #1–#16 ↔ 17-row map). (#8) Added `sentencepiece==0.2.3` and `protobuf==7.37.1` for ProtT5-XL; (#9) ProtT5-XL moved to Colab T4 float32 after fp16 L12/L18 overflow; (#10) ProtT5-XL B1_length aligned to 2-D `make_length_features` and SignalP 6.0 backbone erratum fixed (ProtBERT); (#11) Post-hoc TM × SP extensions (SmallCNN, error analysis, cross-direction LEACE, residue readout) and OSF v2 prep logged separately; (#12) Ankh-base `tokenizer.json`, mandatory float32 (L36 = 406,842), and rel_diff <= 2.78e-6 cross-device tolerance accepted; (#13) OSF v2 Track B extracted/evaluated the exact 7,580-sequence union (100% of matched cohorts and P4 disagreements, omitting redundant raw 4k–6k negative pools) on local Apple M2 MPS float32 (after Colab T4 returned HTTP 503 three times; truncation max_abs_diff = 0.000e+00 on all three models).
- **#14 (BH-FDR secondary non-execution and frozen Holm family boundaries; expanded by 2026-12-28 addendum to cover OSF v1 explicitly):** BOTH OSF v1 and OSF v2 specified BH-FDR for secondary analyses and neither executed it. Earlier revision text disclosed only OSF v2; the addendum dated 2026-12-28 corrects that incomplete disclosure without altering any frozen p-value or original registration. For **OSF v1**, Q18 and field 72-55 explicitly list five secondary categories under BH-FDR (q = 0.05): Floor/Motif/Skyline contrasts, conditional/opposing bleed tests, residue-level probes, 5-fold CV sensitivity checks, and the ECO:0000269 subset. Unlike v2, category membership WAS enumerated in v1 Q18, so non-enumeration cannot justify v1 non-execution. The reason exact q values are not back-filled post-results is that frozen v1 secondary CSVs (`gradient_controls_and_sensitivity.csv`, `gradient_bleed_and_conditional.csv`) do not persist raw bootstrap p-values for those contrasts (only AUROCs, CIs, and Δs; raw p_two_sided_raw was saved only for the 4 primary Holm tests in `gradient_primary_summary.csv`), so exact q-values cannot be reproduced from frozen files without new post-results resampling, and choosing retrospective test groupings within Q18 categories would be data-dependent. All v1 Q18 secondary contrasts (flagged in Tables S7 and S15, including the ECO:0000269 subset) are therefore downgraded to exploratory and unadjusted; the four primary Holm tests are unaffected. For **OSF v2**, fields 72-49 and 72-55 specify Holm for P1/P2 (vs B8 and SmallCNN) and BH-FDR for secondary analyses, but do not unambiguously enumerate BH-FDR family membership/m or per-cohort versus pooled Holm m. The frozen script pooled matched PLM rows per file: m = 12 in `p1_opposing.csv` and m = 44 in `p2_background_tost.csv` for p_vs_B8_holm and p_vs_SmallCNN_holm, with raw columns retained. Frozen bootstrap raw p = 2 min(k_le0, k_ge0)/2000 (non-zero increment 0.001, exact 0.0 when zero tail resamples, no plus-one correction), and Holm preserves 0.0; reported 0.0 values are verbatim frozen entries. P3 bleed, P4, B2, post-hoc SmallCNN comparisons outside frozen columns, and other exploratory contrasts are unadjusted exploratory. Equivalence is governed solely by inclusive TOST 90% CI bounds on n≥400 cohorts.
- **OSF v2 meaningful advantage evaluation (fields 72-49/72-51: Δ ≥ 0.02 and 95% CI lower > 0.005) and H1c bleed-tier omission:** The Δ ≥ 0.02 and 95% CI lower > 0.005 rule was omitted from main-text reporting in earlier drafts and is now evaluated directly from frozen `p2_background_tost.csv` columns delta_vs_SmallCNN, dCNN_ci95_lo, and dCNN_ci95_hi (presentation-only evaluation of archived estimates, no new model runs). On C1 (OPM TM vs PDB Neither) versus SmallCNN, the four PLM results are: ESM-2 α≤100: Δ=+0.0188 [95% CI +0.0085, +0.0304], Holm p=0.036, meaningful advantage=NOT MET; ESM-2 α=1,000: Δ=+0.0266 [95% CI +0.0164, +0.0380], Holm p=0.0, meaningful advantage=MET; ProtT5-XL: Δ=+0.0181 [95% CI +0.0071, +0.0301], Holm p=0.036, meaningful advantage=NOT MET; Ankh-base: Δ=+0.0135 [95% CI +0.0041, +0.0239], Holm p=0.203, meaningful advantage=NOT MET. Only 1 of 4 PLMs (expanded ESM-2 α = 1,000) meets the rule against SmallCNN; versus B8 on C1 all four PLMs meet it (Δ 0.0318–0.0449 with 95% CI lower bounds 0.0209–0.0334). Also recorded with the #6 addendum (Note S1), OSF v1 H1c's subset bleed-tier endpoint was not executed by `ext_step3_gradient.py` and is reported as missing rather than inferred.
- **#15 (OPM-only label sourcing; PDBTM unused):** `scripts/prep_pdbtm_opm.py` implemented OPM pagination and bulk classification in execute_build (type_id / classtype_id filtering excluding monotopic entries and PDB-to-UniProt mapping), whereas for PDBTM it implemented only a single-entry XML reachability check (PDBTM REST API endpoint for entry 1u19.xml) in dry_run() and did not implement validated bulk membrane-type filtering or UniProt cross-reference mapping in execute_build. Executing OPM-only avoided unvalidated PDBTM-to-UniProt mapping before the 2026-12-26 OSF v2 benchmark window. This discrepancy with OSF v2's OPM/PDBTM wording is a code-level scope limitation documented post-results on 2026-12-28 (no contemporaneous justification claimed). Label/sample impact: 0 labels in the independent benchmark derive from PDBTM and the TM structural positive pools are 100% OPM-derived (e.g., C1 OPM TM n = 866 matched pairs; C3_OPP OPM TM pool with 928 matched pairs from 1,037 raw positives). The counterfactual effect of adding PDBTM (additional TM candidates, overlap with OPM, or changes in AUROC/TOST outcomes) was **not computed** and is unquantified because it would require building and evaluating a new independent cohort, outside this no-new-experiment revision's scope. Raw p-values are unchanged.
- **#16 (SmallCNN non-parameter-matching):** OSF v2 described a parameter-matched small 1D-CNN, whereas executed SmallCNN has 3,065 parameters versus 1,281 for the ESM-2 linear probe (~2.39×, ~2.4×), and versus 1,025 ProtT5-XL (~2.99×) and 769 Ankh-base (~3.99×). SmallCNN was introduced post-hoc; C is the `Conv1d` output channel width (channels), not regularization, and hyperparameter selection maximized 5-fold `StratifiedGroupKFold` OOF AUROC on main.trainval (4,000 sequences per probe) over C ∈ {4, 8} and weight_decay ∈ {1e-4, 1e-3, 1e-2} (fold seeds 42–46, selection seed rule 42 + fold_index, first in grid order on exact ties). C = 4 (1,533 parameters, closer to 1,281) was in the grid, but C = 8 (3,065 parameters, weight_decay = 1e-3, OOF AUROC 0.9794 A / 0.9693 B) won on trainval OOF AUROC and was retained to avoid tuning on test_AB. MCC-optimal OOF thresholds were frozen before test evaluation and final models refit on full main.trainval with seed 42; seeds 0–4 were used only for stability assessment under the frozen configuration, never for hyperparameter selection. Non-parameter-matching implication: SmallCNN comparisons cannot isolate pretraining from model capacity alone, and SmallCNN comparisons are confirmatory only within the pre-specified P2 TOST equivalence scope (gated on C2 by TOST δ = 0.01 and the n≥400 precision rule), appear in the frozen OSF v2 P1/P2 Holm columns p_vs_SmallCNN_holm (file-pooled m = 12 in P1 and m = 44 in P2, reported alongside raw p_vs_SmallCNN per Deviation #14), and are exploratory and unadjusted outside those scopes (e.g., P3 bleed, P4 contrasts, and post-hoc TM × SP SmallCNN comparisons). Archived `results/stage10_small_cnn/run_record.json` field note still contains the pre-execution plan label Post-hoc parameter-matched supervised one-hot 1D-CNN baseline...; this note string is legacy pre-run metadata retained unaltered in the frozen JSON and superseded by the Deviation #16 disclosure in this manuscript and Note S6 (so a reader inspecting the repository JSON finds the discrepancy explained). Table S19 maps #14–#16 to OSF v2 fields, manuscript statements, and executed scripts; Table S19 additionally maps the OSF v1 BH-FDR and H1c sub-endpoint omissions and the OSF v2 meaningful-advantage evaluation; complete cohort results appear in Table S14.

![Fig. S1. Primary TM × SP leakage and confounder controls: doubly-filtered nearest-neighbor strata using MMseqs2 (-s 7.5, query coverage ≥ 0.5; panel a), full held-out AB vs optimal 1:1 50/50 length-matched subset (n = 462 pairs; panel b comparing MAIN and B8 with a zoomed inset covering 0.945–1.00; length-only B1 omitted from panel b to keep the high-AUROC range legible), and split-scheme comparison (panel c).](figures/fig2_leakage_controls.png)

![Fig. S2. Exploratory ESM-2 model scaling across 8M–650M parameters (8M exceeds 650M on TM; panel a, y-axis shown from 0.94; error bars are 95% CIs from model_sizes.csv matching Table S5), 650M layer profile (panel b), and Layer-8 pooling alternatives with an untuned MLP-128 reference (panel c; NT-70 denotes N-terminal 70-aa mean pooling from n_term_70, and CLS denotes the class-token readout cls, which is not selected for the primary mean-pooled probes).](figures/fig3_robustness_scaling_layers_poolings.png)

![Fig. S3. Exploratory B8 hydropathy comparison across feature pairs (panel a: blue circles = MAIN passing rows with 95% CI, brown squares = MAIN on the transfer-fail row, dark diamonds = original B8 hydropathy AUROC; for Zn(2+)-binding TM only, the open cross and callout additionally mark the inverted B8 value 1−B8 = 0.669 alongside the raw B8 diamond 0.331, matching Table S6) and 5-fold cluster-grouped CV depth ordering across primary TM/SP and exploratory A-probe scans (panel b).](figures/fig4_extra_feature_pairs.png)

![Fig. S4. Post-hoc biological error analysis on TM × SP (ESM-2 layer-8 probes; enrichment statistics in Tables S13 and S18). Okabe-Ito blue marks True Negatives / TM probe FN and vermillion marks False Positives / SP probe FN, with redundant line-style and hatch cues. a SP-only Probe A false-positive hydrophobicity scatter with solid (TN) and dashed (FP) 2D KDE contours drawn at true 50% and 80% highest-density probability-mass levels (panel a; KD cutoff 1.6 dotted). b TM-only Probe B false-positive first-TM-start density curves; the vertical line at 50 aa is a position reference on the first-TM start coordinate, not the Table S13 TM-length/annotation signal-anchor proxy (panel b). c Within-group ESM-2 false-negative rates (%) on AB proteins by topology (TM = 1, n = 1,313 vs TM ≥ 2, n = 345) and taxonomic domain (Euk n = 1,308, Bact n = 137, Arch n = 17, Vir n = 196; sums = 1,658), with every bar labeled (panel c). Note Table S13's 36.41% vs 18.73% reports composition shares within FN/non-FN sets, whereas panel c plots within-group rates (e.g., SP probe FN 9.44% vs 20.58% for TM = 1 vs TM ≥ 2).](figures/fig_error_cases.png)

**Table S1.** Complete TM × SP baseline panel on matched val_holdout (500 vs 500, prev.=0.50) and the held-out test_AB cohort (1,658 AB vs 500 Neither, prev.=0.768; held out from fitting/threshold selection but subsequently reused for post-hoc extensions, OSF v2 field 72-46; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization). Rows below the midrule additionally give exact 95% CIs for primary ESM-2 opposing and matched excision comparisons and every ESM-2/B8/B2 point plotted in Fig. 1b and Fig. 1c so figure values can be verified verbatim; '—' marks AUPRC/TPR/alpha fields not archived in those summary files. For the Exc. both arm, symmetric-edited B2 uses the symmetric Both-GS-edited Neither negative group (0.5798 TM, 0.5875 SP), while untouched ESM-2 uses Neither_final_neg; opposing arms use B_only_val (Probe A) or A_only_val (Probe B) negatives.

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
| Opposing AB vs SP-only (50/50) | A | MAIN_esm2_650M | 0.9016 [0.8798, 0.9208] | — | TPR@1% = 0.1470 | — | — |
| Opposing AB vs SP-only (50/50) | A | B8_hydro_window | 0.8156 [0.7874, 0.8440] | — | — | — | — |
| Opposing AB vs TM-only (50/50) | B | MAIN_esm2_650M | 0.8549 [0.8289, 0.8786] | — | TPR@1% = 0.1535 | — | — |
| Opposing AB vs TM-only (50/50) | B | B8_hydro_window | 0.7629 [0.7319, 0.7947] | — | — | — | — |
| Excise BOTH matched 50/50 | A | MAIN_esm2_650M (GS-edited Neither) | 0.6046 [0.5663, 0.6415] | — | — | — | — |
| Excise BOTH matched 50/50 | B | MAIN_esm2_650M (GS-edited Neither) | 0.7733 [0.7435, 0.8025] | — | — | — | — |
| Fig. 1b bleed (α=1,000) | A | ESM-2 L8 seq_mean_a1000 | 0.9174 [0.8969, 0.9360] | — | — | — | — |
| Fig. 1b bleed (B8) | A | B8_hydro_window | 0.9099 [0.8908, 0.9291] | — | >thr = 65.8% | — | — |
| Fig. 1b bleed (α=1,000) | B | ESM-2 L8 seq_mean_a1000 | 0.8808 [0.8587, 0.9018] | — | — | — | — |
| Fig. 1b bleed (B8) | B | B8_hydro_window | 0.7511 [0.7197, 0.7815] | — | >thr = 48.4% | — | — |
| Fig. 1c (ESM-2 untouched Neg) | A | Orig. AB vs Neither (n=1631/500) | 0.9820 [0.9723, 0.9903] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | A | Sham GS vs Neither (n=1631/500) | 0.9836 [0.9746, 0.9911] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | A | Exc. both vs Neither (n=1631/500) | 0.8229 [0.7979, 0.8449] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | A | Orig. AB vs Opp. (n=1631/500) | 0.9041 [0.8886, 0.9194] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | A | Exc. target vs Opp. (n=1631/500) | 0.5255 [0.4955, 0.5562] | — | — | — | — |
| Fig. 1c (ESM-2 sym-edited Neg) | A | Sham GS vs Neither (sym) [neg=neither_gs_sp_len] (n=1631/500) | 0.9833 [0.9747, 0.9903] | — | — | — | — |
| Fig. 1c (ESM-2 sym-edited Neg) | A | Exc. both vs Neither (sym) [neg=neither_gs_both_len] (n=1631/500) | 0.6690 [0.6402, 0.6962] | — | — | — | — |
| Fig. 1c (B2) | A | Orig. AB vs Neither (B2) (n=1631/500) | 0.7911 [0.7700, 0.8119] | — | — | — | — |
| Fig. 1c (B2 sym-edited Neg) | A | Exc. both vs Neither (B2 sym) (n=1631/500) | 0.5798 [0.5521, 0.6076] | — | — | — | — |
| Fig. 1c (B2) | A | Orig. AB vs Opp. (B2) (n=1631/500) | 0.7016 [0.6758, 0.7264] | — | — | — | — |
| Fig. 1c (B2) | A | Exc. target vs Opp. (B2) (n=1631/500) | 0.5087 [0.4758, 0.5394] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | B | Orig. AB vs Neither (n=1631/500) | 0.9821 [0.9746, 0.9883] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | B | Sham GS vs Neither (n=1631/500) | 0.9848 [0.9779, 0.9905] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | B | Exc. both vs Neither (n=1631/500) | 0.8900 [0.8720, 0.9062] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | B | Orig. AB vs Opp. (n=1631/500) | 0.8970 [0.8805, 0.9124] | — | — | — | — |
| Fig. 1c (ESM-2 untouched Neg) | B | Exc. target vs Opp. (n=1631/500) | 0.7096 [0.6828, 0.7351] | — | — | — | — |
| Fig. 1c (ESM-2 sym-edited Neg) | B | Sham GS vs Neither (sym) [neg=neither_gs_sp_len] (n=1631/500) | 0.9833 [0.9747, 0.9903] | — | — | — | — |
| Fig. 1c (ESM-2 sym-edited Neg) | B | Exc. both vs Neither (sym) [neg=neither_gs_both_len] (n=1631/500) | 0.6690 [0.6402, 0.6962] | — | — | — | — |
| Fig. 1c (B2) | B | Orig. AB vs Neither (B2) (n=1631/500) | 0.7911 [0.7700, 0.8119] | — | — | — | — |
| Fig. 1c (B2 sym-edited Neg) | B | Exc. both vs Neither (B2 sym) (n=1631/500) | 0.5798 [0.5521, 0.6076] | — | — | — | — |
| Fig. 1c (B2) | B | Orig. AB vs Opp. (B2) (n=1631/500) | 0.5168 [0.4861, 0.5461] | — | — | — | — |
| Fig. 1c (B2) | B | Exc. target vs Opp. (B2) (n=1631/500) | 0.5083 [0.4771, 0.5379] | — | — | — | — |

**Table S2.** Validation-only single-feature sequence interventions (V1–V4) and post-hoc filler/donor controls on TM × SP (truncated L8 650M). *B/V1_excision failed the internal 0.20 CI-low stop rule (0.1529) and was manually overridden; A/V1_excision (CI-low 0.2314, n=413) fell inside [0.20, 0.25]. Shuffled V2 TM donors reproduced 100% of intact insertion boost (Δ=−0.0032); shuffled SP donors retained ≈70% (Δ=+0.1341).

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

**Table S3.** Five-seed AUROC and TPR@1% evaluated on the held-out TM × SP test_AB cohort (frozen layer 8; test_AB is reused across post-hoc analyses and is not an unseen one-time set). Every metric shown in this table is measured on test_AB, which has zero cluster overlap with main.trainval and is therefore independent of layer selection. Separately, the internal validation split (val_holdout, used during each seed's internal fitting/threshold workflow and not the source of the scores tabulated here) overlapped main.trainval clusters by 1,184–1,218 of 1,500 sequences (78.9%–81.2%).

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

**Table S5.** Exploratory ESM-2 scaling (8M–650M), 650M layer scan (L0–L33), L8 pooling alternatives, and single untuned MLP-128 reference on TM × SP. For the Layer scan rows, 'trainval CV AUROC' is the actual 5-fold StratifiedGroupKFold main.trainval selection metric (L8 = 0.9795 TM / 0.9863 SP, exceeding L16 = 0.9780 / 0.9828), whereas 'val_holdout AUROC' is a separate descriptive post-hoc validation score on which L16 SP (0.9862) slightly exceeded L8 (0.9852) and was not used to select the frozen layer. Pooling rows likewise show val_holdout scores, not CV selection scores.

| Analysis | Probe | Setting | trainval CV AUROC | val_holdout AUROC | test_AB AUROC [95% CI] | TPR@1%FPR / Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Model size | A | 650M (L8) | — | 0.9834 | 0.9822 [0.9727, 0.9906] | TPR@1%=0.3667; cos=0.362 |
| Model size | B | 650M (L8) | — | 0.9852 | 0.9810 [0.9736, 0.9873] | TPR@1%=0.5694; cos=0.362 |
| Model size | A | 8M (L2) | — | 0.9826 | 0.9891 [0.9823, 0.9944] | TPR@1%=0.7690; cos=0.416 |
| Model size | B | 8M (L2) | — | 0.9865 | 0.9763 [0.9679, 0.9833] | TPR@1%=0.6671; cos=0.416 |
| Model size | A | 35M (L3) | — | 0.9826 | 0.9863 [0.9797, 0.9919] | TPR@1%=0.6321; cos=0.427 |
| Model size | B | 35M (L3) | — | 0.9891 | 0.9812 [0.9734, 0.9877] | TPR@1%=0.6538; cos=0.427 |
| Model size | A | 150M (L8) | — | 0.9858 | 0.9829 [0.9744, 0.9899] | TPR@1%=0.4125; cos=0.440 |
| Model size | B | 150M (L8) | — | 0.9887 | 0.9789 [0.9709, 0.9862] | TPR@1%=0.6707; cos=0.440 |
| Layer scan | A | 650M L0 | 0.8541 | 0.8580 | 0.7491 [0.7255, 0.7716] | TPR@1%=0.0899 |
| Layer scan | A | 650M L8 | 0.9795 | 0.9834 | 0.9822 [0.9727, 0.9906] | TPR@1%=0.3667 |
| Layer scan | A | 650M L16 | 0.9780 | 0.9804 | 0.9744 [0.9640, 0.9835] | TPR@1%=0.3179 |
| Layer scan | A | 650M L25 | 0.9753 | 0.9780 | 0.9769 [0.9667, 0.9852] | TPR@1%=0.3233 |
| Layer scan | A | 650M L33 | 0.9773 | 0.9819 | 0.9831 [0.9739, 0.9907] | TPR@1%=0.4077 |
| Layer scan | B | 650M L0 | 0.7681 | 0.7905 | 0.7832 [0.7570, 0.8060] | TPR@1%=0.0386 |
| Layer scan | B | 650M L8 | 0.9863 | 0.9852 | 0.9810 [0.9736, 0.9873] | TPR@1%=0.5694 |
| Layer scan | B | 650M L16 | 0.9828 | 0.9862 | 0.9667 [0.9551, 0.9771] | TPR@1%=0.2304 |
| Layer scan | B | 650M L25 | 0.9821 | 0.9816 | 0.9571 [0.9430, 0.9693] | TPR@1%=0.1840 |
| Layer scan | B | 650M L33 | 0.9837 | 0.9849 | 0.9681 [0.9574, 0.9768] | TPR@1%=0.3510 |
| Pooling (L8) | A | mean_main | — | 0.9834 | 0.9822 [0.9727, 0.9906] | Δ=+0.0000 (main) |
| Pooling (L8) | A | cls | — | 0.9839 | 0.9850 [0.9779, 0.9909] | Δ=+0.0027 (not rec.) |
| Pooling (L8) | A | n_term_70 | — | 0.9843 | 0.9805 [0.9725, 0.9876] | Δ=-0.0017 (alt) |
| Pooling (L8) | A | max | — | 0.9793 | 0.9721 [0.9643, 0.9794] | Δ=-0.0101 (alt) |
| Pooling (L8) | B | mean_main | — | 0.9852 | 0.9810 [0.9736, 0.9873] | Δ=+0.0000 (main) |
| Pooling (L8) | B | cls | — | 0.9898 | 0.9863 [0.9790, 0.9917] | Δ=+0.0052 (not rec.) |
| Pooling (L8) | B | n_term_70 | — | 0.9893 | 0.9841 [0.9775, 0.9896] | Δ=+0.0031 (alt) |
| Pooling (L8) | B | max | — | 0.9816 | 0.9725 [0.9644, 0.9795] | Δ=-0.0085 (alt) |
| Untuned MLP ref. | A | MLP-128 (L8) | — | 0.9816 | 0.9824 [0.9732, 0.9903] | MLP−lin=+0.0003 [-0.0020, +0.0027] |
| Untuned MLP ref. | B | MLP-128 (L8) | — | 0.9876 | 0.9754 [0.9673, 0.9826] | MLP−lin=-0.0056 [-0.0082, -0.0031] |

**Table S6.** Exploratory evaluation of three additional pure-30%-cluster feature pairs (500 matched Neither controls each). *ZnBind_x_TM Probe A failed the internal transfer-delta criterion (Δ=−0.0710). †ZnBind B8=0.3307 reflects inverted sign under distribution shift (1−AUROC=0.6693, gap +0.2145). Cross-pair B8 gaps are unpaired exploratory comparisons.

| Pair (OR; n_AB) | Probe | L | MAIN [95% CI] | Δ_single | B8 (MAIN−B8) | ECO269 | Status |
| --- | :---: | --- | ---: | ---: | --- | ---: | --- |
| ActSite_x_SP (1.106; 1021) | A | L16 | 0.9218 [0.9054, 0.9360] | -0.0011 | 0.6393 (+0.2825) | 49 (4.8%) | Pass (expl.) |
| ActSite_x_SP (1.106; 1021) | B | L8 | 0.9763 [0.9673, 0.9845] | -0.0058 | 0.9349 (+0.0414) | 131 (12.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113) | A | L33 | 0.9389 [0.9257, 0.9514] | -0.0199 | 0.8044 (+0.1345) | 154 (13.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113) | B | L8 | 0.9770 [0.9673, 0.9854] | +0.0076 | 0.9745 (+0.0025) | 17 (1.5%) | Pass (expl.) |
| ZnBind_x_TM (0.351; 151) | A | L25 | 0.8837 [0.8508, 0.9146] | -0.0710 | 0.3307† (inv=0.6693) | 10 (6.6%) | FAIL Δ* |
| ZnBind_x_TM (0.351; 151) | B | L8 | 0.9681 [0.9533, 0.9799] | -0.0006 | 0.9569 (+0.0112) | 4 (2.6%) | FAIL Δ* |

**Table S7.** Complete OSF v1 locality-gradient confounding controls and sensitivity analyses across CARBOHYD_Nlinked × SP (primary) and COILED × TM (secondary), belonging to the OSF v1 Q18 secondary family (BH-FDR not executed; Deviation #14; all rows here are exploratory and unadjusted). ECO:0000269 subset rows (n=245/side under frozen Q9 rule from pre-registered n=398, Deviation #6) test only AB vs Context Δ sign consistency; bleed-tier consistency on this subset was not computed and no δ=0.01 TOST applies. *For five_seed_test_AB rows, 'Ref / SD*' is the 5-seed test_AB SD and 'Δ / Range' is max−min spread. For perm200_selectivity rows, ext_step3_gradient.py permuted sequence-level training labels on main.trainval with frozen best_alpha and max_iter=300 (without convergence logging or re-tuning) and scored val_holdout: Value is val_true AUROC minus mean permuted val AUROC, 'Ref / SD*' is mean permuted val AUROC, and 'Δ / Range' is the SD across 200 permutations. This is a fixed-alpha post-hoc control distinct from the full-pipeline cluster label-shuffle B6 (mean 0.5003/0.5010). QC flag: for CARBOHYD Probe A the permuted mean was 0.5213 (SD 0.0297, perm_max 0.5889, ~10 SE above 0.50), an unresolved null-distribution anomaly (not explained by finite-sample fluctuation alone); this row's selectivity (0.4487) is therefore treated as descriptive QC output only and not used for inferential claims.

| Pair | Probe | Control / Sensitivity | Value | Ref / SD* | Δ / Range* | Details |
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

**Table S8.** Complete OSF v1 Layer-8 erasure dose-response table (α ∈ {0.5, 1.0, 1.5, 2.0}) and random-direction summary distributions (4 summary rows below: 20 norm-matched isotropic + 20 orthogonal directions per feature, i.e., 40 per feature and 80 total; all 80 individual means/CIs are in erasure_random_controls.csv; exact +0.0000 cross-device parity on direction validation). Intervals in this table are the original 95% and 90% CIs from erasure_dose_response.csv and are retained as sensitivity intervals (marked sens. CI for α=1.0 LEACE rows); they also form the shaded bands in Fig. 3a. Table S16 is the canonical α=1.0 endpoint table, reporting CIs from erasure_summary.csv (also plotted in Fig. 3b). The two interval sets are NOT independent bootstrap estimates: both come from the same ext_step4_erasure.py::summarize_erasure run on the same checkpoint data, with identical α=1.0 point estimates but different sequential Monte Carlo draws from one shared np.random.default_rng(742) stream (seed = 742, MAIN_SEED 42 + 700; 2,000 paired cluster-bootstrap draws). Within that shared stream, features iterate in sorted order (SP then TM) and method/dose loops at α = 0.5, 1.0, 1.5, 2.0 consume draws before the summary α=1.0 draw, so the sensitivity intervals are the dose-loop draws and the canonical intervals are later draws in the same stream. Example α=1.0 comparisons (mean; canonical 95% CI vs sensitivity 95% CI): SP w_res -0.01010, [-0.01627, -0.00363] vs [-0.01658, -0.00399]; TM 0.00149, [-0.00286, 0.00599] vs [-0.00281, 0.00563]. The original script recorded no run_id; ERASE-SENS-742-bca038d1004c is a deterministic post-hoc provenance locator (script SHA-256 + checkpoint SHA-256 + seed 742 + draw order), not an original logged run ID (full hashes in Note S3). Point estimates and all frozen values are unchanged. Residual-direction Rank-1 controls (resid_rank1_a1) are listed at α=1.0.

| Feature | Method / Control | α / n | Mean ΔΔlogp | 95% CI | 90% CI | Note |
| --- | --- | --- | ---: | ---: | ---: | --- |
| SP | Dose: leace | 0.5 (n=495) | -0.00149 | [-0.00466, +0.00185] | [-0.00403, +0.00127] | within ±0.03 |
| SP | Dose: leace | 1.0 (n=495) | -0.01010 | [-0.01658, -0.00399] | [-0.01547, -0.00492] | within ±0.03; sens. CI |
| SP | Dose: leace | 1.5 (n=495) | -0.02905 | [-0.04271, -0.01652] | [-0.04044, -0.01815] | within ±0.03 |
| SP | Dose: leace | 2.0 (n=495) | -0.06218 | [-0.08049, -0.04470] | [-0.07750, -0.04729] | exceeds ±0.03 |
| SP | Dose: rank1 | 0.5 (n=495) | +0.00071 | [-0.00002, +0.00139] | [+0.00013, +0.00129] | within ±0.03 |
| SP | Dose: rank1 | 1.0 (n=495) | +0.00111 | [-0.00035, +0.00253] | [-0.00013, +0.00230] | within ±0.03 |
| SP | Dose: rank1 | 1.5 (n=495) | +0.00134 | [-0.00104, +0.00382] | [-0.00063, +0.00342] | within ±0.03 |
| SP | Dose: rank1 | 2.0 (n=495) | +0.00112 | [-0.00216, +0.00462] | [-0.00156, +0.00392] | within ±0.03 |
| TM | Dose: leace | 0.5 (n=500) | +0.00125 | [-0.00088, +0.00335] | [-0.00056, +0.00298] | within ±0.03 |
| TM | Dose: leace | 1.0 (n=500) | +0.00149 | [-0.00281, +0.00563] | [-0.00215, +0.00508] | within ±0.03; sens. CI |
| TM | Dose: leace | 1.5 (n=500) | +0.00063 | [-0.00594, +0.00761] | [-0.00493, +0.00627] | within ±0.03 |
| TM | Dose: leace | 2.0 (n=500) | -0.00397 | [-0.01412, +0.00547] | [-0.01216, +0.00419] | within ±0.03 |
| TM | Dose: rank1 | 0.5 (n=500) | +0.00015 | [-0.00025, +0.00055] | [-0.00019, +0.00049] | within ±0.03 |
| TM | Dose: rank1 | 1.0 (n=500) | +0.00023 | [-0.00052, +0.00103] | [-0.00041, +0.00091] | within ±0.03 |
| TM | Dose: rank1 | 1.5 (n=500) | +0.00020 | [-0.00095, +0.00139] | [-0.00079, +0.00120] | within ±0.03 |
| TM | Dose: rank1 | 2.0 (n=500) | +0.00011 | [-0.00142, +0.00163] | [-0.00120, +0.00143] | within ±0.03 |
| SP | Control: residual dir. (Rank-1) | 1.0 (n=495) | +0.00110 | [-0.00031, +0.00252] | [-0.00006, +0.00233] | control (residual dir.) |
| TM | Control: residual dir. (Rank-1) | 1.0 (n=500) | +0.00021 | [-0.00056, +0.00101] | [-0.00044, +0.00090] | control (residual dir.) |
| SP | Control: rand_iso | 20 dirs | -0.00004 | min=-0.00083, max=+0.00057 | P95(\|x\|)=0.00059 | random direction null |
| SP | Control: rand_orth | 20 dirs | +0.00004 | min=-0.00067, max=+0.00044 | P95(\|x\|)=0.00045 | random direction null |
| TM | Control: rand_iso | 20 dirs | -0.00005 | min=-0.00100, max=+0.00053 | P95(\|x\|)=0.00100 | random direction null |
| TM | Control: rand_orth | 20 dirs | -0.00001 | min=-0.00073, max=+0.00044 | P95(\|x\|)=0.00054 | random direction null |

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

**Table S10.** Complete Ankh-base third-family replication summary (ElnaggarLab/ankh-base @ d99cb6b9, Colab T4 float32 mandatory due to L36=406,842 > fp16 max; frozen A=L12/48, B=L24/48; unified α∈{0.01..10000}; verdict: PARTIAL_REPLICATION because SP E4 drop=0.0808 failed the 0.20 gate; GS-artifact AUROC=0.6160/0.7697 on Neither).

| Analysis | Probe | Endpoint / Condition | n_pos / n_neg | AUROC [95% CI] | Δ / Note |
| --- | :---: | --- | ---: | ---: | --- |
| Layer scan | A | L0, α=100 | 4000 | 0.8541 (CV) | 5-fold trainval |
| Layer scan | A | L12 (frozen), α=100 | 4000 | 0.9803 (CV) | 5-fold trainval |
| Layer scan | A | L24, α=100 | 4000 | 0.9797 (CV) | 5-fold trainval |
| Layer scan | A | L36, α=1000 | 4000 | 0.9719 (CV) | 5-fold trainval |
| Layer scan | A | L48, α=100 | 4000 | 0.9755 (CV) | 5-fold trainval |
| Layer scan | B | L0, α=100 | 4000 | 0.7681 (CV) | 5-fold trainval |
| Layer scan | B | L12, α=100 | 4000 | 0.9848 (CV) | 5-fold trainval |
| Layer scan | B | L24 (frozen), α=100 | 4000 | 0.9849 (CV) | 5-fold trainval |
| Layer scan | B | L36, α=100 | 4000 | 0.9785 (CV) | 5-fold trainval |
| Layer scan | B | L48, α=100 | 4000 | 0.9823 (CV) | 5-fold trainval |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (MAIN_ankh) | 449 / 449 | 0.9143 [0.8949, 0.9328] | — |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (B8_hydro_window) | 449 / 449 | 0.8156 [0.7874, 0.8440] | MAIN−base=+0.0987 [+0.0761, +0.1212] |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (B2_composition) | 449 / 449 | 0.7207 [0.6877, 0.7515] | MAIN−base=+0.1936 [+0.1589, +0.2293] |
| E1/E2 opt 50/50 | A | AB_vs_B_only_val (B3_shuffle_Ankh) | 449 / 449 | 0.7305 [0.6953, 0.7612] | MAIN−base=+0.1838 [+0.1497, +0.2205] |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (MAIN_ankh) | 456 / 456 | 0.8369 [0.8108, 0.8633] | — |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (B8_hydro_window) | 456 / 456 | 0.7629 [0.7319, 0.7947] | MAIN−base=+0.0740 [+0.0393, +0.1086] |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (B2_composition) | 456 / 456 | 0.5519 [0.5153, 0.5870] | MAIN−base=+0.2850 [+0.2414, +0.3295] |
| E1/E2 opt 50/50 | B | AB_vs_A_only_val (B3_shuffle_Ankh) | 456 / 456 | 0.5887 [0.5502, 0.6245] | MAIN−base=+0.2482 [+0.2070, +0.2900] |
| E3 AB vs Nte | A | full (MAIN_ankh) | 1658 / 500 | 0.9866 [0.9793, 0.9923] | — |
| E3 AB vs Nte | A | full (B8_hydro_window) | 1658 / 500 | 0.9860 [0.9800, 0.9910] | MAIN−B8=+0.0006 [-0.0044, +0.0053] |
| E3 bleed | A | other 1-feat vs Nval | 500 / 500 | 0.8908 [0.8687, 0.9107] | >thr=41.0% |
| E3 AB vs Nte | B | full (MAIN_ankh) | 1658 / 500 | 0.9822 [0.9747, 0.9889] | — |
| E3 AB vs Nte | B | full (B8_hydro_window) | 1658 / 500 | 0.9707 [0.9610, 0.9790] | MAIN−B8=+0.0115 [+0.0036, +0.0199] |
| E3 bleed | B | other 1-feat vs Nval | 500 / 500 | 0.8670 [0.8438, 0.8891] | >thr=25.0% |
| E4 GS excision | A | orig_AB vs B_only_val | 1631 / 500 | 0.9383 [0.9262, 0.9491] | — |
| E4 GS excision | A | sham_ab_gs vs B_only_val | 1631 / 500 | 0.9467 [0.9360, 0.9564] | drop=-0.0084 [-0.0107, -0.0063] |
| E4 GS excision | A | excise_SP_gs vs B_only_val | 1631 / 500 | 0.9048 [0.8894, 0.9187] | drop=+0.0335 [+0.0289, +0.0381] |
| E4 GS excision | A | excise_TM_gs vs B_only_val | 1631 / 500 | 0.5841 [0.5556, 0.6134] | drop=+0.3543 [+0.3297, +0.3786] |
| E4 GS excision | A | excise_BOTH_gs vs B_only_val | 1631 / 500 | 0.3684 [0.3413, 0.3963] | drop=+0.5699 [+0.5450, +0.5948] |
| E4 GS excision | A | excise_BOTH_gs vs Neither_gs_both_len | 1631 / 500 | 0.7333 [0.7086, 0.7566] | drop=+0.2523 [+0.2316, +0.2753] |
| E4 GS excision | B | orig_AB vs A_only_val | 1631 / 500 | 0.8847 [0.8662, 0.9024] | — |
| E4 GS excision | B | sham_ab_gs vs A_only_val | 1631 / 500 | 0.9070 [0.8904, 0.9231] | drop=-0.0223 [-0.0255, -0.0193] |
| E4 GS excision | B | excise_SP_gs vs A_only_val | 1631 / 500 | 0.8039 [0.7787, 0.8277] | drop=+0.0808 [+0.0706, +0.0910] |
| E4 GS excision | B | excise_TM_gs vs A_only_val | 1631 / 500 | 0.9222 [0.9081, 0.9359] | drop=-0.0375 [-0.0447, -0.0308] |
| E4 GS excision | B | excise_BOTH_gs vs A_only_val | 1631 / 500 | 0.7748 [0.7509, 0.7984] | drop=+0.1099 [+0.0985, +0.1217] |
| E4 GS excision | B | excise_BOTH_gs vs Neither_gs_both_len | 1631 / 500 | 0.8075 [0.7831, 0.8316] | drop=+0.0863 [+0.0768, +0.0964] |
| Weight cosine | A vs B | Shared-layer weight cosine at L12 (probe alpha A=100, B=100) | — | 0.3703 | cos(w_A, w_B) at shared layer |
| Weight cosine | A vs B | Shared-layer weight cosine at L24 (probe alpha A=100, B=100) | — | 0.3620 | cos(w_A, w_B) at shared layer |

**Table S11.** Complete lightweight SmallCNN baseline summary (architecture Conv1d(20, C, k=19, pad=9) -> ReLU -> masked mean||max -> Dropout(0.1) -> Linear(2C, 1); 3,065 params at C=8 vs 1,281 ESM-2 / 1,025 ProtT5 / 769 Ankh linear probes; trained from scratch on main.trainval). Here C is the Conv1d output channel width (channels), not a regularization parameter; kernel size is 19 with symmetric padding 9. Model selection maximized 5-fold StratifiedGroupKFold OOF AUROC on main.trainval (4,000 sequences per probe) over C∈{4,8} and weight_decay∈{1e-4,1e-3,1e-2} (first in grid order on exact ties); both probes selected C=8 and weight_decay=1e-3 (OOF AUROC 0.9794 for A and 0.9693 for B). Fold models used seeds 42–46 (42 + fold_index); MCC-optimal thresholds were computed on OOF probabilities and frozen before test evaluation; final main models were refit on full main.trainval with seed 42. Training used BCEWithLogitsLoss, AdamW (lr=3e-3), cosine annealing, 25 epochs, and batch size 64. Seeds 0–4 were used only for post-selection stability assessment under the frozen configuration, never for hyperparameter selection. Non-parameter-matching implication: 3,065 vs 1,281 (~2.39×, ~2.4×), vs 1,025 ProtT5 (~2.99×) and 769 Ankh (~3.99×) parameters means SmallCNN comparisons cannot isolate pretraining from model capacity; C=4 (1,533 params) was closer to 1,281 but C=8 won on trainval OOF AUROC and was retained to avoid test-set tuning. Five-seed mean±SD: A E3=0.9889±0.0008, E1=0.8608±0.0049; B E3=0.9897±0.0005, E1=0.7183±0.0589 (distinct from the seed-42 single-refit point estimates 0.9894/0.9899 shown in E3 rows above). Rows marked (point est.) for artifact_neither_gs_both had no cluster-bootstrap interval recorded in the frozen e4_ab_excision summary and are not claimed to have CIs.

| Endpoint | Probe | Model / Regime | n_pos / n_neg | AUROC [95% CI] | Other − CNN [95% CI] / Note |
| --- | :---: | --- | ---: | ---: | --- |
| E3_AB_vs_Neither | A | SmallCNN_onehot (full) | 1658 / 500 | 0.9894 [0.9827, 0.9943] | >thr=96.7% |
| E3_AB_vs_Neither | A | ESM2_L8_a100 (full) | 1658 / 500 | 0.9822 [0.9727, 0.9906] | -0.0072 [-0.0152, +0.0000] |
| E3_AB_vs_Neither | A | ESM2_L8_a1000 (full) | 1658 / 500 | 0.9840 [0.9745, 0.9923] | -0.0054 [-0.0125, +0.0010] |
| E3_AB_vs_Neither | A | ProtT5_L6 (full) | 1658 / 500 | 0.9869 [0.9792, 0.9932] | -0.0025 [-0.0072, +0.0017] |
| E3_AB_vs_Neither | A | B8_hydro_window (full) | 1658 / 500 | 0.9860 [0.9800, 0.9910] | -0.0034 [-0.0061, -0.0007] |
| E3_AB_vs_Neither | A | SmallCNN_onehot (optimal_50_50) | 462 / 462 | 0.9854 [0.9788, 0.9913] | >thr=92.4% |
| E3_AB_vs_Neither | A | ESM2_L8_a100 (optimal_50_50) | 462 / 462 | 0.9845 [0.9754, 0.9925] | -0.0009 [-0.0090, +0.0063] |
| E3_AB_vs_Neither | A | ESM2_L8_a1000 (optimal_50_50) | 462 / 462 | 0.9882 [0.9803, 0.9952] | +0.0028 [-0.0044, +0.0096] |
| E3_AB_vs_Neither | A | ProtT5_L6 (optimal_50_50) | 462 / 462 | 0.9888 [0.9821, 0.9945] | +0.0034 [-0.0020, +0.0087] |
| E3_AB_vs_Neither | A | B8_hydro_window (optimal_50_50) | 462 / 462 | 0.9843 [0.9778, 0.9898] | -0.0011 [-0.0050, +0.0031] |
| E3_bleed_other_vs_Nval | A | SmallCNN_onehot (val_50_50) | 500 / 500 | 0.9069 [0.8864, 0.9262] | >thr=57.4% |
| E3_AB_vs_Neither | B | SmallCNN_onehot (full) | 1658 / 500 | 0.9899 [0.9830, 0.9951] | >thr=96.7% |
| E3_AB_vs_Neither | B | ESM2_L8_a100 (full) | 1658 / 500 | 0.9810 [0.9736, 0.9873] | -0.0089 [-0.0135, -0.0045] |
| E3_AB_vs_Neither | B | ESM2_L8_a1000 (full) | 1658 / 500 | 0.9840 [0.9777, 0.9895] | -0.0059 [-0.0107, -0.0013] |
| E3_AB_vs_Neither | B | ProtT5_L6 (full) | 1658 / 500 | 0.9793 [0.9713, 0.9863] | -0.0106 [-0.0150, -0.0062] |
| E3_AB_vs_Neither | B | B8_hydro_window (full) | 1658 / 500 | 0.9707 [0.9610, 0.9790] | -0.0192 [-0.0268, -0.0126] |
| E3_AB_vs_Neither | B | SmallCNN_onehot (optimal_50_50) | 462 / 462 | 0.9903 [0.9841, 0.9954] | >thr=96.8% |
| E3_AB_vs_Neither | B | ESM2_L8_a100 (optimal_50_50) | 462 / 462 | 0.9744 [0.9648, 0.9828] | -0.0159 [-0.0241, -0.0088] |
| E3_AB_vs_Neither | B | ESM2_L8_a1000 (optimal_50_50) | 462 / 462 | 0.9791 [0.9710, 0.9860] | -0.0111 [-0.0182, -0.0049] |
| E3_AB_vs_Neither | B | ProtT5_L6 (optimal_50_50) | 462 / 462 | 0.9614 [0.9488, 0.9733] | -0.0289 [-0.0403, -0.0184] |
| E3_AB_vs_Neither | B | B8_hydro_window (optimal_50_50) | 462 / 462 | 0.9687 [0.9566, 0.9785] | -0.0216 [-0.0322, -0.0131] |
| E3_bleed_other_vs_Nval | B | SmallCNN_onehot (val_50_50) | 500 / 500 | 0.9490 [0.9347, 0.9617] | >thr=79.0% |
| AB_vs_B_only_val | A | SmallCNN_onehot (opt 50/50) | 449 / 449 | 0.8623 [0.8382, 0.8855] | — |
| AB_vs_B_only_val | A | ESM2_L8_a100 (opt 50/50) | 449 / 449 | 0.9016 [0.8798, 0.9208] | +0.0392 [+0.0152, +0.0631] |
| AB_vs_B_only_val | A | ESM2_L8_a1000 (opt 50/50) | 449 / 449 | 0.9357 [0.9193, 0.9503] | +0.0734 [+0.0522, +0.0955] |
| AB_vs_B_only_val | A | ProtT5_L6 (opt 50/50) | 449 / 449 | 0.8990 [0.8774, 0.9200] | +0.0367 [+0.0151, +0.0593] |
| AB_vs_B_only_val | A | B8_hydro_window (opt 50/50) | 449 / 449 | 0.8156 [0.7874, 0.8440] | -0.0467 [-0.0667, -0.0280] |
| AB_vs_A_only_val | B | SmallCNN_onehot (opt 50/50) | 456 / 456 | 0.7622 [0.7308, 0.7921] | — |
| AB_vs_A_only_val | B | ESM2_L8_a100 (opt 50/50) | 456 / 456 | 0.8549 [0.8289, 0.8786] | +0.0927 [+0.0607, +0.1278] |
| AB_vs_A_only_val | B | ESM2_L8_a1000 (opt 50/50) | 456 / 456 | 0.8808 [0.8570, 0.9024] | +0.1186 [+0.0870, +0.1534] |
| AB_vs_A_only_val | B | ProtT5_L6 (opt 50/50) | 456 / 456 | 0.8712 [0.8468, 0.8943] | +0.1090 [+0.0765, +0.1434] |
| AB_vs_A_only_val | B | B8_hydro_window (opt 50/50) | 456 / 456 | 0.7629 [0.7319, 0.7947] | +0.0007 [-0.0332, +0.0346] |
| E4 excision | A | orig_AB vs B_only_val | 1631 / 500 | 0.8925 [0.8761, 0.9073] | — (unablated) |
| E4 excision | A | excise_SP_gs vs B_only_val | 1631 / 500 | 0.8653 [0.8478, 0.8821] | drop=+0.0272 [+0.0229, +0.0321] |
| E4 excision | A | excise_TM_gs vs B_only_val | 1631 / 500 | 0.4317 [0.4035, 0.4591] | drop=+0.4608 [+0.4367, +0.4842] |
| E4 excision | A | artifact_neither_gs_both vs Neither_untouched | 500 / 500 | 0.5274 (point est.) | GS edit artifact |
| E4 excision | B | orig_AB vs A_only_val | 1631 / 500 | 0.7663 [0.7420, 0.7901] | — (unablated) |
| E4 excision | B | excise_SP_gs vs A_only_val | 1631 / 500 | 0.3907 [0.3610, 0.4188] | drop=+0.3756 [+0.3571, +0.3955] |
| E4 excision | B | excise_TM_gs vs A_only_val | 1631 / 500 | 0.6829 [0.6574, 0.7088] | drop=+0.0834 [+0.0747, +0.0923] |
| E4 excision | B | artifact_neither_gs_both vs Neither_untouched | 500 / 500 | 0.5494 (point est.) | GS edit artifact |

**Table S12.** Residue-level ESM-2 L8 readout (38,095 TM / 31,576 SP tokens trained cross-protein on main.trainval positive spans vs Neither; cos(w_mean, w_res_cross)=0.2659/0.2506, larger than the Layer-8 LEACE within-protein AA-matched cos(w_mean, w_res_within)=0.0268/0.0206 because cross-protein training retains global sequence/AA contrast) vs sequence mean pooling, and post-hoc sequence-level cross-direction LEACE erasure (A↔B; fit strictly on main.trainval, cov residual ≤9.5e-15). In the cross-direction rows, grid keys a100 and a1000 denote the sequence-level cross-direction probe regularization parameter α_reg = 100 and α_reg = 1,000 (logistic probe alpha grid), whereas the erasure dose (strength) is α_erasure = 1.0 (full LEACE projection on ESM-2 layer-8 sequence-mean embeddings). All 20 orthogonal random-direction controls equal 0.00000 exactly.

| Analysis | Pr. / Grid | Condition | n / Cohort | Score / Orig→Erased | Δ [95% CI] |
| --- | :---: | --- | --- | ---: | ---: |
| Res (E1_opposing_opt50) | A | res_max | 449/449 | 0.8950 [0.8717, 0.9169] | -0.0065 [-0.0274, +0.0151] |
| Res (E1_opposing_opt50) | A | res_top15_mean | 449/449 | 0.9065 [0.8842, 0.9268] | +0.0050 [-0.0144, +0.0247] |
| Res (E1_opposing_opt50) | A | res_top25_mean | 449/449 | 0.9288 [0.9096, 0.9464] | +0.0273 [+0.0100, +0.0452] |
| Res (E1_opposing_opt50) | A | res_mean | 449/449 | 0.8281 [0.8004, 0.8550] | -0.0735 [-0.0991, -0.0475] |
| Res (E1_opposing_opt50) | A | seq_mean_a100 | 449/449 | 0.9016 [0.8798, 0.9208] | +0.0000 [+0.0000, +0.0000] |
| Res (E1_opposing_opt50) | A | seq_mean_a1000 | 449/449 | 0.9357 [0.9193, 0.9503] | +0.0342 [+0.0245, +0.0445] |
| Res (E3_AB_vs_Neither_full) | A | res_max | 1658/500 | 0.9913 [0.9865, 0.9952] | +0.0091 [+0.0027, +0.0160] |
| Res (E3_AB_vs_Neither_full) | A | res_top15_mean | 1658/500 | 0.9943 [0.9910, 0.9971] | +0.0121 [+0.0057, +0.0192] |
| Res (E3_AB_vs_Neither_full) | A | res_top25_mean | 1658/500 | 0.9946 [0.9905, 0.9975] | +0.0124 [+0.0060, +0.0195] |
| Res (E3_AB_vs_Neither_full) | A | res_mean | 1658/500 | 0.9424 [0.9265, 0.9564] | -0.0397 [-0.0515, -0.0293] |
| Res (E3_AB_vs_Neither_full) | A | seq_mean_a100 | 1658/500 | 0.9822 [0.9727, 0.9906] | +0.0000 [+0.0000, +0.0000] |
| Res (E3_AB_vs_Neither_full) | A | seq_mean_a1000 | 1658/500 | 0.9840 [0.9745, 0.9923] | +0.0018 [-0.0006, +0.0039] |
| Res (BLEED_other_vs_Nval) | A | res_max | 500/500 | 0.9432 [0.9249, 0.9589] | +0.0491 [+0.0330, +0.0649] |
| Res (BLEED_other_vs_Nval) | A | res_top15_mean | 500/500 | 0.9568 [0.9396, 0.9707] | +0.0627 [+0.0469, +0.0779] |
| Res (BLEED_other_vs_Nval) | A | res_top25_mean | 500/500 | 0.9529 [0.9352, 0.9672] | +0.0588 [+0.0430, +0.0736] |
| Res (BLEED_other_vs_Nval) | A | res_mean | 500/500 | 0.8854 [0.8624, 0.9067] | -0.0087 [-0.0272, +0.0093] |
| Res (BLEED_other_vs_Nval) | A | seq_mean_a100 | 500/500 | 0.8941 [0.8731, 0.9148] | +0.0000 [+0.0000, +0.0000] |
| Res (BLEED_other_vs_Nval) | A | seq_mean_a1000 | 500/500 | 0.9174 [0.8969, 0.9360] | +0.0234 [+0.0154, +0.0313] |
| Res (E1_opposing_opt50) | B | res_max | 456/456 | 0.8988 [0.8776, 0.9179] | +0.0438 [+0.0261, +0.0611] |
| Res (E1_opposing_opt50) | B | res_top15_mean | 456/456 | 0.8979 [0.8766, 0.9173] | +0.0430 [+0.0252, +0.0591] |
| Res (E1_opposing_opt50) | B | res_top25_mean | 456/456 | 0.8569 [0.8314, 0.8805] | +0.0019 [-0.0172, +0.0215] |
| Res (E1_opposing_opt50) | B | res_mean | 456/456 | 0.6454 [0.6096, 0.6801] | -0.2095 [-0.2507, -0.1709] |
| Res (E1_opposing_opt50) | B | seq_mean_a100 | 456/456 | 0.8549 [0.8289, 0.8786] | +0.0000 [+0.0000, +0.0000] |
| Res (E1_opposing_opt50) | B | seq_mean_a1000 | 456/456 | 0.8808 [0.8570, 0.9024] | +0.0259 [+0.0172, +0.0348] |
| Res (E3_AB_vs_Neither_full) | B | res_max | 1658/500 | 0.9884 [0.9824, 0.9934] | +0.0074 [+0.0032, +0.0116] |
| Res (E3_AB_vs_Neither_full) | B | res_top15_mean | 1658/500 | 0.9925 [0.9872, 0.9963] | +0.0115 [+0.0072, +0.0160] |
| Res (E3_AB_vs_Neither_full) | B | res_top25_mean | 1658/500 | 0.9900 [0.9828, 0.9955] | +0.0090 [+0.0048, +0.0132] |
| Res (E3_AB_vs_Neither_full) | B | res_mean | 1658/500 | 0.9443 [0.9278, 0.9600] | -0.0367 [-0.0510, -0.0228] |
| Res (E3_AB_vs_Neither_full) | B | seq_mean_a100 | 1658/500 | 0.9810 [0.9736, 0.9873] | +0.0000 [+0.0000, +0.0000] |
| Res (E3_AB_vs_Neither_full) | B | seq_mean_a1000 | 1658/500 | 0.9840 [0.9777, 0.9895] | +0.0030 [+0.0007, +0.0054] |
| Res (BLEED_other_vs_Nval) | B | res_max | 500/500 | 0.8485 [0.8244, 0.8721] | +0.0001 [-0.0244, +0.0239] |
| Res (BLEED_other_vs_Nval) | B | res_top15_mean | 500/500 | 0.9070 [0.8868, 0.9254] | +0.0586 [+0.0384, +0.0794] |
| Res (BLEED_other_vs_Nval) | B | res_top25_mean | 500/500 | 0.9201 [0.9011, 0.9375] | +0.0717 [+0.0520, +0.0923] |
| Res (BLEED_other_vs_Nval) | B | res_mean | 500/500 | 0.9238 [0.9051, 0.9407] | +0.0754 [+0.0545, +0.0958] |
| Res (BLEED_other_vs_Nval) | B | seq_mean_a100 | 500/500 | 0.8484 [0.8235, 0.8711] | +0.0000 [+0.0000, +0.0000] |
| Res (BLEED_other_vs_Nval) | B | seq_mean_a1000 | 500/500 | 0.8808 [0.8587, 0.9018] | +0.0323 [+0.0217, +0.0433] |
| X-LEACE | a100 | erase A → meas A | AB_vs_B_only_opt50 | 0.9016 → 0.6024 | -0.2992 [-0.3411, -0.2578] |
| X-LEACE | a100 | erase A → meas B | AB_vs_B_only_opt50 | 0.2634 → 0.1711 | -0.0923 [-0.1092, -0.0771] |
| X-LEACE | a100 | erase B → meas A | AB_vs_B_only_opt50 | 0.9016 → 0.9257 | +0.0242 [+0.0148, +0.0340] |
| X-LEACE | a100 | erase B → meas B | AB_vs_B_only_opt50 | 0.2634 → 0.6168 | +0.3535 [+0.3133, +0.3938] |
| X-LEACE ctrl | a100 | rand_iso_20dirs_mean (rand_iso) | AB vs B_only 50 | 0.9016 → 0.9017 | +0.00011 [-0.00111, +0.00240] |
| X-LEACE ctrl | a100 | rand_orth_20dirs_mean (rand_orth) | AB vs B_only 50 | 0.9016 → 0.9016 | +0.00000 [+0.00000, +0.00000] |
| X-LEACE ctrl | a100 | perm_LEACE_5draws (perm_A) | AB vs B_only 50 | 0.9016 → 0.9008 | -0.00073 [-0.00407, +0.00057] |
| X-LEACE ctrl | a100 | perm_LEACE_5draws (perm_B) | AB vs B_only 50 | 0.9016 → 0.9011 | -0.00051 [-0.00387, +0.00075] |
| X-LEACE | a100 | erase A → meas A | AB_vs_A_only_opt50 | 0.3287 → 0.4345 | +0.1058 [+0.0648, +0.1470] |
| X-LEACE | a100 | erase A → meas B | AB_vs_A_only_opt50 | 0.8549 → 0.8607 | +0.0058 [-0.0015, +0.0134] |
| X-LEACE | a100 | erase B → meas A | AB_vs_A_only_opt50 | 0.3287 → 0.2262 | -0.1025 [-0.1211, -0.0851] |
| X-LEACE | a100 | erase B → meas B | AB_vs_A_only_opt50 | 0.8549 → 0.4802 | -0.3748 [-0.4178, -0.3279] |
| X-LEACE | a100 | erase A → meas A | AB_vs_Neither_opt50 | 0.9845 → 0.4260 | -0.5585 [-0.5983, -0.5206] |
| X-LEACE | a100 | erase A → meas B | AB_vs_Neither_opt50 | 0.9744 → 0.8844 | -0.0900 [-0.1067, -0.0742] |
| X-LEACE | a100 | erase B → meas A | AB_vs_Neither_opt50 | 0.9845 → 0.9229 | -0.0616 [-0.0759, -0.0475] |
| X-LEACE | a100 | erase B → meas B | AB_vs_Neither_opt50 | 0.9744 → 0.5745 | -0.3999 [-0.4371, -0.3600] |
| X-LEACE | a1000 | erase A → meas A | AB_vs_B_only_opt50 | 0.9357 → 0.6762 | -0.2595 [-0.2972, -0.2208] |
| X-LEACE | a1000 | erase A → meas B | AB_vs_B_only_opt50 | 0.3151 → 0.2252 | -0.0900 [-0.1056, -0.0752] |
| X-LEACE | a1000 | erase B → meas A | AB_vs_B_only_opt50 | 0.9357 → 0.9439 | +0.0082 [+0.0020, +0.0149] |
| X-LEACE | a1000 | erase B → meas B | AB_vs_B_only_opt50 | 0.3151 → 0.6235 | +0.3084 [+0.2713, +0.3431] |
| X-LEACE | a1000 | erase A → meas A | AB_vs_A_only_opt50 | 0.3575 → 0.4661 | +0.1086 [+0.0737, +0.1430] |
| X-LEACE | a1000 | erase A → meas B | AB_vs_A_only_opt50 | 0.8808 → 0.8833 | +0.0025 [-0.0041, +0.0095] |
| X-LEACE | a1000 | erase B → meas A | AB_vs_A_only_opt50 | 0.3575 → 0.2696 | -0.0879 [-0.1020, -0.0734] |
| X-LEACE | a1000 | erase B → meas B | AB_vs_A_only_opt50 | 0.8808 → 0.5484 | -0.3324 [-0.3731, -0.2913] |
| X-LEACE | a1000 | erase A → meas A | AB_vs_Neither_opt50 | 0.9882 → 0.4917 | -0.4965 [-0.5349, -0.4580] |
| X-LEACE | a1000 | erase A → meas B | AB_vs_Neither_opt50 | 0.9791 → 0.9028 | -0.0764 [-0.0914, -0.0621] |
| X-LEACE | a1000 | erase B → meas A | AB_vs_Neither_opt50 | 0.9882 → 0.9459 | -0.0423 [-0.0548, -0.0313] |
| X-LEACE | a1000 | erase B → meas B | AB_vs_Neither_opt50 | 0.9791 → 0.6178 | -0.3613 [-0.3968, -0.3233] |

**Table S13.** Post-hoc exploratory biological error-analysis enrichment (top block: Mann-Whitney U median differences / Fisher exact odds ratios with % rates, unadjusted for multiplicity) and 8 representative failure-mode proteins (bottom block, separated by midrule) on TM × SP. For odds-ratio rows, Fisher exact p-values are two-sided and unadjusted; only for the explicit Type II signal-anchor odds ratio (25.04) is the Woolf log-Wald 95% CI additionally reported, while the other odds-ratio rows do not carry CIs. For this explicit Type II signal-anchor row, the original sample OR (25.04) and two-sided Fisher exact p-value are unchanged; the Woolf 95% CI [7.33, 85.58] is derived from the frozen 2×2 counts a=21, b=104, c=3, d=372 (error rate 21/125 = 16.8% vs comparison rate 3/375 = 0.8%, n_err = 125, n_ok = 375). The complete 142-row enrichment table is provided as Table S18 (source: results/stage10_error_analysis/enrichment.csv).

| Cohort / Case | Feature / ID | Err / Grp | Ok / Len | Effect / TM·SP | p / ESM(A,B)·T5(A,B) |
| --- | --- | :---: | :---: | :---: | ---: |
| B_only_ProbeA_FP_ESM2 | kd19_max | 1.88 (n=236) | 1.77 (n=264) | 0.11 (median_diff) | 1.01 × 10⁻⁴ |
| B_only_ProbeA_FP_ESM2 | nt30_mean_kd | 0.87 (n=236) | 0.79 (n=264) | 0.09 (median_diff) | 5.42 × 10⁻³ |
| B_only_ProbeA_FP_ESM2 | domain==Eukaryota | 76.27% (n=236) | 59.09% (n=264) | 2.23 (odds_ratio) | 5.75 × 10⁻⁵ |
| B_only_ProbeA_FP_ProtT5 | nt35_max_hcore9 | 2.92 (n=451) | 2.34 (n=49) | 0.58 (median_diff) | 1.54 × 10⁻⁹ |
| B_only_ProbeA_FP_ProtT5 | loc==Membrane/Cell membrane | 13.75% (n=451) | 2.04% (n=49) | 7.65 (odds_ratio) | 1.25 × 10⁻² |
| A_only_ProbeB_FP_ESM2 | tm_sa_note_explicit | 16.80% (n=125) | 0.80% (n=375) | 25.04 (odds_ratio) [Woolf 95% CI 7.33, 85.58] | 5.91 × 10⁻¹¹ |
| A_only_ProbeB_FP_ESM2 | is_type2_sa_proxy (TM<=50aa or note) | 88.00% (n=125) | 63.73% (n=375) | 4.17 (odds_ratio) | 8.60 × 10⁻⁸ |
| A_only_ProbeB_FP_ESM2 | first_tm_start | 13.00 (n=125) | 34.00 (n=375) | -21.00 (median_diff) | 2.50 × 10⁻⁸ |
| A_only_ProbeB_FP_ESM2 | is_multi_pass (n_tm>=2) | 46.40% (n=125) | 72.80% (n=375) | 0.32 (odds_ratio) | 1.25 × 10⁻⁷ |
| A_only_ProbeB_FP_ProtT5 | tm_sa_note_explicit | 18.27% (n=104) | 1.26% (n=396) | 17.48 (odds_ratio) | 4.58 × 10⁻¹⁰ |
| AB_ProbeB_FN_ESM2 | first_tm_start | 75.00 (n=195) | 274.00 (n=1463) | -199.00 (median_diff) | 4.47 × 10⁻⁴⁰ |
| AB_ProbeB_FN_ESM2 | is_multi_pass (n_tm>=2) | 36.41% (n=195) | 18.73% (n=1463) | 2.48 (odds_ratio) | 9.04 × 10⁻⁸ |
| AB_ProbeB_FN_ESM2 | domain==Bacteria | 22.56% (n=195) | 6.36% (n=1463) | 4.29 (odds_ratio) | 1.99 × 10⁻¹¹ |
| AB_ProbeB_FN_ProtT5 | is_multi_pass (n_tm>=2) | 50.67% (n=150) | 17.84% (n=1508) | 4.73 (odds_ratio) | 9.49 × 10⁻¹⁸ |
| B_only_ProbeA_FP_extreme_both | P43497 (CWP2_YEAST) | B_only/Eukaryota | 92 aa | —; SP=20 | E(1.00,0.99) T(0.91,1.00) |
| B_only_ProbeA_FP_extreme_both | Q6ASY2 (NLTL1_ORYSJ) | B_only/Eukaryota | 178 aa | —; SP=26 | E(1.00,1.00) T(0.93,1.00) |
| A_only_ProbeB_FP_signal_anchor | A2AWH2 (NALF2_DANRE) | A_only/Eukaryota | 401 aa | TM1@42; — | E(0.98,1.00) T(0.78,0.98) |
| A_only_ProbeB_FP_signal_anchor | Q54QR5 (Y5621_DICDI) | A_only/Eukaryota | 392 aa | TM1@7; — | E(0.73,1.00) T(0.82,0.98) |
| AB_ProbeA_FN_missed_TM | O85228 (HCNC_PSEPH) | AB/Bacteria | 417 aa | TM1@46; SP=18 | E(0.03,0.02) T(0.10,0.03) |
| AB_ProbeA_FN_missed_TM | Q9IAT6 (DLLC_DANRE) | AB/Eukaryota | 664 aa | TM1@512; SP=20 | E(0.05,0.84) T(0.60,0.98) |
| AB_ProbeB_FN_missed_SP | O29600 (Y657_ARCFU) | AB/Archaea | 145 aa | TM1@123; SP=23 | E(0.83,0.00) T(0.89,0.00) |
| AB_ProbeB_FN_missed_SP | Q6NZL0 (MTCL3_MOUSE) | AB/Eukaryota | 945 aa | TM1@913; SP=25 | E(0.16,0.01) T(0.28,0.03) |

**Table S14.** Complete OSF v2 Track B matched 50/50 cohort results and TOST sensitivity matrix ([@osfV2Prereg], 2026-12-26T09:10:36Z; single-shot confirmatory on these independent cohorts). Last column format is B8 triple then CNN code separated by semicolon: the three slash-separated codes for B8 correspond IN ORDER to δ = 0.01 / 0.005 / 0.02, and the code after the semicolon is CNN TOST at δ = 0.01. TOST codes: EQ=EQUIVALENT, NE=NOT_EQUIVALENT, NC=NOT_CLAIMED (n≥400 required for δ=0.01 equivalence); self-comparisons marked '— (ref.)'. All three B8 δ margins are applied to the SAME 90% CI shown in 'Δ vs B8 [90% CI]' (δ = 0.005 and 0.02 narrow or widen the margin, they do not recompute CI coverage); TOST rule is inclusive (ci90_lo ≥ −δ and ci90_hi ≤ δ). Paired Δ vs SmallCNN 90% and 95% CIs are printed in columns 6–7 for all rows (C2 PLM vs SmallCNN 90% CIs lie within ±0.01). Bleed cohorts (P3) report >thr% and bleed tier. Table 2 'C2 ... vs Neither' corresponds to Swiss-Prot Neither ('Swiss N' here); C2b uses 'PDB N'. P4 disagreement summary appears in Table 2. n≥400 is an empirical precision rule based on 90% CI width, not a formal power calculation. Raw bootstrap p (frozen script _boot_p_two_sided) equals 2 min(k_le0, k_ge0)/2000 with nonzero increment 0.001 and exact 0.0 when k = 0 (no plus-one correction); Holm values are the frozen file-pooled m = 12 (P1) and m = 44 (P2) values, reported verbatim from their frozen CSV columns. Secondary BH-FDR was not executed (Deviation #14).

| Cohort (n; tier) | Pr. | Model | AUROC [95% CI] | Δ vs B8 [90% CI] | Δ vs CNN [90% CI] | Δ vs CNN [95% CI] | TOST B8 (3 δ); CNN |
| --- | :---: | --- | ---: | ---: | ---: | ---: | --- |
| C1 OPM TM vs PDB N (866; ≥400) | A | ESM-2 (α≤100) | 0.9237 [0.9090, 0.9369] | +0.0371 [+0.0272, +0.0473] | +0.0188 [+0.0102, +0.0285] | [+0.0085, +0.0304] | NE/NE/NE; NE |
| C1 OPM TM vs PDB N (866; ≥400) | A | ESM-2 (α=1000) | 0.9315 [0.9172, 0.9442] | +0.0449 [+0.0350, +0.0555] | +0.0266 [+0.0183, +0.0357] | [+0.0164, +0.0380] | NE/NE/NE; NE |
| C1 OPM TM vs PDB N (866; ≥400) | A | ProtT5 L6 | 0.9230 [0.9089, 0.9368] | +0.0364 [+0.0268, +0.0470] | +0.0181 [+0.0086, +0.0280] | [+0.0071, +0.0301] | NE/NE/NE; NE |
| C1 OPM TM vs PDB N (866; ≥400) | A | Ankh L12/24 | 0.9184 [0.9037, 0.9320] | +0.0318 [+0.0228, +0.0420] | +0.0135 [+0.0057, +0.0222] | [+0.0041, +0.0239] | NE/NE/NE; NE |
| C1 OPM TM vs PDB N (866; ≥400) | A | SmallCNN | 0.9049 [0.8884, 0.9197] | +0.0183 [+0.0100, +0.0265] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NE/NE/NE; — (ref.) |
| C1 OPM TM vs PDB N (866; ≥400) | A | B8 KD win. | 0.8866 [0.8688, 0.9019] | +0.0000 [+0.0000, +0.0000] | -0.0183 [-0.0265, -0.0100] | [-0.0281, -0.0087] | — (ref.); NE |
| C1 OPM TM vs PDB N (866; ≥400) | A | B2 AA comp. | 0.8477 [0.8285, 0.8664] | -0.0389 [-0.0516, -0.0252] | -0.0572 [-0.0688, -0.0451] | [-0.0711, -0.0431] | NE/NE/NE; NE |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | ESM-2 (α≤100) | 0.9261 [0.9128, 0.9392] | +0.0299 [+0.0197, +0.0397] | +0.0148 [+0.0059, +0.0239] | [+0.0043, +0.0258] | NE/NE/NE; NE |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | ESM-2 (α=1000) | 0.9331 [0.9202, 0.9458] | +0.0369 [+0.0267, +0.0466] | +0.0218 [+0.0131, +0.0304] | [+0.0110, +0.0323] | NE/NE/NE; NE |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | ProtT5 L6 | 0.9240 [0.9106, 0.9375] | +0.0278 [+0.0182, +0.0377] | +0.0127 [+0.0035, +0.0220] | [+0.0016, +0.0241] | NE/NE/NE; NE |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | Ankh L12/24 | 0.9202 [0.9066, 0.9337] | +0.0240 [+0.0144, +0.0337] | +0.0089 [+0.0008, +0.0171] | [-0.0010, +0.0186] | NE/NE/NE; NE |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | SmallCNN | 0.9112 [0.8968, 0.9260] | +0.0151 [+0.0069, +0.0233] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NE/NE/NE; — (ref.) |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | B8 KD win. | 0.8962 [0.8793, 0.9121] | +0.0000 [+0.0000, +0.0000] | -0.0151 [-0.0233, -0.0069] | [-0.0250, -0.0052] | — (ref.); NE |
| C1a OPM AlphaTM vs PDB N (837; ≥400) | A | B2 AA comp. | 0.8563 [0.8372, 0.8739] | -0.0398 [-0.0525, -0.0277] | -0.0549 [-0.0668, -0.0435] | [-0.0695, -0.0413] | NE/NE/NE; NE |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | ESM-2 (α≤100) | 0.9265 [0.9131, 0.9393] | +0.0359 [+0.0263, +0.0467] | +0.0192 [+0.0099, +0.0287] | [+0.0079, +0.0304] | NE/NE/NE; NE |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | ESM-2 (α=1000) | 0.9339 [0.9207, 0.9460] | +0.0433 [+0.0339, +0.0544] | +0.0266 [+0.0177, +0.0360] | [+0.0160, +0.0380] | NE/NE/NE; NE |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | ProtT5 L6 | 0.9239 [0.9096, 0.9371] | +0.0333 [+0.0240, +0.0436] | +0.0166 [+0.0070, +0.0263] | [+0.0052, +0.0282] | NE/NE/NE; NE |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | Ankh L12/24 | 0.9183 [0.9033, 0.9323] | +0.0278 [+0.0187, +0.0379] | +0.0111 [+0.0029, +0.0196] | [+0.0016, +0.0209] | NE/NE/NE; NE |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | SmallCNN | 0.9073 [0.8914, 0.9221] | +0.0167 [+0.0082, +0.0254] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NE/NE/NE; — (ref.) |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | B8 KD win. | 0.8906 [0.8737, 0.9065] | +0.0000 [+0.0000, +0.0000] | -0.0167 [-0.0254, -0.0082] | [-0.0271, -0.0064] | — (ref.); NE |
| C1_NOVEL OPM TM vs PDB N (865; ≥400) | A | B2 AA comp. | 0.8529 [0.8341, 0.8720] | -0.0377 [-0.0505, -0.0245] | -0.0544 [-0.0658, -0.0429] | [-0.0678, -0.0412] | NE/NE/NE; NE |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | ESM-2 (α≤100) | 0.9944 [0.9909, 0.9974] | +0.0202 [+0.0144, +0.0265] | +0.0043 [+0.0013, +0.0072] | [+0.0008, +0.0079] | NE/NE/NE; EQ |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | ESM-2 (α=1000) | 0.9955 [0.9924, 0.9980] | +0.0213 [+0.0154, +0.0275] | +0.0053 [+0.0028, +0.0081] | [+0.0024, +0.0086] | NE/NE/NE; EQ |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | ProtT5 L6 | 0.9947 [0.9908, 0.9978] | +0.0205 [+0.0148, +0.0268] | +0.0045 [+0.0019, +0.0073] | [+0.0014, +0.0078] | NE/NE/NE; EQ |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | Ankh L12/24 | 0.9938 [0.9904, 0.9967] | +0.0196 [+0.0136, +0.0260] | +0.0037 [+0.0009, +0.0067] | [+0.0003, +0.0071] | NE/NE/NE; EQ |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | SmallCNN | 0.9902 [0.9861, 0.9936] | +0.0159 [+0.0109, +0.0211] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NE/NE/NE; — (ref.) |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | B8 KD win. | 0.9742 [0.9662, 0.9815] | +0.0000 [+0.0000, +0.0000] | -0.0159 [-0.0211, -0.0109] | [-0.0222, -0.0101] | — (ref.); NE |
| C2 SP ECO:269 vs Swiss N (848; ≥400) | B | B2 AA comp. | 0.8301 [0.8108, 0.8495] | -0.1441 [-0.1614, -0.1273] | -0.1601 [-0.1757, -0.1441] | [-0.1789, -0.1411] | NE/NE/NE; NE |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | ESM-2 (α≤100) | 0.9974 [0.9957, 0.9987] | +0.0177 [+0.0125, +0.0231] | +0.0026 [+0.0007, +0.0045] | [+0.0003, +0.0048] | NE/NE/NE; EQ |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | ESM-2 (α=1000) | 0.9980 [0.9968, 0.9989] | +0.0183 [+0.0132, +0.0237] | +0.0032 [+0.0016, +0.0050] | [+0.0013, +0.0053] | NE/NE/NE; EQ |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | ProtT5 L6 | 0.9982 [0.9967, 0.9992] | +0.0185 [+0.0134, +0.0239] | +0.0034 [+0.0016, +0.0053] | [+0.0011, +0.0057] | NE/NE/NE; EQ |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | Ankh L12/24 | 0.9972 [0.9958, 0.9984] | +0.0175 [+0.0122, +0.0230] | +0.0024 [+0.0005, +0.0044] | [+0.0002, +0.0048] | NE/NE/NE; EQ |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | SmallCNN | 0.9948 [0.9924, 0.9968] | +0.0151 [+0.0106, +0.0198] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NE/NE/EQ; — (ref.) |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | B8 KD win. | 0.9797 [0.9727, 0.9861] | +0.0000 [+0.0000, +0.0000] | -0.0151 [-0.0198, -0.0106] | [-0.0208, -0.0097] | — (ref.); NE |
| C2b SP ECO:269 vs PDB N (962; ≥400) | B | B2 AA comp. | 0.8489 [0.8307, 0.8652] | -0.1308 [-0.1468, -0.1167] | -0.1459 [-0.1607, -0.1323] | [-0.1643, -0.1295] | NE/NE/NE; NE |
| C4 AB OPM vs PDB N (302; 200–399) | A | ESM-2 (α≤100) | 0.9792 [0.9691, 0.9881] | +0.0121 [+0.0006, +0.0241] | +0.0161 [+0.0034, +0.0287] | [+0.0015, +0.0309] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | A | ESM-2 (α=1000) | 0.9899 [0.9837, 0.9951] | +0.0228 [+0.0129, +0.0332] | +0.0269 [+0.0164, +0.0375] | [+0.0143, +0.0393] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | A | ProtT5 L6 | 0.9905 [0.9823, 0.9964] | +0.0234 [+0.0129, +0.0341] | +0.0274 [+0.0161, +0.0383] | [+0.0142, +0.0408] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | A | Ankh L12/24 | 0.9583 [0.9427, 0.9715] | -0.0088 [-0.0228, +0.0040] | -0.0047 [-0.0189, +0.0089] | [-0.0217, +0.0111] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | A | SmallCNN | 0.9630 [0.9508, 0.9746] | -0.0041 [-0.0135, +0.0055] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4 AB OPM vs PDB N (302; 200–399) | A | B8 KD win. | 0.9671 [0.9552, 0.9775] | +0.0000 [+0.0000, +0.0000] | +0.0041 [-0.0055, +0.0135] | [-0.0074, +0.0155] | — (ref.); NC |
| C4 AB OPM vs PDB N (302; 200–399) | A | B2 AA comp. | 0.7599 [0.7224, 0.7961] | -0.2072 [-0.2393, -0.1752] | -0.2032 [-0.2327, -0.1732] | [-0.2393, -0.1681] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | B | ESM-2 (α≤100) | 0.9941 [0.9891, 0.9981] | +0.0059 [-0.0008, +0.0134] | -0.0027 [-0.0071, +0.0018] | [-0.0081, +0.0028] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | B | ESM-2 (α=1000) | 0.9932 [0.9875, 0.9976] | +0.0050 [-0.0018, +0.0125] | -0.0037 [-0.0084, +0.0010] | [-0.0095, +0.0021] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | B | ProtT5 L6 | 0.9956 [0.9912, 0.9987] | +0.0074 [+0.0014, +0.0143] | -0.0012 [-0.0052, +0.0028] | [-0.0060, +0.0036] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | B | Ankh L12/24 | 0.9889 [0.9811, 0.9955] | +0.0007 [-0.0073, +0.0090] | -0.0079 [-0.0146, -0.0017] | [-0.0156, -0.0006] | NC/NC/NC; NC |
| C4 AB OPM vs PDB N (302; 200–399) | B | SmallCNN | 0.9968 [0.9926, 0.9993] | +0.0086 [+0.0029, +0.0155] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4 AB OPM vs PDB N (302; 200–399) | B | B8 KD win. | 0.9882 [0.9802, 0.9944] | +0.0000 [+0.0000, +0.0000] | -0.0086 [-0.0155, -0.0029] | [-0.0170, -0.0020] | — (ref.); NC |
| C4 AB OPM vs PDB N (302; 200–399) | B | B2 AA comp. | 0.8101 [0.7740, 0.8428] | -0.1781 [-0.2072, -0.1490] | -0.1867 [-0.2162, -0.1582] | [-0.2218, -0.1542] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | ESM-2 (α≤100) | 0.9673 [0.9478, 0.9829] | +0.0155 [-0.0041, +0.0361] | +0.0174 [-0.0032, +0.0385] | [-0.0079, +0.0419] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | ESM-2 (α=1000) | 0.9811 [0.9653, 0.9938] | +0.0294 [+0.0130, +0.0480] | +0.0312 [+0.0134, +0.0507] | [+0.0103, +0.0554] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | ProtT5 L6 | 0.9849 [0.9705, 0.9963] | +0.0332 [+0.0161, +0.0517] | +0.0351 [+0.0172, +0.0547] | [+0.0134, +0.0590] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | Ankh L12/24 | 0.9385 [0.9107, 0.9633] | -0.0132 [-0.0367, +0.0100] | -0.0114 [-0.0352, +0.0129] | [-0.0392, +0.0186] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | SmallCNN | 0.9499 [0.9264, 0.9704] | -0.0019 [-0.0205, +0.0156] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | B8 KD win. | 0.9517 [0.9299, 0.9710] | +0.0000 [+0.0000, +0.0000] | +0.0019 [-0.0156, +0.0205] | [-0.0208, +0.0245] | — (ref.); NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | A | B2 AA comp. | 0.6968 [0.6419, 0.7529] | -0.2549 [-0.3026, -0.2055] | -0.2530 [-0.2991, -0.2052] | [-0.3064, -0.1980] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | ESM-2 (α≤100) | 0.9961 [0.9915, 0.9992] | +0.0121 [+0.0025, +0.0237] | -0.0005 [-0.0028, +0.0019] | [-0.0033, +0.0024] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | ESM-2 (α=1000) | 0.9964 [0.9926, 0.9990] | +0.0124 [+0.0032, +0.0238] | -0.0002 [-0.0030, +0.0030] | [-0.0038, +0.0036] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | ProtT5 L6 | 0.9960 [0.9919, 0.9990] | +0.0120 [+0.0026, +0.0236] | -0.0005 [-0.0037, +0.0028] | [-0.0045, +0.0035] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | Ankh L12/24 | 0.9940 [0.9867, 0.9991] | +0.0101 [+0.0001, +0.0217] | -0.0025 [-0.0075, +0.0016] | [-0.0086, +0.0024] | NC/NC/NC; NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | SmallCNN | 0.9966 [0.9920, 0.9997] | +0.0126 [+0.0029, +0.0242] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | B8 KD win. | 0.9840 [0.9687, 0.9952] | +0.0000 [+0.0000, +0.0000] | -0.0126 [-0.0242, -0.0029] | [-0.0274, -0.0020] | — (ref.); NC |
| C4_NOVEL AB OPM vs PDB N (166; <200) | B | B2 AA comp. | 0.8025 [0.7551, 0.8487] | -0.1814 [-0.2223, -0.1416] | -0.1940 [-0.2335, -0.1552] | [-0.2401, -0.1482] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | ESM-2 (α≤100) | 0.9655 [0.9414, 0.9853] | -0.0007 [-0.0262, +0.0230] | +0.0038 [-0.0212, +0.0289] | [-0.0255, +0.0345] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | ESM-2 (α=1000) | 0.9836 [0.9681, 0.9948] | +0.0174 [-0.0024, +0.0375] | +0.0219 [+0.0020, +0.0438] | [-0.0014, +0.0473] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | ProtT5 L6 | 0.9902 [0.9703, 1.0000] | +0.0239 [+0.0027, +0.0450] | +0.0285 [+0.0073, +0.0510] | [+0.0022, +0.0551] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | Ankh L12/24 | 0.9572 [0.9266, 0.9812] | -0.0090 [-0.0361, +0.0163] | -0.0045 [-0.0320, +0.0228] | [-0.0379, +0.0276] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | SmallCNN | 0.9617 [0.9382, 0.9805] | -0.0045 [-0.0239, +0.0131] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | B8 KD win. | 0.9662 [0.9454, 0.9844] | +0.0000 [+0.0000, +0.0000] | +0.0045 [-0.0131, +0.0239] | [-0.0163, +0.0275] | — (ref.); NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | A | B2 AA comp. | 0.7315 [0.6680, 0.7922] | -0.2347 [-0.2906, -0.1825] | -0.2301 [-0.2810, -0.1789] | [-0.2915, -0.1721] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | ESM-2 (α≤100) | 0.9953 [0.9878, 0.9995] | +0.0103 [-0.0019, +0.0245] | -0.0038 [-0.0097, +0.0006] | [-0.0112, +0.0012] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | ESM-2 (α=1000) | 0.9938 [0.9845, 0.9995] | +0.0088 [-0.0042, +0.0234] | -0.0052 [-0.0131, +0.0003] | [-0.0148, +0.0009] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | ProtT5 L6 | 0.9970 [0.9922, 1.0000] | +0.0120 [+0.0018, +0.0256] | -0.0021 [-0.0059, +0.0011] | [-0.0069, +0.0016] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | Ankh L12/24 | 0.9867 [0.9695, 0.9995] | +0.0017 [-0.0160, +0.0195] | -0.0124 [-0.0262, -0.0013] | [-0.0296, +0.0001] | NC/NC/NC; NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | SmallCNN | 0.9991 [0.9965, 1.0000] | +0.0141 [+0.0031, +0.0284] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | B8 KD win. | 0.9850 [0.9679, 0.9972] | +0.0000 [+0.0000, +0.0000] | -0.0141 [-0.0284, -0.0031] | [-0.0309, -0.0018] | — (ref.); NC |
| C4b AB OPM×SP269 vs PDB N (114; <200) | B | B2 AA comp. | 0.7927 [0.7300, 0.8469] | -0.1923 [-0.2437, -0.1446] | -0.2064 [-0.2582, -0.1593] | [-0.2691, -0.1515] | NC/NC/NC; NC |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | ESM-2 (α≤100) | 0.7113 [0.6836, 0.7382] | +0.0955 [+0.0818, +0.1093] | +0.0464 [+0.0370, +0.0562] | [+0.0355, +0.0582] | NE/NE/NE; NE |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | ESM-2 (α=1000) | 0.7108 [0.6832, 0.7380] | +0.0950 [+0.0812, +0.1086] | +0.0458 [+0.0368, +0.0554] | [+0.0350, +0.0574] | NE/NE/NE; NE |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | ProtT5 L6 | 0.6714 [0.6437, 0.7004] | +0.0556 [+0.0427, +0.0686] | +0.0064 [-0.0023, +0.0153] | [-0.0036, +0.0169] | NE/NE/NE; NE |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | Ankh L12/24 | 0.7091 [0.6829, 0.7357] | +0.0932 [+0.0798, +0.1070] | +0.0441 [+0.0354, +0.0535] | [+0.0337, +0.0556] | NE/NE/NE; NE |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | SmallCNN | 0.6650 [0.6380, 0.6923] | +0.0491 [+0.0392, +0.0590] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NE/NE/NE; — (ref.) |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | B8 KD win. | 0.6158 [0.5871, 0.6444] | +0.0000 [+0.0000, +0.0000] | -0.0491 [-0.0590, -0.0392] | [-0.0606, -0.0374] | — (ref.); NE |
| C3_OPP OPM TM vs SP269 (928; ≥400) | A | B2 AA comp. | 0.6900 [0.6642, 0.7146] | +0.0742 [+0.0559, +0.0925] | +0.0251 [+0.0081, +0.0430] | [+0.0045, +0.0462] | NE/NE/NE; NE |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | ESM-2 (α≤100) | 0.7976 [0.7570, 0.8356] | +0.0585 [+0.0222, +0.0942] | +0.0612 [+0.0290, +0.0947] | [+0.0233, +0.1010] | NC/NC/NC; NC |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | ESM-2 (α=1000) | 0.8391 [0.8030, 0.8733] | +0.0999 [+0.0647, +0.1358] | +0.1027 [+0.0714, +0.1363] | [+0.0645, +0.1442] | NC/NC/NC; NC |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | ProtT5 L6 | 0.7770 [0.7352, 0.8189] | +0.0378 [+0.0082, +0.0679] | +0.0406 [+0.0135, +0.0681] | [+0.0103, +0.0732] | NC/NC/NC; NC |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | Ankh L12/24 | 0.7574 [0.7130, 0.8012] | +0.0182 [-0.0159, +0.0495] | +0.0209 [-0.0071, +0.0488] | [-0.0118, +0.0534] | NC/NC/NC; NC |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | SmallCNN | 0.7364 [0.6898, 0.7824] | -0.0027 [-0.0258, +0.0204] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | B8 KD win. | 0.7392 [0.6941, 0.7833] | +0.0000 [+0.0000, +0.0000] | +0.0027 [-0.0204, +0.0258] | [-0.0250, +0.0302] | — (ref.); NC |
| C4_OPP_A AB OPM vs SP269 (246; 200–399) | A | B2 AA comp. | 0.6516 [0.6030, 0.6999] | -0.0876 [-0.1385, -0.0357] | -0.0848 [-0.1297, -0.0370] | [-0.1388, -0.0295] | NC/NC/NC; NC |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | ESM-2 (α≤100) | 0.9823 [0.9737, 0.9895] | +0.1259 [+0.0993, +0.1543] | +0.1593 [+0.1316, +0.1870] | [+0.1265, +0.1920] | NC/NC/NC; NC |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | ESM-2 (α=1000) | 0.9820 [0.9737, 0.9890] | +0.1256 [+0.0986, +0.1541] | +0.1589 [+0.1306, +0.1874] | [+0.1262, +0.1920] | NC/NC/NC; NC |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | ProtT5 L6 | 0.9837 [0.9749, 0.9911] | +0.1273 [+0.1019, +0.1539] | +0.1607 [+0.1319, +0.1894] | [+0.1269, +0.1936] | NC/NC/NC; NC |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | Ankh L12/24 | 0.9695 [0.9553, 0.9819] | +0.1131 [+0.0864, +0.1403] | +0.1465 [+0.1164, +0.1758] | [+0.1112, +0.1795] | NC/NC/NC; NC |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | SmallCNN | 0.8230 [0.7898, 0.8556] | -0.0334 [-0.0622, -0.0040] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | NC/NC/NC; — (ref.) |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | B8 KD win. | 0.8564 [0.8214, 0.8883] | +0.0000 [+0.0000, +0.0000] | +0.0334 [+0.0040, +0.0622] | [-0.0029, +0.0681] | — (ref.); NC |
| C4_OPP_B AB OPM vs TM (294; 200–399) | B | B2 AA comp. | 0.5903 [0.5440, 0.6365] | -0.2661 [-0.3117, -0.2203] | -0.2327 [-0.2723, -0.1945] | [-0.2818, -0.1876] | NC/NC/NC; NC |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | ESM-2 (α≤100) | 0.8861 [0.8694, 0.9026] | -0.0228 [-0.0363, -0.0091] | -0.0186 [-0.0322, -0.0053] | [-0.0351, -0.0027] | >thr=42.8% (fail) |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | ESM-2 (α=1000) | 0.9083 [0.8932, 0.9229] | -0.0007 [-0.0128, +0.0115] | +0.0035 [-0.0083, +0.0155] | [-0.0105, +0.0177] | >thr=43.5% (fail) |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | ProtT5 L6 | 0.9440 [0.9311, 0.9556] | +0.0351 [+0.0248, +0.0463] | +0.0393 [+0.0288, +0.0499] | [+0.0264, +0.0518] | >thr=88.2% (fail) |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | Ankh L12/24 | 0.8918 [0.8742, 0.9081] | -0.0172 [-0.0306, -0.0040] | -0.0129 [-0.0260, -0.0005] | [-0.0289, +0.0022] | >thr=38.0% (fail) |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | SmallCNN | 0.9047 [0.8899, 0.9195] | -0.0042 [-0.0132, +0.0052] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | >thr=51.8% (fail) |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | B8 KD win. | 0.9090 [0.8945, 0.9223] | +0.0000 [+0.0000, +0.0000] | +0.0042 [-0.0052, +0.0132] | [-0.0068, +0.0152] | >thr=62.9% (fail) |
| P3 Bleed A: SP269 vs Swiss N (848; ≥400) | A | B2 AA comp. | 0.6444 [0.6195, 0.6681] | -0.2646 [-0.2864, -0.2429] | -0.2603 [-0.2810, -0.2404] | [-0.2847, -0.2364] | >thr=15.1% (moderate) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | ESM-2 (α≤100) | 0.8426 [0.8225, 0.8613] | +0.1206 [+0.0993, +0.1426] | -0.0491 [-0.0650, -0.0332] | [-0.0678, -0.0306] | >thr=18.7% (fail) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | ESM-2 (α=1000) | 0.8701 [0.8519, 0.8876] | +0.1482 [+0.1263, +0.1710] | -0.0216 [-0.0362, -0.0074] | [-0.0385, -0.0040] | >thr=15.4% (fail) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | ProtT5 L6 | 0.7507 [0.7268, 0.7746] | +0.0287 [+0.0036, +0.0539] | -0.1410 [-0.1603, -0.1218] | [-0.1644, -0.1184] | >thr=12.8% (fail) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | Ankh L12/24 | 0.8423 [0.8237, 0.8616] | +0.1203 [+0.0975, +0.1434] | -0.0494 [-0.0646, -0.0340] | [-0.0679, -0.0311] | >thr=17.0% (fail) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | SmallCNN | 0.8917 [0.8744, 0.9080] | +0.1697 [+0.1502, +0.1903] | +0.0000 [+0.0000, +0.0000] | [+0.0000, +0.0000] | >thr=65.8% (fail) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | B8 KD win. | 0.7220 [0.6976, 0.7461] | +0.0000 [+0.0000, +0.0000] | -0.1697 [-0.1903, -0.1502] | [-0.1944, -0.1466] | >thr=37.9% (fail) |
| P3 Bleed B: OPM TM vs N (866; ≥400) | B | B2 AA comp. | 0.7559 [0.7321, 0.7773] | +0.0339 [+0.0081, +0.0586] | -0.1358 [-0.1533, -0.1180] | [-0.1569, -0.1154] | >thr=52.3% (fail) |

**Table S15.** OSF v1 feature-locality gradient on length- and domain-matched pure 30%-identity clusters (max|SMD|<0.0001, rounded to 0.0000 via exact taxonomic-domain matching and nearest-length neighbor pairing from >48,000 background candidates). Four-tier baseline ladder: Floor (20-D AA composition), Motif, leak-free Context (primary comparator: 37-D excluding SP/TM/localization for N-linked glycosylation; 28-D with 3.5-period Fourier harmonics for coiled-coil), and Skyline (annotation ceiling). p_H denotes Holm-adjusted p across the 4 primary tests. *Coiled-coil positive proteins carrying ECO:0000255 predicted (or ECO:0000269 experimental) evidence are 11,555/12,057 (95.84%) and 97/12,057 (0.80%), respectively, among the 12,057 coiled-coil-positive proteins in the clean 452,500-protein Swiss-Prot universe (denominator = 12,057 coiled positives, not all 452,500 proteins); in the separate 409 pure-cluster coiled-coil AB positive proteins (n = 409), the rates are 397/409 (97.07%) ECO:0000255 and 5/409 (1.22%) ECO:0000269. Experimental ECO:0000269 subset retains n=245/245 pairs from the pre-registered n=398 target under the frozen Q9 cluster-representative rule (Deviation #6); it is restricted to Δ sign consistency (both probes positive vs Context) and H1c bleed-tier consistency was NOT computed (no subset bleed evaluation archived), with no δ=0.01 TOST permitted by OSF v1 Q14. Conditional bleed is mandatory for the coupled N-linked pair (raw and conditional >thr% percentages are shown in parentheses after each bleed AUROC) and not defined (—) for the coiled-coil rows. Except for the four primary Holm tests, Q18 secondary-family contrasts (Floor/Motif/Skyline, conditional/opposing bleed, ECO subset) are unadjusted exploratory results because OSF v1 secondary BH-FDR was not executed (Deviation #14, expanded 2026-12-28). Online MDL, span-fraction, 5-seed, and 200-permutation controls appear in Additional file 1: Table S7. Values in parentheses in the opposing-class column denote the matched Context baseline and the difference (probe minus Context); differences are computed from unrounded AUROCs.

| Feature (role; n_AB) | Floor / Motif / Ctx / Sky | ESM-2 [95% CI] | Δ vs Ctx [90% CI] (p_H) | Bleed AUROC (>thr%) raw / cond. | Opposing 50/50 (vs Ctx) | Sensitivity / Res. L8 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| N-linked glyc. (pri.; 2737) | 0.753 / 0.675 / 0.808 / 0.998 | 0.9495 [0.9439, 0.9549] | +0.1412 [+0.1320, +0.1500] (0.002) | 0.7288 (25.2%) / 0.7296 (25.4%) | 0.6348 (Context 0.8294; Δ -0.1946) | ECO269(245): 0.9646 (Δ=+0.1396); Res 0.9989 |
| SP in Glyc×SP (pri.; 2737) | 0.745 / 0.957 / 0.968 / 0.998 | 0.9908 [0.9883, 0.9929] | +0.0231 [+0.0193, +0.0269] (0.002) | 0.8550 (28.2%) / 0.8438 (19.8%) | 0.9258 (Context 0.8230; Δ +0.1028) | ECO269(245): 0.9921 (Δ=+0.0192); Res 0.9984 |
| Coiled-coil* (sec.; 409) | 0.759 / 0.799 / 0.830 / 0.992 | 0.8901 [0.8682, 0.9117] | +0.0599 [+0.0422, +0.0774] (0.002) | 0.3953 (6.0%) / — | 0.9382 (Context 0.9299; Δ +0.0083) | 5-fold CV: 0.8931 (Δ=+0.0884); Res 0.9585 |
| TM in Coil×TM (sec.; 409) | 0.524 / 0.913 / 0.929 / 1.000 | 0.9824 [0.9739, 0.9895] | +0.0530 [+0.0404, +0.0659] (0.002) | 0.5457 (6.8%) / — | 0.9738 (Context 0.9697; Δ +0.0040) | 5-fold CV: 0.9756 (Δ=+0.0422); Res 0.9827 |

**Table S16.** Canonical α=1.0 endpoint table for the prospectively registered ESM-2 Layer-8 LEACE directional erasure (nats/token, amino-acid-matched span minus non-span Δlogp; 2,000 paired cluster-bootstrap draws). Direction validation auto-switched both features from mean-pooled w_mean to within-protein AA-matched w_res_within (TM: cos=0.0268, w_mean AUC=0.6371 vs w_res_within=0.9522; SP: cos=0.0206, w_mean AUC=0.8640 vs w_res_within=0.9984). |ΔΔ|/P95 reports |ΔΔlogp| / P95(|rand_iso|), where P95(|rand_iso|) = 0.00059 (SP) and 0.00100 (TM); ρ is dose–response Spearman rank correlation across α=0–2.0. The causal-usage criterion required ΔΔlogp ≤ −0.10 nats/token alongside |ΔΔ|/P95 > 3.0×; at α = 1.0 all interventions remained inside the ±0.03 nats/token band, whereas SP LEACE exceeded it at α = 2.0 (Table S8). Because w_mean failed gate 4.2 direction validation only, closed-form LEACE(w_mean) erasure was never run and its causal effect is untested: erasure targets w_res,within rather than the mean-pooled probe direction. The Rank-1 projection (w_mean) condition in this table and Fig. 3b is a rank-1 projection control along w_mean, not closed-form LEACE erasure of w_mean, and does not constitute a test of LEACE(w_mean). All full LEACE results are restricted to direction w_res,within at ESM-2 layer 8 and stated dose α (canonical α=1.0). Complete dose-response (α=0.5–2.0) and summary distributions of the 80 random-direction controls (40 per feature: 20 isotropic and 20 orthogonal; overall random mean range -0.001003 to +0.000575 nats/token) are summarized in Additional file 1: Table S8 (4 summary rows), with all 80 individual values and intervals archived in results/extension/erasure/erasure_random_controls.csv. Non-random positive-direction controls with 95% CIs excluding 0 on SP (Opposing LEACE +0.00326 [+0.00069, +0.00587]; Hydrophobicity +0.00342 [+0.00145, +0.00547]) are small positive shifts opposite to MLM degradation, not null random draws.

| Feature (n) | Condition (Layer 8, α=1.0) | Mean ΔΔlogp [95% CI] | 90% CI | \|ΔΔ\|/P95 | ρ | Classification |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| SP (495) | LEACE (within-protein w_res) | -0.01010 [-0.01627, -0.00363] | [-0.01524, -0.00475] | 17.19× | -1.00 | sub-threshold trace |
| SP (495) | Rank-1 projection (w_res) | +0.00111 [-0.00040, +0.00257] | [-0.00012, +0.00228] | 1.88× | +0.90 | sub-threshold trace |
| SP (495) | Rank-1 projection (w_mean) | +0.00038 [-0.00041, +0.00112] | [-0.00029, +0.00103] | 0.65× | — | control |
| SP (495) | Opposing LEACE (TM dir.) | +0.00326 [+0.00069, +0.00587] | [+0.00105, +0.00555] | 5.55× | — | control |
| SP (495) | Permuted-label LEACE | +0.00075 [+0.00019, +0.00132] | [+0.00027, +0.00122] | 1.28× | — | control |
| SP (495) | Hydrophobicity (Rank-1) | +0.00342 [+0.00145, +0.00547] | [+0.00175, +0.00511] | 5.83× | — | control |
| TM (500) | LEACE (within-protein w_res) | +0.00149 [-0.00286, +0.00599] | [-0.00220, +0.00518] | 1.49× | -0.30 | sub-threshold trace |
| TM (500) | Rank-1 projection (w_res) | +0.00023 [-0.00055, +0.00103] | [-0.00044, +0.00090] | 0.23× | +0.30 | sub-threshold trace |
| TM (500) | Rank-1 projection (w_mean) | -0.00050 [-0.00124, +0.00020] | [-0.00115, +0.00011] | 0.50× | — | control |
| TM (500) | Opposing LEACE (SP dir.) | +0.00078 [-0.00268, +0.00433] | [-0.00206, +0.00392] | 0.78× | — | control |
| TM (500) | Permuted-label LEACE | +0.00042 [-0.00027, +0.00115] | [-0.00016, +0.00102] | 0.42× | — | control |
| TM (500) | Hydrophobicity (Rank-1) | +0.00207 [-0.00067, +0.00479] | [-0.00014, +0.00435] | 2.07× | — | control |
| SP (495) | Residual dir. (Rank-1) | +0.00110 [-0.00031, +0.00252] | [-0.00006, +0.00233] | 1.87× | — | control |
| TM (500) | Residual dir. (Rank-1) | +0.00021 [-0.00056, +0.00101] | [-0.00044, +0.00090] | 0.20× | — | control |

**Table S17.** Evidence hierarchy separating prospectively OSF-registered single-shot confirmatory tests, locally pre-specified plans, and post-hoc exploratory diagnostics across the study. Full commit SHAs, dataset SHA-256 checksums, and the complete deviation ledger appear in Additional file 1: Notes S1 and S4–S6: 17 historical rows in the deviation log file map transparently to 16 numbered deviations (#1–#12 = rows 1–12; #13 combines the two 2026-12-26 OSF v2 Track B rows on 7,580-sequence extraction scope and local M2 MPS platform; #14–#16 added 2026-12-28 cover BH-FDR non-execution, OPM-only label sourcing, and SmallCNN non-parameter-matching).

| Evidence Tier | Study Component | Provenance & Freeze | Homology & Covariate Control | Multiplicity / Decision Rule |
| --- | --- | --- | --- | --- |
| Prospective OSF v2 (Confirmatory) | Independent OPM TM & ECO:0000269 SP single-shot audit (7,580 seqs) | Public OSF timestamp (2026-12-26; 8tbes); zero retraining | Zero 30%-cluster overlap with dev splits; 1:1 matched cohorts | Holm on matched four-PLM rows pooled per file (P1 m=12, P2 m=44; separate p_vs_B8_holm and p_vs_SmallCNN_holm columns; pooled vs per-cohort boundary not uniquely fixed in OSF); TOST δ=0.01 restricted to n≥400; secondary BH-FDR not executed (Deviation #14; Note S6) |
| Prospective OSF v1 (Confirmatory) | Feature-locality gradient (Glyc×SP, Coil×TM) & Layer-8 LEACE | OSF public timestamp (2026-12-25T14:24:20Z; kxhsp; public=True verified 2026-12-28); 25-Q template | Pure 30% clusters; max\|SMD\|<0.0001; ECO:0000269 n=245 check | Holm across 4 primary tests (confirmed); secondary Q18 BH-FDR NOT executed (Deviation #14 addendum); ±0.03 bystander vs −0.10 usage gate (Notes S1–S3) |
| Locally Frozen Plans (Pre-specified) | Primary TM×SP audit (ESM-2) & cross-family ProtT5-XL / Ankh-base | Local Git commits prior to initial held-out test (Notes S1, S4–S5; test_AB later reused ~70 times) | Pure 30% clusters; 50/50 caliper matching; −s 7.5 NN check | 2,000 paired cluster bootstraps; explicit opposing & excision gates |
| Exploratory / Post-hoc Diagnostics | B8, SmallCNN, Res-L8, X-LEACE, error analysis, extra pairs (ActSite/Disulfid/ZnBind) | Fit strictly on training clusters; zero tuning on test set | Pure 30% clusters; optimal 1:1 50/50 matching | Unadjusted CIs & Mann–Whitney / Fisher tests; labeled exploratory (Notes S2, S5) |
| Queued Prospective (Track A) | Post-2026_04 temporal blind Swiss-Prot validation | Pre-specified in OSF v2 (8tbes); pending UniProt release | Zero 30%-cluster overlap with 2026_04; n_AB ≥ 200 gate | Same single-shot Holm + TOST pipeline upon release |

**Table S18.** Complete 142-row exploratory biological error-analysis enrichment table (Mann-Whitney U median differences / Fisher exact odds ratios with % rates, unadjusted for multiplicity; p-values formatted uniformly in scientific notation; source: results/stage10_error_analysis/enrichment.csv). For the Fisher exact signal-anchor odds ratio (OR = 25.04), cells are a=21, b=104, c=3, d=372 (21/125 = 16.8% vs 3/375 = 0.8%) with Woolf log-Wald 95% CI [7.33, 85.58] reported in Table S13.

| Cohort | Feature | Test | n_err | n_ok | Err stat | Ok stat | Effect | Unit | p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| B only ProbeA FP ESM2 | length | MannWhitneyU | 236 | 264 | 240.5 | 216 | +24.5000 | median diff | 3.39 × 10⁻¹ |
| B only ProbeA FP ESM2 | kd19 max | MannWhitneyU | 236 | 264 | 1.879 | 1.774 | +0.1053 | median diff | 1.01 × 10⁻⁴ |
| B only ProbeA FP ESM2 | rel pos max w19 | MannWhitneyU | 236 | 264 | 0.0234 | 0.0222 | +0.0012 | median diff | 3.36 × 10⁻¹ |
| B only ProbeA FP ESM2 | nt30 mean kd | MannWhitneyU | 236 | 264 | 0.8733 | 0.7867 | +0.0867 | median diff | 5.42 × 10⁻³ |
| B only ProbeA FP ESM2 | nt35 max hcore9 | MannWhitneyU | 236 | 264 | 2.933 | 2.806 | +0.1278 | median diff | 1.55 × 10⁻² |
| B only ProbeA FP ESM2 | nt50 minus rest kd | MannWhitneyU | 236 | 264 | 0.7173 | 0.743 | -0.0257 | median diff | 6.09 × 10⁻¹ |
| B only ProbeA FP ESM2 | sp len | MannWhitneyU | 235 | 261 | 22 | 22 | +0.0000 | median diff | 8.50 × 10⁻¹ |
| B only ProbeA FP ESM2 | domain Eukaryota | Fisher exact | 236 | 264 | 76.27 | 59.09 | +2.2253 | odds ratio | 5.75 × 10⁻⁵ |
| B only ProbeA FP ESM2 | domain Bacteria | Fisher exact | 236 | 264 | 19.49 | 37.12 | +0.4101 | odds ratio | 1.31 × 10⁻⁵ |
| B only ProbeA FP ESM2 | domain Archaea | Fisher exact | 236 | 264 | 1.69 | 1.52 | +1.1207 | odds ratio | 1.00 × 10⁰ |
| B only ProbeA FP ESM2 | loc ER / Golgi / Endomembrane | Fisher exact | 236 | 264 | 2.97 | 3.03 | +0.9782 | odds ratio | 1.00 × 10⁰ |
| B only ProbeA FP ESM2 | loc Membrane / Cell membrane | Fisher exact | 236 | 264 | 13.98 | 11.36 | +1.2680 | odds ratio | 4.19 × 10⁻¹ |
| B only ProbeA FP ESM2 | loc Other | Fisher exact | 236 | 264 | 5.93 | 6.06 | +0.9775 | odds ratio | 1.00 × 10⁰ |
| B only ProbeA FP ESM2 | loc Secreted / Extracellular | Fisher exact | 236 | 264 | 58.9 | 59.09 | +0.9921 | odds ratio | 1.00 × 10⁰ |
| B only ProbeA FP ESM2 | loc Unannotated | Fisher exact | 236 | 264 | 18.22 | 18.94 | +0.9536 | odds ratio | 9.08 × 10⁻¹ |
| B only ProbeA FP ProtT5 | length | MannWhitneyU | 451 | 49 | 226 | 255 | -29.0000 | median diff | 2.56 × 10⁻¹ |
| B only ProbeA FP ProtT5 | kd19 max | MannWhitneyU | 451 | 49 | 1.853 | 1.468 | +0.3842 | median diff | 6.39 × 10⁻⁸ |
| B only ProbeA FP ProtT5 | rel pos max w19 | MannWhitneyU | 451 | 49 | 0.0234 | 0.0168 | +0.0067 | median diff | 6.92 × 10⁻¹ |
| B only ProbeA FP ProtT5 | nt30 mean kd | MannWhitneyU | 451 | 49 | 0.85 | 0.5167 | +0.3333 | median diff | 1.50 × 10⁻⁵ |
| B only ProbeA FP ProtT5 | nt35 max hcore9 | MannWhitneyU | 451 | 49 | 2.922 | 2.344 | +0.5778 | median diff | 1.54 × 10⁻⁹ |
| B only ProbeA FP ProtT5 | nt50 minus rest kd | MannWhitneyU | 451 | 49 | 0.7462 | 0.4527 | +0.2936 | median diff | 1.24 × 10⁻³ |
| B only ProbeA FP ProtT5 | sp len | MannWhitneyU | 450 | 46 | 22 | 22.5 | -0.5000 | median diff | 7.22 × 10⁻¹ |
| B only ProbeA FP ProtT5 | domain Eukaryota | Fisher exact | 451 | 49 | 68.07 | 59.18 | +1.4703 | odds ratio | 2.62 × 10⁻¹ |
| B only ProbeA FP ProtT5 | domain Bacteria | Fisher exact | 451 | 49 | 27.94 | 36.73 | +0.6677 | odds ratio | 2.44 × 10⁻¹ |
| B only ProbeA FP ProtT5 | domain Archaea | Fisher exact | 451 | 49 | 1.33 | 4.08 | +0.3169 | odds ratio | 1.80 × 10⁻¹ |
| B only ProbeA FP ProtT5 | loc ER / Golgi / Endomembrane | Fisher exact | 451 | 49 | 3.1 | 2.04 | +1.5378 | odds ratio | 1.00 × 10⁰ |
| B only ProbeA FP ProtT5 | loc Membrane / Cell membrane | Fisher exact | 451 | 49 | 13.75 | 2.04 | +7.6504 | odds ratio | 1.25 × 10⁻² |
| B only ProbeA FP ProtT5 | loc Other | Fisher exact | 451 | 49 | 5.54 | 10.2 | +0.5164 | odds ratio | 2.00 × 10⁻¹ |
| B only ProbeA FP ProtT5 | loc Secreted / Extracellular | Fisher exact | 451 | 49 | 60.53 | 44.9 | +1.8823 | odds ratio | 4.60 × 10⁻² |
| B only ProbeA FP ProtT5 | loc Unannotated | Fisher exact | 451 | 49 | 16.41 | 38.78 | +0.3099 | odds ratio | 4.06 × 10⁻⁴ |
| A only ProbeB FP ESM2 | length | MannWhitneyU | 125 | 375 | 333 | 283 | +50.0000 | median diff | 2.20 × 10⁻¹ |
| A only ProbeB FP ESM2 | kd19 max | MannWhitneyU | 125 | 375 | 2.421 | 2.453 | -0.0316 | median diff | 4.98 × 10⁻¹ |
| A only ProbeB FP ESM2 | rel pos max w19 | MannWhitneyU | 125 | 375 | 0.1417 | 0.4978 | -0.3561 | median diff | 1.69 × 10⁻¹² |
| A only ProbeB FP ESM2 | nt30 mean kd | MannWhitneyU | 125 | 375 | 0.7633 | 0.1167 | +0.6467 | median diff | 5.28 × 10⁻⁷ |
| A only ProbeB FP ESM2 | nt35 max hcore9 | MannWhitneyU | 125 | 375 | 2.678 | 1.822 | +0.8556 | median diff | 8.07 × 10⁻⁸ |
| A only ProbeB FP ESM2 | nt50 minus rest kd | MannWhitneyU | 125 | 375 | 0.4979 | -0.0882 | +0.5861 | median diff | 2.28 × 10⁻¹⁰ |
| A only ProbeB FP ESM2 | n tm | MannWhitneyU | 125 | 375 | 1 | 3 | -2.0000 | median diff | 4.71 × 10⁻⁶ |
| A only ProbeB FP ESM2 | first tm start | MannWhitneyU | 125 | 375 | 13 | 34 | -21.0000 | median diff | 2.50 × 10⁻⁸ |
| A only ProbeB FP ESM2 | is type2 sa proxy (TM<=50aa or note) | Fisher exact | 125 | 375 | 88 | 63.73 | +4.1729 | odds ratio | 8.60 × 10⁻⁸ |
| A only ProbeB FP ESM2 | tm sa note explicit | Fisher exact | 125 | 375 | 16.8 | 0.8 | +25.0385 | odds ratio | 5.91 × 10⁻¹¹ |
| A only ProbeB FP ESM2 | is multi pass (n tm>=2) | Fisher exact | 125 | 375 | 46.4 | 72.8 | +0.3234 | odds ratio | 1.25 × 10⁻⁷ |
| A only ProbeB FP ESM2 | is single pass (n tm 1) | Fisher exact | 125 | 375 | 53.6 | 27.2 | +3.0918 | odds ratio | 1.25 × 10⁻⁷ |
| A only ProbeB FP ESM2 | domain Eukaryota | Fisher exact | 125 | 375 | 60.8 | 55.47 | +1.2453 | odds ratio | 3.48 × 10⁻¹ |
| A only ProbeB FP ESM2 | domain Bacteria | Fisher exact | 125 | 375 | 29.6 | 33.6 | +0.8309 | odds ratio | 4.42 × 10⁻¹ |
| A only ProbeB FP ESM2 | domain Archaea | Fisher exact | 125 | 375 | 2.4 | 5.6 | +0.4145 | odds ratio | 2.25 × 10⁻¹ |
| A only ProbeB FP ESM2 | loc ER / Golgi / Endomembrane | Fisher exact | 125 | 375 | 21.6 | 14.93 | +1.5694 | odds ratio | 9.56 × 10⁻² |
| A only ProbeB FP ESM2 | loc Membrane / Cell membrane | Fisher exact | 125 | 375 | 68.8 | 75.47 | +0.7169 | odds ratio | 1.59 × 10⁻¹ |
| A only ProbeB FP ESM2 | loc Mitochondrion / Plastid | Fisher exact | 125 | 375 | 7.2 | 9.33 | +0.7537 | odds ratio | 5.85 × 10⁻¹ |
| A only ProbeB FP ProtT5 | length | MannWhitneyU | 104 | 396 | 333 | 289 | +44.0000 | median diff | 1.99 × 10⁻¹ |
| A only ProbeB FP ProtT5 | kd19 max | MannWhitneyU | 104 | 396 | 2.432 | 2.453 | -0.0211 | median diff | 8.92 × 10⁻¹ |
| A only ProbeB FP ProtT5 | rel pos max w19 | MannWhitneyU | 104 | 396 | 0.0955 | 0.4858 | -0.3904 | median diff | 3.47 × 10⁻¹³ |
| A only ProbeB FP ProtT5 | nt30 mean kd | MannWhitneyU | 104 | 396 | 0.8717 | 0.1333 | +0.7383 | median diff | 3.25 × 10⁻⁶ |
| A only ProbeB FP ProtT5 | nt35 max hcore9 | MannWhitneyU | 104 | 396 | 2.789 | 1.778 | +1.0111 | median diff | 1.56 × 10⁻⁹ |
| A only ProbeB FP ProtT5 | nt50 minus rest kd | MannWhitneyU | 104 | 396 | 0.6387 | -0.0482 | +0.6869 | median diff | 3.19 × 10⁻¹¹ |
| A only ProbeB FP ProtT5 | n tm | MannWhitneyU | 104 | 396 | 1 | 4 | -3.0000 | median diff | 3.49 × 10⁻¹⁶ |
| A only ProbeB FP ProtT5 | first tm start | MannWhitneyU | 104 | 396 | 12 | 33.5 | -21.5000 | median diff | 3.91 × 10⁻⁸ |
| A only ProbeB FP ProtT5 | is type2 sa proxy (TM<=50aa or note) | Fisher exact | 104 | 396 | 86.54 | 65.4 | +3.4004 | odds ratio | 1.36 × 10⁻⁵ |
| A only ProbeB FP ProtT5 | tm sa note explicit | Fisher exact | 104 | 396 | 18.27 | 1.26 | +17.4800 | odds ratio | 4.58 × 10⁻¹⁰ |
| A only ProbeB FP ProtT5 | is multi pass (n tm>=2) | Fisher exact | 104 | 396 | 36.54 | 73.99 | +0.2024 | odds ratio | 3.22 × 10⁻¹² |
| A only ProbeB FP ProtT5 | is single pass (n tm 1) | Fisher exact | 104 | 396 | 63.46 | 26.01 | +4.9407 | odds ratio | 3.22 × 10⁻¹² |
| A only ProbeB FP ProtT5 | domain Eukaryota | Fisher exact | 104 | 396 | 56.73 | 56.82 | +0.9964 | odds ratio | 1.00 × 10⁰ |
| A only ProbeB FP ProtT5 | domain Bacteria | Fisher exact | 104 | 396 | 31.73 | 32.83 | +0.9510 | odds ratio | 9.07 × 10⁻¹ |
| A only ProbeB FP ProtT5 | domain Archaea | Fisher exact | 104 | 396 | 3.85 | 5.05 | +0.7520 | odds ratio | 7.98 × 10⁻¹ |
| A only ProbeB FP ProtT5 | loc ER / Golgi / Endomembrane | Fisher exact | 104 | 396 | 23.08 | 14.9 | +1.7136 | odds ratio | 5.41 × 10⁻² |
| A only ProbeB FP ProtT5 | loc Membrane / Cell membrane | Fisher exact | 104 | 396 | 68.27 | 75.25 | +0.7075 | odds ratio | 1.68 × 10⁻¹ |
| A only ProbeB FP ProtT5 | loc Mitochondrion / Plastid | Fisher exact | 104 | 396 | 4.81 | 9.85 | +0.4623 | odds ratio | 1.22 × 10⁻¹ |
| AB ProbeA FN ESM2 | length | MannWhitneyU | 58 | 1600 | 500 | 423.5 | +76.5000 | median diff | 3.50 × 10⁻¹ |
| AB ProbeA FN ESM2 | kd19 max | MannWhitneyU | 58 | 1600 | 1.9 | 2.526 | -0.6263 | median diff | 7.05 × 10⁻⁹ |
| AB ProbeA FN ESM2 | rel pos max w19 | MannWhitneyU | 58 | 1600 | 0.3442 | 0.773 | -0.4287 | median diff | 5.90 × 10⁻³ |
| AB ProbeA FN ESM2 | nt30 mean kd | MannWhitneyU | 58 | 1600 | 0.66 | 0.8167 | -0.1567 | median diff | 5.59 × 10⁻³ |
| AB ProbeA FN ESM2 | nt35 max hcore9 | MannWhitneyU | 58 | 1600 | 2.617 | 2.811 | -0.1944 | median diff | 1.68 × 10⁻³ |
| AB ProbeA FN ESM2 | nt50 minus rest kd | MannWhitneyU | 58 | 1600 | 0.5577 | 0.5403 | +0.0174 | median diff | 5.96 × 10⁻¹ |
| AB ProbeA FN ESM2 | n tm | MannWhitneyU | 58 | 1600 | 1 | 1 | +0.0000 | median diff | 1.32 × 10⁻¹ |
| AB ProbeA FN ESM2 | first tm start | MannWhitneyU | 58 | 1600 | 324 | 248.5 | +75.5000 | median diff | 3.19 × 10⁻¹ |
| AB ProbeA FN ESM2 | is type2 sa proxy (TM<=50aa or note) | Fisher exact | 58 | 1600 | 0 | 0.19 | +0.0000 | odds ratio | 1.00 × 10⁰ |
| AB ProbeA FN ESM2 | tm sa note explicit | Fisher exact | 58 | 1600 | 0 | 0 | +nan | odds ratio | 1.00 × 10⁰ |
| AB ProbeA FN ESM2 | is multi pass (n tm>=2) | Fisher exact | 58 | 1600 | 27.59 | 20.56 | +1.4717 | odds ratio | 1.91 × 10⁻¹ |
| AB ProbeA FN ESM2 | is single pass (n tm 1) | Fisher exact | 58 | 1600 | 72.41 | 79.44 | +0.6795 | odds ratio | 1.91 × 10⁻¹ |
| AB ProbeA FN ESM2 | sp len | MannWhitneyU | 58 | 1587 | 23 | 22 | +1.0000 | median diff | 3.74 × 10⁻¹ |
| AB ProbeA FN ESM2 | domain Eukaryota | Fisher exact | 58 | 1600 | 63.79 | 79.44 | +0.4561 | odds ratio | 7.85 × 10⁻³ |
| AB ProbeA FN ESM2 | domain Bacteria | Fisher exact | 58 | 1600 | 29.31 | 7.5 | +5.1138 | odds ratio | 1.55 × 10⁻⁶ |
| AB ProbeA FN ESM2 | domain Archaea | Fisher exact | 58 | 1600 | 5.17 | 0.88 | +6.1792 | odds ratio | 1.95 × 10⁻² |
| AB ProbeA FN ESM2 | loc ER / Golgi / Endomembrane | Fisher exact | 58 | 1600 | 6.9 | 21.25 | +0.2745 | odds ratio | 7.41 × 10⁻³ |
| AB ProbeA FN ESM2 | loc Membrane / Cell membrane | Fisher exact | 58 | 1600 | 77.59 | 69.12 | +1.5461 | odds ratio | 1.93 × 10⁻¹ |
| AB ProbeA FN ESM2 | loc Secreted / Extracellular | Fisher exact | 58 | 1600 | 13.79 | 9.31 | +1.5581 | odds ratio | 2.51 × 10⁻¹ |
| AB ProbeB FN ESM2 | length | MannWhitneyU | 195 | 1463 | 359 | 429 | -70.0000 | median diff | 2.12 × 10⁻⁴ |
| AB ProbeB FN ESM2 | kd19 max | MannWhitneyU | 195 | 1463 | 2.474 | 2.526 | -0.0526 | median diff | 1.49 × 10⁻¹ |
| AB ProbeB FN ESM2 | rel pos max w19 | MannWhitneyU | 195 | 1463 | 0.396 | 0.8006 | -0.4046 | median diff | 8.81 × 10⁻²⁰ |
| AB ProbeB FN ESM2 | nt30 mean kd | MannWhitneyU | 195 | 1463 | 0.83 | 0.81 | +0.0200 | median diff | 8.36 × 10⁻¹ |
| AB ProbeB FN ESM2 | nt35 max hcore9 | MannWhitneyU | 195 | 1463 | 2.667 | 2.811 | -0.1444 | median diff | 4.29 × 10⁻³ |
| AB ProbeB FN ESM2 | nt50 minus rest kd | MannWhitneyU | 195 | 1463 | 0.3907 | 0.5532 | -0.1624 | median diff | 4.46 × 10⁻⁵ |
| AB ProbeB FN ESM2 | n tm | MannWhitneyU | 195 | 1463 | 1 | 1 | +0.0000 | median diff | 4.62 × 10⁻⁷ |
| AB ProbeB FN ESM2 | first tm start | MannWhitneyU | 195 | 1463 | 75 | 274 | -199.0000 | median diff | 4.47 × 10⁻⁴⁰ |
| AB ProbeB FN ESM2 | is type2 sa proxy (TM<=50aa or note) | Fisher exact | 195 | 1463 | 1.03 | 0.07 | +15.1503 | odds ratio | 3.81 × 10⁻² |
| AB ProbeB FN ESM2 | tm sa note explicit | Fisher exact | 195 | 1463 | 0 | 0 | +nan | odds ratio | 1.00 × 10⁰ |
| AB ProbeB FN ESM2 | is multi pass (n tm>=2) | Fisher exact | 195 | 1463 | 36.41 | 18.73 | +2.4847 | odds ratio | 9.04 × 10⁻⁸ |
| AB ProbeB FN ESM2 | is single pass (n tm 1) | Fisher exact | 195 | 1463 | 63.59 | 81.27 | +0.4025 | odds ratio | 9.04 × 10⁻⁸ |
| AB ProbeB FN ESM2 | sp len | MannWhitneyU | 188 | 1457 | 23 | 22 | +1.0000 | median diff | 1.43 × 10⁻² |
| AB ProbeB FN ESM2 | domain Eukaryota | Fisher exact | 195 | 1463 | 66.67 | 80.52 | +0.4839 | odds ratio | 2.25 × 10⁻⁵ |
| AB ProbeB FN ESM2 | domain Bacteria | Fisher exact | 195 | 1463 | 22.56 | 6.36 | +4.2925 | odds ratio | 1.99 × 10⁻¹¹ |
| AB ProbeB FN ESM2 | domain Archaea | Fisher exact | 195 | 1463 | 1.03 | 1.03 | +1.0003 | odds ratio | 1.00 × 10⁰ |
| AB ProbeB FN ESM2 | loc ER / Golgi / Endomembrane | Fisher exact | 195 | 1463 | 14.36 | 21.6 | +0.6086 | odds ratio | 1.87 × 10⁻² |
| AB ProbeB FN ESM2 | loc Membrane / Cell membrane | Fisher exact | 195 | 1463 | 83.08 | 67.6 | +2.3528 | odds ratio | 4.76 × 10⁻⁶ |
| AB ProbeB FN ESM2 | loc Secreted / Extracellular | Fisher exact | 195 | 1463 | 1.03 | 10.59 | +0.0874 | odds ratio | 6.68 × 10⁻⁷ |
| AB ProbeA FN ProtT5 | length | MannWhitneyU | 10 | 1648 | 564 | 424 | +140.0000 | median diff | 2.19 × 10⁻¹ |
| AB ProbeA FN ProtT5 | kd19 max | MannWhitneyU | 10 | 1648 | 1.45 | 2.518 | -1.0684 | median diff | 5.17 × 10⁻⁵ |
| AB ProbeA FN ProtT5 | rel pos max w19 | MannWhitneyU | 10 | 1648 | 0.1707 | 0.7704 | -0.5997 | median diff | 1.71 × 10⁻² |
| AB ProbeA FN ProtT5 | nt30 mean kd | MannWhitneyU | 10 | 1648 | 0.26 | 0.8133 | -0.5533 | median diff | 9.18 × 10⁻⁴ |
| AB ProbeA FN ProtT5 | nt35 max hcore9 | MannWhitneyU | 10 | 1648 | 1.856 | 2.811 | -0.9556 | median diff | 3.32 × 10⁻⁴ |
| AB ProbeA FN ProtT5 | nt50 minus rest kd | MannWhitneyU | 10 | 1648 | 0.3666 | 0.5425 | -0.1760 | median diff | 3.13 × 10⁻¹ |
| AB ProbeA FN ProtT5 | n tm | MannWhitneyU | 10 | 1648 | 1 | 1 | +0.0000 | median diff | 5.06 × 10⁻¹ |
| AB ProbeA FN ProtT5 | first tm start | MannWhitneyU | 10 | 1648 | 333.5 | 249 | +84.5000 | median diff | 6.91 × 10⁻¹ |
| AB ProbeA FN ProtT5 | is type2 sa proxy (TM<=50aa or note) | Fisher exact | 10 | 1648 | 0 | 0.18 | +0.0000 | odds ratio | 1.00 × 10⁰ |
| AB ProbeA FN ProtT5 | tm sa note explicit | Fisher exact | 10 | 1648 | 0 | 0 | +nan | odds ratio | 1.00 × 10⁰ |
| AB ProbeA FN ProtT5 | is multi pass (n tm>=2) | Fisher exact | 10 | 1648 | 30 | 20.75 | +1.6366 | odds ratio | 4.43 × 10⁻¹ |
| AB ProbeA FN ProtT5 | is single pass (n tm 1) | Fisher exact | 10 | 1648 | 70 | 79.25 | +0.6110 | odds ratio | 4.43 × 10⁻¹ |
| AB ProbeA FN ProtT5 | sp len | MannWhitneyU | 10 | 1635 | 25.5 | 22 | +3.5000 | median diff | 4.55 × 10⁻¹ |
| AB ProbeA FN ProtT5 | domain Eukaryota | Fisher exact | 10 | 1648 | 30 | 79.19 | +0.1126 | odds ratio | 1.17 × 10⁻³ |
| AB ProbeA FN ProtT5 | domain Bacteria | Fisher exact | 10 | 1648 | 60 | 7.95 | +17.3702 | odds ratio | 4.56 × 10⁻⁵ |
| AB ProbeA FN ProtT5 | domain Archaea | Fisher exact | 10 | 1648 | 10 | 0.97 | +11.3333 | odds ratio | 9.82 × 10⁻² |
| AB ProbeA FN ProtT5 | loc ER / Golgi / Endomembrane | Fisher exact | 10 | 1648 | 0 | 20.87 | +0.0000 | odds ratio | 2.31 × 10⁻¹ |
| AB ProbeA FN ProtT5 | loc Membrane / Cell membrane | Fisher exact | 10 | 1648 | 100 | 69.24 | +nan | odds ratio | 3.73 × 10⁻² |
| AB ProbeA FN ProtT5 | loc Secreted / Extracellular | Fisher exact | 10 | 1648 | 0 | 9.53 | +0.0000 | odds ratio | 6.12 × 10⁻¹ |
| AB ProbeB FN ProtT5 | length | MannWhitneyU | 150 | 1508 | 225.5 | 445.5 | -220.0000 | median diff | 2.52 × 10⁻¹⁸ |
| AB ProbeB FN ProtT5 | kd19 max | MannWhitneyU | 150 | 1508 | 2.379 | 2.534 | -0.1553 | median diff | 2.93 × 10⁻⁶ |
| AB ProbeB FN ProtT5 | rel pos max w19 | MannWhitneyU | 150 | 1508 | 0.526 | 0.7894 | -0.2635 | median diff | 6.95 × 10⁻⁷ |
| AB ProbeB FN ProtT5 | nt30 mean kd | MannWhitneyU | 150 | 1508 | 0.7667 | 0.8133 | -0.0467 | median diff | 3.81 × 10⁻¹ |
| AB ProbeB FN ProtT5 | nt35 max hcore9 | MannWhitneyU | 150 | 1508 | 2.422 | 2.828 | -0.4056 | median diff | 2.65 × 10⁻⁹ |
| AB ProbeB FN ProtT5 | nt50 minus rest kd | MannWhitneyU | 150 | 1508 | 0.2403 | 0.5633 | -0.3229 | median diff | 6.00 × 10⁻¹⁰ |
| AB ProbeB FN ProtT5 | n tm | MannWhitneyU | 150 | 1508 | 2 | 1 | +1.0000 | median diff | 5.26 × 10⁻¹⁹ |
| AB ProbeB FN ProtT5 | first tm start | MannWhitneyU | 150 | 1508 | 58.5 | 270 | -211.5000 | median diff | 1.06 × 10⁻⁴⁴ |
| AB ProbeB FN ProtT5 | is type2 sa proxy (TM<=50aa or note) | Fisher exact | 150 | 1508 | 1.33 | 0.07 | +20.3649 | odds ratio | 2.30 × 10⁻² |
| AB ProbeB FN ProtT5 | tm sa note explicit | Fisher exact | 150 | 1508 | 0 | 0 | +nan | odds ratio | 1.00 × 10⁰ |
| AB ProbeB FN ProtT5 | is multi pass (n tm>=2) | Fisher exact | 150 | 1508 | 50.67 | 17.84 | +4.7304 | odds ratio | 9.49 × 10⁻¹⁸ |
| AB ProbeB FN ProtT5 | is single pass (n tm 1) | Fisher exact | 150 | 1508 | 49.33 | 82.16 | +0.2114 | odds ratio | 9.49 × 10⁻¹⁸ |
| AB ProbeB FN ProtT5 | sp len | MannWhitneyU | 142 | 1503 | 24 | 22 | +2.0000 | median diff | 3.21 × 10⁻² |
| AB ProbeB FN ProtT5 | domain Eukaryota | Fisher exact | 150 | 1508 | 62.67 | 80.5 | +0.4065 | odds ratio | 1.64 × 10⁻⁶ |
| AB ProbeB FN ProtT5 | domain Bacteria | Fisher exact | 150 | 1508 | 24 | 6.7 | +4.3992 | odds ratio | 3.73 × 10⁻¹⁰ |
| AB ProbeB FN ProtT5 | domain Archaea | Fisher exact | 150 | 1508 | 2 | 0.93 | +2.1778 | odds ratio | 1.94 × 10⁻¹ |
| AB ProbeB FN ProtT5 | loc ER / Golgi / Endomembrane | Fisher exact | 150 | 1508 | 14.67 | 21.35 | +0.6331 | odds ratio | 5.73 × 10⁻² |
| AB ProbeB FN ProtT5 | loc Membrane / Cell membrane | Fisher exact | 150 | 1508 | 78.67 | 68.5 | +1.6956 | odds ratio | 9.26 × 10⁻³ |
| AB ProbeB FN ProtT5 | loc Secreted / Extracellular | Fisher exact | 150 | 1508 | 4 | 10.01 | +0.3744 | odds ratio | 1.27 × 10⁻² |

**Table S19.** Traceability map from public OSF v1 and OSF v2 registered_meta fields and questions to manuscript statements, executed scripts/outputs, and dated deviation closure/addenda. Neither original OSF registration is rewritten. No raw p-value is altered and no post-hoc q-value is back-filled; the chosen BH-FDR closure for both OSF v1 and OSF v2 is explicit non-execution disclosure with exploratory downgrade. For row 3, the archived run_record.json note string (containing the word parameter-matched from the pre-execution plan) is a legacy pre-run label retained unaltered in the frozen JSON and superseded by the Deviation #16 disclosure here and in Note S6. All file and script names are abbreviated to short forms to ensure line wrapping.

| OSF field | Registered item | Manuscript location | Executed script / output | Deviation closure |
| --- | --- | --- | --- | --- |
| v2 72-49; 72-55 | Holm for P1/P2 (endpoints vs B8 and SmallCNN); BH-FDR for secondary analyses | Main Methods, Results and Limitations; Tables 2 and S17 | P1 and P2 CSVs freeze raw p_vs_B8 and p_vs_SmallCNN plus Holm p_vs_B8_holm and p_vs_SmallCNN_holm (file-pooled matched PLM rows: P1 m=12 over 3 cohorts; P2 m=44 over 11 probe-cohort strata); P3 bleed CSVs have raw p only; no q values | #14: documented 2026-12-28; OSF fixed Holm P1/P2 but not pooled vs per-cohort m unambiguously; frozen pooled Holm columns reported as-is without recomputation; non-Holm secondary contrasts exploratory/unadjusted |
| v2 72-2; 72-4; 72-7 | OPM/PDBTM structure-derived TM labels | Main Methods and Limitations; Note S6 | prep_pdbtm_opm.py: OPM bulk build only; PDBTM dry-run probe (1u19.xml) | #15: PDBTM only dry-run XML probe (1u19.xml); bulk mapping unimplemented; 0 PDBTM labels; OPM-only TM pools; counterfactual n/AUROC unquantified |
| v2 72-2; 72-4 | Parameter-matched small 1D-CNN | Main Table 1 and Methods; Table S11 | SmallCNN script; run_record.json (SmallCNN run); trainval CV | #16: C=8 Conv1d channels selected on trainval OOF AUROC; 3,065 vs 1,281 params (2.39-fold); run_record.json note label legacy |
| v1 Q18 (field 72-55) | BH-FDR q=0.05 for Floor/Motif/Skyline, conditional/opposing bleed, residue probes, 5-fold CV, ECO:0000269 subset | Main Limitations and Methods 5.6; Tables S7, S15 | ext_step3_gradient.py; gradient_primary_summary.csv (raw p saved ONLY for 4 primary Holm tests); gradient_controls/bleed CSVs (no raw p columns) | #14 addendum (2026-12-28): v1 BH-FDR non-execution previously omitted from #14 disclosure; categories WERE enumerated in Q18 unlike v2; raw bootstrap p not persisted for secondary contrasts so no post-hoc q back-filled; all v1 Q18 secondary contrasts downgraded to unadjusted exploratory |
| v1 Q14 (H1c); Q9 | 398 ECO:0000269 AB pairs; check Δ sign and bleed tier consistency only (no TOST) | Main Results 2.3, Methods 5.2; Note S1 #6; Tables S7, S15 | ext_step3_gradient.py (ECO269 directional-only rows compute AB vs Context AUROC and sign match) | #6 addendum (2026-12-28): realized n=245/245 after Q9 dedup (documented pre-evaluation); Δ sign consistency verified (both positive); subset bleed-tier endpoint NOT computed by script and reported as unexecuted; subset is also Q18 unadjusted secondary |
| v2 72-49; 72-51 | meaningful Δ≥0.02 and 95% CI lower >0.005 for baselines including MAIN−SmallCNN | Main Results 2.5 and Discussion 3.1; Note S6; Table S14 | stage11_eval_indep_labels.py (frozen SmallCNN difference and CI columns); checked in build_paper.py | Previously omitted from main text; now explicitly evaluated: on C1 vs SmallCNN only ESM-2 α=1,000 meets Δ≥0.02 and CI-low>0.005 (1/4 PLMs); vs B8 all 4 meet it on C1. Threshold evaluation uses archived point estimate and 95% CI only, no new experiment |

## References
