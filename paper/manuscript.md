---
title: "Hydrophobic Protein Motifs Are Linearly Decodable Across Unseen Combinations Without Exceeding Simple Biophysical Baselines: A Leakage-Controlled Four-Quadrant Probing Audit of ESM-2"
author: "[TODO: Author Name(s), Affiliation(s), Corresponding Author Email, ORCID]"
date: "2026-12-23"
keywords: "protein language models, ESM-2, linear probing, cross-feature specificity, transmembrane helix, signal peptide, label circularity"
bibliography: refs.bib
---

## Abstract

Linear probes on frozen protein language models (PLMs) frequently report near-perfect accuracy on membrane and secretory annotations, yet standard dual-feature evaluations against background negatives cannot distinguish feature-specific decodability from shared hydrophobic or secretory context. Here we report a leakage-controlled, four-quadrant linear probing audit of ESM-2 guided by a timestamped internal protocol (local Git commit `a01d15a`; no external registry timestamp) on UniProtKB/Swiss-Prot release `2026_04` (452,500 deduplicated sequences clustered at 30% identity with MMseqs2).

For transmembrane helices (`ft_transmem`, Probe A) and signal peptides (`ft_signal`, Probe B), development-split cross-validation froze layer 8 (`cos(w_A, w_B) = 0.3617`). Before one-shot evaluation, the Stage 5.5 intervention gate recorded 7/8 passes (`B/V1_excision` failed the 0.20 CI-low stop rule at `0.1529` and was manually overridden). On isolated unseen `TM × SP` pure clusters (`n_AB = 1,658`, `n_Neither = 500`, prevalence `0.768`, random AUPRC `0.7811`), headline `AB vs Neither` AUROCs were `0.9822` [`0.9727`, `0.9906`] (Probe A; AUPRC `0.9888`, MCC `0.9049`, TPR@1%FPR `0.3667` vs `0.7060` on validation; `Δ_single = -0.0012` [`-0.0123`, `+0.0099`]) and `0.9810` [`0.9736`, `0.9873`] (Probe B; AUPRC `0.9930`, MCC `0.7757`, TPR@1%FPR `0.5694`; `Δ_single = -0.0041` [`-0.0138`, `+0.0055`]). However, **simple benchmarks match or exceed ESM-2 on this headline task**: a post-hoc 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) scored `0.9860` on `TM` (`TPR@1%FPR = 0.7352`) and `0.9707` on `SP`, ESM-2 `8M` L2 (`0.9891`) exceeded `650M` L8 on `TM`, and location-keyword confounders (`B7_confounders`) scored `0.9916`.

Crucially, **post-hoc cross-feature specificity tests and dual-feature `AB` causal excision (`n = 1,631`) reveal why `AB vs Neither` overstates feature-specific decodability**: Probe A classifies `B_only` (no TM) above `Neither` at AUROC `0.8941` (`47.2%` above threshold), and Probe B classifies `A_only` (no SP) above `Neither` at `0.8484` (`25.0%` above threshold). Even after erasing **both** TM and SP spans with uncharged `GS` filler, ESM-2 probes still separated `AB` from untouched `Neither` at `0.8229` (A) and `0.8900` (B), **but for different reasons across the two probes**: **Probe A's residual signal stems primarily from `GS` edit artifacts** (`neither_gs_both_len` vs untouched `Neither`: `0.6913`), dropping to `0.6690` under symmetric edited-vs-edited control (`0.6046` matched `50/50`), while `B2_composition` dropped to chance (`0.5129` untouched, `0.5798` symmetric edited) and cannot explain Probe A's untouched score. By contrast, **Probe B's residual signal remains high after symmetric edited-vs-edited control** (`0.8285` full; `0.7733` matched `50/50`; edit artifact alone `0.6532`), staying well above `B2_composition` (`0.5875` symmetric edited; `0.6397` matched edited; `0.7580` untouched), indicating that **Probe B relies on mature-protein context outside the excised signal-peptide segment**. When instead evaluated **against the opposing single-feature class**, headline AUROC drops to `0.9051` (`AB vs B_only`) and `0.8935` (`AB vs A_only`; order-invariant optimal `50/50`: `0.9016` and `0.8549`), ESM-2 **does** outperform `B8_hydro_window` (`+0.0859` and `+0.0920`), and excising TM collapses Probe A to chance (`0.5255`) while excising SP leaves Probe A intact (`0.8957`). Exploratory tests across three additional pure-cluster pairs (`ActSite`, `Disulfid`, `ZnBind`) suggest a hypothesis worth testing in matched designs—that ESM-2 adds more over `B8` on non-local structural annotations—while `ZnBind × TM` (`n_AB = 151`) failed the internal Case-2 delta bar (`Δ_single = -0.0710`, `B8 = 0.3307`, inverted `0.6693`). Overall, hydrophobic annotations are easy to read out linearly across unseen combinations without requiring ESM-2, and rigorous probing requires opposing-class controls, causal `AB` ablations, and biophysical baselines.

## 1. Introduction

Protein language models (PLMs) trained with masked language modeling capture evolutionary and structural regularities from primary sequence corpora [@rives2021esm1b; @lin2023esm2; @uniprot2025]. A recurring question in representation probing is whether individual protein annotations remain separately linearly decodable when combined in unseen proteins [@hupkes2020compositionality; @keysers2020cfq; @dziri2023faith; @sinha2024compositional]. Yet probing studies face well-documented epistemological limits: linear decodability demonstrates accessibility to a hyperplane rather than internal usage [@belinkov2022probing; @elazar2021amnesic]; probe capacity and regularization confound interpretation [@hewitt2019control; @voita2020mdl]; and geometric separability does not imply mechanistic linearity [@park2024linear; @detlefsen2022meaningful].

Four domain-specific hazards further undermine naive PLM probing on UniProtKB annotations: (1) **cross-feature bleed and design degeneracy**—training `A-only` vs `B-only` collapses two features onto one axis, while evaluating `AB` solely against background `Neither` negatives fails to penalize probes that trigger on *any* membrane/secretory cue; (2) **label circularity and shallow biophysical shortcuts**—Swiss-Prot transmembrane and signal-peptide labels derive predominantly from automated tools such as SignalP and TMHMM [@teufel2022signalp6; @hallgren2022deeptmhmm], and amino-acid composition alone drives strong separation in PLM embeddings [@bashar2025composition]; (3) **homology and pretraining overlap**—30% sequence clustering does not eliminate remote homology or UniRef50 pretraining overlap [@suzek2015uniref; @bushuiev2024leakage; @krishnan2026ood; @teufel2023graphpart]; and (4) **layer/pooling sensitivity**—intermediate layers often outperform final layers [@joeres2026layers; @li2024featurereuse], and official guidance cautions against `<cls>` pooling [@tartici2025poolparti; @naderializadeh2025swe].

We conduct a leakage-controlled four-quadrant probing audit of ESM-2 guided by a timestamped internal protocol [@vandenakker2021prereg] (local Git commit `a01d15a`; no external registry timestamp). Beyond matched `Neither` controls [@austin2009smd], pure MMseqs2 30%-cluster splits [@steinegger2017mmseqs2], cluster-bootstrap inference [@field2007clusterboot], and leakage checklists [@kapoor2023leakage; @dallago2021flip], we incorporate post-hoc audits directly testing (i) a 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) [@kyte1982hydropathy], (ii) `ECO:0000269` experimental-evidence coverage, (iii) **cross-feature bleed (`B_only/A_only vs Neither`), opposing-class evaluation (`AB vs B_only/A_only`), and dual-feature causal excision directly on `AB` proteins**, (iv) `50/50` prevalence-balanced confounder re-matching, and (v) exploratory evaluations across ESM-2 scales, layers, poolings, and three additional feature pairs (`ActSite × SP`, `Disulfid × TM`, `ZnBind × TM`).

## 2. Materials and Methods

### 2.1 Internal Protocol, Governance, and AI-Assisted Code Audit

Following the template of @vandenakker2021prereg, we committed hypotheses, thresholds, layer candidates, and baseline definitions to a **timestamped internal protocol** (`preregistration.md`; Chinese filename `预注册.md`, local Git commit `a01d15a`) while `cache/` was empty. Because a local Git commit lacks an independent third-party timestamp (e.g., OSF/AsPredicted), we do **not** describe this study as externally preregistered. Following @kapoor2023leakage, we completed a 21-item Model Info Sheet (`model_info_sheet.md`, `泄漏自查表.md`) and a code-level leakage audit (`leakage_audit.md`, `泄漏审查.md`) performed by a separate, read-only AI agent instance; **no human reviewer external to the project examined the code prior to Stage 6**. A subsequent external strict audit (December 23, 2026) uncovered the cross-feature bleed gap, the missing `AB` causal ablation, and the retracted `final_eval.py:346` misdiagnosis, triggering Wave 5.

Open caveats from the internal audit include: `scripts/prep_b3.py` (relative path fixed in Wave 5) was initially outside the audited tree; sandbox restrictions precluded directory listing; `FROZEN_LAYER` was selected on `main.trainval`, overlapping `seed_0`—`seed_4` `val_holdout` splits (`78.9%`—`81.2%`); `run_probe()` tuned `alpha` and MCC thresholds on the same 5-fold OOF predictions; the initial `B3` cosine check inspected only the first 500 sequences (fixed across all 7,500 + 2,158 sequences in Wave 5); outermost length-decile bin edges in `data.py` used the full dataset min/max including `AB`; and `final_eval.py` was not in the 6-file audit set. Held-out `test_AB` embeddings were physically isolated under `cache/test_AB/` (`final_eval.py`, tag `final-eval-2026-12-23`, append-only outputs in `results/final/run_20261223_104715/`).

### 2.2 Dataset Construction, Clustering, and Confounder Matching

We streamed reviewed, non-fragment UniProtKB/Swiss-Prot entries [@uniprot2025] of length 50—1,022 residues (release `2026_04`; `X-Total-Results = 538,507`; raw SHA-256 checksums recorded in `data/RAW_DATA_SHA256SUMS.txt`). Dropping 1,538 unique sequences with non-standard amino acids (overlapping counts: `X`: 1,178; `U`: 247; `B`: 84; `Z`: 72; `O`: 26; sum 1,607) and MD5-deduplicating exact sequences (`-84,469`) left 452,500 unique proteins. MMseqs2 `18-8cc5c` (`easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`) [@steinegger2017mmseqs2] yielded 65,333 clusters.

For `TM × SP`, full Swiss-Prot annotations (`ft_transmem`, `ft_signal`) were used because experimental-only `_exp` leaves just 25 dual-positive proteins. Excluding 1,240 mixed clusters (`-24,442` proteins, **removing `5,913` of `7,571` (`78.1%`) `AB` proteins**) left 64,093 pure clusters (`A_only`: 10,579; `B_only`: 7,026; `AB`: 1,658; `Neither`: 44,830; OR = 1.4993). Retaining one representative per pure cluster, 3,000 `Neither` clusters were matched to **`A_only ∪ B_only`** across length deciles × four taxonomic domains (`max |SMD| = 0.0080` pool-level, `0.0069` sampled [@austin2009smd]). **`AB` did not participate in matching**; Section 3.4 reports unmatched `AB vs Neither_final_neg` SMDs and deterministic `1:1` `50/50` re-matching. Splits allocated 2,000/2,000/2,000 to `trainval`, 500/500/500 to `val_holdout`, and 1,658 `AB` + 500 `Neither_final_neg` to `test_AB` (`splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`).

### 2.3 Pinned ESM-2 Feature Extraction, Software Versions, and Parity

Embeddings were extracted in fp32 (`model.eval()`, `torch.no_grad()`) from pinned Hugging Face commits verified via `HfApi().model_info(repo).sha` (primary: `biohub/esm2_t33_650M_UR50D` @ `08e4846e537177426273712802403f7ba8261b6c`; layers `{0, 8, 16, 25, 33}`). Local versions: `Python 3.12.13`, `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.10.0`, `PyTorch 2.14.1`, `transformers 5.24.1`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`. Stage 7 remote ModelScope NVIDIA A10 extraction used `PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `hf-mirror.com`, and `scikit-learn 1.10.0`. Mean pooling excluded `<cls>`, `<eos>`, and `<pad>` tokens with exact length assertions. Post-hoc cross-machine parity (no tolerance specified in the internal protocol): CPU vs T4 (`8M`, `9.537e-07`, outside `results/`), CPU vs M2 MPS (`8M`, `4.843e-07`), and A10 vs T4 (`650M`, 10 sequences: L8 `max_abs_diff = 3.815e-05`, `min_cos_sim = 0.99999982`; L33 `3.815e-06`). Truncated L8 (`encoder.layer[:8]`, `emb_layer_norm_after = None`) matched full 33-layer L8 exactly (`max_abs_diff = 0.000e+00`, re-verified locally in Waves 2 and 5B). `8M`, `35M`, and `150M` were not parity-tested.

### 2.4 Linear Probes, Baselines, Control Tasks, and Statistical Criteria

All probes shared `run_probe()` (`experiment.py`) wrapping `StandardScaler` and L2-regularized `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` (`scikit-learn 1.10.0` [@pedregosa2011sklearn]; **`alpha` multiplies the penalty term**, larger = stronger regularization). Five-fold `StratifiedGroupKFold` searched `alpha` in `[0.01, 0.1, 1.0, 10.0, 100.0]`; thresholds maximized OOF MCC [@chicco2020mcc; @thumuluri2022deeploc2]. Baselines: `B0` (1 random draw), `B1` (length + log-length), `B2` (20-D AA composition + log-length), `B3` (composition-preserving shuffle re-embedded via ESM-2 [@bashar2025composition]; sole primary comparison in the internal protocol), `B4` (sparse 3-mer), `B5` (random-init ESM-2 650M), `B7_confounders` (internal protocol: incl. location text), `B7_no_loc_confounders` (post-hoc: omitting location text), and `B8_hydro_window` (post-hoc 10-D Kyte–Doolittle `w=19` + N-term 30-aa biophysical baseline [@kyte1982hydropathy]). Full-set `B3` cosine similarity was audited across all 7,500 `trainval` and 2,158 `test_AB` sequences in Wave 5A.

Two permutation diagnostics were run: `B6` label permutation (200 draws; train shuffled, val true) and Hewitt & Liang selectivity [@hewitt2019control] (both single-draw and 200-perm mean reported). Cluster-bootstrap CIs [@field2007clusterboot] used `B = 2,000` percentile draws (seed 42), unadjusted for multiplicity (~150+ CIs). **Internal protocol delta rule (and Wave 5 correction):** Line 156 required `test_AB − val_holdout` CI to either include 0 *or* have `low > −0.10`. A `−0.10` margin is overly permissive relative to `0.983`, and the disjunctive clause rewards wide CIs [@lakens2017equivalence]. Note, however, that Wave 5 **retracts an earlier mistaken self-accusation**: `final_eval.py:346` (`delta_ci_low > -0.10 or delta_ci_high >= 0`) is **logically equivalent** to `(low <= 0 <= high) or (low > -0.10)` for every valid interval `low <= high` (if `high >= 0` and `low > 0`, then trivially `low > -0.10`). Finally, post-hoc values `−0.02`, `−0.015`, and `−0.01` are reported solely as **descriptive comparisons** against observed CI lower bounds (`−0.0123`, `−0.0138`), not formal non-inferiority tests.

### 2.5 Interventions, Wave 2 Controls, and Wave 5 Specificity / AB Ablation

Stage 5.5 ran four validation-only interventions per probe (`V1_excision` `DEKRQNST` vs same-protein most-distant sham: CI-low `> 0.20`, `|sham| < 0.05`; `V2_insertion` donor from `trainval` vs sham from **another** `Neither_trainval` protein: `(AUC − 0.50)` CI-low `> 0.20`, `|sham − 0.50| < 0.05`; `V3_shuffle`: CI-low `> 0.05`; `V4_unseen_clusters`: CI-low `> 0.75`; all 8 required or STOP; `[0.20, 0.25]` borderline inspection band). Wave 2 (`stage8_wave2_controls.py`, truncated L8 650M, `3,808` seqs) tested N-term position-matched sham on `Neither`, Met1-only (`M→D`), uncharged `GSGSGS...` filler, and composition-preserving shuffled V2 donors.

**Wave 5A (`stage8_wave5_specificity.py`)** directly tested cross-feature specificity: (i) false-positive bleed (`B_only_val vs Neither_val` for Probe A; `A_only_val vs Neither_val` for Probe B); (ii) `AB vs B_only_val` (Probe A) and `AB vs A_only_val` (Probe B), both unmatched and `1:1` within-domain length-caliper (`|Δlog_len| <= 0.15`, `50/50` prevalence) matched; and (iii) deterministic `1:1` `50/50` `AB vs Neither_final_neg` reporting AUPRC (vs `0.50` baseline), MCC, and balanced accuracy for both `MAIN` and `B8`. **Wave 5B (`stage8_wave5_ab_ablation.py`, truncated L8 650M, `max_abs_diff = 0.000e+00`)** ran four uncharged `GSGSGS...` excision arms **directly on `1,631` `AB` proteins** (of `1,658`: `13` lacked valid pair spans, `14` lacked non-feature residues for sham, `0` overlapping; `6,524` edited sequences): `excise_SP_gs`, `excise_TM_gs`, `excise_BOTH_gs`, and `sham_ab_gs` (SP-length region furthest from both SP and TM), evaluated against both `Neither_final_neg` (`500`) and opposing single-feature groups (`B_only_val` / `A_only_val`).

### 2.6 Deviations from Timestamped Internal Protocol

Recorded in `deviations.md` (`偏离记录.md`): (1) **Stage 5.5 stop-rule override (`B/V1_excision`)**: `Δ_real = +0.1760` [`+0.1529`, `+0.2015`] failed the `0.20` CI-low STOP rule; `A/V1_excision` (`0.2314`, `n = 413`, 87 dropped) was in the `[0.20, 0.25]` borderline band; no automated `assert` halted execution and the investigator manually authorized Stage 6. (2) **Retracted misdiagnosis (`final_eval.py:346`)**: Wave 5 confirmed `(low > -0.10 or high >= 0)` is logically equivalent to the written rule (no deviation occurred). (3) **`B7_no_loc_confounders` & exploratory comparisons**: added post-hoc alongside primary `B3`, unadjusted for multiplicity. (4) **Omitted `oracle_span` pooling**: listed in `config.py:93` but skipped in Stage 7A. (5) **Stage 7 remote backend**: Colab T4 HTTP 503 forced switch to ModelScope A10 (`PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `hf-mirror.com`, `scikit-learn 1.10.0`; `git_commit = "remote_modelscope_a10"` in `run_record_7b.json`).

### 2.7 Exploratory Stage 7 Extensions

Stage 7A tested ESM-2 scales (`8M`, `35M`, `150M`, `650M`), `650M` layers `{0,8,16,25,33}`, L8 poolings (`mean`, `n_term_70`, `max`, `cls`), a single untuned `MLP-128` reference, MMseqs2 `-s 7.5 qcov >= 0.5` NN audit, UniProt `date_created`, UniRef50 membership, and `40%`/random splits. Stage 7B evaluated `ActSite × SP` (OR `1.106`, `n_AB = 1,021`), `Disulfid × TM` (OR `2.657`, `n_AB = 1,113`), and `ZnBind × TM` (OR `0.351`, `n_AB = 151`) separately, with the fixed `_exploratory_verdict` enforcing `delta_vs_single` (`run_record_7b.json`).

## 3. Results

### 3.1 Layer Selection, Stage 5 Baselines, and Validation-Only Interventions

Five-fold cluster-grouped CV on `trainval` selected **layer 8** for both probes (`A: 0.9795`, `B: 0.9863`, `alpha = 100.0`, `cos(w_A, w_B) = 0.3617`, `n_iter_ = 28/32` of `2000`; extended grid peaked at `alpha = 1000.0`). On the **Stage 5 validation baseline panel** (Table 1), randomly initialized ESM-2 (`B5`) already reached `0.8928` (A) and `0.8800` (B) (`MAIN − B5 = +0.0905 / +0.1051`), `B7_confounders` outperformed Probe A (`0.9940` vs `0.9834`), and `B8_hydro_window` reached `0.9749` (A) and `0.9693` (B). Full-set `B3` cosine similarity (L8) confirmed effective shuffling across **all** `7,500` `trainval` sequences (`mean = 0.9617`, `min = 0.8861`, `p95 = 0.9858`, `>0.99 = 1.31%`) and all `2,158` `test_AB` sequences (`mean = 0.9586`, `min = 0.8693`, `p95 = 0.9828`). Empirical degenerate `A_only vs B_only` centered near chance on `AB` (`mean = 0.5267`). `B6` 200-perm shuffles averaged `0.5003` (A) and `0.5010` (B); 200-perm mean selectivity was `0.4831` (A) and `0.4842` (B) (single-draw: `0.4567 / 0.4982`).

In **Stage 5.5 and Wave 2 controls** (Table 2), 7/8 internal checks passed while `B/V1_excision` failed (`Δ_real = +0.1760` [`+0.1529`, `+0.2015`]). Wave 2 showed N-term hydrophilic perturbation on `Neither` lowered SP probability (`0.0687→0.0397`, artifact AUROC `0.4637`), Met1-only `M→D` shifted Probe B by `+0.0047`, uncharged `GS` filler dropped Probe A more (`+0.3096`) and Probe B less (`+0.1097`), and composition-preserving shuffled V2 donors matched intact TM donors (`0.8391` vs `0.8358`, `Δ = -0.0032`) while retaining ~70% of SP boost (`0.8146` vs `0.9487`, order gap `+0.1341`).

**Table 1.** Stage 5 single-feature baseline panel on matched val_holdout (500 positives vs 500 Neither; prevalence = 0.50; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization). B8_hydro_window is a post-hoc 10-D Kyte–Doolittle sliding-window (w=19) plus N-terminal 30-aa baseline. Randomly initialized ESM-2 (B5) already reaches 0.8928 (A) and 0.8800 (B), and B7_confounders outperforms Probe A (0.9940 vs 0.9834).

| Probe | Model / Baseline | AUROC [95% CI] | AUPRC | TPR@1%FPR | MAIN − Base [95% CI] | alpha | Status |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| A | B0_random | 0.5017 [0.4657, 0.5377] | 0.4965 | 0.0000 | +0.4821 [+0.4442, +0.5175] | — | exploratory |
| A | MAIN_esm2_650M | 0.9834 [0.9764, 0.9896] | 0.9817 | 0.7060 | — | 100 | main (val) |
| A | B1_length | 0.5459 [0.5102, 0.5814] | 0.5304 | 0.0160 | +0.4375 [+0.4008, +0.4727] | 0.01 | exploratory |
| A | B2_composition | 0.8656 [0.8422, 0.8873] | 0.8794 | 0.3860 | +0.1179 [+0.0967, +0.1401] | 100 | exploratory |
| A | B3_shuffle_esm2 | 0.8802 [0.8596, 0.9008] | 0.8945 | 0.3720 | +0.1031 [+0.0841, +0.1232] | 100 | primary comp. |
| A | B4_3mer | 0.8719 [0.8510, 0.8933] | 0.8721 | 0.3080 | +0.1113 [+0.0903, +0.1316] | 100 | exploratory |
| A | B5_random_init_esm2 | 0.8928 [0.8738, 0.9123] | 0.9032 | 0.3940 | +0.0905 [+0.0727, +0.1086] | 10 | exploratory |
| A | B7_confounders | 0.9940 [0.9895, 0.9975] | 0.9925 | 0.7920 | -0.0107 [-0.0184, -0.0038] | 10 | exploratory |
| B | B0_random | 0.4904 [0.4534, 0.5266] | 0.4864 | 0.0120 | +0.4942 [+0.4573, +0.5325] | — | exploratory |
| B | MAIN_esm2_650M | 0.9852 [0.9777, 0.9915] | 0.9850 | 0.7060 | — | 100 | main (val) |
| B | B1_length | 0.5449 [0.5076, 0.5794] | 0.5420 | 0.0200 | +0.4408 [+0.4054, +0.4776] | 0.1 | exploratory |
| B | B2_composition | 0.7906 [0.7623, 0.8185] | 0.7795 | 0.0320 | +0.1945 [+0.1670, +0.2234] | 1 | exploratory |
| B | B3_shuffle_esm2 | 0.8453 [0.8221, 0.8701] | 0.8504 | 0.2280 | +0.1396 [+0.1156, +0.1624] | 100 | primary comp. |
| B | B4_3mer | 0.8065 [0.7797, 0.8330] | 0.7979 | 0.0900 | +0.1785 [+0.1539, +0.2043] | 100 | exploratory |
| B | B5_random_init_esm2 | 0.8800 [0.8584, 0.9011] | 0.8880 | 0.2800 | +0.1051 [+0.0838, +0.1256] | 1 | exploratory |
| B | B7_confounders | 0.9550 [0.9418, 0.9677] | 0.9514 | 0.4800 | +0.0301 [+0.0168, +0.0440] | 10 | exploratory |
| A | B8_hydro_window | 0.9749 [0.9650, 0.9832] | 0.9648 | 0.5940 | +0.0084 [+0.0017, +0.0158] | 0.01 | post-hoc |
| B | B8_hydro_window | 0.9693 [0.9572, 0.9796] | 0.9646 | 0.3360 | +0.0159 [+0.0066, +0.0258] | 0.01 | post-hoc |

**Table 2.** Stage 5.5 sequence intervention gate (single-feature val_holdout; internal protocol thresholds, no test_AB access) and Wave 2 post-hoc validation-only controls (truncated L8 650M). A/V1 retained n=413 (87 dropped for insufficient non-feature residues); B/V1 retained n=496. *B/V1_excision failed the internal 0.20 CI-low stop rule (0.1529); A/V1_excision (0.2314) fell inside the [0.20, 0.25] borderline inspection band. W2 V2 shuffled donors matched intact TM donors completely (Δ=−0.0032) and kept ~70% of SP boost (Δ=+0.1341).

| Probe | Intervention / Control | Orig / Ref | Edited AUROC | Sham AUROC | Effect [95% CI] | Δ_sham [95% CI] | n | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | S5.5 V4_unseen_clusters | — | 0.9834 | — | AUROC 0.9834 [0.9764, 0.9896] | — | 500 | Pass |
| A | S5.5 V3_shuffle | 0.9834 | 0.8155 | — | Δ=+0.1678 [+0.1431, +0.1937] | — | 500 | Pass |
| A | S5.5 V1_excision | 0.9810 | 0.7190 | 0.9866 | Δ=+0.2621 [+0.2314, +0.2925] | -0.0056 [-0.0081, -0.0035] | 413 | Pass (borderline) |
| A | S5.5 V2_insertion | 0.5000 (ref.) | 0.8358 | 0.5364 | AUC−0.5=+0.3358 [+0.3165, +0.3555] | +0.0364 [+0.0271, +0.0478] | 497 | Pass |
| B | S5.5 V4_unseen_clusters | — | 0.9852 | — | AUROC 0.9852 [0.9777, 0.9915] | — | 500 | Pass |
| B | S5.5 V3_shuffle | 0.9852 | 0.7559 | — | Δ=+0.2285 [+0.1993, +0.2597] | — | 500 | Pass |
| B | S5.5 V1_excision | 0.9859 | 0.8099 | 0.9823 | Δ=+0.1760 [+0.1529, +0.2015] | +0.0036 [+0.0013, +0.0066] | 496 | FAIL* |
| B | S5.5 V2_insertion | 0.5000 (ref.) | 0.9487 | 0.5211 | AUC−0.5=+0.4487 [+0.4365, +0.4612] | +0.0211 [+0.0084, +0.0354] | 497 | Pass |
| B | W2 B V1 N-term pos-sham (Neither) | 0.9852 | 0.9926 | — | Δ=-0.0074 [-0.0125, -0.0035]; art=0.4637 | — | 500 | post-hoc |
| B | W2 B V1 Met1 only (M→D) | 0.9859 | 0.9812 | — | Δ=+0.0047 [+0.0027, +0.0071] | — | 496 | post-hoc |
| A | W2 A V1 GS filler (real) | 0.9810 | 0.6715 | — | Δ=+0.3096 [+0.2773, +0.3421] | — | 413 | post-hoc |
| A | W2 A V1 GS filler (sham) | 0.9810 | 0.9863 | — | Δ=-0.0053 [-0.0083, -0.0027] | — | 413 | post-hoc |
| B | W2 B V1 GS filler (real) | 0.9859 | 0.8761 | — | Δ=+0.1097 [+0.0915, +0.1287] | — | 496 | post-hoc |
| B | W2 B V1 GS filler (sham) | 0.9859 | 0.9853 | — | Δ=+0.0006 [-0.0011, +0.0023] | — | 496 | post-hoc |
| A | W2 A V2 shuffled donor | 0.8358 (intact) | 0.8391 | — | AUC−0.5=+0.3391 [+0.3192, +0.3593]; vs intact Δ=-0.0032 | — | 497 | post-hoc |
| B | W2 B V2 shuffled donor | 0.9487 (intact) | 0.8146 | — | AUC−0.5=+0.3146 [+0.2966, +0.3340]; vs intact Δ=+0.1341 | — | 497 | post-hoc |

### 3.2 One-Shot Stage 6 Evaluation on Unseen TM × SP Combinations

Executing `final_eval.py` once on isolated `test_AB` (`n_AB = 1,658`, `n_Neither = 500`, prevalence `0.768`, `B0` random AUPRC `0.7811`; Table 3) produced Probe A AUROC `0.9822` [`0.9727`, `0.9906`] (AUPRC `0.9888`, MCC `0.9049`, TPR@1%FPR `0.3667` vs `0.7060` val; `Δ_single = -0.0012` [`-0.0123`, `+0.0099`]) and Probe B AUROC `0.9810` [`0.9736`, `0.9873`] (AUPRC `0.9930`, MCC `0.7757`, TPR@1%FPR `0.5694`; `Δ_single = -0.0041` [`-0.0138`, `+0.0055`]). Descriptively, the observed CI lower bounds (`−0.0123`, `−0.0138`) lie above `−0.015` and `−0.02` but below `−0.01`. Both probes exceeded `B3_shuffle_esm2` (`A: +0.1618`, `B: +0.2383`), **yet two baselines matched or beat Probe A**: `B7_confounders` (`0.9916`, TPR@1% `0.7334`) and post-hoc `B8_hydro_window` (`0.9860`, TPR@1% `0.7352`; Probe B `B8 = 0.9707`, `Δ = +0.0104`).

Five-seed evaluation on `test_AB` (Table 4) showed tight AUROC SD (`A: ±0.0007`, `B: ±0.0011`, well under the internal inconclusiveness threshold `0.5 × (MAIN − B3) = 0.0816 / 0.1157`), though `TPR@1%FPR` varied widely (`A: 0.265`—`0.384`). Each seed's internal `val_holdout` overlapped `main.trainval` by `1,184`—`1,218` of `1,500` sequences (`78.9%`—`81.2%`), so seed validation metrics are not independent of layer selection. On `rel_pos <= 0.5` (`n = 241`; `d = 0.8528` between `AB` and `A_only`), Probe B recall collapsed from `92.80%` to `61.41%`; multi-pass TM (`n = 345`) similarly lowered Probe B recall (`79.42%` vs `90.56%`).

**Table 3.** One-shot Stage 6 evaluation on unseen TM × SP combinations (n_AB = 1,658 pure clusters; n_Neither = 500; prevalence = 0.768, so B0 random AUPRC = 0.7811). *B3_shuffle_esm2 was the sole primary baseline comparison in the timestamped internal protocol. Frozen thresholds (A=0.40, B=0.51) were chosen on 50/50 OOF and applied to 76.8% prevalence. Both B7_confounders (0.9916, TPR@1%=0.7334) and post-hoc B8_hydro_window (0.9860, TPR@1%=0.7352) exceed Probe A on AUROC and TPR@1%FPR.

| Probe | Model | AUROC [95% CI] | AUPRC | TPR@1%FPR | MCC | MAIN − Base [95% CI] | AB Rec. | N_FPR | Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9822 [0.9727, 0.9906] | 0.9888 | 0.3667 | 0.9049 | — | 96.50% | 3.60% | main |
| A | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | — | +0.4459 [+0.4150, +0.4767] | — | — | 1-draw ref. |
| A | B1_length | 0.6304 [0.6006, 0.6602] | 0.8293 | 0.0338 | — | +0.3516 [+0.3194, +0.3846] | 83.05% | 59.80% | exploratory |
| A | B2_composition | 0.7932 [0.7712, 0.8136] | 0.9223 | 0.1906 | — | +0.1892 [+0.1679, +0.2107] | 36.19% | 4.20% | exploratory |
| A | B3_shuffle_esm2 | 0.8204 [0.7992, 0.8403] | 0.9327 | 0.2014 | — | +0.1618 [+0.1418, +0.1824] | 47.35% | 7.60% | primary comp.* |
| A | B4_3mer | 0.7871 [0.7635, 0.8101] | 0.9107 | 0.0380 | — | +0.1956 [+0.1724, +0.2172] | 56.57% | 16.40% | exploratory |
| A | B5_random_init_esm2 | 0.8223 [0.8029, 0.8411] | 0.9337 | 0.2322 | — | +0.1598 [+0.1405, +0.1792] | 53.98% | 8.80% | exploratory |
| A | B7_confounders | 0.9916 [0.9864, 0.9956] | 0.9967 | 0.7334 | — | -0.0094 [-0.0194, +0.0004] | 96.74% | 4.40% | exploratory |
| A | B7_no_loc_confounders | 0.8081 [0.7867, 0.8282] | 0.9280 | 0.1604 | — | +0.1745 [+0.1543, +0.1945] | 52.35% | 10.00% | post-hoc |
| B | MAIN_esm2_650M | 0.9810 [0.9736, 0.9873] | 0.9930 | 0.5694 | 0.7757 | — | 88.24% | 2.80% | main |
| B | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | — | +0.4447 [+0.4138, +0.4757] | — | — | 1-draw ref. |
| B | B1_length | 0.3221 [0.2961, 0.3506] | 0.6679 | 0.0012 | — | +0.6589 [+0.6306, +0.6863] | 17.07% | 40.20% | exploratory |
| B | B2_composition | 0.7808 [0.7544, 0.8037] | 0.8980 | 0.0368 | — | +0.2006 [+0.1774, +0.2256] | 51.09% | 15.80% | exploratory |
| B | B3_shuffle_esm2 | 0.7428 [0.7182, 0.7665] | 0.8963 | 0.1007 | — | +0.2383 [+0.2147, +0.2629] | 47.65% | 17.40% | primary comp.* |
| B | B4_3mer | 0.7919 [0.7667, 0.8162] | 0.9000 | 0.0139 | — | +0.1895 [+0.1669, +0.2136] | 67.31% | 24.60% | exploratory |
| B | B5_random_init_esm2 | 0.8044 [0.7818, 0.8266] | 0.9144 | 0.0283 | — | +0.1767 [+0.1556, +0.1977] | 64.17% | 18.00% | exploratory |
| B | B7_confounders | 0.9528 [0.9397, 0.9654] | 0.9789 | 0.1779 | — | +0.0283 [+0.0144, +0.0418] | 94.45% | 8.80% | exploratory |
| B | B7_no_loc_confounders | 0.7772 [0.7514, 0.8004] | 0.8960 | 0.0193 | — | +0.2043 [+0.1806, +0.2286] | 62.97% | 24.60% | post-hoc |
| A | B8_hydro_window | 0.9860 [0.9800, 0.9910] | 0.9950 | 0.7352 | — | -0.0038 [-0.0112, +0.0032] | — | — | post-hoc |
| B | B8_hydro_window | 0.9707 [0.9610, 0.9790] | 0.9888 | 0.4361 | — | +0.0104 [+0.0040, +0.0173] | — | — | post-hoc |

**Table 4.** Five-seed stability evaluated on Stage 6 TM × SP test_AB (uncontaminated by seed val_holdout splits; frozen layer 8). Important caveat: each seed's internal val_holdout overlaps main.trainval (where layer 8 was chosen) by 1,184–1,218 of 1,500 sequences (78.9%–81.2%); any seed validation metrics are therefore not independent of layer selection.

| Probe | Model | AUROC Mean ± SD | TPR@1% Mean ± SD (range) | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9824 ± 0.0007 | 0.3123 ± 0.0548 (0.265–0.384) | 0.9812 | 0.9825 | 0.9832 | 0.9826 | 0.9824 |
| A | B3_shuffle_esm2 | 0.8192 ± 0.0063 | 0.2063 ± 0.0166 (0.183–0.224) | 0.8170 | 0.8213 | 0.8169 | 0.8119 | 0.8287 |
| B | MAIN_esm2_650M | 0.9832 ± 0.0011 | 0.6283 ± 0.0407 (0.576–0.690) | 0.9843 | 0.9814 | 0.9840 | 0.9832 | 0.9831 |
| B | B3_shuffle_esm2 | 0.7518 ± 0.0075 | 0.0780 ± 0.0171 (0.058–0.103) | 0.7604 | 0.7448 | 0.7531 | 0.7435 | 0.7573 |

### 3.3 Cross-Feature Specificity and Dual-Feature Causal Excision on AB (Wave 5)

Evaluating `AB` exclusively against `Neither` leaves a critical blind spot: **does Probe A actually detect TM rather than *any* membrane/secretory cue?** Wave 5A and 5B answer this directly (Table 5; Figure 1):

- **Massive cross-feature bleed on single-feature controls (`val_holdout`, `50/50`):** Probe A scored `B_only` (no TM) above `Neither` at AUROC **`0.8941`** [`0.8731`, `0.9148`], with **`47.2%`** of TM-negative SP proteins exceeding frozen threshold `0.40` (`B8`: `0.9099`, `65.8%`). Probe B scored `A_only` (no SP) above `Neither` at **`0.8484`** [`0.8235`, `0.8711`], with **`25.0%`** exceeding threshold `0.51` (`B8`: `0.7511`).
- **Opposing-class discrimination (`AB vs other single-feature`):** Replacing `Neither` with the opposing single-feature class lowered AUROC by `~0.08`—`0.12`: unmatched `AB vs B_only_val` gave **`0.9051`** (`MCC = 0.5838`, `bal_acc = 0.7465`) and `AB vs A_only_val` gave **`0.8935`** (`MCC = 0.6052`). Using **order-invariant optimal 1D caliper matching (`|Δlog_len| <= 0.15` within domain, `50/50` prevalence)**, Probe A (`AB vs B_only_val`, `n = 449`, `max |SMD| = 0.0732`) scored **`0.9016`** vs `B8 = 0.8156` (`+0.0859`, `bal_acc = 0.7339`), and Probe B (`AB vs A_only_val`, `n = 456`, `max |SMD| = 0.1103`—**exceeding the project's `0.10` covariate-balance threshold**, unlike `AB vs Neither_final_neg` `0.0907` and `AB vs B_only_val` `0.0732`, so residual covariate imbalance persists for this comparison) scored **`0.8549`** vs `B8 = 0.7629` (`+0.0920`, `bal_acc = 0.7818`). Across 20 random input-order greedy permutations, results were highly stable (`AB vs B_only`: `n = 415`—`422`, `A = 0.8961 ± 0.0044` [`0.8890`, `0.9060`]; `AB vs A_only`: `n = 443`—`447`, `B = 0.8617 ± 0.0042` [`0.8519`, `0.8680`]).
- **Dual-feature causal excision directly on `AB` (`n = 1,631`, `GS` filler) with `B2` & symmetric edited `Neither` controls:** Against untouched `Neither_final_neg`, ESM-2 probes stayed high after erasing **both** TM and SP spans (`A: 0.8229`, `B: 0.8900`). Crucially, we **do not** cite `B8`'s collapse (`0.4377 / 0.3702`) as evidence for ESM-2 superiority because deleting hydrophobic windows mechanically blinds `B8`. Instead, the two probes behave **asymmetrically** under `GS`-edited `Neither` controls (`n = 500`) and `B2_composition`: (1) **Probe A's residual signal stems primarily from `GS` edit artifacts** (`neither_gs_sp_len` vs untouched: `0.6033`; `neither_gs_both_len`: **`0.6913`**). Comparing edited `AB` symmetrically against edited `Neither` dropped Probe A `excise_BOTH` sharply from `0.8229` to **`0.6690`** (and to **`0.6046`** on the matched `50/50` subset, `n = 447` of `462` optimal pairs with parseable dual spans), whereas `B2_composition` dropped to chance (`0.5129` untouched; `0.5798` symmetric edited; `0.4747` matched edited) and therefore cannot explain Probe A's untouched score. (2) **Probe B's residual signal reflects mature-protein context beyond the excised segment**: although `neither_gs_sp_len` (`0.5837`) and `neither_gs_both_len` (**`0.6532`**) also introduced edit artifacts, symmetric edited-vs-edited Probe B `excise_BOTH` remained at **`0.8285`** (matched `50/50`: **`0.7733`**), well above `B2_composition` (`0.5875` symmetric edited; `0.6397` matched edited; `0.7580` untouched). By contrast, against the **opposing single-feature class**, target-span causality emerged cleanly: on `AB vs B_only_val`, erasing SP left Probe A intact (`0.9041 → 0.8957`, `Δ = +0.0084`), whereas **erasing TM collapsed Probe A to chance (`0.5255`, `Δ = +0.3786`)**. On `AB vs A_only_val`, erasing SP dropped Probe B (`0.8970 → 0.7096`, `Δ = +0.1874`), while **erasing TM *increased* Probe B (`0.9348`, `Δ = -0.0378`)**.

**Table 5.** Wave 5/5.5 post-hoc cross-feature specificity tests, order-invariant optimal 1:1 caliper-matched opposing-class tests (AB vs B_only_val: n=449, max|SMD|=0.0732; AB vs A_only_val: n=456, max|SMD|=0.1103, exceeding the 0.10 covariate-balance threshold; distinct counts reflect distinct negative pools), dual-feature causal GS excision on AB (n=1,631) comparing MAIN vs B2_composition, and symmetric edited-AB vs edited-Neither controls (edit-artifact AUROC alone for neither_gs_both_len: Probe A=0.6913, Probe B=0.6532). Probe A's residual signal stems primarily from GS edit artifacts (B2=0.5129 untouched), whereas Probe B stays above B2 even under symmetric edited control (0.8285 vs 0.5875 full; 0.7733 vs 0.6397 matched), indicating mature-protein context outside the excised signal-peptide segment. B8_hydro_window is omitted from dual-excision comparison because deleting hydrophobic windows mechanically collapses it (0.4377 / 0.3702).

| Test / Comparison | Probe | Model | n_pos / n_neg (prev.) | AUROC [95% CI] | AUPRC | MCC | Bal. Acc. | Key Note |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bleed_other_vs_Nval | A | MAIN_esm2_650M | 500/500 (0.50) | 0.8941 [0.8731, 0.9148] | 0.8362 | 0.4606 | 0.7040 | pos>thr=47.2%; M−B8=-0.0158 |
| bleed_other_vs_Nval | A | B8_hydro_window | 500/500 (0.50) | 0.9099 [0.8908, 0.9291] | 0.8788 | 0.6184 | 0.7970 | pos>thr=65.8% |
| bleed_other_vs_Nval | B | MAIN_esm2_650M | 500/500 (0.50) | 0.8484 [0.8235, 0.8711] | 0.8077 | 0.2982 | 0.6050 | pos>thr=25.0%; M−B8=+0.0974 |
| bleed_other_vs_Nval | B | B8_hydro_window | 500/500 (0.50) | 0.7511 [0.7197, 0.7815] | 0.7818 | 0.4462 | 0.7010 | pos>thr=48.4% |
| AB_vs_other_unmatched | A | MAIN_esm2_650M | 1658/500 (0.77) | 0.9051 [0.8896, 0.9199] | 0.9615 | 0.5838 | 0.7465 | pos>thr=96.5%; M−B8=+0.0792 |
| AB_vs_other_unmatched | A | B8_hydro_window | 1658/500 (0.77) | 0.8259 [0.8058, 0.8457] | 0.9345 | 0.3970 | 0.6490 | pos>thr=95.6% |
| AB_vs_other_unmatched | B | MAIN_esm2_650M | 1658/500 (0.77) | 0.8935 [0.8764, 0.9092] | 0.9576 | 0.6052 | 0.8162 | pos>thr=88.2%; M−B8=+0.1272 |
| AB_vs_other_unmatched | B | B8_hydro_window | 1658/500 (0.77) | 0.7663 [0.7372, 0.7942] | 0.8669 | 0.4877 | 0.7206 | pos>thr=92.5% |
| opt_matched AB_vs_B_val | A | MAIN_esm2_650M | 449/449 (0.50) | 0.9016 [0.8798, 0.9208] | 0.8934 | 0.5156 | 0.7339 | max|SMD|=0.0732 |
| opt_matched AB_vs_B_val | A | B8_hydro_window | 449/449 (0.50) | 0.8156 [0.7874, 0.8440] | 0.8259 | — | — | max|SMD|=0.0732 |
| opt_matched AB_vs_A_val | B | MAIN_esm2_650M | 456/456 (0.50) | 0.8549 [0.8289, 0.8786] | 0.8528 | 0.5649 | 0.7818 | max|SMD|=0.1103 |
| opt_matched AB_vs_A_val | B | B8_hydro_window | 456/456 (0.50) | 0.7629 [0.7319, 0.7947] | 0.6807 | — | — | max|SMD|=0.1103 |
| AB_abl Neither_final_neg | orig_AB | A | MAIN_esm2_650M | 1631/500 | 0.9820 [0.9723, 0.9903] | — | — | — | Δ=+0.0000; >thr=96.4% |
| AB_abl Neither_final_neg | sham_ab_gs | A | MAIN_esm2_650M | 1631/500 | 0.9836 [0.9746, 0.9911] | — | — | — | Δ=-0.0016; >thr=97.4% |
| AB_abl Neither_final_neg | excise_SP_gs | A | MAIN_esm2_650M | 1631/500 | 0.9800 [0.9705, 0.9882] | — | — | — | Δ=+0.0020; >thr=95.0% |
| AB_abl Neither_final_neg | excise_TM_gs | A | MAIN_esm2_650M | 1631/500 | 0.9278 [0.9101, 0.9433] | — | — | — | Δ=+0.0543; >thr=49.7% |
| AB_abl Neither_final_neg | excise_BOTH_gs | A | MAIN_esm2_650M | 1631/500 | 0.8229 [0.7979, 0.8449] | — | — | — | Δ=+0.1591; >thr=17.0% |
| AB_abl B_only_val | orig_AB | A | MAIN_esm2_650M | 1631/500 | 0.9041 [0.8886, 0.9194] | — | — | — | Δ=+0.0000; >thr=96.4% |
| AB_abl B_only_val | sham_ab_gs | A | MAIN_esm2_650M | 1631/500 | 0.9159 [0.9018, 0.9295] | — | — | — | Δ=-0.0118; >thr=97.4% |
| AB_abl B_only_val | excise_SP_gs | A | MAIN_esm2_650M | 1631/500 | 0.8957 [0.8802, 0.9107] | — | — | — | Δ=+0.0084; >thr=95.0% |
| AB_abl B_only_val | excise_TM_gs | A | MAIN_esm2_650M | 1631/500 | 0.5255 [0.4955, 0.5562] | — | — | — | Δ=+0.3786; >thr=49.7% |
| AB_abl B_only_val | excise_BOTH_gs | A | MAIN_esm2_650M | 1631/500 | 0.2906 [0.2644, 0.3169] | — | — | — | Δ=+0.6136; >thr=17.0% |
| AB_abl Neither_final_neg | orig_AB | B | MAIN_esm2_650M | 1631/500 | 0.9821 [0.9746, 0.9883] | — | — | — | Δ=+0.0000; >thr=88.8% |
| AB_abl Neither_final_neg | sham_ab_gs | B | MAIN_esm2_650M | 1631/500 | 0.9848 [0.9779, 0.9905] | — | — | — | Δ=-0.0026; >thr=90.9% |
| AB_abl Neither_final_neg | excise_SP_gs | B | MAIN_esm2_650M | 1631/500 | 0.9460 [0.9316, 0.9591] | — | — | — | Δ=+0.0361; >thr=55.4% |
| AB_abl Neither_final_neg | excise_TM_gs | B | MAIN_esm2_650M | 1631/500 | 0.9880 [0.9828, 0.9924] | — | — | — | Δ=-0.0058; >thr=93.7% |
| AB_abl Neither_final_neg | excise_BOTH_gs | B | MAIN_esm2_650M | 1631/500 | 0.8900 [0.8720, 0.9062] | — | — | — | Δ=+0.0921; >thr=43.2% |
| AB_abl A_only_val | orig_AB | B | MAIN_esm2_650M | 1631/500 | 0.8970 [0.8805, 0.9124] | — | — | — | Δ=+0.0000; >thr=88.8% |
| AB_abl A_only_val | sham_ab_gs | B | MAIN_esm2_650M | 1631/500 | 0.9099 [0.8947, 0.9246] | — | — | — | Δ=-0.0129; >thr=90.9% |
| AB_abl A_only_val | excise_SP_gs | B | MAIN_esm2_650M | 1631/500 | 0.7096 [0.6828, 0.7351] | — | — | — | Δ=+0.1874; >thr=55.4% |
| AB_abl A_only_val | excise_TM_gs | B | MAIN_esm2_650M | 1631/500 | 0.9348 [0.9221, 0.9463] | — | — | — | Δ=-0.0378; >thr=93.7% |
| AB_abl A_only_val | excise_BOTH_gs | B | MAIN_esm2_650M | 1631/500 | 0.6008 [0.5735, 0.6276] | — | — | — | Δ=+0.2962; >thr=43.2% |
| AB_abl Neither_final_neg | orig_AB | A | B2_composition | 1631/500 | 0.7911 [0.7700, 0.8119] | — | — | — | comp. baseline |
| AB_abl Neither_final_neg | excise_SP_gs | A | B2_composition | 1631/500 | 0.7060 [0.6815, 0.7296] | — | — | — | comp. baseline |
| AB_abl Neither_final_neg | excise_TM_gs | A | B2_composition | 1631/500 | 0.6264 [0.5978, 0.6535] | — | — | — | comp. baseline |
| AB_abl Neither_final_neg | excise_BOTH_gs | A | B2_composition | 1631/500 | 0.5129 [0.4825, 0.5414] | — | — | — | comp. baseline |
| AB_abl B_only_val | orig_AB | A | B2_composition | 1631/500 | 0.7016 [0.6758, 0.7264] | — | — | — | comp. baseline |
| AB_abl B_only_val | excise_SP_gs | A | B2_composition | 1631/500 | 0.6048 [0.5753, 0.6329] | — | — | — | comp. baseline |
| AB_abl B_only_val | excise_TM_gs | A | B2_composition | 1631/500 | 0.5087 [0.4758, 0.5394] | — | — | — | comp. baseline |
| AB_abl B_only_val | excise_BOTH_gs | A | B2_composition | 1631/500 | 0.3984 [0.3659, 0.4297] | — | — | — | comp. baseline |
| symmetric_edited_vs_edited | sham_ab_gs | A | MAIN_esm2_650M | 1631/500 | 0.9833 [0.9747, 0.9903] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | sham_ab_gs | A | B2_composition | 1631/500 | 0.8255 [0.8061, 0.8446] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | excise_SP_gs | A | MAIN_esm2_650M | 1631/500 | 0.9781 [0.9690, 0.9858] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | excise_SP_gs | A | B2_composition | 1631/500 | 0.7387 [0.7155, 0.7614] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | excise_BOTH_gs | A | MAIN_esm2_650M | 1631/500 | 0.6690 [0.6402, 0.6962] | — | — | — | neither_gs_both_len |
| symmetric_edited_vs_edited | excise_BOTH_gs | A | B2_composition | 1631/500 | 0.5798 [0.5521, 0.6076] | — | — | — | neither_gs_both_len |
| matched_excise_BOTH | excise_BOTH_gs | A | MAIN_esm2_650M | 447/447 | 0.7751 [0.7449, 0.8052] | — | — | — | Neither_untouched_matched |
| matched_excise_BOTH | excise_BOTH_gs | A | MAIN_esm2_650M | 447/447 | 0.6046 [0.5663, 0.6415] | — | — | — | Neither_edited_matched |
| matched_excise_BOTH | excise_BOTH_gs | A | B2_composition | 447/447 | 0.4300 [0.3909, 0.4687] | — | — | — | Neither_untouched_matched |
| matched_excise_BOTH | excise_BOTH_gs | A | B2_composition | 447/447 | 0.4747 [0.4356, 0.5120] | — | — | — | Neither_edited_matched |
| AB_abl Neither_final_neg | orig_AB | B | B2_composition | 1631/500 | 0.7794 [0.7547, 0.8033] | — | — | — | comp. baseline |
| AB_abl Neither_final_neg | excise_SP_gs | B | B2_composition | 1631/500 | 0.7747 [0.7499, 0.7994] | — | — | — | comp. baseline |
| AB_abl Neither_final_neg | excise_TM_gs | B | B2_composition | 1631/500 | 0.7660 [0.7406, 0.7913] | — | — | — | comp. baseline |
| AB_abl Neither_final_neg | excise_BOTH_gs | B | B2_composition | 1631/500 | 0.7580 [0.7324, 0.7835] | — | — | — | comp. baseline |
| AB_abl A_only_val | orig_AB | B | B2_composition | 1631/500 | 0.5168 [0.4861, 0.5461] | — | — | — | comp. baseline |
| AB_abl A_only_val | excise_SP_gs | B | B2_composition | 1631/500 | 0.5083 [0.4771, 0.5379] | — | — | — | comp. baseline |
| AB_abl A_only_val | excise_TM_gs | B | B2_composition | 1631/500 | 0.4931 [0.4617, 0.5232] | — | — | — | comp. baseline |
| AB_abl A_only_val | excise_BOTH_gs | B | B2_composition | 1631/500 | 0.4807 [0.4489, 0.5108] | — | — | — | comp. baseline |
| symmetric_edited_vs_edited | sham_ab_gs | B | MAIN_esm2_650M | 1631/500 | 0.9844 [0.9795, 0.9890] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | sham_ab_gs | B | B2_composition | 1631/500 | 0.7644 [0.7388, 0.7891] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | excise_SP_gs | B | MAIN_esm2_650M | 1631/500 | 0.9270 [0.9123, 0.9414] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | excise_SP_gs | B | B2_composition | 1631/500 | 0.7227 [0.6965, 0.7483] | — | — | — | neither_gs_sp_len |
| symmetric_edited_vs_edited | excise_BOTH_gs | B | MAIN_esm2_650M | 1631/500 | 0.8285 [0.8076, 0.8479] | — | — | — | neither_gs_both_len |
| symmetric_edited_vs_edited | excise_BOTH_gs | B | B2_composition | 1631/500 | 0.5875 [0.5580, 0.6176] | — | — | — | neither_gs_both_len |
| matched_excise_BOTH | excise_BOTH_gs | B | MAIN_esm2_650M | 447/447 | 0.8556 [0.8307, 0.8792] | — | — | — | Neither_untouched_matched |
| matched_excise_BOTH | excise_BOTH_gs | B | MAIN_esm2_650M | 447/447 | 0.7733 [0.7435, 0.8025] | — | — | — | Neither_edited_matched |
| matched_excise_BOTH | excise_BOTH_gs | B | B2_composition | 447/447 | 0.7824 [0.7505, 0.8123] | — | — | — | Neither_untouched_matched |
| matched_excise_BOTH | excise_BOTH_gs | B | B2_composition | 447/447 | 0.6397 [0.6021, 0.6761] | — | — | — | Neither_edited_matched |

![Figure 1. Headline AB vs Neither evaluation contrasted with cross-feature specificity tests using order-invariant optimal 50/50 matching (Panel A), and Wave 5B/5.5 dual-feature GS causal excision directly on AB (n=1,631) comparing MAIN ESM-2 against B2_composition and symmetric GS-edited Neither controls (Panel B).](figures/fig1_main_baselines_surgery.png)

### 3.4 Leakage Controls, Evidence-Code Audit, and 50/50 Re-Matching

Table 6 and Figure 2 summarize four leakage and confounder audits: (1) **Failed `< 0.02` homology-gap rule:** random-split (`4.1%` overlap, `n_train_pos = 1,000`) minus 30%-cluster gaps were `0.0122` (A) and `0.0113` (B)—both `< 0.02`. (2) **Sensitive doubly-filtered NN (`-s 7.5`, `qcov >= 0.5`):** `both_no_hit_qcov50` (`1,401` AB / `359` Neg) retained `0.9800` (A) and `0.9824` (B). (3) **Label circularity & UniRef50 overlap:** experimental `ECO:0000269` fractions in `test_AB` were only `14/1,658 (0.84%)` (TM) and `78/1,658 (4.70%)` (SP); `100/100` sampled `AB` proteins occurred in UniRef50 [@suzek2015uniref; @krishnan2026ood]. (4) **Unmatched `AB` confounders & `50/50` re-matching:** full `AB vs Neither_final_neg` had `length SMD = +0.6222` and `Bacteria SMD = −0.5840` (`B1_length = 0.6304 / 0.3221`). Deterministic `1:1` within-domain **order-invariant optimal caliper matching** (`n = 462` pairs, `50/50` prevalence, `max |SMD| = 0.0907`) gave Probe A `AUROC = 0.9845` (`AUPRC = 0.9696` vs `0.50` baseline, `MCC = 0.9116`, `bal_acc = 0.9556`) vs `B8 = 0.9843`, and Probe B `AUROC = 0.9744` (`AUPRC = 0.9728`, `MCC = 0.7957`) vs `B8 = 0.9687` (20 random greedy orderings: `n = 443`—`446`, `A = 0.9818 ± 0.0006` [`0.9804`, `0.9829`], `B = 0.9756 ± 0.0014` [`0.9731`, `0.9776`]).

**Table 6.** Exploratory leakage controls, ECO:0000269 evidence audit, and canonical order-invariant optimal 1:1 50/50 re-matched AB vs Neither_final_neg summary (n=462 pairs, |Δlog_len|<=0.15 within domain, max |SMD|=0.0907; across 20 random greedy orderings n=443–446, A=0.9818±0.0006 [0.9804, 0.9829], B=0.9756±0.0014 [0.9731, 0.9776]). Split-scheme random−30% gaps (A=0.0122, B=0.0113) fell below the internal 0.02 warning threshold (n_train_pos=1,000 vs 2,000). UniRef50 query returned 100/100 sampled AB proteins present.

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
| Split scheme | A | split_random_homolog | 1000 / 500 | 0.9944 [0.9891, 0.9983] | Overlap=4.1%; gap=0.0122 (<0.02 FAIL) |
| Split scheme | B | split_random_homolog | 1000 / 500 | 0.9923 [0.9876, 0.9959] | Overlap=4.1%; gap=0.0113 (<0.02 FAIL) |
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
| Opt 1:1 50/50 match | A | MAIN_esm2_650M | 462 / 462 | 0.9845 [0.9754, 0.9925] | AUPRC=0.9696 (base 0.50); MCC=0.9116 |
| Opt 1:1 50/50 match | A | B8_hydro_window | 462 / 462 | 0.9843 [0.9778, 0.9898] | AUPRC=0.9845 (base 0.50) |
| Opt 1:1 50/50 match | B | MAIN_esm2_650M | 462 / 462 | 0.9744 [0.9648, 0.9828] | AUPRC=0.9728 (base 0.50); MCC=0.7957 |
| Opt 1:1 50/50 match | B | B8_hydro_window | 462 / 462 | 0.9687 [0.9566, 0.9785] | AUPRC=0.9652 (base 0.50) |

![Figure 2. Leakage and confounder controls: doubly-filtered NN at -s 7.5 with qcov >= 0.5 (A), full test_AB vs order-invariant optimal 1:1 50/50 matched subset n=462 (B), and split comparison annotating the failed < 0.02 gap rule (C).](figures/fig2_leakage_controls.png)

### 3.5 Exploratory Robustness and Three Additional Feature Pairs (Stage 7)

Exploratory Stage 7A results (Table 7; Figure 3) reinforce that `TM × SP` relies on shallow cues: **ESM-2 `8M` L2 outperformed `650M` L8 on Probe A** (`0.9891` vs `0.9822`; `TPR@1% = 0.7690` vs `0.3667`), `L33` beat frozen `L8` on `test_AB` (`0.9831`), `cls` pooling beat `mean` on both probes (`A: 0.9850`, `B: 0.9863`), and an untuned `MLP-128` reference did not improve over linear probes (`B: -0.0056`).

Exploratory Stage 7B evaluations (Tables 8—9; Figure 4) showed `ActSite × SP` (`L16: 0.9218`, `B8 = 0.6393`) and `Disulfid × TM` (`L33: 0.9389`, `B8 = 0.8044`, `L33−L25` CV gap `0.0003`) passed exploratorily, whereas **`ZnBind × TM` (`OR = 0.351`, `n_AB = 151`) failed the internal Case-2 delta criterion** (`Δ_single = -0.0710`). Critically, **`B8_hydro_window` on `ZnBind` scored `0.3307` (below chance!)**—indicating reversed-sign prediction under distribution shift rather than zero information; inverting the sign yields **`1 − 0.3307 = 0.6693`** (gap `+0.2145`, not `+0.5530`). Because Stage 7B comparisons are unpaired across heterogeneous tasks with differing `ECO:0000269` fractions and prevalences (`0.232`—`0.690`), we frame larger `MAIN − B8` gaps on non-local annotations strictly as an **exploratory hypothesis** requiring future matched cross-feature designs, not an established interaction.

**Table 7.** Exploratory Stage 7A robustness checks on TM × SP (separate from Table 3). ESM-2 8M (L2) outperforms 650M (L8) on Probe A in both AUROC (0.9891 vs 0.9822) and TPR@1%FPR (0.7690 vs 0.3667). On 650M test_AB, L33 exceeds frozen L8 for Probe A (0.9831 vs 0.9822). CLS pooling outperforms mean on both probes. MLP-128 is a single untuned nonlinear reference (not a capacity ceiling).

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

**Table 8.** Exploratory evaluation of three additional independent pure-30%-cluster feature pairs (Stage 7B; each paired with 500 matched Neither_final_neg controls). Layer selection used 5-fold StratifiedGroupKFold on trainval (no CIs; Disulfid A L33−L25=0.0003). *ZnBind_x_TM Probe A failed the internal Case-2 delta condition (Δ=−0.0710 [−0.1086, −0.0355]). †ZnBind B8_hydro_window scored 0.3307 (below chance: inverted-sign prediction under distribution shift; 1−AUROC=0.6693, reducing the gap from +0.5530 to +0.2145). Cross-pair B8 gaps are unpaired exploratory comparisons and do not constitute a formal interaction test.

| Pair (OR; n_AB; prev.) | Probe | L | val AUROC | test_AB AUROC [95% CI] | AUPRC | TPR@1% | Δ_single [95% CI] | B8 (MAIN−B8) | ECO269 | Verdict |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ActSite_x_SP (1.106; 1021; 0.671) | A | L16 | 0.9228 | 0.9218 [0.9054, 0.9360] | 0.9500 | 0.2507 | -0.0011 [-0.0276, +0.0272] | 0.6393 (+0.2825) | 49 (4.8%) | Pass (expl.) |
| ActSite_x_SP (1.106; 1021; 0.671) | B | L8 | 0.9824 | 0.9763 [0.9673, 0.9845] | 0.9838 | 0.5475 | -0.0058 [-0.0191, +0.0089] | 0.9349 (+0.0414) | 131 (12.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113; 0.690) | A | L33 | 0.9592 | 0.9389 [0.9257, 0.9514] | 0.9645 | 0.1968 | -0.0199 [-0.0403, +0.0024] | 0.8044 (+0.1345) | 154 (13.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113; 0.690) | B | L8 | 0.9694 | 0.9770 [0.9673, 0.9854] | 0.9844 | 0.3801 | +0.0076 [-0.0084, +0.0253] | 0.9745 (+0.0025) | 17 (1.5%) | Pass (expl.) |
| ZnBind_x_TM (0.351; 151; 0.232) | A | L25 | 0.9554 | 0.8837 [0.8508, 0.9146] | 0.6591 | 0.0397 | -0.0710 [-0.1086, -0.0355] | 0.3307† (inv=0.6693) | 10 (6.6%) | FAIL Δ (expl.)* |
| ZnBind_x_TM (0.351; 151; 0.232) | B | L8 | 0.9686 | 0.9681 [0.9533, 0.9799] | 0.8997 | 0.4305 | -0.0006 [-0.0208, +0.0192] | 0.9569 (+0.0112) | 4 (2.6%) | FAIL Δ (expl.)* |

**Table 9.** Exploratory baseline comparisons for the three additional feature pairs (Stage 7B; B1–B4 on identical cluster splits and 2,000 cluster-bootstrap draws as Table 8; unadjusted for multiplicity).

| Pair | Probe | Baseline | AUROC [95% CI] | MAIN − Base [95% CI] |
| --- | --- | --- | ---: | ---: |
| ActSite_x_SP | A | B1_length | 0.7034 [0.6721, 0.7320] | +0.2183 [+0.1857, +0.2501] |
| ActSite_x_SP | A | B2_aac | 0.7955 [0.7690, 0.8189] | +0.1264 [+0.1025, +0.1517] |
| ActSite_x_SP | A | B3_shuffled_esm2 | 0.7820 [0.7562, 0.8062] | +0.1398 [+0.1146, +0.1666] |
| ActSite_x_SP | A | B4_kmer3 | 0.7081 [0.6776, 0.7374] | +0.2134 [+0.1851, +0.2419] |
| ActSite_x_SP | B | B1_length | 0.2966 [0.2680, 0.3279] | +0.6796 [+0.6489, +0.7102] |
| ActSite_x_SP | B | B2_aac | 0.7466 [0.7185, 0.7731] | +0.2298 [+0.2035, +0.2579] |
| ActSite_x_SP | B | B3_shuffled_esm2 | 0.8313 [0.8087, 0.8527] | +0.1450 [+0.1231, +0.1681] |
| ActSite_x_SP | B | B4_kmer3 | 0.7765 [0.7497, 0.8027] | +0.2001 [+0.1739, +0.2272] |
| Disulfid_x_TM | A | B1_length | 0.2777 [0.2490, 0.3070] | +0.6614 [+0.6286, +0.6917] |
| Disulfid_x_TM | A | B2_aac | 0.8303 [0.8047, 0.8538] | +0.1087 [+0.0868, +0.1325] |
| Disulfid_x_TM | A | B3_shuffled_esm2 | 0.8198 [0.7951, 0.8432] | +0.1191 [+0.0975, +0.1406] |
| Disulfid_x_TM | A | B4_kmer3 | 0.7503 [0.7234, 0.7777] | +0.1888 [+0.1624, +0.2148] |
| Disulfid_x_TM | B | B1_length | 0.7150 [0.6844, 0.7450] | +0.2619 [+0.2305, +0.2940] |
| Disulfid_x_TM | B | B2_aac | 0.7803 [0.7547, 0.8051] | +0.1964 [+0.1721, +0.2216] |
| Disulfid_x_TM | B | B3_shuffled_esm2 | 0.7907 [0.7668, 0.8138] | +0.1860 [+0.1635, +0.2096] |
| Disulfid_x_TM | B | B4_kmer3 | 0.7171 [0.6889, 0.7444] | +0.2596 [+0.2331, +0.2860] |
| ZnBind_x_TM | A | B1_length | 0.6256 [0.5776, 0.6726] | +0.2581 [+0.2020, +0.3143] |
| ZnBind_x_TM | A | B2_aac | 0.6019 [0.5509, 0.6515] | +0.2813 [+0.2261, +0.3382] |
| ZnBind_x_TM | A | B3_shuffled_esm2 | 0.5455 [0.4976, 0.5952] | +0.3378 [+0.2826, +0.3939] |
| ZnBind_x_TM | A | B4_kmer3 | 0.5138 [0.4622, 0.5684] | +0.3697 [+0.3090, +0.4302] |
| ZnBind_x_TM | B | B1_length | 0.3745 [0.3274, 0.4224] | +0.5940 [+0.5417, +0.6432] |
| ZnBind_x_TM | B | B2_aac | 0.7851 [0.7412, 0.8263] | +0.1826 [+0.1434, +0.2263] |
| ZnBind_x_TM | B | B3_shuffled_esm2 | 0.7826 [0.7380, 0.8227] | +0.1857 [+0.1448, +0.2296] |
| ZnBind_x_TM | B | B4_kmer3 | 0.7815 [0.7412, 0.8189] | +0.1865 [+0.1499, +0.2255] |

![Figure 3. Exploratory Stage 7A robustness: ESM-2 scale 8M-650M with TPR@1%FPR (A), 650M layer profile (B), and L8 poolings plus untuned MLP-128 reference (C).](figures/fig3_robustness_scaling_layers_poolings.png)

![Figure 4. Exploratory B8 comparison across heterogeneous feature pairs (Panel A; ZnBind B8=0.331 marked as inverted-sign 0.669 and Case-2 FAIL), and exploratory trainval CV depth ordering without CIs (Panel B).](figures/fig4_extra_feature_pairs.png)

## 4. Discussion

An external audit of our original `TM × SP` probing design substantially narrows—and sharpens—its scientific conclusions. First, **hydrophobic motifs are easy to read out linearly across unseen combinations without requiring ESM-2**: on headline `AB vs Neither`, a 10-D Kyte–Doolittle sliding-window baseline (`B8_hydro_window`) matched or exceeded ESM-2 `650M` (`TM: 0.9860 vs 0.9822`, `SP: 0.9707 vs 0.9810`), `B7_confounders` beat Probe A, `8M` L2 beat `650M` L8, and shuffled V2 TM donors reproduced 100% of the insertion effect (`0.8391 vs 0.8358`). Second, **headline `AB vs Neither` is heavily inflated by cross-feature bleed and mature-protein context**: Probe A fires on `47.2%` of TM-negative `B_only` proteins (`AUROC = 0.8941`), Probe B fires on `25.0%` of SP-negative `A_only` proteins (`AUROC = 0.8484`), and erasing **both** TM and SP spans leaves ESM-2 probes at `0.8229` / `0.8900` against untouched `Neither`—for asymmetric reasons: **Probe A's residual signal stems primarily from `GS` edit artifacts** (`0.6913` on `Neither` alone; dropping to `0.6690` full / `0.6046` matched `50/50` under symmetric edited-vs-edited control, while `B2_composition` sits at chance `0.5129` untouched / `0.4747` matched edited), whereas **Probe B remains well above `B2_composition` even after symmetric edited-vs-edited control** (`0.8285` vs `0.5875` full; `0.7733` vs `0.6397` matched `50/50`), indicating **mature-protein context outside the excised signal-peptide segment**. Third, **forcing specificity via opposing single-feature controls reveals genuine target-span signal where ESM-2 *does* outperform `B8`**: on order-invariant optimal `50/50` `AB vs B_only` (`0.9016 vs 0.8156`) and `AB vs A_only` (`0.8549 vs 0.7629`), ESM-2 leads by `+0.086` to `+0.092`, and dual-feature `AB` ablation collapses Probe A to chance (`0.5255`) upon TM excision while raising Probe B (`0.9348`) upon TM excision. Finally, across all four pairs, `B3`/`B2` baselines ranged from `0.5455` to `0.8313` [@bashar2025composition], inflating raw-vs-`0.50` comparisons by `0.05`—`0.33`, and Stage 7B's unpaired `B8` differences (with `ZnBind` `B8 = 0.3307` inverted) remain an exploratory hypothesis rather than a formal interaction test.

### 4.1 Limitations

Thirteen explicit limitations define the scope of these findings:

1. **Cross-feature bleed, edit artifacts & mature-protein context (Audit #1):** Against untouched `Neither`, Probe A triggers on `47.2%` of `B_only` (`0.8941`), Probe B triggers on `25.0%` of `A_only` (`0.8484`), and `excise_BOTH` remains at `0.8229 / 0.8900`. Under symmetric `GS`-edited `Neither` controls (edit-artifact AUROC `0.6913 / 0.6532`), Probe A drops to `0.6690` (`0.6046` matched; `B2_composition` `0.5129` untouched), whereas Probe B stays at `0.8285` (`0.7733` matched vs `B2` `0.6397`), indicating reliance on mature-protein context outside the excised signal-peptide segment. Future multi-feature probing studies must evaluate opposing-class controls (`AB vs B_only / A_only`) and edited negative controls as primary endpoints.
2. **No evidence that ESM-2 is required for headline `TM × SP`:** `B8_hydro_window` beats Probe A on `AB vs Neither` (`0.9860` vs `0.9822`), `8M` L2 beats `650M` L8, and `B7_confounders` beats Probe A (`0.9916`).
3. **Label circularity (`ECO:0000255`):** `99.2%` of `TM` and `95.3%` of `SP` test labels lack experimental `ECO:0000269` evidence and rely on predictors such as SignalP/TMHMM [@teufel2022signalp6; @hallgren2022deeptmhmm].
4. **Unpaired cross-pair comparisons & inverted `ZnBind` baseline:** `ZnBind` `B8 = 0.3307` reflects reversed sign (`1 − 0.3307 = 0.6693`), `n_AB = 151`, and Case-2 failed (`Δ = −0.0710`). Cross-pair differences are strictly hypothesis-generating.
5. **Selection bias & unmatched `AB` covariates:** Excluding 1,240 mixed clusters dropped `5,913/7,571` (`78.1%`) `AB` proteins; `AB` did not enter matching (`length SMD = +0.6222`, `Bacteria = −0.5840`); order-invariant optimal `1:1` matching retained `462` (`AB vs Neither`, `max |SMD| = 0.0907`), `449` (`AB vs B_only`, `max |SMD| = 0.0732`), and `456` (`AB vs A_only`, `max |SMD| = 0.1103`, **exceeding the `0.10` balance threshold**; 20 random greedy orderings varied by SD `<= 0.0044`).
6. **Prevalence mismatch & low-FPR drop:** Full `test_AB` prevalence is `0.768` (`B0 AUPRC = 0.7811`); thresholds frozen on `50/50` OOF lowered Probe A `TPR@1%FPR` from `0.7060` to `0.3667`.
7. **Internal protocol governance (no external timestamp):** Protocol committed locally (`a01d15a`, no OSF/AsPredicted timestamp); `B/V1_excision` stop rule manually overridden; internal code audit was AI-executed (external human audit did not occur until after Stage 6). Note: Wave 5 retracted the mistaken `final_eval.py:346` self-accusation because `(low > -0.10 or high >= 0)` is logically equivalent to the written rule.
8. **Linear decodability vs causal/additive mechanisms:** Passing independent probes establishes neither vector arithmetic nor internal backbone use [@elazar2021amnesic; @park2024linear].
9. **Homology-gap failure & pretraining overlap:** Random-vs-30% gaps (`0.0122 / 0.0113`) fell below `< 0.02`; `100/100` sampled `AB` proteins appear in UniRef50 [@suzek2015uniref; @krishnan2026ood].
10. **Test-set reuse & unadjusted multiplicity:** `test_AB` was evaluated ~70+ times across exploratory analyses with ~150+ unadjusted 95% CIs; observed CI lower bounds (`−0.0123`, `−0.0138`) are descriptive, not formal equivalence tests.
11. **Multi-seed validation overlap:** `seed_0`—`seed_4` `val_holdout` splits overlap `main.trainval` (layer-selection set) by `78.9%`—`81.2%`; only `test_AB` seed scores are uncontaminated by layer selection.
12. **Pooling, untuned MLP & `alpha` ceiling:** `oracle_span` was omitted; `mean` trailed `cls`/`n_term_70`; `MLP-128` was untuned; `alpha = 100` hit the grid boundary (extended peak `1000`).
13. **Single PLM family, uneven scans & missing raw dumps:** Only ESM-2 (`biohub/*` mirrors) was tested; `8M/35M/150M` lacked cross-machine parity logs; raw Swiss-Prot TSV/FASTA dumps are gitignored (SHA-256 hashes recorded in `data/RAW_DATA_SHA256SUMS.txt`).

## 5. Data and Code Availability

Code, scripts, `README.md`, raw data SHA-256 checksums (`data/RAW_DATA_SHA256SUMS.txt`), Stage 6 outputs (`results/final/run_20261223_104715/`, tag `final-eval-2026-12-23`, `splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`), Stage 7 outputs (`results/stage7_robustness/SHA256SUMS.txt`), Wave 1/2/5 outputs (`results/stage8_revision/`), and manuscript scripts (`paper/`) are hosted in the private repository `https://github.com/2488show/esm2-compositional-probe` (`[TODO: Make public / archive on Zenodo with DOI and sanitize local paths in run_record.json prior to submission]`; OSF registration: `[TODO: None at draft time — local Git commit a01d15a only]`). Reference pooling ideas adapted from `taodor24/esm2-composition-probe` [@taodor2024composition] (software provenance only).

Governance file map: `preregistration.md` = `预注册.md`, `deviations.md` = `偏离记录.md`, `leakage_audit.md` = `泄漏审查.md`, `model_info_sheet.md` = `泄漏自查表.md`, `progress.md` = `进度.md`.

- **Funding:** [TODO: Insert funding sources and grant numbers.]
- **Conflicts of Interest:** [TODO: Declare competing interests or state none.]
- **Author Contributions:** [TODO: Insert CRediT author contribution statement.]
- **Ethics / Data Use:** Exclusively public reviewed UniProtKB/Swiss-Prot data (CC BY 4.0).

## 6. AI-Assisted Workflow Disclosure

Generative AI coding and research agents (Google Antigravity / Gemini-based agent workflow) executed the majority of operational engineering in this project under the human investigator's direction and authorization, including data-pipeline implementation, embedding extraction orchestration, probe training/evaluation scripts, automated figure and manuscript generation, citation lookup, and the initial internal read-only code audit (`leakage_audit.md`). An independent follow-up audit (also AI-assisted) uncovered the cross-feature specificity bleed, missing `AB` causal excision, and retracted `final_eval.py:346` misdiagnosis, prompting the Wave 5 experiments and reframed manuscript. All experimental claims, numeric outputs, and citations must be verified by the human author(s), who assume full responsibility for the final published work and will ensure final wording conforms to Freie Universität Berlin and target journal AI policies prior to submission.

## References
