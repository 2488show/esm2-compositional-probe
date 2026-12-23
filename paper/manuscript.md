---
title: "Separable Linear Decodability of Unseen Protein Feature Combinations in Frozen ESM-2 Representations: A Preregistered Four-Quadrant Probing Study with Biophysical Double-Dissociation Controls"
author: "[TODO: Author Name(s), Affiliation(s), Corresponding Author Email, ORCID]"
date: "2026-12-23"
keywords: "protein language models, ESM-2, linear probing, compositional generalization, transmembrane helix, signal peptide, label circularity"
bibliography: refs.bib
---

## Abstract

Whether individual sequence-level protein annotations remain separately linearly decodable in frozen protein language model (PLM) representations when combined in unseen proteins—and whether such decodability reflects structural representations rather than shallow biophysical shortcuts—remains uncertain. Here we report a preregistered, leakage-controlled four-quadrant linear probing study of ESM-2 on four curated UniProtKB/Swiss-Prot feature pairs (release `2026_04`; 452,500 deduplicated sequences clustered at 30% identity with MMseqs2). Introducing a length- and domain-matched `Neither` negative group (`max |SMD| = 0.0080` pool-level, `0.0069` sampled) avoids the expected degeneracy of `A-only` versus `B-only` classifiers.

For the primary pair—transmembrane helices (`ft_transmem`, Probe A) and signal peptides (`ft_signal`, Probe B)—development-split cross-validation froze layer 8 (`cos(w_A, w_B) = 0.3617`). Before confirmatory evaluation, the Stage 5.5 sequence-intervention stop gate recorded 7/8 passes: `B/V1_excision` lowered AUROC by `+0.1760` [`+0.1529`, `+0.2015`], missing the preregistered 0.20 CI-low threshold, and the investigator overrode the stop rule by logged deviation. On isolated unseen `TM × SP` clusters (`n_AB = 1,658`, `n_Neither = 500`, prevalence 0.768), Probe A achieved AUROC `0.9822` [`0.9727`, `0.9906`] (AUPRC `0.9888`, MCC `0.9049`, TPR@1%FPR `0.3667` vs `0.7060` on validation; `Δ_single = -0.0012` [`-0.0123`, `+0.0099`]), and Probe B achieved AUROC `0.9810` [`0.9736`, `0.9873`] (AUPRC `0.9930`, MCC `0.7757`, TPR@1%FPR `0.5694`; `Δ_single = -0.0041` [`-0.0138`, `+0.0055`]). Both probes exceeded the sole preregistered confirmatory baseline (`B3` shuffled ESM-2: A `+0.1618`, B `+0.2383`). However, three critical qualifications temper this result: (i) Swiss-Prot `TM`/`SP` labels are predominantly automated (`ECO:0000269` experimental fractions: `0.84%` TM, `4.70%` SP), and `B7_confounders` (with location text) beat Probe A (`0.9916` vs `0.9822`, val `Δ = -0.0107`); (ii) a post-hoc 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) matched or outperformed ESM-2 650M on `TM` (`0.9860` vs `0.9822`, `TPR@1%FPR = 0.7352`) and `SP` (`0.9707` vs `0.9810`), explaining why ESM-2 `8M` L2 (`0.9891`, `TPR@1% = 0.7690`) outperformed `650M` L8; and (iii) the preregistered `< 0.02` random-vs-30% homology check failed (`0.0122`/`0.0113`), while `1:1` confounder re-matching (`n = 447` pairs) lowered Probe B to `0.9703` (Probe A `0.9834`). Post-hoc non-inferiority testing passed at `−0.02` and `−0.015` but failed at `−0.01`.

In contrast, exploratory evaluation of three additional pure-cluster pairs revealed a **biophysical double dissociation**: on non-local catalytic and structural annotations, ESM-2 650M exceeded `B8_hydro_window` by `+0.2825` (`ActSite` L16), `+0.1345` (`Disulfid` L33), and `+0.5530` (`ZnBind` L25), while `ZnBind × TM` (OR = 0.351, `n_AB = 151`) honestly **failed** the preregistered Case-2 delta criterion (`Δ_single = -0.0710` [`-0.1086`, `-0.0355`], AUROC `0.8837`). Overall, these findings are consistent with separable linear decodability of single annotations on unseen combinations, while demonstrating that simple biophysical baselines are essential to separate shallow hydrophobic motifs from genuinely non-local PLM representations.

## 1. Introduction

Protein language models (PLMs) trained via masked language modeling on evolutionary-scale sequence corpora capture structural, evolutionary, and functional information directly from primary sequences [@rives2021esm1b; @lin2023esm2; @uniprot2025]. Yet strong benchmark accuracy leaves open a foundational question: when a protein carries two distinct annotations simultaneously, do both annotations remain separately linearly decodable in frozen PLM representations, or are dual-feature proteins recognized only as holistic memorized types [@hupkes2020compositionality; @dziri2023faith; @sinha2024compositional]?

Following the compositional generalization framework of @hupkes2020compositionality and compound divergence [@keysers2020cfq], we operationalize *systematicity* by training linear probes solely on single-feature proteins (`A-only`, `B-only`, and matched `Neither`) and evaluating them on held-out pure clusters combining both annotations (`A+B`). At the same time, prior probing literature identifies fundamental epistemological limits: linear decodability shows that information is accessible to a hyperplane, not that the backbone internally uses that direction [@belinkov2022probing; @elazar2021amnesic]; probe capacity and regularization complicate claims about representation structure [@hewitt2019control; @voita2020mdl]; and geometric separability does not automatically imply mechanistic linearity [@park2024linear; @detlefsen2022meaningful].

Four additional methodological hazards commonly confound PLM probing studies: (1) **Binary design degeneracy**: training directly on `A-only` versus `B-only` equates "not A" with "B," collapsing both features onto a single axis where `A+B` proteins would be expected to score near 0.5. (2) **Label circularity and biophysical shortcuts**: Swiss-Prot transmembrane and signal-peptide annotations rely heavily on automated predictors such as SignalP and TMHMM [@teufel2022signalp6; @hallgren2022deeptmhmm], both of which rely on localized hydrophobic segments; amino-acid composition alone can also drive apparent separation [@bashar2025composition]. (3) **Homology and pretraining overlap**: 30% sequence-identity clustering does not eliminate remote homology or UniRef50 pretraining overlap [@suzek2015uniref; @bushuiev2024leakage; @krishnan2026ood; @teufel2023graphpart]. (4) **Layer and pooling defaults**: intermediate layers often outperform final layers [@joeres2026layers; @li2024featurereuse], and official ESM-2 guidance advises against `<cls>` pooling [@tartici2025poolparti; @naderializadeh2025swe].

Here we implement a preregistered [@vandenakker2021prereg] four-quadrant probing protocol incorporating matched `Neither` controls [@austin2009smd], non-degeneracy checks (`|cos(w_A, w_B)| <= 0.80`), MMseqs2 30% pure-cluster partitioning [@steinegger2017mmseqs2] with cluster bootstrap [@field2007clusterboot], leakage-audit checklists [@kapoor2023leakage; @dallago2021flip], composition-preserving shuffled controls (`B3`), a pre-evaluation sequence-intervention gate plus post-hoc Wave 2 controls, a post-hoc Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`) [@kyte1982hydropathy], `ECO:0000269` evidence-code stratification, and exploratory extensions across ESM-2 scales, layers, poolings, an untuned MLP reference, and three additional independent feature pairs (`ActSite × SP`, `Disulfid × TM`, and `ZnBind × TM`).

## 2. Materials and Methods

### 2.1 Preregistration, Governance, and AI-Assisted Code Audit

Using the secondary-data preregistration template of @vandenakker2021prereg, we committed hypotheses, numeric thresholds, layer-scan candidates, and baseline definitions to a local Git repository (`preregistration.md`; Chinese filename `预注册.md`, commit `a01d15a`) while `cache/` was empty. Note that a local Git commit does **not** carry a third-party immutable timestamp (e.g., OSF/AsPredicted); see Section 5 and Limitation 12. Following @kapoor2023leakage, we completed a 21-item Model Info Sheet (`model_info_sheet.md`, `泄漏自查表.md`) and a code-level leakage audit (`leakage_audit.md`, `泄漏审查.md`) performed by a separate, read-only AI agent instance that had not written any project code; **no human reviewer external to the author team examined the code**.

Six audit caveats remained open at the time of Stage 6 execution: (i) the `B3` shuffling script (`scripts/prep_b3.py`, archived into the repo post-hoc during Wave 0) resided outside the audited directory; (ii) sandbox restrictions prevented directory listing, so the auditor could not exhaustively rule out unaudited scripts touching `cache/test_AB/`; (iii) `FROZEN_LAYER` was chosen on `main.trainval`, overlapping `seed_0`—`seed_4` `val_holdout` splits (Table 4); (iv) `run_probe()` tuned `alpha` and MCC thresholds on the same 5-fold OOF predictions (no nested CV); (v) the `B3` cosine check (`< 0.99`, observed `0.9622`) inspected only the first 500 sequences; and (vi) outermost length-decile bin edges in `data.py` used the combined dataset min/max including `AB`. Additionally, `final_eval.py` was not in the 6-file audit set. Held-out `test_AB` embeddings were physically isolated under `cache/test_AB/` prior to Stage 6 (`final_eval.py`, tag `final-eval-2026-12-23`; append-only outputs in `results/final/run_20261223_104715/`).

### 2.2 Dataset Construction, Clustering, and Confounder Matching

We streamed reviewed, non-fragment UniProtKB/Swiss-Prot entries [@uniprot2025] of length 50—1,022 residues (release `2026_04`; `X-Total-Results = 538,507`). Dropping 1,538 unique sequences with non-standard residues (overlapping per-character counts: `X`: 1,178; `U`: 247; `B`: 84; `Z`: 72; `O`: 26; sum 1,607 due to multi-character overlap) and MD5-deduplicating exact sequences (`-84,469`) left 452,500 unique proteins. MMseqs2 `18-8cc5c` (`easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`) [@steinegger2017mmseqs2] yielded 65,333 clusters.

For `TM × SP`, we used full Swiss-Prot annotations (`ft_transmem`, `ft_signal`) because requiring experimental evidence (`_exp`) leaves only 25 dual-positive proteins; open-world absence assumptions and predictor-derived `ECO:0000255` labels are audited explicitly in Sections 3.3 and 4. Excluding 1,240 mixed clusters (`-24,442` proteins, including `5,913` of `7,571` `AB` proteins—creating a conservative purity bias toward uniformly annotated families) left 64,093 pure clusters (`A_only`: 10,579; `B_only`: 7,026; `AB`: 1,658; `Neither`: 44,830; OR = 1.4993). Retaining one representative per pure cluster, we sampled 2,500 `A_only`, 2,500 `B_only`, all 1,658 `AB`, and 3,000 `Neither` clusters stratified to match the **`A_only ∪ B_only`** distribution across length deciles × four taxonomic domains (Eukaryota, Bacteria, Archaea, Viruses), yielding `max |SMD| = 0.0080` at the pool level (`results/feature_pairs.csv`, down from `0.7035` [@austin2009smd]) and `0.0069` in the sampled dataset (`data/filter_stats.csv`). **Critically, `AB` did not participate in matching** (`data.py` computed SMDs only for `target/A_only/B_only vs Neither`); Section 3.3 reports the unmatched `AB vs Neither_final_neg` SMDs and a post-hoc `1:1` re-matched analysis. Splits allocated 2,000/2,000/2,000 to `trainval`, 500/500/500 to `val_holdout`, and 1,658 `AB` + 500 `Neither_final_neg` to `test_AB` (full `splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`).

### 2.3 Pinned ESM-2 Feature Extraction, Software Versions, and Cross-Machine Parity

Embeddings were extracted in fp32 (`model.eval()`, `torch.no_grad()`) from pinned Hugging Face commits verified at runtime via `HfApi().model_info(repo).sha` (primary model: `biohub/esm2_t33_650M_UR50D`, commit `08e4846e537177426273712802403f7ba8261b6c`; layers `{0, 8, 16, 25, 33}`). Note: `biohub/*` mirrors (downloaded via `hf-mirror.com` during remote Stage 7 extraction) were used rather than `facebook/*` repos. Local environment: `Python 3.12.13`, `NumPy 2.4.6`, `pandas 2.2.3`, `scikit-learn 1.10.0`, `PyTorch 2.14.1`, `transformers 5.24.1`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`. Stage 7 remote ModelScope NVIDIA A10 extraction used `PyTorch 2.13.0+cu130`, `transformers 5.16.1`, and `scikit-learn 1.10.0`. Tokenization enforced `truncation=True, max_length=1024` with exact assertions on sequence length, finite values, and excluded `<cls>`/`<eos>`/`<pad>` tokens during mean pooling.

Cross-machine parity checks were performed post-hoc (no tolerance was preregistered): local CPU vs Colab T4 (`8M`, `max_abs_diff = 9.537e-07`, raw logs outside `results/`) and CPU vs M2 MPS (`8M`, `4.843e-07`); ModelScope A10 vs Colab T4 (`650M`, 10 sequences, L8 `max_abs_diff = 3.815e-05`, exceeding the `1e-5` threshold used elsewhere, `min_cos_sim = 0.99999982`; L33 `max_abs_diff = 3.815e-06`, `min_cos_sim = 1.000000`). Verified L8 truncation (`encoder.layer[:8]`, `emb_layer_norm_after = None`) matched full 33-layer L8 exactly (`max_abs_diff = 0.000e+00`, logged on ModelScope A10 and re-verified during local Wave 2 extraction). Note that `8M`, `35M`, and `150M` Stage 7 embeddings were not cross-machine parity-tested.

### 2.4 Linear Probes, Baselines, Control Tasks, Equivalence Criteria, and Inference

All linear probes and baselines shared `run_probe()` (`experiment.py`) wrapping `StandardScaler` and L2-regularized `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` in `scikit-learn 1.10.0` [@pedregosa2011sklearn], where **`alpha` multiplies the penalty term** (larger `alpha` = stronger L2 regularization; `C` is deprecated in 1.10). Grid search over `[0.01, 0.1, 1.0, 10.0, 100.0]` used 5-fold `StratifiedGroupKFold` grouped by cluster ID; thresholds maximized out-of-fold MCC [@chicco2020mcc; @thumuluri2022deeploc2]. We evaluated: `B0` (single random draw), `B1` (length + log-length), `B2` (20-D AA composition + log-length), `B3` (composition-preserving sequence shuffle re-embedded via ESM-2 [@bashar2025composition]; **sole preregistered confirmatory baseline comparison**), `B4` (sparse 3-mer frequencies), `B5` (randomly initialized ESM-2 650M), `B7_confounders` (preregistered: length + composition + domain + Swiss-Prot subcellular location keywords), `B7_no_loc_confounders` (post-hoc: omitting location keywords), and `B8_hydro_window` (post-hoc 10-D Kyte–Doolittle hydropathy sliding window `w=19` max/top-k + N-terminal 30-aa biophysical features [@kyte1982hydropathy]). Convergence diagnostics (`n_iter_` vs `max_iter=2000`) and an extended `alpha` grid (`0.01..10000`) were checked post-hoc (Section 3.2).

Two distinct permutation diagnostics were computed: (i) **`B6` label permutation** (200 draws shuffling training labels while evaluating on true validation labels; expected AUROC = 0.50); and (ii) **control-task selectivity** [@hewitt2019control] (training and evaluating on random labels). Because each cluster has one representative, cluster-level and sample-level permutation coincide here. In addition to the original single-draw selectivity in `selectivity.csv`, we report the 200-permutation mean selectivity. Cluster-bootstrap inference [@field2007clusterboot] used `B = 2,000` percentile draws (seed 42), paired on identical draws for `MAIN − Base` and `test_AB − val_holdout`. All reported CIs are **unadjusted for multiplicity** (~150+ intervals across exploratory tables).

**Equivalence / non-degradation criteria and implementation audit:** Preregistration line 156 required that `test_AB − val_holdout` CI either include 0 *or* have lower bound `> −0.10`. This rule has three structural weaknesses: (a) a `−0.10` margin allows a drop from `0.983` to `0.883` (the level where `ZnBind` visibly degraded) to pass; (b) the disjunctive "or includes 0" rewards wider, less precise CIs [@lakens2017equivalence]; and (c) `final_eval.py:346` checked only `ci_high >= 0.0` (omitting `ci_low <= 0.0`), a unilateral loosening logged in `deviations.md`. Moreover, preregistration Section G.1 omitted single-feature comparison entirely. Accordingly, we report post-hoc strict non-inferiority checks at `−0.02`, `−0.015`, and `−0.01` margins alongside the preregistered rule.

### 2.5 Sequence Intervention Gate (Stage 5.5) and Wave 2 Controls

Before accessing `test_AB`, Stage 5.5 ran four validation-only interventions per probe (`V1_excision`, `V2_insertion`, `V3_shuffle`, `V4_unseen_clusters`; re-embedded via ESM-2 650M into `cache/surgery/`). **Exact preregistered thresholds (all 8 required to pass; otherwise STOP):** `V1_excision` (replace exact `TRANSMEM`/`SIGNAL` spans with equal-length hydrophilic `DEKRQNST` vs same-protein most-distant non-feature sham): `Δ_real` CI-low `> 0.20` and `|Δ_sham| < 0.05`; `V2_insertion` (insert `trainval` donor TM [15—35 aa, midpoint] or SP [15—40 aa, N-terminal minus initial Met] into `Neither_val` vs equal-length sham segment drawn from **another** `Neither_trainval` protein): `(AUROC − 0.50)` CI-low `> 0.20` and `|AUROC_sham − 0.50| < 0.05`; `V3_shuffle` (`B3` global shuffle): `Δ` CI-low `> 0.05`; `V4_unseen_clusters`: AUROC CI-low `> 0.75`. Preregistration Section 10.3 further specified inspecting probe strength whenever `Δ` CI-low falls in `[0.20, 0.25]`.

To address Wave 0—1 audit findings on Stage 5.5 (N-terminal vs C-terminal sham position mismatch, Met1 deletion, charged `K/R` residues in `DEKRQNST`, and un-matched composition in V2 donors), **Wave 2 (`stage8_wave2_controls.py`)** computed eight post-hoc validation-only control arms (truncated L8 650M, exact equivalence verified vs full 33-layer L8): `B_v1_pos_sham_neither` (`n = 500` `Neither` val, replace `1..L_sp` with `DEKRQNST`), `B_v1_met1_only` (`n = 496`, replace only residue 1 `M→D`), uncharged `GSGSGS...` filler at exact V1 real and sham spans for both Probe A (`n = 413`) and Probe B (`n = 496`), and composition-preserving shuffled real donors at exact V2 insertion sites (`n = 497` each).

### 2.6 Deviations from Preregistration

All deviations are logged in `deviations.md` (`偏离记录.md`):

1. **Stage 5.5 stop-rule override (`B/V1_excision`, 2026-12-23):** Under Probe B, excising `SIGNAL` spans (`n = 496`, 4 unparseable skipped) gave `Δ_real = +0.1760` [`+0.1529`, `+0.2015`], **failing the preregistered `0.20` CI-low STOP rule** (`Δ_sham = +0.0036`). Additionally, `A/V1_excision` (`n = 413`, 87 dropped for `n_insufficient_nonfeat`) had CI-low `0.2314` inside the `[0.20, 0.25]` borderline band. Stage 5.5 sentinels logged `passed=False` without automated `assert` termination; the investigator manually overrode the stop rule and authorized Stage 6. (A post-hoc descriptive ratio of `Δ_real / Δ_sham` is ~49×, but is **not** a preregistered criterion.)
2. **`final_eval.py:346` equivalence check discrepancy:** Implemented `ci_high >= 0.0` rather than requiring `ci_low <= 0.0 <= ci_high` (did not alter `TM_x_SP` outcomes because both CIs spanned 0, but relaxed the written rule).
3. **`B7_no_loc_confounders` & exploratory reporting scope:** Preregistration specified `B7_confounders` (including location keywords) and designated `B3` as the sole confirmatory comparison; `B7_no_loc_confounders` was added post-hoc, and Tables 3/5/6/7/8 also report exploratory baselines without multiplicity adjustment.
4. **Omitted `oracle_span` pooling:** Listed in preregistration and `config.py:93` and implemented in `embed.py`, but omitted from Stage 7 execution to avoid embedding overhead; `mean`, `n_term_70`, `max`, and `cls` were evaluated instead.
5. **Stage 7 remote compute backend:** After Colab free-tier T4 returned `HTTP 503`, Stage 7 ran on ModelScope NVIDIA A10 (`PyTorch 2.13.0+cu130`, `transformers 5.16.1`, `hf-mirror.com`, `scikit-learn 1.10.0`; `git_commit` recorded as `"remote_modelscope_a10"` in `run_record_7b.json`).

### 2.7 Exploratory Robustness and Multi-Pair Extensions (Stage 7)

All Stage 7 and Wave 1/2 analyses are labeled exploratory/post-hoc and stored outside `results/final/`. On `TM × SP`, Stage 7A evaluated ESM-2 scales (`8M`, `35M`, `150M`, `650M`), `650M` layers `{0,8,16,25,33}`, L8 poolings (`mean`, `n_term_70`, `max`, `cls`), a single untuned `MLP-128` reference (`StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, early_stopping=True)`), MMseqs2 nearest-neighbor identity bins (re-run in Wave 1 at sensitivity `-s 7.5` with `qcov >= 0.5`!), UniProt `date_created` stratification (`<2022`, `>=2022`, `>=2023`), a 100-protein UniRef50 audit, and `40%` pure-cluster vs random homolog-permitting splits (`n_train_pos = 1,000` vs `2,000` in main).

Stage 7B evaluated three additional independent pure-30%-cluster pairs separately (never pooled): `ActSite × SP` (OR = 1.106, `n_AB = 1,021`; pool-level `max |SMD| = 0.0006` vs sampled `0.0093`), `Disulfid × TM` (OR = 2.657, `n_AB = 1,113`; pool `0.0056` vs sampled `0.0085`), and `ZnBind × TM` (OR = 0.351, `n_AB = 151`; pool `0.0101` vs sampled `0.0012`). Wave 1 added `B8_hydro_window` and `ECO:0000269` audits to all three pairs. Note that `stage7b_extra_pairs.py::_exploratory_verdict` originally omitted the preregistered `delta_vs_single` check; this bug was fixed in Wave 0 (`results/stage7_robustness/run_record_7b.json`).

## 3. Results

### 3.1 Layer Selection, Stage 5 Baselines, Control Tasks, and Interventions

On `TM × SP` `trainval` (`4,000` proteins/probe), 5-fold cluster-grouped CV selected **layer 8** for both Probe A (CV `0.9795`, `alpha = 100.0`) and Probe B (`0.9863`, `alpha = 100.0`), with `cos(w_A, w_B) = 0.3617` (`0.3808` at L33). Both fits converged cleanly (`n_iter_ = 28/2000` for A, `32/2000` for B). An extended `alpha` grid (`0.01..10000`) revealed both probes hit the original upper grid boundary (`100.0`) and actually peaked at **`alpha = 1000.0`** (stronger L2 penalty; A CV `0.9795→0.9811`, B `0.9863→0.9868`).

The **Stage 5 validation baseline panel** (Table 1) establishes two critical caveats before `test_AB` is even touched. First, **randomly initialized ESM-2 (`B5`)** already reached `0.8928` (A) and `0.8800` (B), leaving a pretrained gain (`MAIN − B5`) of only `+0.0905` (A) and `+0.1051` (B)—roughly half the gap seen on `test_AB`. Second, **`B7_confounders` outperformed Probe A** (`0.9940` vs `0.9834`, `MAIN − B7 = -0.0107` [`-0.0184`, `-0.0038`], CI entirely below 0!). Post-hoc `B8_hydro_window` already reached `0.9749` (A) and `0.9693` (B) on `val_holdout`. In addition, empirically fitting a degenerate `A_only vs B_only` classifier (no `Neither`, 2,000 vs 2,000) confirmed that `AB` scores centered near chance (`mean = 0.5267`, `median = 0.5174`, `p10 = 0.0512`, `p90 = 0.9849`, `51.21%` predicted A).

`B6` 200-permutation label shuffles centered on chance (A: `0.5003` [`0.4334`, `0.5529`]; B: `0.5010` [`0.4495`, `0.5522`]). Single-draw selectivity was `0.4567` (A) and `0.4982` (B); using the 200-permutation mean removed sampling noise (**A: `0.4831`, B: `0.4842`**).

In **Stage 5.5 and Wave 2 controls** (Table 2; Figure 1B), 7/8 preregistered checks passed while `B/V1_excision` failed (`Δ_real = +0.1760` [`+0.1529`, `+0.2015`]) and `A/V1_excision` (`n = 413`, 87 multi-pass TM proteins dropped) fell in the borderline `[0.20, 0.25]` inspection band (`0.2314`). Wave 2 post-hoc validation controls directly tested the four Stage 5.5 design critiques: (i) **N-terminal position-matched sham** on `Neither` val (`B_v1_pos_sham_neither`, `n = 500`, replacing `1..L_sp` with `DEKRQNST`) lowered `Neither` mean SP probability (`0.0687→0.0397`, edited-vs-untouched artifact AUROC `0.4637`, `B_only` vs edited `Neither` `Δ = -0.0074`), confirming hydrophilic N-terminal perturbation does **not** mimic a signal peptide; (ii) **Met1-only (`M→D`)** (`n = 496`, all starting with Met) moved Probe B by only `+0.0047`; (iii) **uncharged `GSGSGS...` filler** yielded a **larger** drop on Probe A (`+0.3096`) than `DEKRQNST` (`+0.2621`), but a **smaller** drop on Probe B (`+0.1097` vs `+0.1760`, showing charged `DEKRQNST` contributed part of `B/V1`'s drop), with near-zero sham shifts (`A: -0.0053`, `B: +0.0006`); and (iv) **composition-preserving shuffled V2 donors** (`n = 497` each) dissociated the two features: for **Probe A (TM)**, shuffled donors **matched intact donors completely** (`0.8391` vs `0.8358`, gap `-0.0032` [`-0.0166`, `+0.0100`]), indicating `A/V2` insertion sensitivity is driven by localized hydrophobic composition rather than donor residue order; for **Probe B (SP)**, shuffled donors retained most of the boost (`0.8146` vs `0.50`, `~70%` of intact `+0.4487`), while intact donors added `+0.1341` [`+0.1196`, `+0.1482`] consistent with additional SP motif ordering.

**Table 1.** Stage 5 single-feature baseline panel on matched val_holdout (500 positives vs 500 Neither; prevalence = 0.50; frozen layer 8; 2,000 cluster-bootstrap draws). In scikit-learn 1.10.0, alpha multiplies the L2 penalty (larger = stronger regularization). B8_hydro_window is a post-hoc 10-D Kyte–Doolittle sliding-window (w=19) plus N-terminal 30-aa baseline. On Probe A, both B7_confounders (CI fully below 0) and randomly initialized ESM-2 (B5 = 0.8928) are informative references.

| Probe | Model / Baseline | AUROC [95% CI] | AUPRC | TPR@1%FPR | MAIN − Base [95% CI] | alpha | Status |
| --- | --- | ---: | ---: | ---: | ---: | :---: | --- |
| A | B0_random | 0.5017 [0.4657, 0.5377] | 0.4965 | 0.0000 | +0.4821 [+0.4442, +0.5175] | — | exploratory |
| A | MAIN_esm2_650M | 0.9834 [0.9764, 0.9896] | 0.9817 | 0.7060 | — | 100 | main (val) |
| A | B1_length | 0.5459 [0.5102, 0.5814] | 0.5304 | 0.0160 | +0.4375 [+0.4008, +0.4727] | 0.01 | exploratory |
| A | B2_composition | 0.8656 [0.8422, 0.8873] | 0.8794 | 0.3860 | +0.1179 [+0.0967, +0.1401] | 100 | exploratory |
| A | B3_shuffle_esm2 | 0.8802 [0.8596, 0.9008] | 0.8945 | 0.3720 | +0.1031 [+0.0841, +0.1232] | 100 | primary conf. |
| A | B4_3mer | 0.8719 [0.8510, 0.8933] | 0.8721 | 0.3080 | +0.1113 [+0.0903, +0.1316] | 100 | exploratory |
| A | B5_random_init_esm2 | 0.8928 [0.8738, 0.9123] | 0.9032 | 0.3940 | +0.0905 [+0.0727, +0.1086] | 10 | exploratory |
| A | B7_confounders | 0.9940 [0.9895, 0.9975] | 0.9925 | 0.7920 | -0.0107 [-0.0184, -0.0038] | 10 | exploratory |
| B | B0_random | 0.4904 [0.4534, 0.5266] | 0.4864 | 0.0120 | +0.4942 [+0.4573, +0.5325] | — | exploratory |
| B | MAIN_esm2_650M | 0.9852 [0.9777, 0.9915] | 0.9850 | 0.7060 | — | 100 | main (val) |
| B | B1_length | 0.5449 [0.5076, 0.5794] | 0.5420 | 0.0200 | +0.4408 [+0.4054, +0.4776] | 0.1 | exploratory |
| B | B2_composition | 0.7906 [0.7623, 0.8185] | 0.7795 | 0.0320 | +0.1945 [+0.1670, +0.2234] | 1 | exploratory |
| B | B3_shuffle_esm2 | 0.8453 [0.8221, 0.8701] | 0.8504 | 0.2280 | +0.1396 [+0.1156, +0.1624] | 100 | primary conf. |
| B | B4_3mer | 0.8065 [0.7797, 0.8330] | 0.7979 | 0.0900 | +0.1785 [+0.1539, +0.2043] | 100 | exploratory |
| B | B5_random_init_esm2 | 0.8800 [0.8584, 0.9011] | 0.8880 | 0.2800 | +0.1051 [+0.0838, +0.1256] | 1 | exploratory |
| B | B7_confounders | 0.9550 [0.9418, 0.9677] | 0.9514 | 0.4800 | +0.0301 [+0.0168, +0.0440] | 10 | exploratory |
| A | B8_hydro_window | 0.9749 [0.9650, 0.9832] | 0.9648 | 0.5940 | +0.0084 [+0.0017, +0.0158] | 0.01 | post-hoc |
| B | B8_hydro_window | 0.9693 [0.9572, 0.9796] | 0.9646 | 0.3360 | +0.0159 [+0.0066, +0.0258] | 0.01 | post-hoc |

**Table 2.** Stage 5.5 sequence intervention gate (S5.5, preregistered thresholds, no test_AB access) and Wave 2 post-hoc validation-only controls (W2, truncated L8 650M). V4 reports raw AUROC (no edit); V2 uses a fixed 0.50 reference line. A/V1 retained n=413 pairs (87 dropped for insufficient non-feature residues, biasing against dense multi-pass TM proteins); B/V1 retained n=496 (4 unparseable). *B/V1_excision failed the preregistered 0.20 CI-low stop gate (0.1529); A/V1_excision (0.2314) fell in the preregistered [0.20, 0.25] borderline inspection band. W2 V2 shuffled donors preserve exact amino-acid composition and insertion site.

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

### 3.2 Confirmatory Evaluation on Unseen TM × SP Combinations (Stage 6)

Executing `final_eval.py` once produced the confirmatory results in Table 3 (Figure 1A). All subsequent uses of `test_AB` (Tables 4—8) were exploratory or post-hoc analyses and are reported separately. On `n_AB = 1,658` and `n_Neither = 500` (prevalence `0.768`), Probe A (`ft_transmem`, L8, `thr = 0.40`) achieved AUROC `0.9822` [`0.9727`, `0.9906`], AUPRC `0.9888`, MCC `0.9049`, recall `96.50%` (`Neither` FPR `3.60%`), and **`Δ_single = -0.0012` [`-0.0123`, `+0.0099`]**. Probe B (`ft_signal`, L8, `thr = 0.51`) achieved AUROC `0.9810` [`0.9736`, `0.9873`], AUPRC `0.9930`, MCC `0.7757`, recall `88.24%` (`Neither` FPR `2.80%`), and **`Δ_single = -0.0041` [`-0.0138`, `+0.0055`]**. Post-hoc strict non-inferiority testing passed at `−0.02` and `−0.015` for both probes, but **failed at `−0.01`** (CI lows `−0.0123` and `−0.0138`). Thus no degradation beyond `~0.014` AUROC was observed.

**Primary confirmatory comparison and key counter-benchmarks:** Both probes surpassed the sole preregistered confirmatory baseline `B3_shuffle_esm2` (`MAIN − B3`: A = `+0.1618` [`+0.1418`, `+0.1824`]; B = `+0.2383` [`+0.2147`, `+0.2629`]). However, **two baselines matched or beat Probe A**: (1) preregistered **`B7_confounders`** (including Swiss-Prot location keywords) beat Probe A on every metric (AUROC `0.9916`, AUPRC `0.9967`, TPR@1%FPR `0.7334`—twice Probe A's `0.3667`; `MAIN − B7 = -0.0094` [`-0.0194`, `+0.0004`]); removing location keywords post-hoc (`B7_no_loc_confounders`) dropped B7 to `0.8081` (A) and `0.7772` (B). (2) Post-hoc **`B8_hydro_window`** (10-D Kyte–Doolittle `w=19` + N-term 30-aa) **exceeded Probe A** (`0.9860` [`0.9800`, `0.9910`] vs `0.9822`, `Δ = -0.0038` [`-0.0112`, `+0.0032`], `TPR@1%FPR = 0.7352`) and closely tracked Probe B (`0.9707` vs `0.9810`, `Δ = +0.0104` [`+0.0040`, `+0.0173`], **far below the `0.05` biophysical-clearance bar**).

**Low-FPR sensitivity drop, multi-pass & positional interference, and five-seed stability:** Although rank-average AUROC barely moved, **`TPR@1%FPR` fell sharply for Probe A** from `0.7060` (val) to `0.3667` (test; paired `Δ = -0.3301` [`-0.6557`, `+0.1452`]) and for Probe B from `0.7060` to `0.5694` (`Δ = -0.1471` [`-0.4803`, `+0.2004`]). Five-seed re-trained stability (Table 4) showed tight AUROC SD (`A: ±0.0007`, `B: ±0.0011`) but wide `TPR@1%FPR` spread (`A: 0.3123 ± 0.0548`, range `0.265`—`0.384`). Stratified by TM segment count, Probe B dropped from single-pass (`n = 1,313`: recall `90.56%`, `mean_prob = 0.8606`) to multi-pass (`n = 345`: recall `79.42%`, `mean_prob = 0.7309`). Even more strikingly, **relative TM position (`d = 0.8528` between `AB` and `A_only`, exceeding preregistration's `|d| > 0.30` biological-difference trigger)** strongly interfered with Probe B: recall dropped from `92.80%` (`AUROC = 0.9860`) when `rel_pos > 0.5` (`n = 1,417`) to **`61.41%` (`AUROC = 0.9516`)** when `rel_pos <= 0.5` (`n = 241`), while Probe A was invariant (`0.9821` vs `0.9822`).

**Table 3.** Confirmatory Stage 6 evaluation on unseen TM × SP combinations (n_AB = 1,658 pure clusters; n_Neither = 500; prevalence = 0.768, so random AUPRC baseline = 0.768; frozen layer 8; 2,000 cluster-bootstrap draws). *B3_shuffle_esm2 is the sole preregistered confirmatory baseline comparison; all other baselines are exploratory or post-hoc. B0_random CI bootstraps a single fixed random-score vector (0.5364 [0.5062, 0.5663]), not the null distribution. Frozen thresholds (A=0.40, B=0.51) were chosen on 50/50 trainval OOF and applied to 76.8% test prevalence. B7_confounders (preregistered, includes location keywords) outperforms Probe A on every metric; B8_hydro_window (post-hoc) outperforms Probe A on AUROC and TPR@1%FPR.

| Probe | Model | AUROC [95% CI] | AUPRC | TPR@1%FPR | MCC | MAIN − Base [95% CI] | AB Rec. | N_FPR | Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9822 [0.9727, 0.9906] | 0.9888 | 0.3667 | 0.9049 | — | 96.50% | 3.60% | main |
| A | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | — | +0.4459 [+0.4150, +0.4767] | — | — | 1-draw ref. |
| A | B1_length | 0.6304 [0.6006, 0.6602] | 0.8293 | 0.0338 | — | +0.3516 [+0.3194, +0.3846] | 83.05% | 59.80% | exploratory |
| A | B2_composition | 0.7932 [0.7712, 0.8136] | 0.9223 | 0.1906 | — | +0.1892 [+0.1679, +0.2107] | 36.19% | 4.20% | exploratory |
| A | B3_shuffle_esm2 | 0.8204 [0.7992, 0.8403] | 0.9327 | 0.2014 | — | +0.1618 [+0.1418, +0.1824] | 47.35% | 7.60% | confirmatory* |
| A | B4_3mer | 0.7871 [0.7635, 0.8101] | 0.9107 | 0.0380 | — | +0.1956 [+0.1724, +0.2172] | 56.57% | 16.40% | exploratory |
| A | B5_random_init_esm2 | 0.8223 [0.8029, 0.8411] | 0.9337 | 0.2322 | — | +0.1598 [+0.1405, +0.1792] | 53.98% | 8.80% | exploratory |
| A | B7_confounders | 0.9916 [0.9864, 0.9956] | 0.9967 | 0.7334 | — | -0.0094 [-0.0194, +0.0004] | 96.74% | 4.40% | exploratory |
| A | B7_no_loc_confounders | 0.8081 [0.7867, 0.8282] | 0.9280 | 0.1604 | — | +0.1745 [+0.1543, +0.1945] | 52.35% | 10.00% | post-hoc |
| B | MAIN_esm2_650M | 0.9810 [0.9736, 0.9873] | 0.9930 | 0.5694 | 0.7757 | — | 88.24% | 2.80% | main |
| B | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | — | +0.4447 [+0.4138, +0.4757] | — | — | 1-draw ref. |
| B | B1_length | 0.3221 [0.2961, 0.3506] | 0.6679 | 0.0012 | — | +0.6589 [+0.6306, +0.6863] | 17.07% | 40.20% | exploratory |
| B | B2_composition | 0.7808 [0.7544, 0.8037] | 0.8980 | 0.0368 | — | +0.2006 [+0.1774, +0.2256] | 51.09% | 15.80% | exploratory |
| B | B3_shuffle_esm2 | 0.7428 [0.7182, 0.7665] | 0.8963 | 0.1007 | — | +0.2383 [+0.2147, +0.2629] | 47.65% | 17.40% | confirmatory* |
| B | B4_3mer | 0.7919 [0.7667, 0.8162] | 0.9000 | 0.0139 | — | +0.1895 [+0.1669, +0.2136] | 67.31% | 24.60% | exploratory |
| B | B5_random_init_esm2 | 0.8044 [0.7818, 0.8266] | 0.9144 | 0.0283 | — | +0.1767 [+0.1556, +0.1977] | 64.17% | 18.00% | exploratory |
| B | B7_confounders | 0.9528 [0.9397, 0.9654] | 0.9789 | 0.1779 | — | +0.0283 [+0.0144, +0.0418] | 94.45% | 8.80% | exploratory |
| B | B7_no_loc_confounders | 0.7772 [0.7514, 0.8004] | 0.8960 | 0.0193 | — | +0.2043 [+0.1806, +0.2286] | 62.97% | 24.60% | post-hoc |
| A | B8_hydro_window | 0.9860 [0.9800, 0.9910] | 0.9950 | 0.7352 | — | -0.0038 [-0.0112, +0.0032] | — | — | post-hoc |
| B | B8_hydro_window | 0.9707 [0.9610, 0.9790] | 0.9888 | 0.4361 | — | +0.0104 [+0.0040, +0.0173] | — | — | post-hoc |

**Table 4.** Five-seed stability on Stage 6 TM × SP test_AB (frozen layer 8). Note: Each seed re-splits trainval/val_holdout inside dev, re-selects alpha and threshold, and re-trains the probe (unlike Table 3, which freezes a single model). Because layer 8 was chosen on main.trainval overlapping seeds 0–4, Table 4 is not strictly independent of layer selection. Seed SD is reported separately from cluster-bootstrap CIs.

| Probe | Model | AUROC Mean ± SD | TPR@1% Mean ± SD (range) | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9824 ± 0.0007 | 0.3123 ± 0.0548 (0.265–0.384) | 0.9812 | 0.9825 | 0.9832 | 0.9826 | 0.9824 |
| A | B3_shuffle_esm2 | 0.8192 ± 0.0063 | 0.2063 ± 0.0166 (0.183–0.224) | 0.8170 | 0.8213 | 0.8169 | 0.8119 | 0.8287 |
| B | MAIN_esm2_650M | 0.9832 ± 0.0011 | 0.6283 ± 0.0407 (0.576–0.690) | 0.9843 | 0.9814 | 0.9840 | 0.9832 | 0.9831 |
| B | B3_shuffle_esm2 | 0.7518 ± 0.0075 | 0.0780 ± 0.0171 (0.058–0.103) | 0.7604 | 0.7448 | 0.7531 | 0.7435 | 0.7573 |

![Figure 1. Confirmatory TM x SP test_AB evaluation against B0-B7 and post-hoc B8 hydropathy window (Panel A), and Stage 5.5 sequence intervention gate alongside Wave 2 post-hoc validation-only controls (Panel B).](figures/fig1_main_baselines_surgery.png)

### 3.3 Leakage Controls, Label Circularity Audit, and Confounder Re-Matching

Because the preregistered Case-2 qualification requires ruling out homology, label, and confounder artifacts, Table 5 and Figure 2 report four critical diagnostics:

1. **Failed preregistered homology-gap check:** Comparing pure 30%-cluster splits against a random homolog-permitting split (`4.1%` shared 30%-clusters; note `n_train_pos = 1,000` vs `2,000` in main) yielded gaps of **`0.0122` (A)** and **`0.0113` (B)**—**both below the preregistered `< 0.02` warning threshold** (`split_comparison.csv`). Rather than dismissing the random split as an optimistic upper bound, this indicates high sensitivity to even `4.1%` homolog overlap (~`0.3` AUROC points per `1%` overlap).
2. **Sensitive doubly-filtered nearest-neighbor search (`-s 7.5`, `qcov >= 0.5`):** Re-running MMseqs2 `easy-search` against `trainval` (6,000 sequences; not a full database) at `-s 7.5` showed unfiltered short-segment hits (`all_hits`: `AB` `>30% = 71.17%`, `Neg` `66.60%`). Filtering both positives and negatives by **`qcov >= 0.5`** eliminated most short-segment hits (`no_hit`: `AB = 84.50%`, `Neg = 71.80%`), and on the doubly filtered `both_no_hit_qcov50` stratum (`1,401` AB / `359` Neg) AUROC remained high (`A = 0.9800`, `B = 0.9824`).
3. **Label circularity (`ECO:0000269`) and UniRef50 overlap:** In `test_AB`, only **`14/1,658 (0.84%)`** TM labels and **`78/1,658 (4.70%)`** SP labels carry experimental `ECO:0000269` evidence (`96.6%` TM and `88.3%` SP are automated `ECO:0000255` predictions!). On the small experimental subsets (`either = 87`, `both = 5`), AUROCs remained high (`A = 0.9811` / `0.9860`; `B = 0.9831` / `0.9928`), matching non-experimental entries (`non269 = 1,571`: A `0.9822`, B `0.9809`)—though all share the same 500 `Neither_final_neg` controls. Separately, **`100/100`** sampled `AB` proteins appeared in UniRef50 [@suzek2015uniref]; note that UniProt `date_created >= 2023` (`n = 68`: A `0.9844`, B `0.9798`) does **not** guarantee absence from UniRef50 pretraining clusters [@krishnan2026ood].
4. **Unmatched `AB` confounders and `1:1` re-matching:** On the full `test_AB` set, `AB` and `Neither_final_neg` were badly imbalanced (`length SMD = +0.6222`, `log_length = +0.6575`, `Eukaryota = +0.3767`, `Bacteria = -0.5840`, `Viruses = +0.2836`), allowing `B1_length` to jump from `0.5459` (val) to `0.6304` (A) / `0.3221` (B, reversed `0.6779`). Performing greedy `1:1` within-domain caliper matching (`|Δlog_len| <= 0.15`, `n = 447` pairs, `max |SMD| = 0.0015`) collapsed `B1_length` to chance (`A = 0.5010`, `B = 0.4992`). Probe A held (`0.9834`), **while Probe B dropped by `0.0107` AUROC to `0.9703` (`TPR@1% = 0.4966`)**, tightening Probe B interpretation (`> 0.01` shift trigger!).

**Table 5.** Exploratory leakage controls, experimental-evidence (ECO:0000269) audit, and 1:1 confounder re-matching on TM × SP (post-hoc / Stage 7A; separate from Table 3). Note: Split-scheme random control trained on 1,000 vs 2,000 positives per probe; still, random−30% gaps (A=0.0122, B=0.0113) fell below the preregistered 0.02 rule. Creation-date and ECO strata share the same 500 Neither_final_neg controls (correlated CIs). UniRef50 query returned 100/100 sampled AB proteins present.

| Diagnostic | Probe | Subset / Scheme | n_AB / n_Neg | AUROC [95% CI] | Key Note |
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
| 1:1 re-matched AB | A | MAIN_esm2_650M | 447 / 447 | 0.9834 [0.9732, 0.9914] | TPR@1%=0.4497 (max|SMD|=0.0015) |
| 1:1 re-matched AB | A | B1_length | 447 / 447 | 0.5010 [0.4637, 0.5381] | TPR@1%=0.0089 (max|SMD|=0.0015) |
| 1:1 re-matched AB | A | B8_hydro_window | 447 / 447 | 0.9848 [0.9787, 0.9903] | TPR@1%=0.7248 (max|SMD|=0.0015) |
| 1:1 re-matched AB | B | MAIN_esm2_650M | 447 / 447 | 0.9703 [0.9601, 0.9798] | TPR@1%=0.4966 (max|SMD|=0.0015) |
| 1:1 re-matched AB | B | B1_length | 447 / 447 | 0.4992 [0.4609, 0.5363] | TPR@1%=0.0089 (max|SMD|=0.0015) |
| 1:1 re-matched AB | B | B8_hydro_window | 447 / 447 | 0.9650 [0.9525, 0.9763] | TPR@1%=0.4228 (max|SMD|=0.0015) |

![Figure 2. Leakage control and confounder diagnostics on TM x SP: doubly-filtered nearest-neighbor strata at -s 7.5 with qcov >= 0.5 (A), full unmatched test_AB vs 1:1 re-matched n=447 pairs (B), and split comparison annotating the failed < 0.02 gap rule (C).](figures/fig2_leakage_controls.png)

### 3.4 Exploratory Robustness Analyses on TM × SP (Stage 7A)

Exploratory sensitivity checks are reported separately in Table 6 and Figure 3. **Scale inversion:** contrary to typical PLM scaling expectations, the smallest **`8M` model (L2) outperformed `650M` (L8) on Probe A** in both AUROC (`0.9891` vs `0.9822`) and `TPR@1%FPR` (`0.7690` vs `0.3667`), and achieved higher `TPR@1%FPR` on Probe B (`0.6671` vs `0.5694`). Together with `B8_hydro_window`, this confirms that `TM × SP` relies heavily on shallow, local hydrophobic signatures accessible in tiny early-layer models [@li2024featurereuse]. Note that layer-scan granularity differed across scales (5 of 6 layers for `8M` vs 5 of 33 for `650M`). Across `650M` layers, **L33 exceeded frozen L8 for Probe A on `test_AB`** (`0.9831` vs `0.9822`), while Probe B dipped at L25 (`0.9571`). Among pooling strategies, preregistered **`mean_main` was worse than both `cls` (`A = 0.9850`, `B = 0.9863`) and `n_term_70` on Probe B (`0.9841`)**, consistent with mean pooling diluting short N-terminal signal motifs [@tartici2025poolparti; @naderializadeh2025swe]; `max` fell `-0.0101` below `mean` on Probe A. Finally, a single untuned `MLP-128` nonlinear reference did **not** exceed the tuned linear probe (`A: Δ = +0.0003`; `B: Δ = -0.0056` [`-0.0082`, `-0.0031`]), and does not constitute a capacity ceiling.

**Table 6.** Exploratory Stage 7A robustness checks on TM × SP (separate from Table 3). Notably, ESM-2 8M (L2) outperforms 650M (L8) on Probe A in both AUROC (0.9891 vs 0.9822) and TPR@1%FPR (0.7690 vs 0.3667); scan granularity differs across sizes (5 of 6 layers for 8M vs 5 of 33 for 650M). On 650M test_AB, L33 exceeds frozen L8 for Probe A (0.9831 vs 0.9822). CLS pooling (not recommended by official ESM docs) is best on both probes. MLP-128 is a single untuned nonlinear reference (not a capacity ceiling).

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

![Figure 3. Exploratory Stage 7A robustness on TM x SP: ESM-2 scale 8M-650M with TPR@1%FPR annotated (A), 650M layer profile highlighting L33 > L8 for Probe A (B), and L8 poolings plus single untuned MLP-128 reference (C).](figures/fig3_robustness_scaling_layers_poolings.png)

### 3.5 Double Dissociation and Case-2 Failure Across Three Additional Pairs (Stage 7B)

Evaluating three additional pure-30%-cluster feature pairs independently (Tables 7—8; Figure 4) overturned any simple generalization from `TM × SP`. First, applying the corrected preregistered Case-2 criterion (`verdict_bugfix_note` in `run_record_7b.json`), **two pairs passed exploratorily (`ActSite × SP`, `Disulfid × TM`), and `ZnBind × TM` failed**:

- **`ActSite × SP` (OR = 1.106, `n_AB = 1,021`, prev. `0.671`; `Case2_both_decodable_exploratory`):** Probe A (`L16`) AUROC `0.9218` [`0.9054`, `0.9360`] (`Δ_single = -0.0011`, `MAIN − B3 = +0.1398`); Probe B (`L8`) `0.9763` (`Δ_single = -0.0058`).
- **`Disulfid × TM` (OR = 2.657, `n_AB = 1,113`, prev. `0.690`; `Case2_both_decodable_exploratory`):** Probe A (`L33`; CV `0.9573` vs L25 `0.9570`, gap `0.0003`!) AUROC `0.9389` [`0.9257`, `0.9514`] (`Δ_single = -0.0199`, `MAIN − B3 = +0.1191`); Probe B (`L8`) `0.9770` (`Δ_single = +0.0076`).
- **`ZnBind × TM` (OR = 0.351, `n_AB = 151`, prev. `0.232`; `Case2_failed_delta_drop_exploratory`):** Probe A (`L25`) AUROC `0.8837` [`0.8508`, `0.9146`] (`TPR@1% = 0.0397`, AUPRC `0.6591` vs prev. `0.232`), **dropping `-0.0710` [`-0.1086`, `-0.0355`]** relative to `val_holdout` (`0.9554`)—failing **both** branches of the Case-2 delta requirement (CI does not span 0; lower bound `< −0.10`). Probe B (`L8`) showed no drop (`0.9681`, `Δ_single = -0.0006`).

Second, **applying `B8_hydro_window` across all four pairs revealed a sharp biophysical double dissociation** (Figure 4A; Table 7). On every hydrophobic annotation (`TM` and `SP` across all pairs), `B8_hydro_window` matched or exceeded ESM-2 (`TM_x_SP`: `−0.0038` / `+0.0104`; `Disulfid_x_TM` TM: `+0.0025`; `ZnBind_x_TM` TM: `+0.0112`; `ActSite_x_SP` SP: `+0.0414`). In stark contrast, on **every non-local catalytic or structural annotation**, ESM-2 650M outperformed `B8_hydro_window` by wide margins (non-paired point differences): **`ActSite` L16 `+0.2825`** (`0.9218` vs `0.6393`), **`Disulfid` L33 `+0.1345`** (`0.9389` vs `0.8044`), and **`ZnBind` L25 `+0.5530`** (`0.8837` vs `0.3307`). Note that experimental `ECO:0000269` fractions were higher for `Disulfid` (`13.8%`) and `ActSite` SP (`12.8%`) than for `TM` (`0.8%–2.7%`). Third, CV layer scans suggested an exploratory depth ordering (L8 for TM/SP, L16 for ActSite, L25 for ZnBind, L33 for Disulfid; Figure 4B), but several adjacent-layer gaps are tiny (`Disulfid` L33—L25 = `0.0003`; `TM` L8—L16 = `0.0015`; `SP` L8—L33 = `0.0026`) without CIs or repeated CV, so this pattern is strictly suggestive. Finally, same-layer probe cosine similarities were low (`|cos| <= 0.1722`), but `cos_shared_selected` remained empty because probes A and B selected different layers.

**Table 7.** Exploratory evaluation of three additional independent pure-30%-cluster feature pairs (Stage 7B; each paired with 500 matched Neither_final_neg controls). Layer selection used 5-fold StratifiedGroupKFold on each pair's own trainval split (no CIs/SEs). Note: Disulfid A L33 vs L25 CV gap = 0.0003; cos_shared_selected is empty because A and B were selected at different layers (same-layer |cos| <= 0.1722). B8 column shows post-hoc hydropathy-window AUROC and non-paired point difference (MAIN−B8). AUPRC values are not comparable across pairs due to differing prevalence (0.232 to 0.690). *ZnBind_x_TM Probe A failed the preregistered Case-2 delta condition (Δ = −0.0710 [−0.1086, −0.0355]).

| Pair (OR; n_AB; prev.) | Probe | L | val AUROC | test_AB AUROC [95% CI] | AUPRC | TPR@1% | Δ_single [95% CI] | B8 (MAIN−B8) | ECO269 | Verdict |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ActSite_x_SP (1.106; 1021; 0.671) | A | L16 | 0.9228 | 0.9218 [0.9054, 0.9360] | 0.9500 | 0.2507 | -0.0011 [-0.0276, +0.0272] | 0.6393 (+0.2825) | 49 (4.8%) | Pass (expl.) |
| ActSite_x_SP (1.106; 1021; 0.671) | B | L8 | 0.9824 | 0.9763 [0.9673, 0.9845] | 0.9838 | 0.5475 | -0.0058 [-0.0191, +0.0089] | 0.9349 (+0.0414) | 131 (12.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113; 0.690) | A | L33 | 0.9592 | 0.9389 [0.9257, 0.9514] | 0.9645 | 0.1968 | -0.0199 [-0.0403, +0.0024] | 0.8044 (+0.1345) | 154 (13.8%) | Pass (expl.) |
| Disulfid_x_TM (2.657; 1113; 0.690) | B | L8 | 0.9694 | 0.9770 [0.9673, 0.9854] | 0.9844 | 0.3801 | +0.0076 [-0.0084, +0.0253] | 0.9745 (+0.0025) | 17 (1.5%) | Pass (expl.) |
| ZnBind_x_TM (0.351; 151; 0.232) | A | L25 | 0.9554 | 0.8837 [0.8508, 0.9146] | 0.6591 | 0.0397 | -0.0710 [-0.1086, -0.0355] | 0.3307 (+0.5530) | 10 (6.6%) | FAIL Δ (expl.)* |
| ZnBind_x_TM (0.351; 151; 0.232) | B | L8 | 0.9686 | 0.9681 [0.9533, 0.9799] | 0.8997 | 0.4305 | -0.0006 [-0.0208, +0.0192] | 0.9569 (+0.0112) | 4 (2.6%) | FAIL Δ (expl.)* |

**Table 8.** Exploratory baseline comparisons for the three additional feature pairs (Stage 7B; B1–B4 on identical cluster splits and 2,000 cluster-bootstrap draws as Table 7; unadjusted for multiplicity). Note: ZnBind_x_TM Probe A B3_shuffled_esm2 = 0.5455 and B2_aac = 0.6019.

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

![Figure 4. Double dissociation across all four feature pairs comparing MAIN ESM-2 650M against post-hoc B8 hydropathy window and B3 shuffled ESM-2 (Panel A; ZnBind_x_TM Probe A marked as preregistered Case-2 failure), and exploratory trainval CV depth ordering without CIs (Panel B).](figures/fig4_extra_feature_pairs.png)

## 4. Discussion

Re-evaluating our preregistered study alongside biophysical, confounder, and evidence-code audits fundamentally reshapes its central finding. On the primary confirmatory pair (`TM × SP`), both features remained separately linearly decodable on unseen `A+B` pure clusters (`AUROC 0.9822 / 0.9810`, `Δ_single = −0.0012 / −0.0041`), consistent with non-inferiority down to `−0.015` (not `−0.01`). Yet **`TM × SP` alone cannot distinguish deep PLM representations from shallow biophysical predictors**: Swiss-Prot labels are overwhelmingly automated (`96.6%` TM and `88.3%` SP non-`ECO:0000269`), a 10-D Kyte–Doolittle sliding-window baseline (`B8_hydro_window`) matched or outperformed ESM-2 650M (`0.9860` vs `0.9822` on TM; `0.9707` vs `0.9810` on SP), `B7_confounders` beat Probe A, ESM-2 `8M` L2 beat `650M` L8, and Wave 2 shuffled V2 donors reproduced all of the TM insertion effect (`0.8391` vs `0.8358`) and roughly `70%` of the SP insertion effect (`0.8146` vs `0.9487`, intact order gain `+0.1341`). Moreover, across all four pairs, `B3` shuffled ESM-2 and `B2` composition alone ranged from **`0.5455` to `0.8313`** [@bashar2025composition], meaning naive comparisons against `0.50` would overstate sequence-order contributions by **`0.05` to `0.33`** AUROC (the quantity `B3 − 0.50`).

Crucially, however, extending the same `B8_hydro_window` test to Stage 7B establishes a **compelling double dissociation**: where `B8` saturates hydrophobic motifs (`TM`, `SP`), it collapses on non-local catalytic and structural annotations (`ActSite`: `0.6393`, `MAIN−B8 = +0.2825`; `Disulfid`: `0.8044`, `+0.1345`; `ZnBind`: `0.3307`, `+0.5530`), with higher experimental-evidence fractions on `Disulfid` (`13.8%`) and `ActSite` (`4.8%` / `12.8%`). At the same time, `ZnBind × TM` (`OR = 0.351`, `n_AB = 151`) serves as a genuine preregistered **Case-2 failure** (`Δ = −0.0710 [−0.1086, −0.0355]`), while `TM × SP` exhibits clear N-terminal/multi-pass interference on Probe B (`rel_pos <= 0.5`: recall `61.41%` vs `92.80%`; multi-pass TM: `79.42%` vs `90.56%`). Together, these findings reject blanket claims of compositional vector addition and argue instead for a nuanced, benchmark-aware view: **separable linear decodability holds for several protein annotations, depends heavily on task biophysics, and breaks down on rare anti-correlated combinations (`ZnBind × TM`)**—we refrain from speculating on a general mechanism from a single `n = 151` pair.

### 4.1 Limitations

Twelve explicit limitations bound the interpretation of this study:

1. **Label circularity (`ECO:0000255` predictors):** `TM` (`99.2%` non-`ECO:0000269`) and `SP` (`95.3%`) labels in `test_AB` derive predominantly from automated tools (SignalP/TMHMM/UniRule) [@teufel2022signalp6; @hallgren2022deeptmhmm]. *Done:* Reported `ECO` audits, stratified experimental subsets, and `B8_hydro_window`. *Remaining:* Direct DeepTMHMM/SignalP 6.0 baseline scores and fully experimental structural cohorts.
2. **Separable decodability vs additive vector arithmetic:** Passing two independent probes on `A+B` establishes separable linear decodability, not `v_AB ≈ v_Neither + v_A + v_B` vector arithmetic or mechanistic usage [@elazar2021amnesic; @park2024linear]. *Done:* Removed additive claims; reported `cos(w_A, w_B)` and empirical degenerate `A vs B` test. *Remaining:* Activation patching and compositional vector-arithmetic tests.
3. **Preregistration governance & AI audit:** The preregistration resided in a local Git commit (not OSF/AsPredicted), the `B/V1_excision` stop rule was manually overridden, `final_eval.py:346` checked only `ci_high >= 0`, and the leakage audit was executed by a read-only AI agent rather than an external human reviewer (with 6 open audit caveats). *Done:* Full disclosure in Sections 2.1 and 2.6. *Remaining:* External third-party preregistration and human code audit in future replications.
4. **Confounder mismatch in `test_AB`:** `AB` was excluded from covariate matching (`length SMD = +0.6222`, `Bacteria = −0.5840`), shifting Probe B by `−0.0107` AUROC after `1:1` re-matching (`n = 447`). *Done:* Reported full SMDs and re-matched subset (Table 5). *Remaining:* Matching `AB` directly in future experimental designs.
5. **Failed homology-gap rule & pretraining overlap:** Random-vs-30% gaps (`0.0122`/`0.0113`) fell below `< 0.02`, `100/100` sampled `AB` proteins occur in UniRef50 [@suzek2015uniref; @krishnan2026ood], and UniProt `date_created >= 2023` does not guarantee UniRef50 exclusion. *Done:* Doubly-filtered `-s 7.5` `qcov >= 0.5` NN audit (`n = 1,401 / 359`). *Remaining:* Probing PLMs pretrained with strictly held-out protein families.
6. **Test-set reuse & unadjusted multiplicity:** Beyond the single `final_eval.py` run (Table 3), `test_AB` was evaluated repeatedly in exploratory Stage 7/Wave 1 diagnostics (~70+ evaluations, ~150+ unadjusted 95% CIs). *Done:* Clearly separated confirmatory vs exploratory/post-hoc tables. *Remaining:* Family-wise/FDR control and fresh blind replication cohorts.
7. **Sequence-intervention artifacts & sample loss:** Artificial edits are OOD; `A/V1` dropped 87/500 dense multi-pass proteins (`n = 413`); Wave 2 showed shuffled V2 donors still boosted AUROC strongly via hydrophobic composition. *Done:* Full Wave 2 controls (position-matched sham, Met1-only, GS filler, shuffled donors). *Remaining:* Natural-variant mutagenesis benchmarks.
8. **Low-FPR sensitivity, threshold shift & `alpha` grid ceiling:** `TPR@1%FPR` dropped sharply for Probe A (`0.7060→0.3667`), frozen thresholds tuned at 50/50 OOF were applied at 76.8% prevalence, and the main grid peaked at its boundary (`alpha = 100` vs extended peak `1000`). *Done:* Reported paired `ΔTPR@1%`, MCC, prevalence baselines, and extended grid check. *Remaining:* Pre-specifying wider grids and prevalence-calibrated operating points.
9. **Suboptimal pooling & untuned MLP:** Mean pooling trailed `cls` and `n_term_70`, `oracle_span` was omitted (Deviation 4), and `MLP-128` used a single untuned configuration (performing worse than linear on Probe B). *Done:* Disclosed explicitly in Table 6 and Deviation 4. *Remaining:* Attention/optimal-transport pooling (SWE, Pool PaRTI) and tuned nonlinear controls.
10. **Single PLM family & uneven scale/layer scans:** Only ESM-2 (`biohub/*` mirrors) was tested, with uneven layer-scan density across sizes (`8M` 5/6 vs `650M` 5/33) and no cross-machine parity logs for `8M/35M/150M`. *Done:* Documented exact commits, software versions, and `3.815e-05` A10-vs-T4 L8 diff. *Remaining:* Cross-family replication (ProtT5, ESM-C).
11. **Open-world negatives & mixed-cluster exclusion:** Absence of annotation is imperfect, and dropping 1,240 mixed clusters removed `5,913/7,571` `AB` proteins (conservative purity, potential bias toward canonical families). *Done:* Documented exact filter counts. *Remaining:* Structure-verified negative sets and soft-overlap sensitivity analyses.
12. **Finite pairs, cluster sample size & reproducibility packaging:** Four pairs cannot span protein biology; `ZnBind × TM` has only `n_AB = 151` clusters; `cross_machine_parity` for CPU-vs-T4/MPS `8M` lacks archived JSON files in `results/`; and the repo lacks a public URL/DOI and OSF registration ID at draft time. *Done:* Full disclosure and SHA-256 checksums where archived (`results/stage7_robustness/SHA256SUMS.txt`).

## 5. Data and Code Availability

Code, scripts, and structured outputs are maintained in the project repository (`[TODO: Insert public GitHub/Zenodo URL and DOI prior to submission]`; OSF/AsPredicted registration: `[TODO: None at draft time — local Git commit a01d15a only]`). Key files: confirmatory outputs (`results/final/run_20261223_104715/`, tag `final-eval-2026-12-23`, `splits_sha256`: `6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277`, with local absolute paths sanitized prior to public release), Stage 7 outputs (`results/stage7_robustness/`, checksums in `results/stage7_robustness/SHA256SUMS.txt`), Wave 1/2 revision outputs (`results/stage8_revision/`, scripts `stage8_wave1_diagnostics.py` and `stage8_wave2_controls.py`), archived `B3` script (`scripts/prep_b3.py`), and manuscript generation scripts (`paper/make_figures.py`, `paper/build_paper.py`, `paper/verify_paper.py`, `paper/refs.bib`). Reference residue-masked pooling code adapted ideas from `taodor24/esm2-composition-probe` [@taodor2024composition], cited solely as software provenance (not as peer-reviewed scientific evidence).

Repository governance documents originally carry Chinese filenames; English mappings used in this manuscript are: `preregistration.md` = `预注册.md`, `deviations.md` = `偏离记录.md`, `leakage_audit.md` = `泄漏审查.md`, `model_info_sheet.md` = `泄漏自查表.md`, and `progress.md` = `进度.md`.

- **Funding:** [TODO: Insert funding sources and grant numbers.]
- **Conflicts of Interest:** [TODO: Declare competing interests or state none.]
- **Author Contributions:** [TODO: Insert CRediT author contribution statement.]
- **Ethics / Data Use:** Uses exclusively public, reviewed UniProtKB/Swiss-Prot sequences (CC BY 4.0); no human subjects or animal experiments.
- **Supplementary Material:** [TODO: Package Stage 5/5.5/7/8 manifests, full leakage audit, and deviation log into a supplementary archive upon submission.]

## 6. AI-Assisted Workflow Disclosure

[TODO: Insert AI-assisted workflow disclosure in accordance with Freie Universität Berlin and target journal policies prior to submission.]

## References
