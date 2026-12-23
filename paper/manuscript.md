---
title: "Linear Decodability of Unseen Protein Feature Combinations in Frozen ESM-2 Representations: A Preregistered Four-Quadrant Probing Study"
author: "[Author Name(s) — To Be Filled Before Submission]"
date: "2026-12-23"
bibliography: refs.bib
---

## Abstract

Protein language models (PLMs) such as ESM-2 achieve strong downstream transfer across structural and functional tasks, yet it remains unclear whether individual sequence-level annotations are linearly decodable in a combinable fashion or merely tracked as memorized holistic sequence types. Here we present a preregistered, leakage-controlled four-quadrant linear probing study restricted to ESM-2 and four curated UniProtKB/Swiss-Prot feature pairs (release 2026_04; 452,500 deduplicated sequences clustered at 30% sequence identity with MMseqs2). Critically, training linear probes on single-feature groups alone (`A-only` versus `B-only`) produces a degenerate single axis on which dual-feature (`A+B`) proteins necessarily fall near 0.5; we therefore introduce a length- and domain-matched `Neither` negative group (`max |SMD| = 0.0069`) and evaluate separate probes for features A and B on strictly held-out `A+B` pure clusters.

For the confirmatory primary pair—transmembrane helices (`ft_transmem`, Probe A) and signal peptides (`ft_signal`, Probe B)—layer selection on the development split froze layer 8 for both probes, with non-degenerate weight geometry (`cos(w_A, w_B) = 0.3617`). In a single preregistered evaluation on unseen `TM × SP` clusters (`n_AB = 1,658`, `n_Neither = 500`), both features remained linearly decodable: Probe A achieved AUROC 0.9822 [95% cluster-bootstrap CI: 0.9727, 0.9906] (AUPRC 0.9888, recall 96.50%, delta versus single-feature validation -0.0012 [-0.0123, +0.0099]), and Probe B achieved AUROC 0.9810 [0.9736, 0.9873] (AUPRC 0.9930, recall 88.24%, delta versus single-feature validation -0.0041 [-0.0138, +0.0055]). Both probes exceeded composition-preserving shuffled ESM-2 controls (`MAIN − B3`: A = +0.1618 [+0.1418, +0.1824]; B = +0.2383 [+0.2147, +0.2629]), amino-acid composition, 3-mer frequencies, length, and randomly initialized ESM-2. Performance remained stable across zero-hit nearest-neighbor proteins (`n = 759`: A = 0.9842, B = 0.9795), proteins created in 2023 or later (`n = 68`: A = 0.9844, B = 0.9798), 40% clustering, alternative poolings, a 128-unit MLP upper bound, and ESM-2 scales from 8M to 650M. In exploratory evaluations of three additional pure-cluster pairs, all six probes remained linearly decodable above B1—B4 baselines while revealing a depth hierarchy (layer 8 for TM/SP, layer 16 for active sites, layer 25 for Zn(2+) binding, and layer 33 for disulfide bonds) and an informative boundary condition: for the rare anti-correlated `ZnBind × TM` pair (OR = 0.351, `n_AB = 151`), the Zn(2+) probe dropped by -0.0710 relative to single-feature validation (AUROC 0.8837). Together, these findings are consistent with linearly additive encoding of the studied feature pairs in frozen ESM-2 representations, subject to pretraining overlap, feature-co-occurrence scarcity, and the correlational nature of linear probes.

## 1. Introduction

Protein language models (PLMs) trained with masked language modeling on evolutionary-scale sequence corpora capture structural, evolutionary, and functional signals directly from amino-acid sequences [@lin2023esm2; @uniprot2025]. Yet high accuracy on standard sequence benchmarks leaves open a central question from representation learning: when a PLM represents a protein carrying multiple distinct annotations simultaneously, are those attributes linearly decodable in a combinable (systematic) manner, or only recognized as memorized holistic sequence patterns [@hupkes2020compositionality; @dziri2023faith; @sinha2024compositional]?

Drawing on the compositional generalization taxonomy of Hupkes et al. [@hupkes2020compositionality] and the compound-divergence principle of Keysers et al. [@keysers2020cfq], we test *systematicity*: whether linear probes trained solely on single-feature proteins (`A-only` and `B-only`) retain linear decodability on held-out proteins combining both features (`A+B`). Three methodological hazards frequently invalidate naive PLM probing studies. First, **binary design degeneracy**: training a linear classifier on `A-only` versus `B-only` equates "not A" with "B," collapsing Probe A and Probe B onto opposing ends of a single axis on which `A+B` proteins naturally score near 0.5 regardless of internal representation geometry. Second, **composition, length, and homology leakage**: amino-acid composition alone can drive apparent family separation in PLM layers [@bashar2025composition; @taodor2024composition], sequence-similarity partitioning at 30% identity can still leave substantial near-neighbor leakage [@bushuiev2024leakage; @teufel2023graphpart], and unmeasured pretraining corpus overlap can inflate apparent out-of-distribution generalization [@krishnan2026ood]. Third, **last-layer and pooling defaults**: intermediate PLM layers frequently outperform final layers on whole-protein tasks [@joeres2026layers; @li2024featurereuse], and pretrained ESM-2 models explicitly caution against using the BOS/`<cls>` token [@tartici2025poolparti; @naderializadeh2025swe].

To address these hazards, we designed a preregistered [@vandenakker2021prereg] four-quadrant probing protocol incorporating: (i) a length- and taxonomic-domain-matched `Neither` negative group (`A-only`, `B-only`, `Neither`, and strictly isolated `A+B`); (ii) a non-degeneracy diagnostic on probe weight cosine similarity (`|cos(w_A, w_B)| <= 0.80`); (iii) MMseqs2 30% pure-cluster partitioning [@steinegger2017mmseqs2] with cluster-level bootstrap inference and leakage controls [@kapoor2023leakage; @dallago2021flip]; (iv) composition-preserving shuffled ESM-2 controls (`B3`), random-init ESM-2 (`B5`), and full-pipeline cluster-permutation control tasks [@hewitt2019control; @belinkov2022probing]; (v) a pre-evaluation sequence intervention gate (excision, insertion, shuffling, and unseen-cluster holdout) with sham controls; and (vi) exploratory extensions across ESM-2 scales, layers, pooling schemes, a nonlinear MLP upper bound, and three additional independent feature pairs (`ActSite × SP`, `Disulfid × TM`, and `ZnBind × TM`).

## 2. Materials and Methods

### 2.1 Preregistration, Physical Isolation, and Data Governance

Following the secondary data analysis preregistration template [@vandenakker2021prereg], we committed all hypotheses, numeric decision thresholds (Case 1, Case 2, Case 3, and inconclusive criteria), layer-scan candidates, baseline definitions, and diagnostic procedures to version control (`预注册.md`, commit `a01d15a`) while `cache/` was empty. Following Kapoor and Narayanan [@kapoor2023leakage], we completed a 21-item Model Info Sheet (`泄漏自查表.md`) and an independent code-level leakage audit (`泄漏审查.md`) by an uninvolved reviewer before executing the single confirmatory evaluation script (`final_eval.py`, tagged `final-eval-2026-12-23`, writing append-only outputs to `results/final/run_20261223_104715/`). Embeddings for the held-out `test_AB` set (`A+B` plus `Neither_final_neg`) were stored in a physically isolated directory (`cache/test_AB/`) inaccessible to all development, layer-selection, baseline, and sequence-surgery scripts.

### 2.2 Dataset Construction, Clustering, and Confounder Matching

We downloaded reviewed, non-fragment UniProtKB/Swiss-Prot entries [@uniprot2025] with sequence length 50—1,022 amino acids (release `2026_04`; `X-Total-Results = 538,507`, matching the streamed TSV row count verbatim). The 1,022-residue upper bound matches the default `fair-esm` extraction window (1,022 residues + `<cls>` + `<eos>` = 1,024 tokens). After removing 1,538 sequences containing non-standard amino acids (`X`: 1,178; `U`: 247; `B`: 84; `Z`: 72; `O`: 26) and deduplicating exact sequences by MD5 hash (`-84,469`), 452,500 unique proteins remained. We clustered all 452,500 sequences with MMseqs2 (`easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0`) [@steinegger2017mmseqs2], yielding 65,333 sequence clusters.

For the primary feature pair (`TM × SP`), we used all Swiss-Prot annotations (`ft_transmem` and `ft_signal`) because requiring experimental evidence codes (`_exp`) yields only 25 dual-positive proteins. Absence of a feature reflects an open-world annotation approximation. Across the 65,333 clusters, 1,240 mixed clusters spanned multiple quadrants and were excluded (`-24,442` proteins), leaving 64,093 pure clusters (`A_only`: 10,579; `B_only`: 7,026; `AB`: 1,658; `Neither`: 44,830; co-occurrence OR = 1.4993). Exactly one representative protein per pure cluster was retained (`N_protein == N_cluster`). We sampled 2,500 `A_only`, 2,500 `B_only`, all 1,658 `AB` clusters, and 3,000 `Neither` clusters stratified across length deciles × four taxonomic domains (Eukaryota, Bacteria, Archaea, Viruses), reducing `max |SMD|` from 0.7035 to 0.0069 (well below 0.10). Splits allocated 2,000 `A_only` / 2,000 `B_only` / 2,000 `Neither` to `trainval`, 500 each to `val_holdout`, and 500 `Neither` (`Neither_final_neg`) plus 1,658 `AB` to the isolated `test_AB` set (`splits_sha256`: `6eb0e0cec788...`).

### 2.3 Pinned ESM-2 Feature Extraction and Cross-Machine Parity

All embeddings were extracted in fp32 using `model.eval()` and `torch.no_grad()` from pinned Hugging Face commits verified at runtime via `HfApi().model_info(repo).sha`. Primary model: `biohub/esm2_t33_650M_UR50D` (`08e4846e537177426273712802403f7ba8261b6c`; layers `{0, 8, 16, 25, 33}`). Sequences were upper-cased and tokenized with explicit `truncation=True, max_length=1024`, asserting `len(ids) == len(seq) + 2` and `hidden_states[-1] == last_hidden_state`. Primary mean pooling excluded `<cls>`, `<eos>`, and `<pad>` tokens, asserting the pooled token count equaled true sequence length. Cross-platform numeric parity was confirmed on identical sequences across local Apple Silicon CPU versus Colab Tesla T4 (`8M`, `max_abs_diff = 9.537e-07`, `allclose(1e-5) = True`), local CPU versus Apple M2 MPS (`8M`, `max_abs_diff = 4.843e-07`), and ModelScope NVIDIA A10 versus Colab T4 (`650M`, 10 sequences spanning 100—600 residues: L8 `max_abs_diff = 3.815e-05`, `min_cos_sim = 0.99999982`; L33 `max_abs_diff = 3.815e-06`, `min_cos_sim = 1.000000`). Verified L8 truncation (`encoder.layer[:8]` with `emb_layer_norm_after = None`) matched full 33-layer L8 hidden states exactly (`max_abs_diff = 0.000e+00`).

### 2.4 Linear Probes, Baselines, Control Tasks, and Statistical Inference

All linear probes and baselines shared a single unified function (`run_probe()` in `experiment.py`) wrapping `StandardScaler` and L2-regularized `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` (`scikit-learn==1.10.0`) inside a `Pipeline` fit strictly within training folds. Regularization `alpha` was selected over `[0.01, 0.1, 1.0, 10.0, 100.0]` via 5-fold `StratifiedGroupKFold` grouped by cluster ID; classification thresholds maximized out-of-fold MCC on `trainval` [@thumuluri2022deeploc2]. We evaluated: `B0` (random uniform score), `B1` (length and log-length), `B2` (20-D amino-acid composition + log-length), `B3` (deterministic composition-preserving sequence shuffle re-embedded through ESM-2 [@bashar2025composition]), `B4` (sparse 3-mer frequencies), `B5` (randomly initialized ESM-2 650M asserted unequal to pretrained weights), `B7_confounders` (length + composition + domain + Swiss-Prot subcellular location keywords), and `B7_no_loc_confounders` (omitting location text keywords).

Control tasks (`B6`) performed 200 full-pipeline cluster-level label permutations (re-running inner CV hyperparameter tuning and threshold selection on each draw) and computed selectivity as real AUROC minus random-label control AUROC [@hewitt2019control]. Uncertainty intervals used `B = 2,000` percentile cluster-bootstrap draws (seed 42); comparisons between `MAIN` and baselines or between `test_AB` and `val_holdout` used paired differences on identical bootstrap draws. Seed stability was evaluated across five seeds (`0—4`) and reported separately from bootstrap CIs.

### 2.5 Sequence Intervention Gate (Stage 5.5)

Prior to accessing `test_AB`, we evaluated four interventions per probe on single-feature `val_holdout` proteins (`n = 500` positive, `500` negative), re-embedding all edited sequences through ESM-2 650M into `cache/surgery/`: `V1_excision` (replacing exact UniProt `TRANSMEM` or `SIGNAL` spans with equal-length hydrophilic filler `DEKRQNST`), `V2_insertion` (inserting real donor TM or SP segments from `trainval` into `Neither` proteins), `V3_shuffle` (composition-preserving shuffling), and `V4_unseen_clusters` (unseen `val_holdout` clusters). Both `V1` and `V2` paired each real edit with a matched sham edit in a distant non-feature region of the same protein. Because edited sequences are artificial out-of-distribution inputs, these interventions test feature-region dependence rather than internal causal mechanisms.

### 2.6 Deviations from Preregistration

One confirmatory-gate deviation occurred and was logged in `偏离记录.md` and appended to `预注册.md` before `test_AB` was ever accessed:

1. **Stage 5.5 `B / V1_excision` threshold deviation (2026-12-23):** Under Probe B (`ft_signal`), excising exact `SIGNAL` coordinates (`n = 496` pairs, median 17—30 N-terminal residues) lowered AUROC from 0.9859 to 0.8099 (`Δ_real = +0.1760` [+0.1529, +0.2015]), whereas sham editing moved AUROC by only `+0.0036` (49-fold specificity). The CI lower bound (0.1529) fell below the preregistered 0.20 gate. Inspection confirmed exact coordinate parsing; residual signal (`0.8099`) reflects evolutionary cues retained in the mature secreted protein body after N-terminal signal-peptide removal. With `B / V2_insertion` passing strongly (`Δ_real = +0.4487`), the investigator authorized proceeding to Stage 6 while flagging this deviation as a caveat on Probe B interpretation.
2. **Compute backend note (Stage 7, exploratory only):** Following Google Colab free-tier T4 unavailability (`HTTP 503`), Stage 7 embeddings were computed on an NVIDIA A10 GPU (ModelScope DSW, PyTorch 2.13.0+cu130) after verifying exact repository SHAs and 10-sequence numerical parity against Colab T4 (Section 2.3). Stage 7 evaluation used the identical pinned `scikit-learn==1.10.0` version.

### 2.7 Exploratory Robustness and Multi-Pair Extensions (Stage 7)

All Stage 7 analyses are labeled *exploratory/robustness* and stored separately in `results/stage7_robustness/`. On `TM × SP`, we evaluated: (i) ESM-2 scales `8M` (`layers 0,2,3,5,6`), `35M` (`0,3,6,9,12`), `150M` (`0,8,15,23,30`), and `650M`; (ii) full `650M` layer profiles (`0,8,16,25,33`); (iii) pooling sensitivity at L8 (`mean`, `n_term_70`, `max`, and `cls`, noting official ESM documentation advises against `bos`/`<cls>` for pretrained models); (iv) a 128-unit ReLU MLP upper bound (`StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, early_stopping=True)`); (v) nearest-neighbor identity stratification via MMseqs2 `easy-search`; (vi) UniProt `date_created` stratification (`< 2022`, `>= 2022`, `>= 2023`) and a 100-protein UniRef50 membership audit; and (vii) 40% pure-cluster partitioning versus a random homolog-permitting split.

We additionally evaluated three independent pure-30%-cluster feature pairs separately (never pooled): `ActSite × SP` (`ft_act_site` vs `ft_signal`, OR = 1.106, `n_AB = 1,021`, `max |SMD| = 0.0093`), `Disulfid × TM` (`ft_disulfid` vs `ft_transmem`, OR = 2.657, `n_AB = 1,113`, `max |SMD| = 0.0085`), and `ZnBind × TM` (`ft_binding:"Zn(2+)"` vs `ft_transmem`, OR = 0.351, `n_AB = 151`, `max |SMD| = 0.0012`). Each pair used `1,000` trainval / `250` val_holdout positives per feature, `1,000` trainval / `250` val_holdout / `500` final_neg matched `Neither` controls, all pure `AB` clusters, independent 5-fold CV layer selection over `{0, 8, 16, 25, 33}` on its own `trainval` split, and baselines `B1—B4`.

## 3. Results

### 3.1 Layer Selection, Non-Degeneracy, Control Tasks, and Intervention Gate

On the `TM × SP` `trainval` split (`4,000` proteins per probe), 5-fold cluster-grouped CV selected **layer 8** for both Probe A (CV AUROC = 0.9795, `alpha = 100.0`) and Probe B (CV AUROC = 0.9863, `alpha = 100.0`), outperforming layer 0 (`A = 0.8541`, `B = 0.7681`) and layer 33 (`A = 0.9773`, `B = 0.9837`). Weight cosine similarity remained well below the 0.80 degeneracy threshold at both layer 8 (`cos(w_A, w_B) = 0.3617`) and layer 33 (`0.3808`). Full-pipeline cluster-permutation control tasks (200 draws) centered tightly on chance: Probe A mean = 0.5003 [0.4334, 0.5529], Probe B mean = 0.5010 [0.4495, 0.5522]. Selectivity reached `0.4567` (Probe A) and `0.4982` (Probe B).

In the Stage 5.5 intervention gate (Table 1; Figure 1B), 7 of 8 checks passed preregistered thresholds: `V4_unseen_clusters` (`A = 0.9834`, `B = 0.9852`), `V3_shuffle` (`A Δ = +0.1678`, `B Δ = +0.2285`), `V1_excision` for Probe A (`Δ_real = +0.2621`, `Δ_sham = -0.0056`), and `V2_insertion` for both probes (`A Δ_real = +0.3358`, `B Δ_real = +0.4487`, both shams `<= 0.0364`). As documented in Section 2.6, `B / V1_excision` showed high specificity (`+0.1760` real vs `+0.0036` sham) but a CI lower bound of `0.1529` (`< 0.20`).

**Table 1.** Stage 5.5 sequence intervention gate on the validation holdout (single-feature clusters only; no test_AB access). *B/V1_excision did not reach the preregistered 0.20 CI-low threshold and was logged in Deviations prior to Stage 6.

| Probe | Test | Orig AUROC | Real AUROC | Sham AUROC | Δ_real [95% CI] | Δ_sham [95% CI] | n_pairs | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | V4_unseen_clusters | 0.9834 | 0.9834 | — | +0.9834 [+0.9764, +0.9896] | — | 500 | Yes |
| A | V3_shuffle | 0.9834 | 0.8155 | — | +0.1678 [+0.1431, +0.1937] | — | 500 | Yes |
| A | V1_excision | 0.9810 | 0.7190 | 0.9866 | +0.2621 [+0.2314, +0.2925] | -0.0056 [-0.0081, -0.0035] | 413 | Yes |
| A | V2_insertion | 0.5000 | 0.8358 | 0.5364 | +0.3358 [+0.3165, +0.3555] | +0.0364 [+0.0271, +0.0478] | 497 | Yes |
| B | V4_unseen_clusters | 0.9852 | 0.9852 | — | +0.9852 [+0.9777, +0.9915] | — | 500 | Yes |
| B | V3_shuffle | 0.9852 | 0.7559 | — | +0.2285 [+0.1993, +0.2597] | — | 500 | Yes |
| B | V1_excision | 0.9859 | 0.8099 | 0.9823 | +0.1760 [+0.1529, +0.2015] | +0.0036 [+0.0013, +0.0066] | 496 | No* |
| B | V2_insertion | 0.5000 | 0.9487 | 0.5211 | +0.4487 [+0.4365, +0.4612] | +0.0211 [+0.0084, +0.0354] | 497 | Yes |

### 3.2 Confirmatory Evaluation on Unseen TM × SP Combinations (Stage 6)

Executing `final_eval.py` once on the isolated `test_AB` set (`n_AB = 1,658`, `n_Neither = 500`) yielded **Preregistered Case Two** (both probes linearly decodable on unseen combinations; Table 2; Figure 1A). Probe A (`ft_transmem`, L8) achieved AUROC `0.9822` [`0.9727`, `0.9906`], AUPRC `0.9888`, TPR@1%FPR `0.3667`, and recall `96.50%` at its frozen threshold (`0.40`, `Neither` FPR `3.60%`), differing from single-feature validation (`0.9834`) by `-0.0012` [`-0.0123`, `+0.0099`]. Probe B (`ft_signal`, L8) achieved AUROC `0.9810` [`0.9736`, `0.9873`], AUPRC `0.9930`, TPR@1%FPR `0.5694`, and recall `88.24%` at threshold `0.51` (`Neither` FPR `2.80%`), differing from single-feature validation (`0.9852`) by `-0.0041` [`-0.0138`, `+0.0055`].

Both probes exceeded every sequence-derived and random-initialization baseline by wide margins: `MAIN − B3` (composition-preserving shuffled ESM-2) was `+0.1618` [`+0.1418`, `+0.1824`] for A and `+0.2383` [`+0.2147`, `+0.2629`] for B; `MAIN − B2` (amino-acid composition) was `+0.1892` (A) and `+0.2006` (B); `MAIN − B4` (3-mer) was `+0.1956` (A) and `+0.1895` (B); `MAIN − B5` (random-init ESM-2) was `+0.1598` (A) and `+0.1767` (B); and `MAIN − B1` (length) was `+0.3516` (A) and `+0.6589` (B). When Swiss-Prot subcellular location keywords were included in `B7_confounders`, Probe A's B7 scored `0.9916` (reflecting direct label-proxy text such as *Membrane*/*Secreted*); removing those location keywords (`B7_no_loc_confounders`) dropped B7 to `0.8081` (A, `MAIN − B7_no_loc = +0.1745`) and `0.7772` (B, `MAIN − B7_no_loc = +0.2043`).

Across five random seeds (`0—4`, Table 7), `MAIN` showed low variance (Probe A: `0.9824 ± 0.0007`; Probe B: `0.9832 ± 0.0011`). Stratifying `test_AB` by transmembrane segment count (`single-pass`, `n = 1,313` vs `multi-pass >= 2`, `n = 345`) showed Probe A remained high in both strata (`0.9806` vs `0.9879`), whereas Probe B recall was lower in multi-pass membrane proteins (`79.42%`, AUROC `0.9718`) than in single-pass proteins (`90.56%`, AUROC `0.9834`). Physicochemical comparison of TM segments (`Kyte—Doolittle` hydropathy [@kyte1982hydropathy]) revealed shifted relative position (`mean 0.6898` in `AB` vs `0.4758` in `A_only`, Cohen's `d = 0.8528`), modest length difference (`20.34` vs `21.03`, `d = -0.2811`), and small hydropathy shift (`1.8834` vs `1.7718`, `d = 0.1645`).

**Table 2.** Confirmatory Stage 6 evaluation on unseen TM × SP combinations (n_AB = 1,658 pure clusters; n_Neither = 500 pure clusters; frozen layer 8; 2,000 cluster-bootstrap draws). B7_confounders includes Swiss-Prot subcellular location text; B7_no_loc_confounders omits location text.

| Probe | Model | AUROC [95% CI] | AUPRC | TPR@1%FPR | MAIN − Base [95% CI] | AB Recall | Neither FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9822 [0.9727, 0.9906] | 0.9888 | 0.3667 | — | 96.50% | 3.60% |
| A | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | +0.4459 [+0.4150, +0.4767] | — | — |
| A | B1_length | 0.6304 [0.6006, 0.6602] | 0.8293 | 0.0338 | +0.3516 [+0.3194, +0.3846] | 83.05% | 59.80% |
| A | B2_composition | 0.7932 [0.7712, 0.8136] | 0.9223 | 0.1906 | +0.1892 [+0.1679, +0.2107] | 36.19% | 4.20% |
| A | B3_shuffle_esm2 | 0.8204 [0.7992, 0.8403] | 0.9327 | 0.2014 | +0.1618 [+0.1418, +0.1824] | 47.35% | 7.60% |
| A | B4_3mer | 0.7871 [0.7635, 0.8101] | 0.9107 | 0.0380 | +0.1956 [+0.1724, +0.2172] | 56.57% | 16.40% |
| A | B5_random_init_esm2 | 0.8223 [0.8029, 0.8411] | 0.9337 | 0.2322 | +0.1598 [+0.1405, +0.1792] | 53.98% | 8.80% |
| A | B7_confounders | 0.9916 [0.9864, 0.9956] | 0.9967 | 0.7334 | -0.0094 [-0.0194, +0.0004] | 96.74% | 4.40% |
| A | B7_no_loc_confounders | 0.8081 [0.7867, 0.8282] | 0.9280 | 0.1604 | +0.1745 [+0.1543, +0.1945] | 52.35% | 10.00% |
| B | MAIN_esm2_650M | 0.9810 [0.9736, 0.9873] | 0.9930 | 0.5694 | — | 88.24% | 2.80% |
| B | B0_random | 0.5364 [0.5062, 0.5663] | 0.7811 | 0.0115 | +0.4447 [+0.4138, +0.4757] | — | — |
| B | B1_length | 0.3221 [0.2961, 0.3506] | 0.6679 | 0.0012 | +0.6589 [+0.6306, +0.6863] | 17.07% | 40.20% |
| B | B2_composition | 0.7808 [0.7544, 0.8037] | 0.8980 | 0.0368 | +0.2006 [+0.1774, +0.2256] | 51.09% | 15.80% |
| B | B3_shuffle_esm2 | 0.7428 [0.7182, 0.7665] | 0.8963 | 0.1007 | +0.2383 [+0.2147, +0.2629] | 47.65% | 17.40% |
| B | B4_3mer | 0.7919 [0.7667, 0.8162] | 0.9000 | 0.0139 | +0.1895 [+0.1669, +0.2136] | 67.31% | 24.60% |
| B | B5_random_init_esm2 | 0.8044 [0.7818, 0.8266] | 0.9144 | 0.0283 | +0.1767 [+0.1556, +0.1977] | 64.17% | 18.00% |
| B | B7_confounders | 0.9528 [0.9397, 0.9654] | 0.9789 | 0.1779 | +0.0283 [+0.0144, +0.0418] | 94.45% | 8.80% |
| B | B7_no_loc_confounders | 0.7772 [0.7514, 0.8004] | 0.8960 | 0.0193 | +0.2043 [+0.1806, +0.2286] | 62.97% | 24.60% |

**Table 7.** Five-seed stability on the Stage 6 TM × SP test_AB set (frozen layer 8). Seed variability (SD) is reported separately from cluster-bootstrap CIs.

| Probe | Model | Mean AUROC ± SD | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | MAIN_esm2_650M | 0.9824 ± 0.0007 | 0.9812 | 0.9825 | 0.9832 | 0.9826 | 0.9824 |
| A | B3_shuffle_esm2 | 0.8192 ± 0.0063 | 0.8170 | 0.8213 | 0.8169 | 0.8119 | 0.8287 |
| B | MAIN_esm2_650M | 0.9832 ± 0.0011 | 0.9843 | 0.9814 | 0.9840 | 0.9832 | 0.9831 |
| B | B3_shuffle_esm2 | 0.7518 ± 0.0075 | 0.7604 | 0.7448 | 0.7531 | 0.7435 | 0.7573 |

![Figure 1. Confirmatory TM × SP test_AB evaluation against baselines B0–B7 (Panel A) and Stage 5.5 sequence intervention gate with real versus sham controls on val_holdout (Panel B). Asterisk denotes B/V1_excision deviation.](figures/fig1_main_baselines_surgery.png)

### 3.3 Leakage Control and Generalization Diagnostics

Because 30% sequence-identity clustering cannot guarantee zero remote homology [@bushuiev2024leakage], we report multiple independent leakage controls (Table 3; Figure 2). MMseqs2 `easy-search` of all 1,658 `AB` test proteins against `trainval` revealed `45.78%` (`n = 759`) had no detectable hit (`fident = 0.0`), median identity `0.259`, 90th percentile `0.476`, and `41.38%` exceeding `0.30` (18.94% exceeding `0.40`). Crucially, probe performance did **not** degrade in the zero-hit stratum (`n = 759`: Probe A AUROC `0.9842` [`0.9747`, `0.9922`], recall `97.10%`; Probe B `0.9795` [`0.9716`, `0.9870`], recall `88.27%`). Similarly, stratifying by UniProt entry creation date showed unchanged AUROC on entries created after ESM-2's release (`created >= 2023`, `n = 68`: Probe A `0.9844`, Probe B `0.9798`). Comparing partitioning schemes showed 30% and 40% pure-cluster splits gave closely matching estimates (`A: 0.9822 vs 0.9795`, `B: 0.9810 vs 0.9844`), whereas a random homolog-permitting split (with only `4.1%` 30%-cluster overlap between `AB` and train) yielded an inflated optimistic upper bound (`A: 0.9944`, `B: 0.9923`). However, querying a random sample of 100 `AB` test proteins against UniRef50 returned **`100/100` present**, confirming that pretraining-corpus overlap remains an irreducible limitation [@krishnan2026ood].

**Table 3.** Leakage control and generalization diagnostics on TM × SP (Exploratory Stage 7A analyses, separate from Stage 6 primary table). UniRef50 overlap check found 100/100 sampled AB proteins present in UniRef50.

| Diagnostic | Probe | Subset / Scheme | n_AB | AUROC [95% CI] | AB Recall / Overlap |
| --- | --- | --- | ---: | ---: | ---: |
| NN identity | A | no_hit_0.0 | 759 | 0.9842 [0.9747, 0.9922] | Recall 97.10% |
| NN identity | A | gt0_to_0.30 | 213 | 0.9826 [0.9725, 0.9911] | Recall 96.71% |
| NN identity | A | gt0.30_to_0.40 | 372 | 0.9811 [0.9702, 0.9903] | Recall 97.85% |
| NN identity | A | gt0.40 | 314 | 0.9783 [0.9679, 0.9873] | Recall 93.31% |
| NN identity | B | no_hit_0.0 | 759 | 0.9795 [0.9716, 0.9870] | Recall 88.27% |
| NN identity | B | gt0_to_0.30 | 213 | 0.9802 [0.9695, 0.9889] | Recall 89.67% |
| NN identity | B | gt0.30_to_0.40 | 372 | 0.9831 [0.9746, 0.9901] | Recall 88.17% |
| NN identity | B | gt0.40 | 314 | 0.9826 [0.9743, 0.9890] | Recall 87.26% |
| Creation date | A | created_lt_2022 | 1564 | 0.9819 [0.9727, 0.9902] | Recall 96.55% |
| Creation date | A | created_ge_2022 | 94 | 0.9857 [0.9768, 0.9934] | Recall 95.74% |
| Creation date | A | created_ge_2023 | 68 | 0.9844 [0.9747, 0.9926] | Recall 95.59% |
| Creation date | B | created_lt_2022 | 1564 | 0.9813 [0.9739, 0.9873] | Recall 88.55% |
| Creation date | B | created_ge_2022 | 94 | 0.9763 [0.9634, 0.9866] | Recall 82.98% |
| Creation date | B | created_ge_2023 | 68 | 0.9798 [0.9653, 0.9912] | Recall 88.24% |
| Split scheme | A | cluster_30pct_main | 1658 | 0.9822 [0.9727, 0.9906] | Overlap 0.0% |
| Split scheme | B | cluster_30pct_main | 1658 | 0.9810 [0.9736, 0.9873] | Overlap 0.0% |
| Split scheme | A | split_40pct | 1000 | 0.9795 [0.9696, 0.9882] | Overlap 0.0% |
| Split scheme | B | split_40pct | 1000 | 0.9844 [0.9762, 0.9910] | Overlap 0.0% |
| Split scheme | A | split_random_homolog | 1000 | 0.9944 [0.9891, 0.9983] | Overlap 4.1% |
| Split scheme | B | split_random_homolog | 1000 | 0.9923 [0.9876, 0.9959] | Overlap 4.1% |

![Figure 2. Leakage control diagnostics on TM × SP: nearest-neighbor identity bins (A), UniProt entry creation date stratification (B), and 30% cluster vs 40% cluster vs random split (C).](figures/fig2_leakage_controls.png)

### 3.4 Exploratory Robustness Analyses on TM × SP (Stage 7A)

Exploratory sensitivity checks on `TM × SP` are summarized separately in Table 4 and Figure 3. Across ESM-2 model scales, even the smallest `8M` model reached high linear decodability at layer 2 (Probe A `0.9891`, Probe B `0.9763`, `cos = 0.4158`), consistent with prior observations that non-structural downstream transfer can rely heavily on low-level features acquired in small/early models [@li2024featurereuse]. Across `650M` layers, performance jumped sharply from layer 0 (`A = 0.7491`, `B = 0.7832`) to layer 8 (`A = 0.9822`, `B = 0.9810`), remaining flat through layer 33 for Probe A (`0.9831`) and dipping slightly for Probe B (`L25 = 0.9571`, `L33 = 0.9681`). Across pooling strategies at layer 8, `n_term_70` (`A = 0.9805`, `B = 0.9841`), `max` (`A = 0.9721`, `B = 0.9725`), and `cls` (explicitly not recommended for pretrained ESM-2; `A = 0.9850`, `B = 0.9863`) all stayed within `±0.0101` of `mean_main`. Finally, a 128-unit nonlinear MLP upper bound did not improve over the linear probe (`A: Δ = +0.0003` [-0.0020, +0.0027]; `B: Δ = -0.0056` [-0.0082, -0.0031]).

**Table 4.** Exploratory robustness checks on TM × SP (Stage 7A, separate from Stage 6 primary results). CLS pooling is explicitly not recommended for pretrained ESM-2 models and is included solely as a sensitivity control.

| Analysis | Probe | Setting | val AUROC | test_AB AUROC [95% CI] | Note / Δ |
| --- | --- | --- | ---: | ---: | ---: |
| Model size | A | 650M (L8) | 0.9834 | 0.9822 [0.9727, 0.9906] | cos=0.3617 |
| Model size | B | 650M (L8) | 0.9852 | 0.9810 [0.9736, 0.9873] | cos=0.3617 |
| Model size | A | 8M (L2) | 0.9826 | 0.9891 [0.9823, 0.9944] | cos=0.4158 |
| Model size | B | 8M (L2) | 0.9865 | 0.9763 [0.9679, 0.9833] | cos=0.4158 |
| Model size | A | 35M (L3) | 0.9826 | 0.9863 [0.9797, 0.9919] | cos=0.4273 |
| Model size | B | 35M (L3) | 0.9891 | 0.9812 [0.9734, 0.9877] | cos=0.4273 |
| Model size | A | 150M (L8) | 0.9858 | 0.9829 [0.9744, 0.9899] | cos=0.4397 |
| Model size | B | 150M (L8) | 0.9887 | 0.9789 [0.9709, 0.9862] | cos=0.4397 |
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
| Pooling (L8) | A | cls | 0.9839 | 0.9850 [0.9779, 0.9909] | Δ=+0.0027 (not rec. (ESM)) |
| Pooling (L8) | A | n_term_70 | 0.9843 | 0.9805 [0.9725, 0.9876] | Δ=-0.0017 (alt) |
| Pooling (L8) | A | max | 0.9793 | 0.9721 [0.9643, 0.9794] | Δ=-0.0101 (alt) |
| Pooling (L8) | B | mean_main | 0.9852 | 0.9810 [0.9736, 0.9873] | Δ=+0.0000 (main) |
| Pooling (L8) | B | cls | 0.9898 | 0.9863 [0.9790, 0.9917] | Δ=+0.0052 (not rec. (ESM)) |
| Pooling (L8) | B | n_term_70 | 0.9893 | 0.9841 [0.9775, 0.9896] | Δ=+0.0031 (alt) |
| Pooling (L8) | B | max | 0.9816 | 0.9725 [0.9644, 0.9795] | Δ=-0.0085 (alt) |
| Nonlinear MLP | A | MLP-128 (L8) | 0.9816 | 0.9824 [0.9732, 0.9903] | MLP−lin=+0.0003 [-0.0020, +0.0027] |
| Nonlinear MLP | B | MLP-128 (L8) | 0.9876 | 0.9754 [0.9673, 0.9826] | MLP−lin=-0.0056 [-0.0082, -0.0031] |

![Figure 3. Exploratory robustness on TM × SP: ESM-2 scale from 8M to 650M (A), full 650M layer profile (B), and pooling strategies plus 128-unit MLP upper bound at layer 8 (C). CLS pooling is not recommended by ESM official documentation.](figures/fig3_robustness_scaling_layers_poolings.png)

### 3.5 Exploratory Evaluation Across Three Additional Feature Pairs (Stage 7B)

To test whether linear decodability of unseen feature combinations extends beyond `TM × SP`, we evaluated three additional independent pure-30%-cluster pairs separately (Tables 5—6; Figure 4). Probe weight cosine similarities were low across all three pairs (`|cos| <= 0.1722`), ruling out single-axis degeneracy. Applying the preregistered Case 2 thresholds exploratorily, all three pairs fell into `Case2_both_decodable_exploratory`, with every probe exceeding `B1—B4` baselines (paired `MAIN − B3` CI lower bounds all `>= +0.0975`):

- **`ActSite × SP` (OR = 1.106, `n_AB = 1,021`):** Active-site Probe A (selected **L16**) achieved AUROC `0.9218` [`0.9054`, `0.9360`] (`Δ_single = -0.0011`, `MAIN − B3 = +0.1398`); SP Probe B (**L8**) achieved `0.9763` [`0.9673`, `0.9845`] (`Δ_single = -0.0058`, `MAIN − B3 = +0.1450`).
- **`Disulfid × TM` (OR = 2.657, `n_AB = 1,113`):** Disulfide-bond Probe A (selected **L33**) achieved AUROC `0.9389` [`0.9257`, `0.9514`] (`Δ_single = -0.0199`, `MAIN − B3 = +0.1191`); TM Probe B (**L8**) achieved `0.9770` [`0.9673`, `0.9854`] (`Δ_single = +0.0076`, `MAIN − B3 = +0.1860`).
- **`ZnBind × TM` (OR = 0.351, rare anti-correlated pair, `n_AB = 151`):** Zn(2+)-binding Probe A (selected **L25**) achieved AUROC `0.8837` [`0.8508`, `0.9146`] (`MAIN − B3 = +0.3378`), **yet dropped by `-0.0710` [`-0.1086`, `-0.0355`] relative to single-feature validation (`0.9554`)**, with lower AUPRC (`0.6591`) and TPR@1%FPR (`0.0397`). TM Probe B (**L8**) showed no drop (`0.9681`, `Δ_single = -0.0006`).

Notably, automatic `trainval` 5-fold CV layer selection revealed a clear **representation depth hierarchy** (Figure 4B): localized hydrophobic segments (`TM` and `SP`) consistently peaked at shallow **layer 8**, catalytic motifs (`Active site`) peaked at **layer 16**, long-range metal coordination (`Zn(2+) binding`) peaked at **layer 25**, and covalent tertiary-structure crosslinks (`Disulfide bond`) peaked at the deepest **layer 33**.

**Table 5.** Exploratory evaluation of three additional independent protein feature pairs (Stage 7B; each pair evaluated separately on pure 30% clusters with 500 matched Neither_final_neg controls). Layer selection used 5-fold StratifiedGroupKFold exclusively on each pair's trainval split.

| Pair (OR; n_AB) | Probe | Layer | val AUROC | test_AB AUROC [95% CI] | AUPRC | TPR@1%FPR | Δ_single [95% CI] | AB Recall | cos(L8/L33) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ActSite_x_SP (1.106; 1021) | A | L16 | 0.9228 | 0.9218 [0.9054, 0.9360] | 0.9500 | 0.2507 | -0.0011 [-0.0276, +0.0272] | 92.07% | 0.127 / 0.126 |
| ActSite_x_SP (1.106; 1021) | B | L8 | 0.9824 | 0.9763 [0.9673, 0.9845] | 0.9838 | 0.5475 | -0.0058 [-0.0191, +0.0089] | 95.10% | 0.127 / 0.126 |
| Disulfid_x_TM (2.657; 1113) | A | L33 | 0.9592 | 0.9389 [0.9257, 0.9514] | 0.9645 | 0.1968 | -0.0199 [-0.0403, +0.0024] | 78.71% | 0.150 / 0.172 |
| Disulfid_x_TM (2.657; 1113) | B | L8 | 0.9694 | 0.9770 [0.9673, 0.9854] | 0.9844 | 0.3801 | +0.0076 [-0.0084, +0.0253] | 95.24% | 0.150 / 0.172 |
| ZnBind_x_TM (0.351; 151) | A | L25 | 0.9554 | 0.8837 [0.8508, 0.9146] | 0.6591 | 0.0397 | -0.0710 [-0.1086, -0.0355] | 76.82% | 0.091 / 0.046 |
| ZnBind_x_TM (0.351; 151) | B | L8 | 0.9686 | 0.9681 [0.9533, 0.9799] | 0.8997 | 0.4305 | -0.0006 [-0.0208, +0.0192] | 84.11% | 0.091 / 0.046 |

**Table 6.** Exploratory baseline comparisons for the three additional feature pairs (Stage 7B; B1–B4 evaluated on the identical cluster splits and 2,000 cluster-bootstrap draws as Table 5).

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

![Figure 4. Exploratory evaluation of three additional feature pairs reported separately (Panel A) and representation depth hierarchy showing 5-fold trainval CV AUROC peaks at L8 (TM/SP), L16 (Active site), L25 (Zn(2+) binding), and L33 (Disulfide bond) (Panel B).](figures/fig4_extra_feature_pairs.png)

## 4. Discussion

Across four distinct protein feature pairs, frozen ESM-2 representations yielded linearly decodable directions for single annotations that largely persisted on held-out dual-feature (`A+B`) pure clusters, consistent with approximately additive linear encoding of the studied feature pairs. Three findings merit emphasis. First, **design hygiene matters**: introducing a matched `Neither` group prevented the single-axis degeneracy inherent to `A-only` versus `B-only` classifiers, and `B7` revealed the dramatic difference between leakage-prone metadata keywords (`B7_confounders`) and sequence-derived confounders (`B7_no_loc_confounders`). Second, **composition-preserving shuffling (`B3`) is essential**: amino-acid composition and shuffled sequences alone achieved AUROCs of `0.74—0.83` across pairs [@bashar2025composition], so evaluating raw AUROC against `0.50` would overstate sequence-order contributions by `0.12—0.34`. Third, **feature complexity aligns with layer depth**: whereas the `8M` model sufficed for shallow hydrophobic motifs (`TM × SP`, L8 in 650M), structurally coupled annotations shifted peak linear decodability progressively deeper (`ActSite` L16, `ZnBind` L25, `Disulfid` L33) [@joeres2026layers; @li2024featurereuse].

Equally important is the **negative boundary condition** exposed by `ZnBind × TM` (OR = 0.351, `n_AB = 151`). While the transmembrane probe transferred with zero loss (`-0.0006`), the Zn(2+) probe lost `-0.0710` AUROC and fell to `TPR@1%FPR = 0.0397` on rare dual-positive membrane zinc-binding proteins. This pattern is consistent with reduced transferability when biological co-occurrence is scarce and structural context shifts sharply relative to single-feature training distributions.

### 4.1 Limitations

We highlight eight explicit limitations defining the boundary of our conclusions:

1. **Operational definition of linear probing:** Linear decodability measures information accessible to a regularized hyperplane; it does not establish whether ESM-2 internally uses those directions during masked language modeling or downstream inference [@belinkov2022probing; @hewitt2019control]. *What we did:* Reported full-pipeline control-task selectivity (`0.4567`/`0.4982`) and an MLP-128 upper bound. *What remains:* Circuit-level or activation-patching causal analysis.
2. **Mean pooling is suboptimal:** Averaging residue embeddings dilutes short motifs in long proteins and can couple sequence length to representation geometry [@naderializadeh2025swe; @tartici2025poolparti]. *What we did:* Compared `mean`, `n_term_70`, `max`, and `cls` at L8 (`±0.0101`). *What remains:* Optimal-transport or attention-weighted pooling (e.g., SWE, Pool PaRTI).
3. **Single PLM family:** All experiments used ESM-2 checkpoints (`8M—650M`) [@lin2023esm2]; conclusions do not automatically generalize to ProtT5, ESM-C, or autoregressive PLMs. *What we did:* Tested four ESM-2 parameter scales. *What remains:* Cross-family replication.
4. **Finite feature-pair coverage:** Four UniProt feature pairs cannot represent the full space of protein domains, folds, and post-translational modifications. *What we did:* Evaluated three additional pairs spanning neutral, positively correlated, and anti-correlated co-occurrence (`OR = 0.351—2.657`). *What remains:* Broader InterPro/Pfam domain pairs and strictly experimental (`_exp`) subsets where larger datasets permit.
5. **Open-world annotation approximation:** "Absence of feature A" relies on missing Swiss-Prot annotations, which may include unannotated true positives; additionally, `B7` revealed subcellular-location text proxies. *What we did:* Restricted to reviewed Swiss-Prot release `2026_04` and reported `B7_no_loc_confounders`. *What remains:* Structurally verified negative sets.
6. **Residual homology and pretraining overlap:** MMseqs2 30% clustering leaves residual sequence similarity (`41.38%` of `AB` proteins had `>30%` nearest-neighbor hits), and `100/100` sampled `AB` proteins appear in UniRef50 [@bushuiev2024leakage; @krishnan2026ood]. *What we did:* Verified stable AUROC in the `no_hit` bin (`n = 759`) and post-2023 UniProt entries (`n = 68`), plus a 40% cluster split and random-split optimistic control. *What remains:* Evaluation against a PLM explicitly pretrained with held-out protein families.
7. **Cluster-level effective sample size:** Observations within evolutionary families are non-independent; effective sample size is cluster count (`n_AB = 151` for `ZnBind × TM`, `1,658` for `TM × SP`). *What we did:* Enforced one representative per pure cluster and used 2,000-draw cluster-bootstrap CIs. *What remains:* Power simulations targeting low-FPR metrics on rare co-occurrence pairs.
8. **Correlational evidence and artificial sequence interventions:** Linear probing is associational; Stage 5.5 excision/insertion edits produce artificial out-of-distribution inputs, and `B / V1_excision` fell below the preregistered 0.20 CI-low threshold (`0.1529`). *What we did:* Included matched sham controls (49-fold specificity for `B / V1`) and disclosed the deviation before Stage 6. *What remains:* Natural-variant or experimentally validated mutagenesis benchmarks; moreover, prior work [@detlefsen2022meaningful] cautions against over-interpreting global embedding geometry.

## 5. Data and Code Availability

All code, preregistration records (`预注册.md`, commit `a01d15a`), deviation log (`偏离记录.md`), independent leakage audit (`泄漏审查.md`), 21-item Model Info Sheet (`泄漏自查表.md`), frozen probe outputs (`results/final/run_20261223_104715/`, tag `final-eval-2026-12-23`), exploratory robustness tables (`results/stage7_robustness/`), and figure/manuscript generation scripts (`paper/`) are archived in the project repository. Exact UniProt release (`2026_04`), pinned Hugging Face model commits, and SHA-256 checksums (`SHA256SUMS.txt`) are recorded in the corresponding `run_record*.json` files. Reference code for residue-masked pooling and caching drew on the public `taodor24/esm2-composition-probe` repository [@taodor2024composition], which studied amino-acid composition and subcellular localization (distinct from the four-quadrant compositional design here).

## 6. AI-Assisted Workflow Disclosure

[TODO: Insert AI-assisted workflow disclosure in accordance with Freie Universität Berlin and target journal policies prior to submission.]

## References
