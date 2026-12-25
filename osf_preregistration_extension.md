# Secondary Data Analysis Preregistration (OSF — van den Akker et al., 2021, 25 Questions)

> **Title:** Locality Gradient and Layer-8 Directional Causal Usage in ESM-2 Linear Probes: A Preregistered Extension on N-Linked Glycosylation (`CARBOHYD_Nlinked × SP`), Coiled-Coil (`COILED × TM`), and LEACE Directional Erasure
>
> **Status:** **REGISTERED & FROZEN ON OSF** (Decision Gate 2 PASSED). **NO new probes, NO new ESM-2 embeddings, and NO erasure experiments were executed prior to the timestamp below.**
>
> **OSF Registration URL:** https://osf.io/kxhsp/overview  
> **OSF UTC Timestamp:** `2026-12-25T14:24:00Z` (`Dec 25, 2026 3:24 PM CET`)  
> **Template:** van den Akker et al. (2021), *Preregistration of secondary data analysis: A template and tutorial*, *Meta-Psychology*, doi:10.15626/MP.2020.2625 (25 questions).  
> **Repository / Companion Code:** `https://github.com/2488show/esm2-compositional-probe` (currently private; planned public release + Zenodo DOI upon submission).
>
> **Disclosure & Confirmatory Scope Banner (READ FIRST):**  
> This document explicitly separates **(1) Prior Knowledge** (already-observed main `TM × SP` results, exploratory `ActSite × SP` / `Disulfid × TM` / `ZnBind × TM` results, and Step 1 ECO/cluster audits — **all disclosed first in Section B before any confirmatory claims**) from **(2) Strict Confirmatory Scope**, which covers **ONLY**: (a) unrun linear probes, four-tier baselines, and conditional/opposing-class controls on `CARBOHYD_Nlinked × SP` (**primary pair**) and `COILED × TM` (**secondary pair**); and (b) the unrun Step 4 directional erasure causal experiment (LEACE + rank-1 projection) on ESM-2 650M layer 8. Nothing from the completed `TM × SP` study is claimed as preregistered on OSF.

---

## A. Study Information (Questions 1–3)

### Q1. Title
Locality Gradient and Layer-8 Directional Causal Usage in ESM-2 Linear Probes: A Preregistered Extension on N-Linked Glycosylation (`CARBOHYD_Nlinked × SP`), Coiled-Coil (`COILED × TM`), and LEACE Directional Erasure.

### Q2. Authors and Contact
- **Author:** Mamutijiang Saimaiti
- **Affiliation:** Freie Universität Berlin
- **Email:** `mamutijias02@zedat.fu-berlin.de`
- **ORCID:** `0009-0002-6208-058X` (`https://orcid.org/0009-0002-6208-058X`)

### Q3. Research Questions and Hypotheses
This extension upgrades a single-pair methodological audit (`TM × SP`) into two confirmatory tests:

1. **RQ1 — Locality & Baseline-Gap Gradient (Confirmatory, Primary Pair `CARBOHYD_Nlinked × SP` & Secondary Pair `COILED × TM`):**  
   Does the apparent advantage of a frozen ESM-2 650M layer-8 linear probe over a domain-matched, untuned `Context` baseline (`ΔAUROC = AUROC_probe − AUROC_context`) and its cross-feature bleed vary systematically with feature locality and predictor circularity?
   - **H1a (Primary pair — `CARBOHYD_Nlinked × SP`, secretory-pathway coupled):** Because N-linked glycosylation depends on the `N-X-[S/T] (X ≠ P)` sequon **plus** ER translocation/structural accessibility beyond the local tripeptide, we test whether `CARBOHYD_Nlinked` exhibits either (i) equivalence to its motif+context baseline (TOST, `δ = 0.01`) or (ii) meaningful advantage (`ΔAUROC ≥ +0.02`, 95% CI low `> +0.005`, or relative error ratio `≤ 0.70`) — **both outcomes are publishable** (see Q22). Because `CARBOHYD_Nlinked` and `SP` are strongly coupled (`OR = 18.8071` on pure clusters), **conditional bleed tests are mandatory** and raw bleed is not interpreted as standalone specificity evidence.
   - **H1b (Secondary pair — `COILED × TM`, confounding helices):** `COILED` was downgraded to secondary following the Step 1 ECO audit (`95.84%` `ECO:0000255` predicted; `0.80%` `ECO:0000269` experimental). It explicitly tests **predictor-tool reproduction and α-helical cross-feature bleed** against a 3.5-residue Fourier + heptad `a/d` hydropathy baseline.
   - **H1c (High-confidence experimental subset — directional consistency only):** On the `398` pure-cluster `CARBOHYD_Nlinked × SP` `AB` proteins carrying experimental `ECO:0000269` evidence, we test whether the **sign** of `ΔAUROC(probe − context)` and the **bleed tier** match the full `2,737`-cluster primary analysis (no `δ = 0.01` equivalence claim; see Q16).
2. **RQ2 — Layer-8 Directional Causal Usage (Confirmatory, Step 4 Erasure):**  
   Does erasing the frozen layer-8 linear concept direction (primary: LEACE; control: rank-1 projection) for `TM` or `SP` alter ESM-2's masked-language-modeling log-probability of true amino acids specifically inside feature spans (`ΔΔlogp`) relative to amino-acid-type-matched outside positions and four negative controls?
   - **H2a (Causal usage):** `ΔΔlogp ≤ −0.10 nats/token`, 95% CI excludes `0`, magnitude `> 3 × P95(|random control|)`, and monotonic across dose `α ∈ {0, 0.5, 1, 1.5, 2}`.
   - **H2b (Bystander trace):** `ΔΔlogp` 90% CI falls inside `±0.03 nats/token`.
   - **Intermediate values** (`−0.10 < ΔΔlogp < −0.03` or failing any secondary criterion) are reported strictly as **weak usage**, without forced dichotomization.

---

## B. Prior Knowledge & Data Description (Questions 4–11) — **DISCLOSED FIRST**

### Q4. Dataset(s) Used
- **UniProtKB/Swiss-Prot release `2026_04`** (`https://rest.uniprot.org/uniprotkb/stream`, `X-UniProt-Release-Date: 04-November-2026`), identical query as the completed study:  
  `(reviewed:true) AND (fragment:false) AND (length:[50 TO 1022])` → **`538,507`** entries (`X-Total-Results: 538507`).
- **Base file (existing):** `data/swissprot_2026_04.tsv.gz` (`SHA-256: 7ff92483d9628cc9de22270ee05bf0bcf0ebf8d8b16d04fce16d60092f1502b1`).
- **Extension annotation file (Step 1 download, exact same release & 538,507 entries):** `data/swissprot_2026_04_ext_coiled_carbohyd.tsv.gz` (`fields=accession,ft_coiled,ft_carbohyd`; `SHA-256: 88103eeafa009aafdfaa9d7e8f4290deada0e99154851c4402db8706ac11475d`; columns `['Entry', 'Coiled coil', 'Glycosylation']`).
- **Clean deduplicated universe:** `50 ≤ len(seq) ≤ 1022`, standard 20 amino acids only (`ACDEFGHIKLMNPQRSTVWY`; drops `1,538`), MD5 sequence dedup (`keep="first"`; drops `84,469`) → **`452,500`** unique proteins.
- **MMseqs2 clustering (reused verbatim from main study):** `mmseqs2 18-8cc5c easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0` → **`65,333`** clusters.

### Q5. Complete Disclosure of Previously Observed Results (Prior to Registration)
**Before submitting this OSF registration, the investigators have observed ALL of the following:**

1. **Completed main study (`TM × SP`, `n_AB = 1,658`, `n_Neither = 500`, `prev = 0.768`):**
   - Frozen ESM-2 650M layer-8 mean-pooled `AB vs Neither`: Probe A (TM) `AUROC = 0.9822` `[0.9727, 0.9906]`, Probe B (SP) `AUROC = 0.9810` `[0.9736, 0.9873]`.
   - Post-hoc 10-D Kyte–Doolittle hydropathy-window baseline (`B8_hydro_window`): TM `0.9860` (ties/exceeds Probe A), SP `0.9707`.
   - ESM-2 `8M` L2 (`0.9891`) exceeded `650M` L8 on TM; `B7_confounders` (location text) reached `0.9916` on TM.
   - Cross-feature bleed (`val_holdout`, `50/50`): Probe A on `B_only vs Neither` `0.8941` (`47.2% > thr 0.40`); Probe B on `A_only vs Neither` `0.8484` (`25.0% > thr 0.51`).
   - Opposing-class evaluation: unmatched `AB vs B_only` `0.9051`, `AB vs A_only` `0.8935`; order-invariant optimal `50/50` caliper-matched `AB vs B_only` (`n=449, max|SMD|=0.0732`) `0.9016 vs B8 0.8156` (`+0.0859`); `AB vs A_only` (`n=456, max|SMD|=0.1103`) `0.8549 vs B8 0.7629` (`+0.0920`).
   - Dual-feature `GS` causal excision on `AB` (`n=1,631`): against untouched `Neither`, `excise_BOTH` stayed `0.8229 / 0.8900` (Probe A drops to `0.6690` full / `0.6046` matched under symmetric edited `Neither`, edit artifact alone `0.6913`, `B2 = 0.5129` untouched; Probe B stays `0.8285` full / `0.7733` matched vs `B2 = 0.5875 / 0.6397`). Against opposing single-feature class, TM excision collapses Probe A (`0.5255`) while raising Probe B (`0.9348`).
   - Known historical limitations: original analysis plan had local Git timestamp only (`a01d15a`); validation check `B/V1_excision` (CI-low `0.1529 < 0.20`) was manually overridden; `B8` and specificity/`AB` ablation were post-hoc.
2. **Completed exploratory extra pairs (`ActSite × SP`, `Disulfid × TM`, `ZnBind × TM`):**
   - `ActSite × SP` (`L16: 0.9218`, `B8 = 0.6393`), `Disulfid × TM` (`L33: 0.9389`, `B8 = 0.8044`), `ZnBind × TM` (`n_AB = 151`, `L25: 0.8837`, failed transfer-delta bar `Δ_single = −0.0710`, `B8 = 0.3307` inverted sign = `0.6693`).
3. **Raw Swiss-Prot `2026_04` counts provided in the extension checklist** (full `576,073` incl. fragments): `CARBOHYD 32,403`, `COILED 15,859`, `SIGNAL 45,547`, `TRANSMEM 81,016`, `COILED∩TM 2,385`, `CARBOHYD∩SP 19,429`.
4. **Completed Step 1 Pre-Registration Audit (`ext_step1_audit.py`, SHA-256 `b6b4c7f4a60de1af9381b5d11151722de3be2d575d91da3bc0f6d1a31ededdc1`):**
   - **`results/extension/eco_audit.csv`** (`SHA-256: e19c5a4a7726f8565a4eb913937eedde18d8f84992bea9cda9323173b7be683c`):

     | Feature | Subset | `n_pos` | `ECO:0000269` (exp.) | Has `ECO:0000255` (pred.) | Only pred. family | Only hom. `250/312` | No ECO |
     | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
     | **`COILED`** | clean `452,500` | 12,057 | **0.80%** (97) | **95.84%** | **95.71%** | 2.76% | 0.51% |
     | **`CARBOHYD_Nlinked`** | clean `452,500` | 26,584 | **8.40%** (2,233) | **92.91%** | **88.79%** | 1.32% | 0.56% |
     | `CARBOHYD_all` | clean `452,500` | 27,533 | 9.13% (2,515) | 90.00% | 85.78% | 3.56% | 0.58% |
     | `TM` | clean `452,500` | 64,152 | 0.99% (637) | 91.84% | 91.80% | 6.43% | 0.30% |
     | `SP` | clean `452,500` | 39,390 | 9.24% (3,639) | 78.49% | 78.19% | 8.06% | 3.52% |
     | **`COILED`** | pure `AB` (`COILED×TM`) | 409 | **1.22%** (5) | **97.07%** | **96.82%** | 0.98% | 0.24% |
     | `TM` | pure `AB` (`COILED×TM`) | 409 | 1.47% (6) | 94.13% | 93.64% | 1.71% | 1.22% |
     | **`CARBOHYD_Nlinked`** | pure `AB` (`CARB×SP`) | 2,737 | **14.54%** (398) | **91.96%** | **83.78%** | 0.26% | 0.62% |
     | `SP` | pure `AB` (`CARB×SP`) | 2,737 | 9.43% (258) | 83.19% | 83.16% | 2.52% | 4.20% |

     - **Decision Gate 1.1 Outcome (`TRIGGERED`):** `COILED` exceeded the `80%` predicted-annotation threshold (`95.84%` `ECO:0000255`, `0.80%` experimental). Per protocol, **`CARBOHYD_Nlinked × SP` is promoted to PRIMARY**, and **`COILED × TM` is downgraded to SECONDARY** with explicit disclosure that it tests predictor-tool reproduction.
   - **`CARBOHYD` N-linked filter (Step 1.2):** Split `Glycosylation` cell on `(?=CARBOHYD\s+\d)`; retain only entries whose `/note="..."` contains `N-linked` (case-insensitive); extract ECO codes strictly from retained N-linked entries. Raw `538,507`: `28,329 → 27,311` (`−1,018` non-N-linked); clean `452,500`: `27,533 → 26,584` (`−949`). Linkage protein counts (raw, overlapping): `N-linked = 27,311` (`90,899` sites), `O-linked = 1,553` (`4,489`), `C-linked = 58` (`337`), `S-linked = 9` (`9`), `other = 34` (`91`).
   - **`results/extension/cluster_counts.csv`** (`SHA-256: 7ec7bc87c3d41525ab3feb254652a23f0e0e1506fb838afbe1d512294b7a06fb`):

     | Pair | Clean `AB` | `AB` in mixed clusters (`%`) | Pure `A_only` | Pure `B_only` | Pure `AB` | Pure `Neither` | Pure OR | Gate (`≥400`) |
     | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
     | `TM × SP` (sanity) | 7,571 | 1,637 (21.62%) | 10,579 | 7,026 | 1,658 | 44,830 | 1.0000 | PASS |
     | **`CARBOHYD_Nlinked × SP`** | 16,536 | 7,475 (45.20%) | **1,422** | **5,497** | **2,737** | **53,712** | **18.8071** | **PASS** |
     | **`COILED × TM`** | 1,846 | 656 (35.54%) | **2,696** | **11,825** | **409** | **48,859** | **0.6268** | **PASS (thin margin +9)** |

5. **Explicit Zero-Peek Confirmation:** **ZERO** ESM-2 embeddings have been computed for `CARBOHYD_Nlinked` or `COILED` sequences; **ZERO** probes or baselines have been trained or evaluated on either new pair; **ZERO** LEACE, rank-1 projection, or masked-LM `ΔΔlogp` erasure runs have been executed.

### Q6. Data Access and Availability
Publicly downloadable from UniProtKB REST API (`2026_04` archived via SHA-256 checksums in `data/RAW_DATA_SHA256SUMS.txt` and `results/extension/step1_report.json`).

### Q7. Date of Data Access
Base file: `2026-12-22`. Extension annotation file (`ft_coiled`, `ft_carbohyd`): `2026-12-25` (verified `X-UniProt-Release: 2026_04`, `X-Total-Results: 538507`).

### Q8. Data Identifiers / Codebooks
Exact UniProt fields: `ft_transmem` (`Transmembrane`), `ft_signal` (`Signal peptide`), `ft_coiled` (`Coiled coil`), `ft_carbohyd` (`Glycosylation`, filtered to `N-linked`). Open-world operational definition: empty column = negative.

### Q9. Unit of Analysis and Clustering
One representative sequence per MMseqs2 30%-identity pure cluster (`accession == cluster_id`, else lexicographically smallest `accession`), ensuring `N_protein == N_cluster` and zero cross-group `accession`, `seq_md5`, or `cluster_id` overlap.

### Q10. Missing Data, Inclusion, and Exclusion Criteria
- Length outside `[50, 1022]` aa: excluded.
- Non-standard residues (`X`, `B`, `Z`, `U`, `O`): excluded.
- Duplicate sequences (`seq_md5`): keep first.
- Mixed-quadrant 30%-identity clusters: **excluded entirely** (`1,965` clusters for `CARBOHYD_Nlinked × SP`; `1,544` clusters for `COILED × TM`).
- `CARBOHYD` entries without `N-linked` in `/note`: excluded from feature definition and ECO extraction.

### Q11. Pretraining Leakage Caveat
30%-identity clustering between train, validation, and test splits does **not** eliminate **UniRef50 pretraining overlap** with ESM-2 (`100/100` sampled `TM × SP` `AB` proteins appeared in UniRef50). This caveat applies equally to both extension pairs and will be stated explicitly in the manuscript limitations.

---

## C. Variables, Model, Splits & Four-Tier Baselines (Questions 12–15)

### Q12. Frozen Sampling, Split Design, and Sensitivity Analyses
`MAIN_SEED = 42`; multi-seed stability `SEEDS = [0, 1, 2, 3, 4]`.

1. **Primary Pair — `CARBOHYD_Nlinked × SP` (secretory-pathway coupled, `OR = 18.8071`):**
   - `A_only` (`CARBOHYD_Nlinked` only; pool = `1,422`): **`1,000 train / 422 val`** (all `1,422` pure clusters used, stratified by length decile × taxonomic domain).
   - `B_only` (`SP` only; pool = `5,497`): **`2,000 train / 500 val`**.
   - `Neither` (pool = `53,712`): `2,000 train / 500 val` matched to `A_only ∪ B_only` (`|Δlog_len|` decile × domain, `max |SMD| < 0.10`).
   - **Held-out primary test set (`test_AB`):** **ALL `2,737` pure-cluster `AB` proteins** + **`2,737` disjoint `Neither_final_neg` proteins** selected 1:1 via order-invariant optimal 1D caliper matching (`|Δlog_len| ≤ 0.15` within taxonomic domain; prevalence `0.50`). Any unmatched `AB` (<5% expected) will be reported explicitly alongside unmatched full-test numbers.
   - **Frozen secondary high-confidence verification subset:** **`398` pure-cluster `AB` proteins with `ECO:0000269` experimental `CARBOHYD_Nlinked` evidence** + their `398` matched `Neither_final_neg` controls (`50/50`). Restricted strictly to **directional consistency** (`ΔAUROC` sign and bleed tier) — **NO `δ = 0.01` TOST equivalence claim**.
   - **Mandatory coupling rule:** Because `CARBOHYD_Nlinked × SP` is secretory-pathway coupled, **conditional bleed tests (Q17)** are mandatory and raw bleed is reported only alongside conditional bleed.

2. **Secondary Pair — `COILED × TM` (downgraded due to `95.84%` predicted / `0.80%` experimental `COILED` labels):**
   - `A_only` (`COILED` only; pool = `2,696`): **`2,000 train / 500 val`**.
   - `B_only` (`TM` only; pool = `11,825`): **`2,000 train / 500 val`**.
   - `Neither` (pool = `48,859`): `2,000 train / 500 val` matched to `A_only ∪ B_only` (`max |SMD| < 0.10`).
   - **Primary held-out test set (`test_AB`):** **ALL `409` pure-cluster `AB` proteins** + **`409` disjoint `Neither_final_neg` proteins** matched 1:1 (`|Δlog_len| ≤ 0.15` within domain; `50/50`).
   - **Mandatory sensitivity analysis (frozen unconditionally — reported regardless of primary outcome):** **`5-fold` cluster-level cross-validation** across all pure-cluster `COILED × TM` data (holding out 20% of pure clusters per fold, rotating all `409` `AB` clusters through out-of-fold evaluation alongside matched negatives, training only on out-of-fold `A_only`/`B_only`/`Neither`), positioned strictly as a sensitivity check that **never replaces** the primary held-out `test_AB` result.

### Q13. Frozen Model, Layer Convention, Pooling, and Probe Specification
- **Model:** `biohub/esm2_t33_650M_UR50D`, pinned revision **`08e4846e537177426273712802403f7ba8261b6c`**, `fp32`, `model.eval()`, `torch.no_grad()`. Verify `HfApi().model_info(repo).sha == revision` (or offline hash verification if mirrored).
- **Layer convention:** **Layer 8** = `outputs.hidden_states[8]` (output of the 8th Transformer encoder block out of 33; index `0` = token embedding output before block 1). Truncated forward (`encoder.layer[:8]`, `emb_layer_norm_after=None`) permitted only after asserting `max_abs_diff < 1e-6` against full 33-layer `hidden_states[8]` on ≥10 sequences.
- **Pooling:** `mean` over real amino-acid residue tokens strictly excluding `<cls>` (index 0), `<eos>`, and `<pad>` (`n_tokens_pooled == len(seq)`).
- **Truncation:** Pre-filtered to `[50, 1022]` aa (`truncation=True, max_length=1024`, zero sequences truncated).
- **Primary Probe:** `StandardScaler()` + `LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=2000, class_weight="balanced")` (`scikit-learn 1.10.0`, where **`alpha` multiplies the L2 penalty**). `alpha` selected exclusively on `trainval` via 5-fold `StratifiedGroupKFold` over `[0.01, 0.1, 1.0, 10.0, 100.0]`. Classification threshold maximizes out-of-fold MCC on `trainval` only.
- **Test-set lock:** `test_AB` embeddings isolated under `cache/ext_test_AB/`; evaluated **exactly once** after all probe parameters, baselines, and thresholds are frozen on `trainval`/`val`.

### Q14. Exact Four-Tier Baseline Formulas (Step 3.2 — Zero Post-Hoc Feature Search)
All four tiers use the identical `run_probe()` pipeline (`StandardScaler` + L2 `LogisticRegression`, 5-fold `StratifiedGroupKFold` on `trainval` only, OOF MCC threshold).

1. **Tier 1 — Floor (20-D):**  
   `x_floor = [count(aa) / L for aa in ACDEFGHIKLMNPQRSTVWY]` (20-D global amino-acid composition).
2. **Tier 2 — Motif:**
   - **`CARBOHYD_Nlinked` (4-D):** Scan all 3-mers matching canonical N-glycosylation sequon `N-[^P]-[ST]` (`s[i]=='N' and s[i+1]!='P' and s[i+2] in {'S','T'}`): `[n_sequon, n_sequon / max(1, L-2), n_NXT / max(1, n_sequon), has_sequon]`.
   - **`COILED` (3-D):** Canonical 4-heptad (28-aa) coiled-coil amphipathic contrast over all 7 phase offsets `p ∈ {0..6}` using Kyte–Doolittle scale `KD(aa)`: at each window `w` and phase `p`, `score(w, p) = mean(KD[a,d]) − mean(KD[b,c,e,f,g])`, taking `s_max(w) = max_p score(w, p)`. Features: `[max_w s_max(w), top2_nonoverlap_mean(s_max, gap=28), count_nonoverlap(s_max > 0.5, gap=28)]`.
   - **`TM` / `SP` (10-D):** Existing untuned `B8_hydro_window` (max and top-3 non-overlapping 19-aa KD windows, count `>1.6`, peak relative position, N-term `1–30` mean KD, max 9-aa KD core in `1–35`, `1–10` `K+R` frac, `15–35` `A+G+S+T` frac, N-term-vs-rest KD contrast, `log(L)`).
3. **Tier 3 — Context (PRIMARY Confirmatory Baseline):**
   - **`CARBOHYD_Nlinked` (NO SP/TM annotations, NO subcellular location text!):** Tier 2 Motif (4-D) + **sequon positional stats** (7-D: min/mean/max relative sequon position [0 if none], sequon densities in N/mid/C sequence thirds, median normalized inter-sequon spacing [0 if `<2`]) + **local `±5`-aa flanking stats** averaged across sequons (5-D: mean KD, `P` fraction, `K+R` fraction, `D+E` fraction, `S+T+G+A` fraction; 0 if none) + Tier 1 20-D AA composition + `log(L)` = **37-D**.
   - **`COILED`:** Tier 2 Motif (3-D) + **3.5-residue Fourier periodicity power** over 28-aa sliding KD windows (mean-centered Hann-tapered DFT power at frequency `f = 2/7` cycles/residue, i.e., period `3.5` aa; normalized by window variance): `[max_w P_3.5(w), p95_w P_3.5(w), mean_w P_3.5(w)]` (3-D) + **heptad `b/c/e/f/g` charged fraction** (`D/E/K/R` fraction at the optimal-phase solvent-exposed positions of the peak 28-aa window, 1-D) + Tier 1 20-D AA composition + `log(L)` = **28-D**.
   - **`TM` / `SP`:** Tier 2 `B8_hydro_window` (10-D) + Tier 1 20-D AA composition = **30-D**.
4. **Tier 4 — Skyline (Reference Only / Cheating Upper Bound, NEVER primary comparator):**  
   UniProt metadata keywords + `cc_subcellular_location` text (TF-IDF / one-hot, identical `run_probe()`). Reported solely as an annotation-proxy ceiling.

### Q15. Confounder Controls for the Locality Gradient (Step 3.1)
1. **Span-fraction dilution control:** Compute `span_frac = total_feature_residues / L` for every positive protein. Report: (a) logistic regression probe augmented with `span_frac` covariate vs unadjusted; (b) **residue-level (per-token) secondary linear probe** evaluated at exact feature-span tokens vs non-feature tokens (removing mean-pooling dilution completely).
2. **Label-noise ceiling:** Report full ECO distribution (`eco_audit.csv`) alongside AUROC for every feature, explicitly avoiding cross-feature ceiling claims without ECO context.
3. **Baseline-strength joint reading:** Always report absolute `AUROC_context` alongside `ΔAUROC = AUROC_probe − AUROC_context` (since a ceiling baseline leaves mechanically small `Δ`).

---

## D. Statistical Plan, Power, Decision Windows & Step 4 Causal Erasure (Questions 16–25)

### Q16. Pre-Computed Analytical Power & CI-Width Table (Hanley–McNeil, 50/50 Balance)
Before observing any new probe result, analytical single-AUROC SEs and paired `ΔAUROC` 90% CI half-widths (`TOST`, equal-SE approximation `1.6449 * SE * sqrt(2*(1-r))`) are:

| Cohort (`n_pos = n_neg`) | Assumed AUROC | Single AUROC SE | 95% CI half-width | Paired `Δ` 90% hw (`r=0.50`) | (`r=0.70`) | (`r=0.85`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CARBOHYD_Nlinked × SP` full (`2,737`) | 0.85 | 0.0052 | ±0.0103 | ±0.0086 | ±0.0067 | ±0.0047 |
| `CARBOHYD_Nlinked × SP` full (`2,737`) | 0.90 | 0.0043 | ±0.0084 | ±0.0071 | ±0.0055 | ±0.0039 |
| `CARBOHYD_Nlinked × SP` full (`2,737`) | 0.95 | 0.0030 | ±0.0060 | ±0.0050 | ±0.0039 | ±0.0027 |
| `CARBOHYD_Nlinked × SP` full (`2,737`) | 0.98 | 0.0019 | ±0.0038 | ±0.0032 | ±0.0024 | ±0.0017 |
| `COILED × TM` (`409`) | 0.85 | 0.0136 | ±0.0266 | ±0.0223 | ±0.0173 | ±0.0122 |
| `COILED × TM` (`409`) | 0.90 | 0.0112 | ±0.0219 | ±0.0184 | ±0.0142 | ±0.0101 |
| `COILED × TM` (`409`) | 0.95 | 0.0079 | ±0.0155 | ±0.0130 | ±0.0101 | ±0.0071 |
| `COILED × TM` (`409`) | 0.98 | 0.0050 | ±0.0097 | ±0.0082 | ±0.0063 | ±0.0045 |
| `CARBOHYD ECO:0000269` subset (`398`) | 0.85 | 0.0138 | ±0.0270 | ±0.0226 | ±0.0175 | ±0.0124 |
| `CARBOHYD ECO:0000269` subset (`398`) | 0.90 | 0.0113 | ±0.0222 | ±0.0186 | ±0.0144 | ±0.0102 |
| `CARBOHYD ECO:0000269` subset (`398`) | 0.95 | 0.0080 | ±0.0157 | ±0.0132 | ±0.0102 | ±0.0072 |
| `CARBOHYD ECO:0000269` subset (`398`) | 0.98 | 0.0050 | ±0.0099 | ±0.0083 | ±0.0064 | ±0.0045 |

**Consequence:** `CARBOHYD_Nlinked × SP` (`2,737`) is well-powered for `TOST δ = 0.01` across all realistic AUROCs. `COILED × TM` (`409`) is marginal for `TOST δ = 0.01` unless `AUROC ≥ 0.95` and `r ≥ 0.70` — hence the mandatory `5-fold` cluster-level CV sensitivity analysis. The `CARBOHYD ECO:0000269` subset (`398`) is **explicitly restricted to directional consistency only** (no `δ = 0.01` equivalence claim).

### Q17. Required Evaluation & Control Suite Per Pair (Step 3.3)
1. `AB vs Neither` (headline, 1:1 matched `50/50` + unmatched if any).
2. `AB vs opposing single-feature class` (`AB vs B_only` for Probe A; `AB vs A_only` for Probe B; both unmatched and optimal `1:1` length-caliper `|Δlog_len| ≤ 0.15` within domain).
3. Cross-feature bleed (`B_only vs Neither` for Probe A; `A_only vs Neither` for Probe B; `val_holdout`, `50/50`).
4. **Mandatory Conditional Bleed for `CARBOHYD_Nlinked × SP`:**
   - `CARBOHYD` probe on `SP_only vs Neither` matched 1:1 on **sequon density** (`|Δsequon_density| ≤ 0.002` sites/aa), **taxonomic domain**, and **`log(length)`** (`|Δlog_len| ≤ 0.15`).
   - `SP` probe on `CARBOHYD_only vs Neither` matched 1:1 on **N-terminal `hcore9`** (`|Δhcore9| ≤ 0.50` KD units), **taxonomic domain**, and **`log(length)`** (`|Δlog_len| ≤ 0.15`).
5. **Cluster-level permuted-label selectivity** (`Hewitt & Liang` adaptation): `AUROC_true − AUROC_perm_mean` (200 cluster-level permutations on `trainval`).
6. **Label-shuffled control**, **5 seeds** (`[0..4]`), **`B = 2,000` cluster-bootstrap percentile CIs** (seed 42).
7. **Auxiliary complexity metric:** **MDL (Voita & Titov online codelength, bits)** on `trainval` cluster-ordered blocks (`[1%, 2%, 4%, 8%, 16%, 32%, 64%, 100%]`) comparing ESM-2 L8 vs Context baseline.

### Q18. Frozen Statistical Decision Windows (Step 3.4 — Inferential Thresholds, Sensitivity Defended)
- **Equivalence (TOST):** `ΔAUROC = AUROC_probe − AUROC_context`. **90% cluster-bootstrap CI completely inside `[−0.01, +0.01]`** → *Equivalent to Context baseline*. Pre-specified sensitivity bands: **`δ = 0.005`** and **`δ = 0.02`** (always reported alongside `δ = 0.01`).
- **Meaningful advantage:** `ΔAUROC ≥ +0.02` **and** 95% CI lower bound `> +0.005`, **or** relative error ratio `(1 − AUROC_probe) / (1 − AUROC_context) ≤ 0.70` (evaluated only when `AUROC_context < 0.99`).
- **Inconclusive / modest gap:** Neither equivalence nor meaningful advantage met.
- **Cross-feature bleed tiers:** `AUROC ≤ 0.60` (*acceptable specificity*); `0.60 < AUROC ≤ 0.70` (*moderate bleed*); `AUROC > 0.70` (*specificity failure*).
- **Multiple-comparison correction:**
  - **Primary confirmatory family (Holm–Bonferroni, `α = 0.05`):** 4 tests (`CARBOHYD_Nlinked` probe vs Context; `SP` probe vs Context; `COILED` probe vs Context; `TM` probe vs Context — two-sided paired cluster-bootstrap p-values).
  - **Secondary/exploratory family (BH-FDR, `q = 0.05`):** Floor/Motif/Skyline contrasts, conditional/opposing bleed tests, residue-level probes, `5-fold` CV sensitivity checks, and `ECO:0000269` subset.

### Q19. Step 4 Frozen Causal Directional Erasure Protocol (ESM-2 650M, Layer 8)
- **Primary method:** **LEACE** (closed-form least-squares optimal linear concept erasure, zeroing covariance `Cov(X, Y) = 0` with minimal Mahalanobis distortion). **Comparator:** rank-1 orthogonal projection erasure `x' = x − α * (x · u) u` (`u = w / ||w||`). **INLP is explicitly excluded** (high collateral damage, incomplete erasure).
- **Mandatory Pre-Erasure Direction Validation Gate (Step 4.2):**  
  Because a mean-pooled probe vector `w_mean` and a per-token direction `w_res` are distinct mathematical objects, **prior to running masked-LM erasure** we compute on held-out single-feature validation proteins:
  1. `AUROC(w_mean · h_i)` discriminating inside-span tokens from AA-type-matched outside-span tokens.
  2. `cos(w_mean, w_res)` where `w_res` is a residue-level linear probe fit on layer-8 token vectors.
  - **Gate rule:** Both `AUROC ≥ 0.75` **and** `cos ≥ 0.50` required to erase `w_mean`; otherwise **switch to `w_res`** (and LEACE fit on residue-level `(h_i, y_i)`), log to `偏离记录.md`, and report both.
- **Erasure & Measurement Design (Step 4.3):**  
  Sample `n = 500` pure-cluster positive proteins per target feature (`TM`, `SP`; stratified by length × domain; `MAIN_SEED = 42`, separate from `test_AB` probe training). For each protein, mask a balanced subset of target positions (inside-span `m_in` and **AA-type-matched** outside-span `m_out` positions of equal amino-acid identity distribution, `seed = 42`), apply the layer-8 per-token erasure operator at **every residue token** (`1..len(seq)`), continue forward propagation through **layers `9..33` + `lm_head`**, and compute:
  $$\Delta\Delta\log p = \text{mean}_{i \in m_{\text{in}}}\bigl(\log p_{\text{erased}}(x_i) - \log p_{\text{base}}(x_i)\bigr) - \text{mean}_{j \in m_{\text{out}}}\bigl(\log p_{\text{erased}}(x_j) - \log p_{\text{base}}(x_j)\bigr)$$
  (units: `nats/token`; 2,000 protein-cluster bootstrap CIs).
- **Four Mandatory Controls:**
  1. `≥ 20` norm-matched isotropic random directions (compute empirical `P95(|ΔΔlogp|)`).
  2. `≥ 20` norm-matched random directions **orthogonal** to `w` (and `w_opp`).
  3. **Opposing feature direction** (`SP` direction on `TM` spans; `TM` direction on `SP` spans).
  4. **Permuted-label probe direction** (trained on cluster-permuted labels).
- **Pure-hydrophobicity control:** Fit a layer-8 linear ridge direction `w_hydro` predicting per-residue Kyte–Doolittle hydropathy; erase `w_hydro` and also erase the residualized component `w_TM ⊥ w_hydro` to separate the "TM concept" from raw hydrophobicity.
- **Dose–response curve:** Evaluate rank-1 erasure (and LEACE interpolation `x' = x + α (LEACE(x) − x)`) across **`α ∈ {0.0, 0.5, 1.0, 1.5, 2.0}`**; monotonicity checked via Spearman `ρ` (`α` vs `ΔΔlogp`) and step-wise decreases.
- **Explicit 25-Layer Reconstruction Caveat:** Layers `9..33` may reconstruct erased linear features from non-erased nonlinear cues; **a null `ΔΔlogp` does NOT prove ESM-2 ignores the feature** — it bounds only the causal contribution of the linear layer-8 direction.
- **Frozen Decision Criteria (Step 4.4):**
  - *Causal usage evidence:* `ΔΔlogp ≤ −0.10 nats/token` (at `α = 1.0`), 95% CI excludes `0`, `|ΔΔlogp| > 3 × P95(|random controls|)`, **and** monotonic dose–response (`Spearman ρ ≤ −0.80` across `α`).
  - *Bystander trace:* 90% CI fully inside `[−0.03, +0.03] nats/token`.
  - *Weak usage:* Anything between these two regimes (reported verbatim without forcing binary classification).

### Q20. Downgrade Rules and Deviation Protocol
- If any pair fails data integrity or `n < 200`, halt and document in `偏离记录.md` before analysis.
- Because `COILED × TM` triggered Gate 1.1 (`95.84%` predicted), it is pre-downgraded to secondary.
- Because `COILED × TM` pure `AB = 409` is close to `400`, both held-out `test_AB` and `5-fold` cluster-level CV sensitivity are frozen unconditionally.
- If the Step 4.2 direction validation gate fails, automatically switch to `w_res`, record in `偏离记录.md`, and report both `w_mean` and `w_res`.
- Any other unplanned change requires **appending to `偏离记录.md` and stopping for explicit user confirmation** before executing.

### Q21. Exploratory Analyses (Strictly Separated)
Any post-hoc subgrouping, alternative pooling (`cls`, `n_term_70`, `max`), model-size sweep (`8M/35M/150M`), or `MLP-128` probe performed after seeing Step 3/4 outputs will be tagged **exploratory** with BH-FDR or unadjusted CIs, completely separated from confirmatory claims.

### Q22. Inference / Bidirectional Publishability Rule
Both outcomes are pre-committed as valid scientific findings:
- If `CARBOHYD_Nlinked` is equivalent to its Context baseline (`TOST δ = 0.01`), it strengthens the universality of the shallow-motif illusion across local and semi-local features.
- If `CARBOHYD_Nlinked` meaningfully exceeds its Context baseline (`Δ ≥ +0.02`), it identifies genuine beyond-sequon structural/translocation context — **directly sharpening the locality-gradient claim**.

### Q23. Software, Hardware, and Exact Environment
- Local environment: `Python 3.12.13` (`macOS-27.2.1-arm64`), `numpy 2.4.6`, `pandas 2.2.3`, `scipy 1.16.3`, `scikit-learn 1.10.0`, `torch 2.14.1`, `transformers 5.24.1`, `huggingface_hub 1.33.0`, `h5py 3.14.0`, `MMseqs2 18-8cc5c`.
- Remote GPU (if used for Step 3 embedding extraction or Step 4 masked-LM forward passes): must verify `scikit-learn==1.10.0`, pinned ESM-2 SHA `08e4846e537177426273712802403f7ba8261b6c`, and ≥10-sequence layer-8 parity (`max_abs_diff` + `min_cos_sim` logged).

### Q24. Code Commit & File Hashes at Registration
- Repository HEAD at drafting: **`d9ece243789cdfdf2b062dd6bd1afda4b95763b0`** (local; `ext_step1_audit.py` and `results/extension/*` uncommitted at drafting time; SHA-256 pinned below).
- `ext_step1_audit.py`: `b6b4c7f4a60de1af9381b5d11151722de3be2d575d91da3bc0f6d1a31ededdc1`
- `data/swissprot_2026_04.tsv.gz`: `7ff92483d9628cc9de22270ee05bf0bcf0ebf8d8b16d04fce16d60092f1502b1`
- `data/swissprot_2026_04_ext_coiled_carbohyd.tsv.gz`: `88103eeafa009aafdfaa9d7e8f4290deada0e99154851c4402db8706ac11475d`
- `results/extension/eco_audit.csv`: `e19c5a4a7726f8565a4eb913937eedde18d8f84992bea9cda9323173b7be683c`
- `results/extension/cluster_counts.csv`: `7ec7bc87c3d41525ab3feb254652a23f0e0e1506fb838afbe1d512294b7a06fb`

### Q25. Deviations Log & Public Archiving Commitment
All deviations will be appended chronologically (never deleted) to `偏离记录.md`. Prior to journal submission, the repository will be made public, archived on Zenodo with a persistent DOI, and accompanied by a bioRxiv preprint referencing this OSF registration URL and UTC timestamp.
