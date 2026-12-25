"""Extension Step 3B: Locality gradient experiment (primary CARBOHYD_Nlinked x SP,
secondary COILED x TM + mandatory 5-fold cluster CV, 4-tier baselines, conditional bleed,
ECO:0000269 directional subset, span-fraction & residue-level controls, MDL, Holm/BH-FDR).

Strictly executes frozen OSF preregistration: https://osf.io/kxhsp/overview (2026-12-25T14:24:00Z).
Test set test_AB is evaluated ONCE per pair. Zero mutation of main-experiment files.

Outputs under results/extension/gradient/:
  - gradient_primary_summary.csv
  - gradient_bleed_and_conditional.csv
  - gradient_controls_and_sensitivity.csv
  - gradient_report.json
"""

from __future__ import annotations

import json
import math
from collections import Counter

import h5py
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import experiment as exp
from embed import load_h5_aligned
from ext_step3_prepare_and_extract import EXT_DEV_H5, EXT_RES_H5, EXT_TEST_H5, OUT_META as EXT_META, OUT_SPLITS as EXT_SPLITS, optimal_1d_caliper_match, parse_spans_generic
from stage8_wave1_diagnostics import KD, make_hydro_window_features

OUT_DIR = config.RESULTS_DIR / "extension" / "gradient"
AA = "ACDEFGHIKLMNPQRSTVWY"
DOMAINS = ("Eukaryota", "Bacteria", "Archaea", "Viruses", "Other")
MAIN_SEED = 42
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 2000

# Precompute heptad masks for 28-aa windows (4 heptads, 7 phase offsets)
_POS_AD = np.array([[1 if ((k + p) % 7) in (0, 3) else 0 for k in range(28)] for p in range(7)], dtype=np.float64)
_POS_OTHER = 1.0 - _POS_AD
_POS_AD_NORM = _POS_AD / 8.0
_POS_OTHER_NORM = _POS_OTHER / 20.0
_CONTRAST_MAT = (_POS_AD_NORM - _POS_OTHER_NORM).T  # (28, 7)
_HANN_28 = np.hanning(28)
_T_28 = np.arange(28, dtype=np.float64)
_COS_28 = np.cos(2.0 * np.pi * (2.0 / 7.0) * _T_28) * _HANN_28
_SIN_28 = np.sin(2.0 * np.pi * (2.0 / 7.0) * _T_28) * _HANN_28


def make_floor_features(seqs: list[str]) -> np.ndarray:
    """Tier 1 Floor: 20-D global amino acid proportions."""
    out = np.zeros((len(seqs), 20), dtype=np.float64)
    idx_map = {a: i for i, a in enumerate(AA)}
    for i, s in enumerate(seqs):
        n = len(s)
        for ch in s:
            j = idx_map.get(ch)
            if j is not None:
                out[i, j] += 1.0
        out[i] /= max(1, n)
    return out


def _sequon_positions(seq: str) -> list[tuple[int, bool]]:
    res = []
    n = len(seq)
    for i in range(n - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in ("S", "T"):
            res.append((i, seq[i + 2] == "T"))
    return res


def make_carbohyd_motif_and_context(seqs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tier 2 Motif (4-D) and Tier 3 Context (37-D, ZERO SP/TM/location annotations) + sequon density."""
    motif = np.zeros((len(seqs), 4), dtype=np.float64)
    ctx_extra = np.zeros((len(seqs), 12), dtype=np.float64)
    floor = make_floor_features(seqs)
    log_lens = np.array([math.log(len(s)) for s in seqs], dtype=np.float64)[:, None]

    for idx, s in enumerate(seqs):
        n = len(s)
        sqs = _sequon_positions(s)
        ns = len(sqs)
        dens = ns / max(1, n - 2)
        nxt_frac = sum(1 for _, is_t in sqs if is_t) / max(1, ns)
        motif[idx] = [ns, dens, nxt_frac, 1.0 if ns > 0 else 0.0]

        if ns > 0:
            pos = np.array([p / max(1, n - 1) for p, _ in sqs], dtype=np.float64)
            t1 = n / 3.0
            t2 = 2.0 * n / 3.0
            d1 = sum(1 for p, _ in sqs if p < t1) / max(1.0, t1)
            d2 = sum(1 for p, _ in sqs if t1 <= p < t2) / max(1.0, t1)
            d3 = sum(1 for p, _ in sqs if p >= t2) / max(1.0, n - t2)
            med_gap = float(np.median(np.diff([p for p, _ in sqs])) / n) if ns >= 2 else 0.0
            # Local +-5 aa flanking stats (excluding sequon itself)
            fl_kd, fl_p, fl_kr, fl_de, fl_stga = [], [], [], [], []
            for p, _ in sqs:
                lo = max(0, p - 5)
                hi = min(n, p + 8)
                flank = s[lo:p] + s[min(n, p + 3) : hi]
                if flank:
                    fn = len(flank)
                    fl_kd.append(sum(KD[c] for c in flank) / fn)
                    fl_p.append(sum(1 for c in flank if c == "P") / fn)
                    fl_kr.append(sum(1 for c in flank if c in ("K", "R")) / fn)
                    fl_de.append(sum(1 for c in flank if c in ("D", "E")) / fn)
                    fl_stga.append(sum(1 for c in flank if c in ("S", "T", "G", "A")) / fn)
            ctx_extra[idx] = [
                float(pos.min()), float(pos.mean()), float(pos.max()), d1, d2, d3, med_gap,
                float(np.mean(fl_kd)) if fl_kd else 0.0,
                float(np.mean(fl_p)) if fl_p else 0.0,
                float(np.mean(fl_kr)) if fl_kr else 0.0,
                float(np.mean(fl_de)) if fl_de else 0.0,
                float(np.mean(fl_stga)) if fl_stga else 0.0,
            ]

    context = np.hstack([motif, ctx_extra, floor, log_lens])
    assert context.shape[1] == 37
    return motif, context, motif[:, 1]


def make_coiled_motif_and_context(seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Tier 2 Motif (3-D) and Tier 3 Context (28-D with 3.5-aa Hann-tapered Fourier power)."""
    motif = np.zeros((len(seqs), 3), dtype=np.float64)
    fourier_and_chg = np.zeros((len(seqs), 4), dtype=np.float64)
    floor = make_floor_features(seqs)
    log_lens = np.array([math.log(len(s)) for s in seqs], dtype=np.float64)[:, None]

    for idx, s in enumerate(seqs):
        n = len(s)
        kd = np.array([KD[ch] for ch in s], dtype=np.float64)
        if n < 28:
            kd_pad = np.pad(kd, (0, 28 - n), mode="constant")
            wins = kd_pad[None, :]
        else:
            wins = np.lib.stride_tricks.sliding_window_view(kd, 28)
        # (W, 7) contrast scores across all 7 heptad phases
        scores_wp = wins @ _CONTRAST_MAT
        best_p = np.argmax(scores_wp, axis=1)
        s_max = scores_wp[np.arange(len(wins)), best_p]

        # Non-overlapping greedy selection (gap=28)
        order = np.argsort(-s_max)
        picked = []
        for wi in order:
            if all(abs(int(wi) - p) >= 28 for p in picked):
                picked.append(int(wi))
                if len(picked) == 2:
                    break
        if len(picked) == 1:
            top2_mean = float(s_max[picked[0]])
        else:
            top2_mean = float(0.5 * (s_max[picked[0]] + s_max[picked[1]]))
        taken = []
        for wi in order:
            if s_max[wi] <= 0.5:
                break
            if all(abs(int(wi) - p) >= 28 for p in taken):
                taken.append(int(wi))
        motif[idx] = [float(s_max[order[0]]), top2_mean, float(len(taken))]

        # 3.5-residue Fourier power (f = 2/7) Hann-tapered, variance-normalized
        w_cent = wins - wins.mean(axis=1, keepdims=True)
        var = (w_cent * w_cent).sum(axis=1)
        re_p = w_cent @ _COS_28
        im_p = w_cent @ _SIN_28
        pwr = np.where(var > 1e-8, (re_p * re_p + im_p * im_p) / np.maximum(var, 1e-8), 0.0)

        # Charged fraction at b/c/e/f/g of optimal phase of peak window
        pk_w = int(order[0])
        pk_p = int(best_p[pk_w])
        seg = s[pk_w : min(n, pk_w + 28)]
        other_pos = [k for k in range(len(seg)) if ((k + pk_p) % 7) not in (0, 3)]
        chg_frac = sum(1 for k in other_pos if seg[k] in ("D", "E", "K", "R")) / max(1, len(other_pos))
        fourier_and_chg[idx] = [float(pwr.max()), float(np.percentile(pwr, 95)), float(pwr.mean()), chg_frac]

    context = np.hstack([motif, fourier_and_chg, floor, log_lens])
    assert context.shape[1] == 28
    return motif, context


def make_skyline_features(tr_df: pd.DataFrame, other_dfs: list[pd.DataFrame]) -> list[np.ndarray]:
    """Tier 4 Skyline (cheating upper bound, reference only): Keywords + Subcellular location TF-IDF + domain + log(L)."""
    def _txt(d: pd.DataFrame) -> list[str]:
        return [f"{k or ''} {l or ''}" for k, l in zip(d["Keywords"].fillna(""), d["Subcellular location [CC]"].fillna(""))]

    vec = TfidfVectorizer(max_features=300, token_pattern=r"[A-Za-z0-9\-]+", lowercase=True)
    X_tr_t = vec.fit_transform(_txt(tr_df)).toarray()

    def _pack(d: pd.DataFrame, t_mat: np.ndarray) -> np.ndarray:
        dom = np.column_stack([(d["tax_domain"] == dm).astype(float).to_numpy() for dm in DOMAINS])
        ll = np.log(d["length"].astype(float).to_numpy())[:, None]
        return np.hstack([t_mat, dom, ll])

    outs = [_pack(tr_df, X_tr_t)]
    for od in other_dfs:
        outs.append(_pack(od, vec.transform(_txt(od)).toarray()))
    return outs


def feature_span_fraction(df: pd.DataFrame, col: str, kind: str) -> np.ndarray:
    fracs = np.zeros(len(df), dtype=np.float64)
    for i, (cell, L) in enumerate(zip(df[col], df["length"].astype(int))):
        spans = parse_spans_generic(cell, kind, L)
        total = sum(b - a + 1 for a, b in spans)
        fracs[i] = total / max(1, L)
    return fracs


def bleed_tier(auc: float) -> str:
    if auc <= 0.60:
        return "acceptable_le_0.60"
    if auc <= 0.70:
        return "moderate_0.60_0.70"
    return "specificity_failure_gt_0.70"


def paired_two_sided_p(diffs: np.ndarray) -> float:
    p_pos = float(np.mean(diffs >= 0.0))
    p_neg = float(np.mean(diffs <= 0.0))
    return max(1.0 / (len(diffs) + 1.0), min(1.0, 2.0 * min(p_pos, p_neg)))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, (m / (rank + 1.0)) * pvals[idx])
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj.tolist()


def classify_delta(auc_m: float, auc_c: float, diff_boot: np.ndarray) -> dict:
    d_pt = auc_m - auc_c
    ci95_lo, ci95_hi = float(np.percentile(diff_boot, 2.5)), float(np.percentile(diff_boot, 97.5))
    ci90_lo, ci90_hi = float(np.percentile(diff_boot, 5.0)), float(np.percentile(diff_boot, 95.0))
    tost_005 = (ci90_lo >= -0.005) and (ci90_hi <= 0.005)
    tost_010 = (ci90_lo >= -0.010) and (ci90_hi <= 0.010)
    tost_020 = (ci90_lo >= -0.020) and (ci90_hi <= 0.020)
    rel_err = ((1.0 - auc_m) / max(1e-9, 1.0 - auc_c)) if auc_c < 0.99 else None
    meaningful = (d_pt >= 0.02 and ci95_lo > 0.005) or (rel_err is not None and rel_err <= 0.70)
    if tost_010:
        verdict = "equivalent_to_context_TOST_0.01"
    elif meaningful:
        verdict = "meaningful_advantage_over_context"
    else:
        verdict = "inconclusive_modest_gap"
    return {
        "delta_point": round(d_pt, 6),
        "ci95_low": round(ci95_lo, 6),
        "ci95_high": round(ci95_hi, 6),
        "ci90_low": round(ci90_lo, 6),
        "ci90_high": round(ci90_hi, 6),
        "p_two_sided": round(paired_two_sided_p(diff_boot), 6),
        "rel_error_ratio": round(rel_err, 4) if rel_err is not None else None,
        "tost_0.005": bool(tost_005),
        "tost_0.01": bool(tost_010),
        "tost_0.02": bool(tost_020),
        "meaningful_adv": bool(meaningful),
        "verdict": verdict,
    }


def compute_mdl_online(X: np.ndarray, y: np.ndarray, alpha: float, seed: int = 42) -> float:
    """Voita & Titov online codelength (bits) over cluster-ordered doubling blocks."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    X_s, y_s = X[idx], y[idx]
    n = len(y_s)
    fracs = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.0]
    cuts = sorted(set(max(10, int(round(f * n))) for f in fracs))
    # First block uniform coding: t0 * log2(2) = t0 bits
    total_bits = float(cuts[0]) * 1.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        if len(np.unique(y_s[:a])) < 2:
            total_bits += float(b - a)
            continue
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=alpha, l1_ratio=0.0, max_iter=1000, class_weight="balanced")),
        ])
        pipe.fit(X_s[:a], y_s[:a])
        probs = np.clip(pipe.predict_proba(X_s[a:b]), 1e-7, 1.0 - 1e-7)
        ll_nats = log_loss(y_s[a:b], probs, labels=[0, 1], normalize=False)
        total_bits += float(ll_nats / math.log(2.0))
    return round(total_bits, 2)


def conditional_1d_match(pos_df: pd.DataFrame, neg_df: pd.DataFrame, cov_col: str, cov_caliper: float, len_caliper: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic greedy 1:1 matching within tax_domain on both log(length) and one extra covariate."""
    p = pos_df.copy().reset_index(drop=True)
    n = neg_df.copy().reset_index(drop=True)
    p["_ll"] = np.log(p["length"].astype(float))
    n["_ll"] = np.log(n["length"].astype(float))
    sel_p, sel_n = [], []
    for dom in DOMAINS:
        pd_ = p[p["tax_domain"] == dom].sort_values([cov_col, "_ll", "accession"])
        nd_ = n[n["tax_domain"] == dom].sort_values([cov_col, "_ll", "accession"])
        if len(pd_) == 0 or len(nd_) == 0:
            continue
        p_ll = pd_["_ll"].to_numpy()
        n_ll = nd_["_ll"].to_numpy()
        p_cv = pd_[cov_col].to_numpy(dtype=float)
        n_cv = nd_[cov_col].to_numpy(dtype=float)
        pi = pd_.index.to_numpy()
        ni = nd_.index.to_numpy()
        used = np.zeros(len(nd_), dtype=bool)
        for i in range(len(pd_)):
            ok = (~used) & (np.abs(n_ll - p_ll[i]) <= len_caliper) & (np.abs(n_cv - p_cv[i]) <= cov_caliper)
            cand = np.where(ok)[0]
            if len(cand) == 0:
                continue
            dist = (np.abs(n_ll[cand] - p_ll[i]) / len_caliper) + (np.abs(n_cv[cand] - p_cv[i]) / cov_caliper)
            j = int(cand[np.argmin(dist)])
            used[j] = True
            sel_p.append(int(pi[i]))
            sel_n.append(int(ni[j]))
    return p.loc[sel_p].drop(columns=["_ll"]).reset_index(drop=True), n.loc[sel_n].drop(columns=["_ll"]).reset_index(drop=True)


def run_feature_tier_bundle(feat_kind: str, tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame, other_val_df: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Build exact 4-tier feature arrays (Floor, Motif, Context, Skyline) for a single feature."""
    dfs = [tr_df, va_df, te_df, other_val_df]
    floors = [make_floor_features(d["sequence"].tolist()) for d in dfs]
    if feat_kind == "CARBOHYD_Nlinked":
        mc = [make_carbohyd_motif_and_context(d["sequence"].tolist()) for d in dfs]
        motifs = [x[0] for x in mc]
        contexts = [x[1] for x in mc]
    elif feat_kind == "COILED":
        mc = [make_coiled_motif_and_context(d["sequence"].tolist()) for d in dfs]
        motifs = [x[0] for x in mc]
        contexts = [x[1] for x in mc]
    elif feat_kind in ("TM", "SP"):
        motifs = [make_hydro_window_features(d["sequence"].tolist()) for d in dfs]
        contexts = [np.hstack([motifs[i], floors[i]]) for i in range(4)]
    else:
        raise ValueError(feat_kind)
    skylines = make_skyline_features(tr_df, [va_df, te_df, other_val_df])
    return {
        "Floor": {"tr": floors[0], "va": floors[1], "te": floors[2], "ov": floors[3]},
        "Motif": {"tr": motifs[0], "va": motifs[1], "te": motifs[2], "ov": motifs[3]},
        "Context": {"tr": contexts[0], "va": contexts[1], "te": contexts[2], "ov": contexts[3]},
        "Skyline": {"tr": skylines[0], "va": skylines[1], "te": skylines[2], "ov": skylines[3]},
    }


def eval_residue_probe(feat_name: str) -> dict:
    with h5py.File(EXT_RES_H5, "r") as hf:
        g = hf[feat_name]
        X = g["X"][:]
        y = g["y"][:].astype(int)
        sp = g["split"][:]
        clu = np.array([c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in g["cluster_id"][:]])
    tr_m = sp == 0
    te_m = sp == 2
    draws = exp.cluster_bootstrap_indices(clu[te_m], y[te_m], N_BOOT, MAIN_SEED)
    res = exp.run_probe(X[tr_m], y[tr_m], clu[tr_m], X[te_m], y[te_m], seed=MAIN_SEED, draws=draws)
    return {
        "feature": feat_name,
        "n_tokens_tr": int(tr_m.sum()),
        "n_tokens_te": int(te_m.sum()),
        "residue_test_auroc": round(float(res["auroc"]), 4),
        "ci_low": round(float(res["ci_low"]), 4),
        "ci_high": round(float(res["ci_high"]), 4),
        "best_alpha": float(res["best_alpha"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads(EXT_SPLITS.read_text(encoding="utf-8"))
    meta_df = pd.read_csv(OUT_META := EXT_META, sep="\t", low_memory=False)
    by_acc = meta_df.set_index("accession")

    # Precompute conditional-bleed matching covariates on meta_df
    _, _, seq_dens = make_carbohyd_motif_and_context(meta_df["sequence"].tolist())
    hydro_all = make_hydro_window_features(meta_df["sequence"].tolist())
    meta_df["sequon_density"] = seq_dens
    meta_df["hcore9"] = hydro_all[:, 5]
    by_acc = meta_df.set_index("accession")

    # Load all L8 embeddings once (strict physical split files)
    def _load_h5_dict(path) -> dict[str, np.ndarray]:
        with h5py.File(path, "r") as hf:
            accs = [a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]]
            embs = hf["embeddings"][:, 0, :]
            return {a: v for a, v in zip(accs, embs)}

    dev_emb = _load_h5_dict(EXT_DEV_H5)
    test_emb = _load_h5_dict(EXT_TEST_H5)

    def _get_X(accs: list[str], source: str) -> np.ndarray:
        lut = dev_emb if source == "dev" else test_emb
        return np.stack([lut[a] for a in accs], axis=0).astype(np.float32)

    primary_rows = []
    bleed_rows = []
    ctrl_rows = []
    report: dict = {"osf_url": splits["osf_url"], "osf_timestamp_utc": splits["osf_timestamp_utc"], "pairs": {}}

    pair_specs = [
        ("CARBOHYD_Nlinked_x_SP", "CARBOHYD_Nlinked", "SP", "Glycosylation_Nlinked", "Signal peptide", True),
        ("COILED_x_TM", "COILED", "TM", "Coiled_coil", "Transmembrane", False),
    ]

    for pair_name, fA, fB, colA, colB, is_primary in pair_specs:
        ps = splits["pairs"][pair_name]
        ms = ps["main_split"]
        pair_rep: dict = {"role": "primary" if is_primary else "secondary", "match_meta": ps["test_AB_match_meta"], "probes": {}}

        te_pos_accs = ps["test_AB_matched_pos"]
        te_neg_accs = ps["test_AB_matched_neg"]
        te_accs = te_pos_accs + te_neg_accs
        te_df = by_acc.loc[te_accs].reset_index()
        y_te = np.concatenate([np.ones(len(te_pos_accs), dtype=int), np.zeros(len(te_neg_accs), dtype=int)])
        g_te = te_df["cluster_id"].to_numpy()
        X_m_te = _get_X(te_accs, "test")
        draws_te = exp.cluster_bootstrap_indices(g_te, y_te, N_BOOT, MAIN_SEED)

        # Opposing single-feature val sets
        A_va_df = by_acc.loc[ms["A_val"]].reset_index()
        B_va_df = by_acc.loc[ms["B_val"]].reset_index()
        N_va_df = by_acc.loc[ms["N_val"]].reset_index()
        te_ab_only_df = by_acc.loc[te_pos_accs].reset_index()

        for p_lbl, fname, fcol, tr_pos_k, va_pos_k, opp_va_df, opp_lbl in (
            ("A", fA, colA, "A_train", "A_val", B_va_df, fB),
            ("B", fB, colB, "B_train", "B_val", A_va_df, fA),
        ):
            tr_pos_df = by_acc.loc[ms[tr_pos_k]].reset_index()
            tr_neg_df = by_acc.loc[ms["N_train"]].reset_index()
            tr_df = pd.concat([tr_pos_df, tr_neg_df], ignore_index=True)
            y_tr = np.concatenate([np.ones(len(tr_pos_df), dtype=int), np.zeros(len(tr_neg_df), dtype=int)])
            g_tr = tr_df["cluster_id"].to_numpy()
            X_m_tr = _get_X(tr_df["accession"].tolist(), "dev")

            va_pos_df = by_acc.loc[ms[va_pos_k]].reset_index()
            va_df = pd.concat([va_pos_df, N_va_df], ignore_index=True)
            y_va = np.concatenate([np.ones(len(va_pos_df), dtype=int), np.zeros(len(N_va_df), dtype=int)])
            g_va = va_df["cluster_id"].to_numpy()
            X_m_va = _get_X(va_df["accession"].tolist(), "dev")
            X_m_ov = _get_X(opp_va_df["accession"].tolist(), "dev")

            # Train MAIN L8 probe on trainval -> evaluate val & ONCE on test_AB
            r_main = exp.run_probe(X_m_tr, y_tr, g_tr, X_m_te, y_te, seed=MAIN_SEED, draws=draws_te)
            pipe_m = r_main["pipe"]
            thr_m = float(r_main["threshold"])
            s_m_te = pipe_m.predict_proba(X_m_te)[:, 1]
            s_m_va = pipe_m.predict_proba(X_m_va)[:, 1]
            s_m_ov = pipe_m.predict_proba(X_m_ov)[:, 1]
            s_m_nva = s_m_va[len(va_pos_df) :]
            b_m_te = r_main["boots"]

            # 4-tier baselines
            tiers = run_feature_tier_bundle(fname, tr_df, va_df, te_df, opp_va_df)
            tier_res: dict[str, dict] = {}
            for tname in ("Floor", "Motif", "Context", "Skyline"):
                td = tiers[tname]
                rt = exp.run_probe(td["tr"], y_tr, g_tr, td["te"], y_te, seed=MAIN_SEED, draws=draws_te)
                st_te = rt["pipe"].predict_proba(td["te"])[:, 1]
                diff_b = b_m_te - rt["boots"]
                cls = classify_delta(float(r_main["auroc"]), float(rt["auroc"]), diff_b)
                tier_res[tname] = {
                    "auroc": round(float(rt["auroc"]), 6),
                    "ci_low": round(float(rt["ci_low"]), 6),
                    "ci_high": round(float(rt["ci_high"]), 6),
                    "auprc": round(float(rt["auprc"]), 6),
                    "tpr_1fpr": round(float(rt["tpr_1fpr"]), 6),
                    "best_alpha": float(rt["best_alpha"]),
                    "val_auroc": round(float(roc_auc_score(y_va, rt["pipe"].predict_proba(td["va"])[:, 1])), 6),
                    "vs_main": cls,
                    "_pipe": rt["pipe"],
                    "_scores_te": st_te,
                    "_boots_te": rt["boots"],
                }

            ctx_info = tier_res["Context"]
            primary_rows.append({
                "pair": pair_name,
                "role": "primary" if is_primary else "secondary",
                "probe": p_lbl,
                "feature": fname,
                "n_pos_test": len(te_pos_accs),
                "n_neg_test": len(te_neg_accs),
                "main_val_auroc": round(float(roc_auc_score(y_va, s_m_va)), 4),
                "main_test_auroc": round(float(r_main["auroc"]), 4),
                "main_ci95_lo": round(float(r_main["ci_low"]), 4),
                "main_ci95_hi": round(float(r_main["ci_high"]), 4),
                "main_auprc": round(float(r_main["auprc"]), 4),
                "main_tpr1fpr": round(float(r_main["tpr_1fpr"]), 4),
                "main_alpha": float(r_main["best_alpha"]),
                "main_thr": round(thr_m, 3),
                "floor_auroc": round(tier_res["Floor"]["auroc"], 4),
                "motif_auroc": round(tier_res["Motif"]["auroc"], 4),
                "context_auroc": round(ctx_info["auroc"], 4),
                "skyline_auroc": round(tier_res["Skyline"]["auroc"], 4),
                "delta_vs_context": round(ctx_info["vs_main"]["delta_point"], 4),
                "d_ci95_lo": round(ctx_info["vs_main"]["ci95_low"], 4),
                "d_ci95_hi": round(ctx_info["vs_main"]["ci95_high"], 4),
                "d_ci90_lo": round(ctx_info["vs_main"]["ci90_low"], 4),
                "d_ci90_hi": round(ctx_info["vs_main"]["ci90_high"], 4),
                "p_two_sided_raw": ctx_info["vs_main"]["p_two_sided"],
                "tost_0.005": ctx_info["vs_main"]["tost_0.005"],
                "tost_0.01": ctx_info["vs_main"]["tost_0.01"],
                "tost_0.02": ctx_info["vs_main"]["tost_0.02"],
                "rel_error_ratio": ctx_info["vs_main"]["rel_error_ratio"],
                "verdict": ctx_info["vs_main"]["verdict"],
            })

            # Bleed: opposing single-feature vs Neither_val
            y_bl = np.concatenate([np.ones(len(opp_va_df), dtype=int), np.zeros(len(N_va_df), dtype=int)])
            s_bl = np.concatenate([s_m_ov, s_m_nva])
            g_bl = np.concatenate([opp_va_df["cluster_id"].to_numpy(), N_va_df["cluster_id"].to_numpy()])
            draws_bl = exp.cluster_bootstrap_indices(g_bl, y_bl, N_BOOT, MAIN_SEED)
            bl_b = exp.boot_metrics(y_bl, s_bl, draws_bl)
            bl_auc = float(roc_auc_score(y_bl, s_bl))
            bleed_rows.append({
                "pair": pair_name, "probe": p_lbl, "feature": fname, "test": "raw_bleed_other_vs_Nval",
                "n_pos": len(opp_va_df), "n_neg": len(N_va_df),
                "auroc": round(bl_auc, 4),
                "ci95_lo": round(float(np.percentile(bl_b, 2.5)), 4),
                "ci95_hi": round(float(np.percentile(bl_b, 97.5)), 4),
                "pos_gt_thr_pct": round(100.0 * float(np.mean(s_m_ov >= thr_m)), 2),
                "tier": bleed_tier(bl_auc),
            })

            # Mandatory Conditional Bleed for CARBOHYD_Nlinked x SP
            if pair_name == "CARBOHYD_Nlinked_x_SP":
                cov_c, cov_cal = ("sequon_density", 0.002) if p_lbl == "A" else ("hcore9", 0.50)
                cp_df, cn_df = conditional_1d_match(opp_va_df, N_va_df, cov_c, cov_cal, 0.15)
                if len(cp_df) >= 20:
                    s_cp = pipe_m.predict_proba(_get_X(cp_df["accession"].tolist(), "dev"))[:, 1]
                    s_cn = pipe_m.predict_proba(_get_X(cn_df["accession"].tolist(), "dev"))[:, 1]
                    y_cb = np.concatenate([np.ones(len(cp_df), dtype=int), np.zeros(len(cn_df), dtype=int)])
                    s_cb = np.concatenate([s_cp, s_cn])
                    g_cb = np.concatenate([cp_df["cluster_id"].to_numpy(), cn_df["cluster_id"].to_numpy()])
                    dr_cb = exp.cluster_bootstrap_indices(g_cb, y_cb, N_BOOT, MAIN_SEED)
                    cb_b = exp.boot_metrics(y_cb, s_cb, dr_cb)
                    cb_auc = float(roc_auc_score(y_cb, s_cb))
                    bleed_rows.append({
                        "pair": pair_name, "probe": p_lbl, "feature": fname, "test": f"conditional_bleed_match_{cov_c}",
                        "n_pos": len(cp_df), "n_neg": len(cn_df),
                        "auroc": round(cb_auc, 4),
                        "ci95_lo": round(float(np.percentile(cb_b, 2.5)), 4),
                        "ci95_hi": round(float(np.percentile(cb_b, 97.5)), 4),
                        "pos_gt_thr_pct": round(100.0 * float(np.mean(s_cp >= thr_m)), 2),
                        "tier": bleed_tier(cb_auc),
                    })

            # Opposing-class: AB vs opposing single-feature (unmatched + optimal 50/50)
            s_ab_m = s_m_te[: len(te_pos_accs)]
            s_ab_c = ctx_info["_scores_te"][: len(te_pos_accs)]
            s_ov_c = ctx_info["_pipe"].predict_proba(tiers["Context"]["ov"])[:, 1]
            for tag, p_df, n_df, sp_m, sn_m, sp_c, sn_c in (
                ("opposing_AB_vs_other_unmatched", te_ab_only_df, opp_va_df, s_ab_m, s_m_ov, s_ab_c, s_ov_c),
                ("opposing_AB_vs_other_opt50", *optimal_1d_caliper_match(te_ab_only_df, opp_va_df, 0.15)[:2], None, None, None, None),
            ):
                if sp_m is None:
                    p_accs = p_df["accession"].tolist()
                    n_accs = n_df["accession"].tolist()
                    sp_m = pipe_m.predict_proba(_get_X(p_accs, "test"))[:, 1]
                    sn_m = pipe_m.predict_proba(_get_X(n_accs, "dev"))[:, 1]
                    if fname == "CARBOHYD_Nlinked":
                        _, cp_c, _ = make_carbohyd_motif_and_context(p_df["sequence"].tolist())
                        _, cn_c, _ = make_carbohyd_motif_and_context(n_df["sequence"].tolist())
                    elif fname == "COILED":
                        _, cp_c = make_coiled_motif_and_context(p_df["sequence"].tolist())
                        _, cn_c = make_coiled_motif_and_context(n_df["sequence"].tolist())
                    else:
                        cp_c = np.hstack([make_hydro_window_features(p_df["sequence"].tolist()), make_floor_features(p_df["sequence"].tolist())])
                        cn_c = np.hstack([make_hydro_window_features(n_df["sequence"].tolist()), make_floor_features(n_df["sequence"].tolist())])
                    sp_c = ctx_info["_pipe"].predict_proba(cp_c)[:, 1]
                    sn_c = ctx_info["_pipe"].predict_proba(cn_c)[:, 1]
                yo = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
                go = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
                dro = exp.cluster_bootstrap_indices(go, yo, N_BOOT, MAIN_SEED)
                om_b = exp.boot_metrics(yo, np.concatenate([sp_m, sn_m]), dro)
                oc_b = exp.boot_metrics(yo, np.concatenate([sp_c, sn_c]), dro)
                oa_m = float(roc_auc_score(yo, np.concatenate([sp_m, sn_m])))
                oa_c = float(roc_auc_score(yo, np.concatenate([sp_c, sn_c])))
                bleed_rows.append({
                    "pair": pair_name, "probe": p_lbl, "feature": fname, "test": tag,
                    "n_pos": len(p_df), "n_neg": len(n_df),
                    "auroc": round(oa_m, 4),
                    "ci95_lo": round(float(np.percentile(om_b, 2.5)), 4),
                    "ci95_hi": round(float(np.percentile(om_b, 97.5)), 4),
                    "pos_gt_thr_pct": round(100.0 * float(np.mean(sp_m >= thr_m)), 2),
                    "tier": f"ctx={oa_c:.4f}; Δ={oa_m-oa_c:+.4f}",
                })

            # ECO:0000269 high-confidence subset (directional consistency ONLY)
            if is_primary and "eco269_subset" in ps:
                ep = ps["eco269_subset"]
                ep_accs = ep["pos_accs"] + ep["neg_accs"]
                idx_map_te = {a: i for i, a in enumerate(te_accs)}
                eidx = np.array([idx_map_te[a] for a in ep_accs])
                ye = y_te[eidx]
                ea_m = float(roc_auc_score(ye, s_m_te[eidx]))
                ea_c = float(roc_auc_score(ye, ctx_info["_scores_te"][eidx]))
                full_sign = 1 if ctx_info["vs_main"]["delta_point"] >= 0 else -1
                eco_sign = 1 if (ea_m - ea_c) >= 0 else -1
                ctrl_rows.append({
                    "pair": pair_name, "probe": p_lbl, "control": "ECO269_high_conf_directional_only",
                    "value": round(ea_m, 4), "ref_or_ctx": round(ea_c, 4),
                    "delta": round(ea_m - ea_c, 4),
                    "note": f"n={len(ep['pos_accs'])}/side; sign_match={full_sign==eco_sign} (NO TOST 0.01 claim)",
                })

            # Span-fraction covariate-adjusted probe (trainval -> test_AB)
            sf_tr = feature_span_fraction(tr_df, fcol, fname)[:, None]
            sf_te = feature_span_fraction(te_df, fcol, fname)[:, None]
            X_sf_tr = np.hstack([X_m_tr, sf_tr])
            X_sf_te = np.hstack([X_m_te, sf_te])
            r_sf = exp.run_probe(X_sf_tr, y_tr, g_tr, X_sf_te, y_te, seed=MAIN_SEED, alpha_grid=[float(r_main["best_alpha"])])
            ctrl_rows.append({
                "pair": pair_name, "probe": p_lbl, "control": "span_frac_adjusted_probe",
                "value": round(float(r_sf["auroc"]), 4), "ref_or_ctx": round(float(r_main["auroc"]), 4),
                "delta": round(float(r_sf["auroc"]) - float(r_main["auroc"]), 4),
                "note": f"mean_span_frac_pos_tr={float(sf_tr[:len(tr_pos_df)].mean()):.4f}",
            })

            # Residue-level secondary probe (from ext_residue_L8.h5)
            rp = eval_residue_probe(fname)
            ctrl_rows.append({
                "pair": pair_name, "probe": p_lbl, "control": "residue_level_L8_probe",
                "value": rp["residue_test_auroc"], "ref_or_ctx": round(float(r_main["auroc"]), 4),
                "delta": round(rp["residue_test_auroc"] - float(r_main["auroc"]), 4),
                "note": f"CI=[{rp['ci_low']:.4f},{rp['ci_high']:.4f}], n_tok_te={rp['n_tokens_te']}",
            })

            # 200-perm cluster-level selectivity & label-shuffle control (fast fixed alpha)
            rng_p = np.random.default_rng(MAIN_SEED + (0 if p_lbl == "A" else 100))
            sc_m = StandardScaler().fit(X_m_tr)
            X_tr_z = sc_m.transform(X_m_tr)
            X_va_z = sc_m.transform(X_m_va)
            perm_aucs = []
            for _ in range(200):
                yp = rng_p.permutation(y_tr)
                clf_p = LogisticRegression(alpha=float(r_main["best_alpha"]), l1_ratio=0.0, max_iter=300, class_weight="balanced")
                clf_p.fit(X_tr_z, yp)
                perm_aucs.append(float(roc_auc_score(y_va, clf_p.predict_proba(X_va_z)[:, 1])))
            val_true_auc = float(roc_auc_score(y_va, s_m_va))
            ctrl_rows.append({
                "pair": pair_name, "probe": p_lbl, "control": "perm200_selectivity",
                "value": round(val_true_auc - float(np.mean(perm_aucs)), 4), "ref_or_ctx": round(float(np.mean(perm_aucs)), 4),
                "delta": round(float(np.std(perm_aucs, ddof=1)), 4),
                "note": f"val_true={val_true_auc:.4f}, perm_max={max(perm_aucs):.4f}",
            })

            # 5-seed stability on test_AB
            seed_aucs = []
            for s in SEEDS:
                sp_s = ps["seed_splits"][str(s)]
                s_tr_accs = sp_s[tr_pos_k] + sp_s["N_train"]
                y_s = np.concatenate([np.ones(len(sp_s[tr_pos_k]), dtype=int), np.zeros(len(sp_s["N_train"]), dtype=int)])
                clf_s = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(alpha=float(r_main["best_alpha"]), l1_ratio=0.0, max_iter=2000, class_weight="balanced")),
                ])
                clf_s.fit(_get_X(s_tr_accs, "dev"), y_s)
                seed_aucs.append(float(roc_auc_score(y_te, clf_s.predict_proba(X_m_te)[:, 1])))
            ctrl_rows.append({
                "pair": pair_name, "probe": p_lbl, "control": "five_seed_test_AB",
                "value": round(float(np.mean(seed_aucs)), 4), "ref_or_ctx": round(float(np.std(seed_aucs, ddof=1)), 4),
                "delta": round(max(seed_aucs) - min(seed_aucs), 4),
                "note": "seeds=" + ",".join(f"{v:.4f}" for v in seed_aucs),
            })

            # MDL online codelength (bits): ESM-2 L8 vs Context
            mdl_m = compute_mdl_online(X_m_tr, y_tr, float(r_main["best_alpha"]), seed=MAIN_SEED)
            mdl_c = compute_mdl_online(tiers["Context"]["tr"], y_tr, float(ctx_info["best_alpha"]), seed=MAIN_SEED)
            ctrl_rows.append({
                "pair": pair_name, "probe": p_lbl, "control": "MDL_online_bits_vs_Context",
                "value": mdl_m, "ref_or_ctx": mdl_c,
                "delta": round(mdl_m - mdl_c, 2),
                "note": f"ratio={mdl_m/max(1.0,mdl_c):.3f} (<1 = ESM-2 simpler/better)",
            })

            # Clean non-serializable objects before saving report
            pair_rep["probes"][p_lbl] = {
                "feature": fname,
                "main_test_auroc": float(r_main["auroc"]),
                "main_ci95": [float(r_main["ci_low"]), float(r_main["ci_high"])],
                "tiers": {tn: {k: v for k, v in tv.items() if not k.startswith("_")} for tn, tv in tier_res.items()},
            }
            print(f"[GRAD] {pair_name} P{p_lbl} ({fname:16s}) | MAIN={r_main['auroc']:.4f} | Floor={tier_res['Floor']['auroc']:.4f} Motif={tier_res['Motif']['auroc']:.4f} Ctx={ctx_info['auroc']:.4f} Sky={tier_res['Skyline']['auroc']:.4f} | Δ={ctx_info['vs_main']['delta_point']:+.4f} [{ctx_info['vs_main']['ci90_low']:+.4f},{ctx_info['vs_main']['ci90_high']:+.4f}] -> {ctx_info['vs_main']['verdict']}")

        # Mandatory 5-fold cluster-level CV sensitivity analysis for COILED x TM
        if pair_name == "COILED_x_TM":
            fmap = ps["cv5_fold_map"]
            cv_accs = sorted(fmap.keys())
            cv_df = by_acc.loc[cv_accs].reset_index()
            all_emb = {**dev_emb, **test_emb}
            X_cv_m = np.stack([all_emb[a] for a in cv_accs], axis=0).astype(np.float32)
            folds = np.array([fmap[a] for a in cv_accs], dtype=int)
            for p_lbl, fname, pos_col, opp_col in (("A", "COILED", "has_coiled", "has_tm"), ("B", "TM", "has_tm", "has_coiled")):
                if fname == "COILED":
                    _, X_cv_c = make_coiled_motif_and_context(cv_df["sequence"].tolist())
                else:
                    X_cv_c = np.hstack([make_hydro_window_features(cv_df["sequence"].tolist()), make_floor_features(cv_df["sequence"].tolist())])
                pos_b = cv_df[pos_col].to_numpy(dtype=bool)
                opp_b = cv_df[opp_col].to_numpy(dtype=bool)
                tr_mask_all = (pos_b & ~opp_b) | (~pos_b & ~opp_b)
                ev_mask_all = (pos_b & opp_b) | (~pos_b & ~opp_b)
                oof_m = np.full(len(cv_df), np.nan)
                oof_c = np.full(len(cv_df), np.nan)
                for fk in range(5):
                    tr_idx = np.where((folds != fk) & tr_mask_all)[0]
                    ev_idx = np.where((folds == fk) & ev_mask_all)[0]
                    y_fk = pos_b[tr_idx].astype(int)
                    pm = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(alpha=100.0, l1_ratio=0.0, max_iter=2000, class_weight="balanced"))])
                    pc = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=2000, class_weight="balanced"))])
                    pm.fit(X_cv_m[tr_idx], y_fk)
                    pc.fit(X_cv_c[tr_idx], y_fk)
                    oof_m[ev_idx] = pm.predict_proba(X_cv_m[ev_idx])[:, 1]
                    oof_c[ev_idx] = pc.predict_proba(X_cv_c[ev_idx])[:, 1]
                valid = ~np.isnan(oof_m)
                yv = pos_b[valid].astype(int)
                am = float(roc_auc_score(yv, oof_m[valid]))
                ac = float(roc_auc_score(yv, oof_c[valid]))
                ctrl_rows.append({
                    "pair": pair_name, "probe": p_lbl, "control": "CV5_cluster_sensitivity_AB_vs_Neither",
                    "value": round(am, 4), "ref_or_ctx": round(ac, 4),
                    "delta": round(am - ac, 4),
                    "note": f"n_AB={int((pos_b & opp_b).sum())}, n_N={int((~pos_b & ~opp_b).sum())} (unconditional sensitivity)",
                })
                print(f"[CV5] {pair_name} P{p_lbl} ({fname}): MAIN={am:.4f} vs Context={ac:.4f} | Δ={am-ac:+.4f}")

        report["pairs"][pair_name] = pair_rep

    # Holm-Bonferroni across the 4 primary confirmatory tests
    p_raw = [r["p_two_sided_raw"] for r in primary_rows]
    p_holm = holm_adjust(p_raw)
    for row, ph in zip(primary_rows, p_holm):
        row["p_holm_4tests"] = round(ph, 6)

    # Save CSVs & JSON
    pd.DataFrame(primary_rows).to_csv(OUT_DIR / "gradient_primary_summary.csv", index=False)
    pd.DataFrame(bleed_rows).to_csv(OUT_DIR / "gradient_bleed_and_conditional.csv", index=False)
    pd.DataFrame(ctrl_rows).to_csv(OUT_DIR / "gradient_controls_and_sensitivity.csv", index=False)
    report["primary_summary"] = primary_rows
    (OUT_DIR / "gradient_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== STEP 3 PRIMARY SUMMARY ===")
    print(pd.DataFrame(primary_rows)[["pair", "probe", "feature", "main_test_auroc", "motif_auroc", "context_auroc", "delta_vs_context", "d_ci90_lo", "d_ci90_hi", "p_holm_4tests", "verdict"]].to_string(index=False))
    print("\n=== STEP 3 BLEED & CONDITIONAL ===")
    print(pd.DataFrame(bleed_rows)[["pair", "probe", "test", "n_pos", "n_neg", "auroc", "pos_gt_thr_pct", "tier"]].to_string(index=False))
    print(f"\n[OK] Saved all Step 3 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
