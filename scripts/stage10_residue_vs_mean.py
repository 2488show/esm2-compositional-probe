"""Stage 10 Task 4 [2.1]: Residue-Level Linear Probe vs Sequence Mean-Pooling on TM x SP.

Two modes:
  - `--gpu-extract`: runs on Colab T4 (or local MPS) using truncated ESM-2 650M L8 (exact 0.000e+00 parity).
    1) Samples 600 pos + 600 neg proteins from main.trainval (seed=42; zero overlap with val/test).
       Extracts per-residue L8 embeddings for annotated TM/SP spans vs non-span tokens.
    2) Trains residue-level L2 logistic probes (w_res_TM, w_res_SP) via 5-fold StratifiedGroupKFold
       over alpha in {0.01..10000}.
    3) Streams truncated L8 forward on all val_holdout (1,500) and test_AB (2,158) sequences, computing
       per-protein residue-score aggregations: res_max, res_top15_mean, res_top25_mean, res_mean.
       Saves compact scalar CSV (< 1 MB) and residue_probe_meta.json.
  - `--eval`: runs locally, comparing residue-level aggregations vs sequence mean-pooling (alpha<=100 & alpha=1000)
    and B8_hydro_window across E1 (opposing 50/50 + unmatched), E3 (AB vs Neither full + 50/50), and
    cross-feature bleed (2,000 paired cluster-bootstrap draws).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import config_models as cm
import experiment as exp
from embed import load_h5_aligned
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features
from stage8_wave5_polish import _optimal_1d_caliper_match

OUT_DIR = config.RESULTS_DIR / "stage10_residue_vs_mean"
SCORES_CSV = OUT_DIR / "protein_residue_scores.csv"
META_JSON = OUT_DIR / "residue_probe_meta.json"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
N_SAMPLE_PER_CLASS = 600
MAX_SPAN_TOKS = 40
MAX_NONSPAN_TOKS = 20
ALPHA_GRID = list(cm.T5_ALPHA_GRID)


def _sample_pos_neg_tokens(h_seq: np.ndarray, spans: list[tuple[int, int]], rng: np.random.Generator, is_pos: bool) -> tuple[np.ndarray, np.ndarray]:
    n = h_seq.shape[0]
    if is_pos:
        m = np.zeros(n, dtype=bool)
        for a, b in exp._merge_spans(spans):
            m[max(0, a - 1) : min(n, b)] = True
        in_idx = np.where(m)[0]
        out_idx = np.where(~m)[0]
        if len(in_idx) > MAX_SPAN_TOKS:
            in_idx = rng.choice(in_idx, size=MAX_SPAN_TOKS, replace=False)
        if len(out_idx) > MAX_NONSPAN_TOKS // 2:
            out_idx = rng.choice(out_idx, size=MAX_NONSPAN_TOKS // 2, replace=False)
        X = np.vstack([h_seq[in_idx], h_seq[out_idx]]) if len(in_idx) > 0 and len(out_idx) > 0 else (h_seq[in_idx] if len(in_idx) > 0 else h_seq[out_idx])
        y = np.concatenate([np.ones(len(in_idx), dtype=int), np.zeros(len(out_idx), dtype=int)])
        return X, y
    else:
        idx = np.arange(n)
        if n > MAX_NONSPAN_TOKS:
            idx = rng.choice(idx, size=MAX_NONSPAN_TOKS, replace=False)
        return h_seq[idx], np.zeros(len(idx), dtype=int)


def _agg_scores(tok_probs: np.ndarray) -> dict[str, float]:
    n = len(tok_probs)
    s_sorted = np.sort(tok_probs)[::-1]
    k15 = min(15, n)
    k25 = min(25, n)
    return {
        "res_max": float(s_sorted[0]),
        "res_top15_mean": float(s_sorted[:k15].mean()),
        "res_top25_mean": float(s_sorted[:k25].mean()),
        "res_mean": float(tok_probs.mean()),
        "res_p95": float(np.percentile(tok_probs, 95)),
    }


@torch.no_grad()
def _gpu_extract(args) -> None:
    from huggingface_hub import HfApi
    from transformers import AutoModel, AutoTokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    spec = config.ESM2_MODELS["650M"]
    repo, revision = spec["repo"], spec["revision"]
    if not args.no_verify_sha:
        assert HfApi().model_info(repo).sha == revision
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision).eval().to(device)

    dev_df, te_df, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])

    # Truncation parity check at L8
    test_seq = dev_df.iloc[0]["sequence"][:120]
    enc_chk = {k: v.to(device) for k, v in tok([test_seq], return_tensors="pt", padding=True, truncation=True, max_length=1024).items()}
    ref_h8 = model(**enc_chk, output_hidden_states=True).hidden_states[8].detach().clone()
    model.encoder.layer = model.encoder.layer[:8]
    model.encoder.emb_layer_norm_after = None
    if device == "mps":
        torch.mps.empty_cache()
    tr_h8 = model(**enc_chk, output_hidden_states=True).hidden_states[8].detach()
    trunc_diff = float((tr_h8 - ref_h8).abs().max().item())
    assert trunc_diff <= 1e-5, f"Truncated L8 mismatch: {trunc_diff}"
    print(f"[TRUNC] ESM-2 L8 parity verified on {device}: max_abs_diff={trunc_diff:.3e}")

    def _run_l8_batch(seqs: list[str]) -> list[np.ndarray]:
        enc = {k: v.to(device) for k, v in tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).items()}
        hs = model(**enc, output_hidden_states=True).hidden_states[8].float().cpu().numpy()
        out = []
        for i, s in enumerate(seqs):
            sl = min(len(s), 1022)
            out.append(hs[i, 1 : 1 + sl, :])  # strip <cls> and trailing <eos>/<pad>
        return out

    rng = np.random.default_rng(config.MAIN_SEED)
    res_probes: dict[str, dict] = {}
    bs = 16 if device == "cuda" else 8

    for probe, pos_grp, col_name, kw in (("A", "A_only", "Transmembrane", "TRANSMEM"), ("B", "B_only", "Signal peptide", "SIGNAL")):
        pos_df = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"] == pos_grp)].sort_values("accession")
        neg_df = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"] == "Neither")].sort_values("accession")
        p_idx = rng.choice(len(pos_df), size=min(N_SAMPLE_PER_CLASS, len(pos_df)), replace=False)
        n_idx = rng.choice(len(neg_df), size=min(N_SAMPLE_PER_CLASS, len(neg_df)), replace=False)
        samp_df = pd.concat([pos_df.iloc[p_idx], neg_df.iloc[n_idx]]).sort_values("length").reset_index(drop=True)

        Xs, ys, gs = [], [], []
        for st in range(0, len(samp_df), bs):
            b = samp_df.iloc[st : st + bs]
            hs_list = _run_l8_batch(b["sequence"].tolist())
            for h_seq, (_, row) in zip(hs_list, b.iterrows()):
                is_pos = (row["group"] == pos_grp)
                spans, _ = exp.parse_feature_spans(row[col_name], kw) if is_pos else ([], None)
                xi, yi = _sample_pos_neg_tokens(h_seq, spans, rng, is_pos)
                if len(yi) > 0:
                    Xs.append(xi)
                    ys.append(yi)
                    gs.append(np.full(len(yi), row["cluster_id"], dtype=object))
        X_tok = np.vstack(Xs).astype(np.float32)
        y_tok = np.concatenate(ys)
        g_tok = np.concatenate(gs)
        print(f"[TOK] Probe {probe}: {len(y_tok)} tokens (pos={y_tok.sum()}, neg={(y_tok==0).sum()}) from {len(samp_df)} trainval seqs")

        alpha, cv_auc, oof, _ = exp._select_alpha_and_oof(X_tok, y_tok, g_tok, ALPHA_GRID, seed=config.MAIN_SEED)
        res = exp.run_probe(X_tok, y_tok, g_tok, X_tok[:10], y_tok[:10], alpha_grid=[alpha], seed=config.MAIN_SEED)
        res_probes[probe] = {
            "pipe": res["pipe"], "best_alpha": float(alpha), "cv_tok_auroc": round(float(cv_auc), 6),
            "n_tokens": int(len(y_tok)), "n_pos_tokens": int(y_tok.sum()), "n_proteins": int(len(samp_df)),
        }
        print(f"[FIT] Residue Probe {probe}: alpha={alpha:g} | tok 5-fold CV AUROC={cv_auc:.5f}")

    # Also compute cos(w_mean_a100, w_res) for direct reference
    p_seq = joblib.load(S5_PROBES)
    cos_meta = {}
    for p in ("A", "B"):
        wm = p_seq[p]["pipe"].named_steps["clf"].coef_[0] / p_seq[p]["pipe"].named_steps["scaler"].scale_
        wr = res_probes[p]["pipe"].named_steps["clf"].coef_[0] / res_probes[p]["pipe"].named_steps["scaler"].scale_
        cos_meta[p] = round(float(np.dot(wm, wr) / max(1e-12, np.linalg.norm(wm) * np.linalg.norm(wr))), 4)

    # Stream val_holdout (1,500) and test_AB (2,158) once!
    va_df = dev_df[dev_df["accession"].isin(va_set)].copy()
    va_df["eval_split"] = "val_holdout"
    te_c = te_df.copy()
    te_c["eval_split"] = "test_AB"
    eval_df = pd.concat([va_df[["accession", "sequence", "eval_split", "group", "cluster_id"]], te_c[["accession", "sequence", "eval_split", "group", "cluster_id"]]]).reset_index(drop=True)
    eval_df["_len"] = eval_df["sequence"].str.len()
    eval_df = eval_df.sort_values("_len").reset_index(drop=True)

    score_rows = []
    t_inf = time.time()
    for st in range(0, len(eval_df), bs):
        b = eval_df.iloc[st : st + bs]
        hs_list = _run_l8_batch(b["sequence"].tolist())
        # Batch predict per protein
        lens = [len(h) for h in hs_list]
        X_cat = np.vstack(hs_list)
        probs_A = res_probes["A"]["pipe"].predict_proba(X_cat)[:, 1]
        probs_B = res_probes["B"]["pipe"].predict_proba(X_cat)[:, 1]
        off = 0
        for (_, row), ln in zip(b.iterrows(), lens):
            pa = _agg_scores(probs_A[off : off + ln])
            pb = _agg_scores(probs_B[off : off + ln])
            off += ln
            rec = {"accession": row["accession"], "eval_split": row["eval_split"], "group": row["group"], "cluster_id": row["cluster_id"]}
            for k, v in pa.items():
                rec[f"A_{k}"] = round(v, 6)
            for k, v in pb.items():
                rec[f"B_{k}"] = round(v, 6)
            score_rows.append(rec)
        if (st // bs) % 50 == 0:
            done_n = min(st + bs, len(eval_df))
            print(f"[STREAM] {done_n}/{len(eval_df)} ({done_n/max(1e-6, time.time()-t_inf):.1f} seq/s)", flush=True)

    pd.DataFrame(score_rows).to_csv(SCORES_CSV, index=False)
    # Save residue-probe thresholds from val_holdout single-feature vs Neither? NO — keep threshold strictly from OOF token or trainval!
    meta = {
        "device": device, "trunc_max_abs_diff": trunc_diff, "elapsed_sec": round(time.time() - t0, 1),
        "cos_w_mean_a100_vs_w_res": cos_meta,
        "probes": {p: {k: v for k, v in res_probes[p].items() if k != "pipe"} for p in ("A", "B")},
        "n_eval_rows": int(len(score_rows)),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    META_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved residue scores -> {SCORES_CSV} ({len(score_rows)} rows) in {meta['elapsed_sec']}s")


def _eval_local() -> None:
    assert SCORES_CSV.is_file(), f"Missing {SCORES_CSV}!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(SCORES_CSV).set_index("accession")
    dev_df, te_df, splits = _load_all_splits()
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])
    te_ab_accs = list(splits["test_AB"]["AB"])
    te_neg_accs = list(splits["test_AB"]["Neither_final_neg"])
    by_te = te_df.set_index("accession")

    ab_df = by_te.loc[te_ab_accs].reset_index()
    nte_df = by_te.loc[te_neg_accs].reset_index()
    nva_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "Neither")].sort_values("accession").reset_index(drop=True)
    opp_dfs = {
        "A": dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "B_only")].sort_values("accession").reset_index(drop=True),
        "B": dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == "A_only")].sort_values("accession").reset_index(drop=True),
    }

    esm_dev_h5, esm_te_h5, _, _ = _main_h5_paths()
    p_esm100 = joblib.load(S5_PROBES)
    p_esm1000, p_b8 = {}, {}
    for p, pg in (("A", "A_only"), ("B", "B_only")):
        sub = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"].isin([pg, "Neither"]))].sort_values("accession").reset_index(drop=True)
        yt = (sub["group"] == pg).astype(int).to_numpy()
        gt = sub["cluster_id"].to_numpy()
        Xe = load_h5_aligned(esm_dev_h5, sub["accession"].tolist(), 8)
        p_esm1000[p] = exp.run_probe(Xe, yt, gt, Xe[:10], yt[:10], alpha_grid=[1000.0], seed=config.MAIN_SEED)["pipe"]
        Xb = make_hydro_window_features(sub["sequence"].tolist())
        p_b8[p] = exp.run_probe(Xb, yt, gt, Xb[:10], yt[:10], alpha_grid=list(config.ALPHA_GRID), seed=config.MAIN_SEED)["pipe"]

    def _scores(probe: str, mk: str, df_sub: pd.DataFrame, is_test: bool) -> np.ndarray:
        accs = df_sub["accession"].tolist()
        if mk.startswith("res_"):
            return sc.loc[accs, f"{probe}_{mk}"].to_numpy(dtype=float)
        if mk == "seq_mean_a100":
            return p_esm100[probe]["pipe"].predict_proba(load_h5_aligned(esm_te_h5 if is_test else esm_dev_h5, accs, 8))[:, 1]
        if mk == "seq_mean_a1000":
            return p_esm1000[probe].predict_proba(load_h5_aligned(esm_te_h5 if is_test else esm_dev_h5, accs, 8))[:, 1]
        if mk == "B8_hydro_window":
            return p_b8[probe].predict_proba(make_hydro_window_features(df_sub["sequence"].tolist()))[:, 1]
        raise ValueError(mk)

    methods = ["res_max", "res_top15_mean", "res_top25_mean", "res_p95", "res_mean", "seq_mean_a100", "seq_mean_a1000", "B8_hydro_window"]
    rows = []
    mp_n, mn_n, _ = _optimal_1d_caliper_match(ab_df, nte_df, 0.15)
    for probe, other_lbl in (("A", "B_only_val"), ("B", "A_only_val")):
        opp_df = opp_dfs[probe]
        mp_o, mn_o, _ = _optimal_1d_caliper_match(ab_df, opp_df, 0.15)
        specs = [
            ("E1_opposing_opt50", mp_o, mn_o, True, False),
            ("E1_opposing_unmatched", ab_df, opp_df, True, False),
            ("E3_AB_vs_Neither_full", ab_df, nte_df, True, True),
            ("E3_AB_vs_Neither_opt50", mp_n, mn_n, True, True),
            ("BLEED_other_vs_Nval", opp_df, nva_df, False, False),
        ]
        for ep, p_df, n_df, p_te, n_te in specs:
            y = np.concatenate([np.ones(len(p_df), dtype=int), np.zeros(len(n_df), dtype=int)])
            g = np.concatenate([p_df["cluster_id"].to_numpy(), n_df["cluster_id"].to_numpy()])
            draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, config.MAIN_SEED)
            s_ref = np.concatenate([_scores(probe, "seq_mean_a100", p_df, p_te), _scores(probe, "seq_mean_a100", n_df, n_te)])
            b_ref = exp.boot_metrics(y, s_ref, draws)
            for mk in methods:
                s = np.concatenate([_scores(probe, mk, p_df, p_te), _scores(probe, mk, n_df, n_te)])
                b = exp.boot_metrics(y, s, draws)
                d = b - b_ref
                rows.append({
                    "probe": probe, "endpoint": ep, "n_pos": len(p_df), "n_neg": len(n_df), "model": mk,
                    "auroc": round(float(roc_auc_score(y, s)), 4),
                    "ci_lo": round(float(np.percentile(b, 2.5)), 4),
                    "ci_hi": round(float(np.percentile(b, 97.5)), 4),
                    "delta_vs_seq_mean_a100": round(float(roc_auc_score(y, s) - roc_auc_score(y, s_ref)), 4),
                    "diff_ci_lo": round(float(np.percentile(d, 2.5)), 4),
                    "diff_ci_hi": round(float(np.percentile(d, 97.5)), 4),
                })

    cdf = pd.DataFrame(rows)
    cdf.to_csv(OUT_DIR / "comparison.csv", index=False)
    meta = json.loads(META_JSON.read_text(encoding="utf-8")) if META_JSON.is_file() else {}
    rec = {"analysis": "stage10_residue_vs_mean_pooling", "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "extract_meta": meta}
    (OUT_DIR / "run_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("[OK] Task 4 residue-vs-mean evaluation complete!")
    print(cdf[cdf["endpoint"].isin(["E1_opposing_opt50", "E3_AB_vs_Neither_full", "BLEED_other_vs_Nval"])][["probe", "endpoint", "model", "auroc", "delta_vs_seq_mean_a100"]].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-extract", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--no-verify-sha", action="store_true")
    args = ap.parse_args()
    if args.gpu_extract:
        _gpu_extract(args)
    if args.eval:
        _eval_local()


if __name__ == "__main__":
    main()
