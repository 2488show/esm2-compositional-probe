"""Wave 5.5 — Final Audit Polish:
  1. B2_composition baseline on all 5 Wave 5B AB arms (incl. matched AB vs Neither_final_neg).
  2. Edited Neither_final_neg (n=500, 1,000 seqs) GS-filler symmetry control on MPS truncated L8:
       - neither_gs_sp_len   (replace 1..L_sp with GSGSGS...)
       - neither_gs_both_len (replace 1..L_sp AND midpoint L_tm with GSGSGS...)
     Reports direct edit-artifact AUROC (edited vs untouched Neither) for BOTH Probe A and Probe B,
     plus symmetric edited-vs-edited AUROCs (AB excise_SP vs neither_gs_sp, AB excise_BOTH vs neither_gs_both, AB sham vs neither_gs_sp).
  3. Order-invariant optimal 1D two-pointer caliper matching (|Δlog_len| <= 0.15 within domain)
     plus 20 random input-order greedy matching permutations for all three pairs:
       - AB vs Neither_final_neg
       - AB vs B_only_val
       - AB vs A_only_val

Zero modification of frozen Stage 6 artifacts. Writes relative repo paths only.
"""

from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from transformers import AutoModel, AutoTokenizer

import config
from embed import _pool_layer, load_h5_aligned
import experiment as exp
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features
from stage8_wave5_ab_ablation import _gs_fill, _replace_mask_gs, _span_indices, build_ab_ablation_inputs
from stage8_wave5_specificity import DOMAINS, _tax_domain

OUT_DIR = config.RESULTS_DIR / "stage8_revision"
CACHE_DIR = config.CACHE_DIR / "stage8_wave5"
H5_AB = CACHE_DIR / "wave5_ab_ablation_L8.h5"
H5_NEG = CACHE_DIR / "wave5_neither_gs_L8.h5"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def _b2_features(seqs: list[str]) -> np.ndarray:
    """Exact 21-D B2 baseline: 20-D AA composition + log(length)."""
    aa_list = "ACDEFGHIKLMNPQRSTVWY"
    aa_idx = {ch: i for i, ch in enumerate(aa_list)}
    X = np.zeros((len(seqs), 21), dtype=np.float64)
    for i, s_raw in enumerate(seqs):
        s = str(s_raw).upper()
        n = len(s)
        for ch in s:
            X[i, aa_idx[ch]] += 1.0
        X[i, :20] /= float(n)
        X[i, 20] = np.log(float(n))
    return X


def _optimal_1d_caliper_match(pos_df: pd.DataFrame, neg_df: pd.DataFrame, caliper: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Provably order-invariant max-cardinality 1:1 caliper matching within domain via sorted two-pointer."""
    p = pos_df.copy().reset_index(drop=True)
    n = neg_df.copy().reset_index(drop=True)
    p["_dom"] = _tax_domain(p)
    n["_dom"] = _tax_domain(n)
    p["_ll"] = np.log(p["length"].astype(float))
    n["_ll"] = np.log(n["length"].astype(float))

    sel_p, sel_n = [], []
    for dom in DOMAINS:
        pd_ = p[p["_dom"] == dom].sort_values(["_ll", "accession"]).reset_index()
        nd_ = n[n["_dom"] == dom].sort_values(["_ll", "accession"]).reset_index()
        i = j = 0
        while i < len(pd_) and j < len(nd_):
            diff = float(pd_.loc[i, "_ll"] - nd_.loc[j, "_ll"])
            if abs(diff) <= caliper:
                sel_p.append(int(pd_.loc[i, "index"]))
                sel_n.append(int(nd_.loc[j, "index"]))
                i += 1
                j += 1
            elif diff < -caliper:
                i += 1
            else:
                j += 1

    mp = p.loc[sel_p].drop(columns=["_dom", "_ll"]).reset_index(drop=True)
    mn = n.loc[sel_n].drop(columns=["_dom", "_ll"]).reset_index(drop=True)

    def _smd(df1, df2):
        res = {}
        for col, v1, v2 in (
            ("length", df1["length"].astype(float).to_numpy(), df2["length"].astype(float).to_numpy()),
            ("log_length", np.log(df1["length"].astype(float).to_numpy()), np.log(df2["length"].astype(float).to_numpy())),
        ):
            sd = float(np.sqrt(0.5 * (v1.var(ddof=1) + v2.var(ddof=1))))
            res[col] = round(float(v1.mean() - v2.mean()) / sd if sd > 0 else 0.0, 4)
        d1, d2 = _tax_domain(df1), _tax_domain(df2)
        for dom in DOMAINS:
            p1, p2 = float((d1 == dom).mean()), float((d2 == dom).mean())
            sd = float(np.sqrt(0.5 * (p1 * (1 - p1) + p2 * (1 - p2))))
            res[f"dom_{dom}"] = round((p1 - p2) / sd if sd > 0 else 0.0, 4)
        return res

    smd_after = _smd(mp, mn)
    return mp, mn, {
        "n_pairs": len(mp),
        "max_abs_smd_after": round(max(abs(v) for v in smd_after.values()), 4),
        "smd_after": smd_after,
    }


def _random_greedy_match(pos_df: pd.DataFrame, neg_df: pd.DataFrame, seed: int, caliper: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    p = pos_df.copy().reset_index(drop=True)
    n = neg_df.copy().reset_index(drop=True)
    p["_dom"] = _tax_domain(p)
    n["_dom"] = _tax_domain(n)
    p["_ll"] = np.log(p["length"].astype(float))
    n["_ll"] = np.log(n["length"].astype(float))

    sel_p, sel_n = [], []
    for dom in DOMAINS:
        pd_ = p[p["_dom"] == dom].copy()
        nd_ = n[n["_dom"] == dom].copy()
        if len(pd_) == 0 or len(nd_) == 0:
            continue
        p_ord = rng.permutation(pd_.index.to_numpy())
        n_idx = nd_.index.to_numpy()
        n_vals = nd_["_ll"].to_numpy()
        used = np.zeros(len(n_idx), dtype=bool)
        for pi in p_ord:
            diffs = np.abs(n_vals - float(p.loc[pi, "_ll"]))
            diffs[used] = np.inf
            j = int(np.argmin(diffs))
            if diffs[j] <= caliper:
                used[j] = True
                sel_p.append(int(pi))
                sel_n.append(int(n_idx[j]))
    return p.loc[sel_p].reset_index(drop=True), n.loc[sel_n].reset_index(drop=True)


def build_neither_gs_inputs(neg_df: pd.DataFrame, ab_df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame, dict]:
    """Build 2 GS-filler arms on all 500 Neither_final_neg proteins matching AB SP & TM span lengths."""
    sp_lens, tm_lens = [], []
    for rec in ab_df.to_dict(orient="records"):
        n = len(str(rec["sequence"]))
        s_tm, _ = exp.parse_feature_spans(rec["Transmembrane"], "TRANSMEM")
        s_sp, _ = exp.parse_feature_spans(rec["Signal peptide"], "SIGNAL")
        v_tm = [(a, b) for a, b in s_tm if 1 <= a <= b <= n]
        v_sp = [(a, b) for a, b in s_sp if 1 <= a <= b <= n]
        if v_tm and v_sp:
            m_tm = _span_indices(v_tm, n)
            m_sp = _span_indices(v_sp, n)
            if not np.any(m_tm & m_sp):
                sp_lens.append(int(m_sp.sum()))
                tm_lens.append(int(m_tm.sum()))
    sp_arr = np.array(sp_lens, dtype=int)
    tm_arr = np.array(tm_lens, dtype=int)
    rng = np.random.default_rng(config.MAIN_SEED + 550)

    records, meta_rows = [], []
    sp_used, tm_used = [], []
    for rec in neg_df.sort_values("accession").to_dict(orient="records"):
        acc = rec["accession"]
        seq = str(rec["sequence"]).upper()
        n = len(seq)
        L_sp = min(int(sp_arr[rng.integers(0, len(sp_arr))]), n - 10)
        L_tm = min(int(tm_arr[rng.integers(0, len(tm_arr))]), max(1, n - L_sp - 10))
        sp_used.append(L_sp)
        tm_used.append(L_tm)

        # Arm 1: N-term 1..L_sp
        seq_sp = _gs_fill(L_sp) + seq[L_sp:]
        # Arm 2: N-term 1..L_sp AND midpoint L_tm
        mid_st = max(L_sp + 1, (n - L_tm) // 2)
        if mid_st + L_tm > n:
            mid_st = max(L_sp, n - L_tm)
        mask_both = np.zeros(n, dtype=bool)
        mask_both[:L_sp] = True
        mask_both[mid_st : mid_st + L_tm] = True
        seq_both = _replace_mask_gs(seq, mask_both)

        for arm, ed_seq in (("neither_gs_sp_len", seq_sp), ("neither_gs_both_len", seq_both)):
            assert len(ed_seq) == n and set(ed_seq) <= AA
            sid = f"{acc}__{arm}"
            records.append({"accession": sid, "sequence": ed_seq, "length": n})
            meta_rows.append({"edit_id": sid, "orig_accession": acc, "arm": arm, "sequence": ed_seq, "length": n})

    stats = {
        "n_neither": int(len(neg_df)),
        "n_edited_seqs": int(len(records)),
        "L_sp_mean": round(float(np.mean(sp_used)), 2),
        "L_tm_mean": round(float(np.mean(tm_used)), 2),
    }
    return records, pd.DataFrame(meta_rows), stats


@torch.no_grad()
def extract_truncated_l8_neg(records: list[dict]) -> float:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    spec = config.ESM2_MODELS["650M"]
    repo, revision, hidden_size = spec["repo"], spec["revision"], int(spec["hidden_size"])
    target_layer = 8

    done: set[str] = set()
    if H5_NEG.is_file():
        with h5py.File(H5_NEG, "r") as hf:
            if "accessions" in hf:
                done = {a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]}
    todo = [r for r in records if r["accession"] not in done]
    print(f"[INFO] Wave 5.5 Neg HDF5: {H5_NEG.relative_to(config.PROJECT_ROOT)} | total={len(records)} cached={len(done)} todo={len(todo)} device={device}")
    if not todo:
        with h5py.File(H5_NEG, "r") as hf:
            return float(hf.attrs.get("trunc_max_abs_diff", 0.0))

    assert HfApi().model_info(repo).sha == revision
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision).eval().to(device)
    enc_s = {k: v.to(device) for k, v in tok([todo[0]["sequence"][: min(120, todo[0]["length"])]], return_tensors="pt", padding=True, truncation=True, max_length=1024).items()}
    ref_hs = model(**enc_s, output_hidden_states=True).hidden_states[target_layer].detach().clone()
    model.encoder.layer = model.encoder.layer[:target_layer]
    model.encoder.emb_layer_norm_after = None
    if device == "mps":
        torch.mps.empty_cache()
    trunc_hs = model(**enc_s, output_hidden_states=True).hidden_states[target_layer].detach()
    trunc_diff = float((trunc_hs - ref_hs).abs().max().item())
    print(f"[TRUNC] 650M L8/33 verified on {device}: max_abs_diff={trunc_diff:.3e}")
    assert torch.allclose(trunc_hs, ref_hs, atol=1e-6)
    del ref_hs, trunc_hs, enc_s
    if device == "mps":
        torch.mps.empty_cache()

    def _bs(L: int) -> int:
        if device == "mps":
            return 1 if L > 500 else (4 if L > 300 else 8)
        return 16

    todo_s = sorted(todo, key=lambda r: r["length"])
    batches, i = [], 0
    while i < len(todo_s):
        end = min(len(todo_s), i + _bs(todo_s[i]["length"]))
        end = min(len(todo_s), i + _bs(todo_s[end - 1]["length"]))
        batches.append(todo_s[i:end])
        i = end

    t0, n_done = time.time(), 0
    mode = "a" if H5_NEG.is_file() else "w"
    with h5py.File(H5_NEG, mode) as hf:
        if "accessions" not in hf:
            dt = h5py.string_dtype(encoding="utf-8")
            hf.create_dataset("accessions", shape=(0,), maxshape=(None,), dtype=dt, chunks=(256,))
            hf.create_dataset("embeddings", shape=(0, 1, hidden_size), maxshape=(None, 1, hidden_size), dtype="float32", chunks=(128, 1, hidden_size))
            hf.attrs["layers"] = [target_layer]
            hf.attrs["pooling"] = "mean"
            hf.attrs["trunc_max_abs_diff"] = trunc_diff
        ds_acc, ds_emb = hf["accessions"], hf["embeddings"]
        for b_idx, batch in enumerate(batches, start=1):
            enc = tok([r["sequence"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=1024)
            am = enc["attention_mask"]
            for r, rm in zip(batch, am):
                assert int(rm.sum().item()) == r["length"] + 2
            out = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
            hs = out.hidden_states[target_layer].detach().float().cpu()
            pooled = _pool_layer(hs, am, "mean").astype(np.float32)
            assert np.isfinite(pooled).all()
            np0 = ds_acc.shape[0]
            ds_acc.resize((np0 + len(batch),))
            ds_emb.resize((np0 + len(batch), 1, hidden_size))
            ds_acc[np0:] = [r["accession"] for r in batch]
            ds_emb[np0:, 0, :] = pooled
            n_done += len(batch)
            del out, hs
            if b_idx % 20 == 0:
                if device == "mps":
                    torch.mps.empty_cache()
                hf.flush()
            if b_idx % 50 == 0 or n_done == len(todo):
                print(f"[PROG] Neg GS: {n_done}/{len(todo)} ({100*n_done/len(todo):.1f}%) | elapsed={time.time()-t0:.1f}s")
    return trunc_diff


def _load_emb(path: Path, ids: list[str]) -> np.ndarray:
    with h5py.File(path, "r") as hf:
        raw = [a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]]
        idx = {a: i for i, a in enumerate(raw)}
        embs = hf["embeddings"][:, 0, :]
    return embs[[idx[x] for x in ids]].astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, test_df, splits = _load_all_splits()
    h_tr, h_te, _, _ = _main_h5_paths()
    frozen = joblib.load(S5_PROBES)

    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    val_df = dev_df[dev_df["accession"].isin(set(va_accs))].copy()
    ab_te = test_df[test_df["y"] == 1].sort_values("accession").reset_index(drop=True)
    neg_te = test_df[test_df["y"] == 0].sort_values("accession").reset_index(drop=True)
    a_val = val_df[val_df["group"] == "A_only"].sort_values("accession").reset_index(drop=True)
    b_val = val_df[val_df["group"] == "B_only"].sort_values("accession").reset_index(drop=True)

    # Fit B2_composition and B8_hydro_window strictly on main.trainval
    b2_pipes, b2_thrs, b8_pipes = {}, {}, {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, _ = exp._subset_binary(dev_df, va_accs, pos_g)
        r_b2 = exp.run_probe(_b2_features(sub_tr["sequence"].tolist()), y_tr, g_tr, _b2_features(sub_va["sequence"].tolist()), y_va, seed=config.MAIN_SEED)
        r_b8 = exp.run_probe(make_hydro_window_features(sub_tr["sequence"].tolist()), y_tr, g_tr, make_hydro_window_features(sub_va["sequence"].tolist()), y_va, seed=config.MAIN_SEED)
        b2_pipes[p_name], b2_thrs[p_name] = r_b2["pipe"], float(r_b2["threshold"])
        b8_pipes[p_name] = r_b8["pipe"]

    # Build Wave 5B AB metadata (reuses cached H5_AB)
    _, ab_meta, _ = build_ab_ablation_inputs(ab_te)
    kept_accs = sorted(ab_meta["orig_accession"].unique().tolist())
    ab_kept = ab_te[ab_te["accession"].isin(set(kept_accs))].sort_values("accession").reset_index(drop=True)
    assert ab_kept["accession"].tolist() == kept_accs

    # Step 2: Build & extract edited Neither_final_neg (1,000 seqs on MPS truncated L8)
    neg_recs, neg_meta, neg_stats = build_neither_gs_inputs(neg_te, ab_te)
    trunc_diff = extract_truncated_l8_neg(neg_recs)

    neg_accs = neg_te["accession"].tolist()
    neg_clu = neg_te["cluster_id"].to_numpy()
    pos_clu = ab_kept["cluster_id"].to_numpy()

    # Step 3: Order-invariant optimal 1D caliper matching + 20 random greedy orderings
    opt_matches = {}
    greedy_stability = {}
    for pair_lbl, p_df, n_df in (
        ("AB_vs_Nte", ab_te, neg_te),
        ("AB_vs_B_val", ab_te, b_val),
        ("AB_vs_A_val", ab_te, a_val),
    ):
        mp, mn, mmeta = _optimal_1d_caliper_match(p_df, n_df, caliper=0.15)
        opt_matches[pair_lbl] = (mp, mn, mmeta)

        # Precompute scores once for fast 20-order stability check
        s_cache = {}
        for p_name in ("A", "B"):
            L = int(config.FROZEN_LAYER[p_name])
            p_h5 = h_te
            n_h5 = h_te if pair_lbl == "AB_vs_Nte" else h_tr
            s_cache[(p_name, "MAIN", "p")] = pd.Series(frozen[p_name]["pipe"].predict_proba(load_h5_aligned(p_h5, p_df["accession"].tolist(), L))[:, 1], index=p_df["accession"].tolist())
            s_cache[(p_name, "MAIN", "n")] = pd.Series(frozen[p_name]["pipe"].predict_proba(load_h5_aligned(n_h5, n_df["accession"].tolist(), L))[:, 1], index=n_df["accession"].tolist())
            s_cache[(p_name, "B8", "p")] = pd.Series(b8_pipes[p_name].predict_proba(make_hydro_window_features(p_df["sequence"].tolist()))[:, 1], index=p_df["accession"].tolist())
            s_cache[(p_name, "B8", "n")] = pd.Series(b8_pipes[p_name].predict_proba(make_hydro_window_features(n_df["sequence"].tolist()))[:, 1], index=n_df["accession"].tolist())

        # Canonical optimal metrics
        opt_scores = {}
        probes_for_pair = ("A", "B") if pair_lbl == "AB_vs_Nte" else (("A",) if pair_lbl == "AB_vs_B_val" else ("B",))
        for p_name in probes_for_pair:
            y_o = np.concatenate([np.ones(len(mp), dtype=int), np.zeros(len(mn), dtype=int)])
            g_o = np.concatenate([mp["cluster_id"].to_numpy(), mn["cluster_id"].to_numpy()])
            draws_o = exp.cluster_bootstrap_indices(g_o, y_o, config.N_BOOTSTRAP, config.MAIN_SEED)
            for mk in ("MAIN", "B8"):
                sp = s_cache[(p_name, mk, "p")].loc[mp["accession"]].to_numpy()
                sn = s_cache[(p_name, mk, "n")].loc[mn["accession"]].to_numpy()
                so = np.concatenate([sp, sn])
                bo = exp.boot_metrics(y_o, so, draws_o)
                thr = float(frozen[p_name]["threshold"]) if mk == "MAIN" else 0.5
                pr_ = (so >= thr).astype(int)
                opt_scores[f"{p_name}_{mk}"] = {
                    "auroc": round(float(roc_auc_score(y_o, so)), 6),
                    "ci_low": round(float(np.percentile(bo, 2.5)), 6),
                    "ci_high": round(float(np.percentile(bo, 97.5)), 6),
                    "auprc": round(float(average_precision_score(y_o, so)), 6),
                    "mcc": round(float(matthews_corrcoef(y_o, pr_)), 6) if mk == "MAIN" else None,
                    "bal_acc": round(float(balanced_accuracy_score(y_o, pr_)), 6) if mk == "MAIN" else None,
                    "tpr_1fpr": round(float(exp.tpr_at_fpr(y_o, so)), 6),
                }
        mmeta["optimal_metrics"] = opt_scores

        # 20 random input-order greedy runs
        n_list = []
        auc_runs = {f"{p}_{mk}": [] for p in probes_for_pair for mk in ("MAIN", "B8")}
        for rs in range(20):
            gp, gn = _random_greedy_match(p_df, n_df, seed=1000 + rs, caliper=0.15)
            n_list.append(len(gp))
            yg = np.concatenate([np.ones(len(gp), dtype=int), np.zeros(len(gn), dtype=int)])
            for p_name in probes_for_pair:
                for mk in ("MAIN", "B8"):
                    sg = np.concatenate([s_cache[(p_name, mk, "p")].loc[gp["accession"]].to_numpy(), s_cache[(p_name, mk, "n")].loc[gn["accession"]].to_numpy()])
                    auc_runs[f"{p_name}_{mk}"].append(float(roc_auc_score(yg, sg)))
        greedy_stability[pair_lbl] = {
            "n_runs": 20,
            "n_pairs_min": int(min(n_list)),
            "n_pairs_max": int(max(n_list)),
            "n_pairs_mean": round(float(np.mean(n_list)), 1),
            "aurocs": {
                k: {
                    "mean": round(float(np.mean(v)), 6),
                    "std": round(float(np.std(v, ddof=1)), 6),
                    "min": round(float(np.min(v)), 6),
                    "max": round(float(np.max(v)), 6),
                }
                for k, v in auc_runs.items()
            },
        }

    # Gather B2 & MAIN scores for all AB arms + untouched/edited Neither_final_neg + opposing val groups
    rows = []
    artifact_rows = []
    for p_name in ("A", "B"):
        L = int(config.FROZEN_LAYER[p_name])
        opp_df = b_val if p_name == "A" else a_val
        opp_name = "B_only_val" if p_name == "A" else "A_only_val"
        opp_clu = opp_df["cluster_id"].to_numpy()

        sn_unt_m = frozen[p_name]["pipe"].predict_proba(load_h5_aligned(h_te, neg_accs, L))[:, 1]
        sn_unt_b2 = b2_pipes[p_name].predict_proba(_b2_features(neg_te["sequence"].tolist()))[:, 1]
        so_opp_b2 = b2_pipes[p_name].predict_proba(_b2_features(opp_df["sequence"].tolist()))[:, 1]

        neg_sp_m = neg_meta[neg_meta["arm"] == "neither_gs_sp_len"].sort_values("orig_accession")
        neg_bo_m = neg_meta[neg_meta["arm"] == "neither_gs_both_len"].sort_values("orig_accession")
        assert neg_sp_m["orig_accession"].tolist() == neg_accs
        sn_sp_m = frozen[p_name]["pipe"].predict_proba(_load_emb(H5_NEG, neg_sp_m["edit_id"].tolist()))[:, 1]
        sn_bo_m = frozen[p_name]["pipe"].predict_proba(_load_emb(H5_NEG, neg_bo_m["edit_id"].tolist()))[:, 1]
        sn_sp_b2 = b2_pipes[p_name].predict_proba(_b2_features(neg_sp_m["sequence"].tolist()))[:, 1]
        sn_bo_b2 = b2_pipes[p_name].predict_proba(_b2_features(neg_bo_m["sequence"].tolist()))[:, 1]

        # Direct edit-artifact AUROC: edited Neither vs untouched Neither
        y_art = np.concatenate([np.ones(len(neg_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
        g_art = np.concatenate([neg_clu, neg_clu])
        d_art = exp.cluster_bootstrap_indices(g_art, y_art, config.N_BOOTSTRAP, config.MAIN_SEED)
        for arm_lbl, em, eb2 in (("neither_gs_sp_len", sn_sp_m, sn_sp_b2), ("neither_gs_both_len", sn_bo_m, sn_bo_b2)):
            for m_lbl, se, su in (("MAIN_esm2_650M", em, sn_unt_m), ("B2_composition", eb2, sn_unt_b2)):
                sa = np.concatenate([se, su])
                ba = exp.boot_metrics(y_art, sa, d_art)
                artifact_rows.append({
                    "probe": p_name,
                    "model": m_lbl,
                    "arm": arm_lbl,
                    "artifact_auroc": round(float(roc_auc_score(y_art, sa)), 6),
                    "ci_low": round(float(np.percentile(ba, 2.5)), 6),
                    "ci_high": round(float(np.percentile(ba, 97.5)), 6),
                    "mean_prob_untouched": round(float(su.mean()), 6),
                    "mean_prob_edited": round(float(se.mean()), 6),
                })

        # AB arms: B2 against untouched Neither + opposing val; MAIN & B2 symmetric edited-vs-edited
        s_ab_orig_m = frozen[p_name]["pipe"].predict_proba(load_h5_aligned(h_te, kept_accs, L))[:, 1]
        s_ab_orig_b2 = b2_pipes[p_name].predict_proba(_b2_features(ab_kept["sequence"].tolist()))[:, 1]
        ab_m_map = {"orig_AB": s_ab_orig_m}
        ab_b2_map = {"orig_AB": s_ab_orig_b2}
        for arm in ("sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
            sub_m = ab_meta[ab_meta["arm"] == arm].sort_values("orig_accession")
            assert sub_m["orig_accession"].tolist() == kept_accs
            ab_m_map[arm] = frozen[p_name]["pipe"].predict_proba(_load_emb(H5_AB, sub_m["ablation_id"].tolist()))[:, 1]
            ab_b2_map[arm] = b2_pipes[p_name].predict_proba(_b2_features(sub_m["sequence"].tolist()))[:, 1]

        # 1. B2 on all 5 arms vs untouched Neither & vs opposing single-feature
        for neg_lbl, n_clu, n_b2 in (("Neither_final_neg", neg_clu, sn_unt_b2), (opp_name, opp_clu, so_opp_b2)):
            y = np.concatenate([np.ones(len(kept_accs), dtype=int), np.zeros(len(n_b2), dtype=int)])
            g = np.concatenate([pos_clu, n_clu])
            draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, config.MAIN_SEED)
            for arm in ("orig_AB", "sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
                sa = np.concatenate([ab_b2_map[arm], n_b2])
                ba = exp.boot_metrics(y, sa, draws)
                rows.append({
                    "test_type": "B2_ab_ablation",
                    "probe": p_name,
                    "model": "B2_composition",
                    "neg_group": neg_lbl,
                    "arm": arm,
                    "n_pos": len(kept_accs),
                    "n_neg": len(n_b2),
                    "auroc": round(float(roc_auc_score(y, sa)), 6),
                    "ci_low": round(float(np.percentile(ba, 2.5)), 6),
                    "ci_high": round(float(np.percentile(ba, 97.5)), 6),
                    "ab_mean_prob": round(float(ab_b2_map[arm].mean()), 6),
                })

        # 2. Symmetric edited AB vs edited Neither_final_neg (MAIN & B2)
        y_sym = np.concatenate([np.ones(len(kept_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
        g_sym = np.concatenate([pos_clu, neg_clu])
        d_sym = exp.cluster_bootstrap_indices(g_sym, y_sym, config.N_BOOTSTRAP, config.MAIN_SEED)
        for arm, neg_m_vec, neg_b2_vec, neg_lbl in (
            ("sham_ab_gs", sn_sp_m, sn_sp_b2, "neither_gs_sp_len"),
            ("excise_SP_gs", sn_sp_m, sn_sp_b2, "neither_gs_sp_len"),
            ("excise_BOTH_gs", sn_bo_m, sn_bo_b2, "neither_gs_both_len"),
        ):
            for mk, sp_v, sn_v in (("MAIN_esm2_650M", ab_m_map[arm], neg_m_vec), ("B2_composition", ab_b2_map[arm], neg_b2_vec)):
                sa = np.concatenate([sp_v, sn_v])
                ba = exp.boot_metrics(y_sym, sa, d_sym)
                rows.append({
                    "test_type": "symmetric_edited_vs_edited",
                    "probe": p_name,
                    "model": mk,
                    "neg_group": neg_lbl,
                    "arm": arm,
                    "n_pos": len(kept_accs),
                    "n_neg": len(neg_accs),
                    "auroc": round(float(roc_auc_score(y_sym, sa)), 6),
                    "ci_low": round(float(np.percentile(ba, 2.5)), 6),
                    "ci_high": round(float(np.percentile(ba, 97.5)), 6),
                    "ab_mean_prob": round(float(sp_v.mean()), 6),
                })

        # 3. Matched 50/50 excise_BOTH_gs (MAIN vs B2, both untouched & edited Neither)
        mp, mn, _ = opt_matches["AB_vs_Nte"]
        keep_set = set(kept_accs)
        pair_keep = mp["accession"].isin(keep_set)
        mp_k, mn_k = mp[pair_keep].reset_index(drop=True), mn[pair_keep].reset_index(drop=True)
        ab_idx_map = {a: i for i, a in enumerate(kept_accs)}
        n_idx_map = {a: i for i, a in enumerate(neg_accs)}
        pi = [ab_idx_map[a] for a in mp_k["accession"]]
        ni = [n_idx_map[a] for a in mn_k["accession"]]
        ym = np.concatenate([np.ones(len(pi), dtype=int), np.zeros(len(ni), dtype=int)])
        gm = np.concatenate([mp_k["cluster_id"].to_numpy(), mn_k["cluster_id"].to_numpy()])
        dm = exp.cluster_bootstrap_indices(gm, ym, config.N_BOOTSTRAP, config.MAIN_SEED)
        for mk, sp_v, sn_u, sn_e in (
            ("MAIN_esm2_650M", ab_m_map["excise_BOTH_gs"][pi], sn_unt_m[ni], sn_bo_m[ni]),
            ("B2_composition", ab_b2_map["excise_BOTH_gs"][pi], sn_unt_b2[ni], sn_bo_b2[ni]),
        ):
            for nlbl, sn_v in (("Neither_untouched_matched", sn_u), ("Neither_edited_matched", sn_e)):
                sa = np.concatenate([sp_v, sn_v])
                ba = exp.boot_metrics(ym, sa, dm)
                rows.append({
                    "test_type": "matched_excise_BOTH",
                    "probe": p_name,
                    "model": mk,
                    "neg_group": nlbl,
                    "arm": "excise_BOTH_gs",
                    "n_pos": len(pi),
                    "n_neg": len(ni),
                    "auroc": round(float(roc_auc_score(ym, sa)), 6),
                    "ci_low": round(float(np.percentile(ba, 2.5)), 6),
                    "ci_high": round(float(np.percentile(ba, 97.5)), 6),
                    "ab_mean_prob": round(float(sp_v.mean()), 6),
                })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "wave5_polish.csv"
    out_df.to_csv(out_csv, index=False)

    meta = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "neg_edit_stats": neg_stats,
        "trunc_max_abs_diff": trunc_diff,
        "h5_neg_path": str(H5_NEG.relative_to(config.PROJECT_ROOT)),
        "artifact_checks": artifact_rows,
        "optimal_1d_caliper_matching": {k: v[2] for k, v in opt_matches.items()},
        "greedy_20_order_stability": greedy_stability,
    }
    out_json = OUT_DIR / "wave5_polish.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print("=== ARTIFACT CHECKS (edited Neither vs untouched Neither) ===")
    print(pd.DataFrame(artifact_rows).to_string(index=False))
    print("\n=== B2 & SYMMETRIC EDITED-VS-EDITED ===")
    print(out_df[out_df["test_type"] != "B2_ab_ablation"].to_string(index=False))
    print("\n=== B2 ON AB ABLATION (Neither_final_neg) ===")
    print(out_df[(out_df["test_type"] == "B2_ab_ablation") & (out_df["neg_group"] == "Neither_final_neg")][["probe", "arm", "auroc", "ci_low", "ci_high", "ab_mean_prob"]].to_string(index=False))
    print("\n=== OPTIMAL MATCHING & 20-ORDER STABILITY ===")
    print(json.dumps({k: {"opt_n": v[2]["n_pairs"], "opt_max_smd": v[2]["max_abs_smd_after"], "opt_metrics": v[2]["optimal_metrics"], "greedy20": greedy_stability[k]} for k, v in opt_matches.items()}, indent=2))
    print("[OK] Saved:", out_csv.relative_to(config.PROJECT_ROOT), out_json.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()
