"""阶段 7A 稳健性 / 探索性分析脚本（独立于主评估，绝不改动 results/final/、experiment.py、final_eval.py 或 config.py）。

用法：
    python stage7_robustness.py --part local    # 本地零 GPU：全层曲线、MLP、近邻分层、时间/UniRef50、40%簇与随机划分准备
    python stage7_robustness.py --part eval7a   # 拉回 Colab 7A 缓存后：多尺寸、池化对比、40%簇 vs 随机划分评估
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import data as data_mod
from embed import load_h5_aligned
import experiment as exp

S7_OUT = config.RESULTS_DIR / "stage7_robustness"
S7_CACHE = config.CACHE_DIR / "stage7"

SMALL_MODELS = {
    "8M": [0, 2, 3, 5, 6],
    "35M": [0, 3, 6, 9, 12],
    "150M": [0, 8, 15, 23, 30],
}


def _load_test_ab(splits_payload: dict) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    full_df = pd.read_csv(config.DATA_DIR / "groups.tsv", sep="\t", low_memory=False)
    test_ids = pd.DataFrame({"accession": sorted(splits_payload["test_AB"]["all"])})
    test_df = pd.merge(test_ids, full_df, on="accession", how="inner", validate="one_to_one")
    assert len(test_df) == 2158
    ab_set = set(splits_payload["test_AB"]["AB"])
    test_df["y"] = test_df["accession"].isin(ab_set).astype(int)
    test_df = test_df.sort_values("accession").reset_index(drop=True)
    return test_df, test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()


def _h5_paths_main():
    rev_short = config.ESM2_MODELS[config.MODEL_KEY]["revision"][:8]
    h5_tr = config.CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_trainval.h5"
    h5_te = config.TEST_AB_CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_test_AB.h5"
    return h5_tr, h5_te


def run_layer_profile_650M(dev_df, test_df, splits, h5_tr, h5_te):
    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)

    rows = []
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
        draws_va = exp.cluster_bootstrap_indices(g_va, y_va, config.N_BOOTSTRAP, config.MAIN_SEED)
        for L in config.LAYER_SCAN_LAYERS:
            Xtr = load_h5_aligned(h5_tr, sub_tr["accession"].tolist(), L)
            Xva = load_h5_aligned(h5_tr, sub_va["accession"].tolist(), L)
            Xte = load_h5_aligned(h5_te, te_accs, L)
            r_va = exp.run_probe(Xtr, y_tr, g_tr, Xva, y_va, seed=config.MAIN_SEED, draws=draws_va)
            s_te = r_va["pipe"].predict_proba(Xte)[:, 1]
            b_te = exp.boot_metrics(y_te, s_te, draws_te)
            rows.append({
                "probe": p_name, "layer": L, "best_alpha": r_va["best_alpha"],
                "val_auroc": round(r_va["auroc"], 6), "val_ci_low": round(r_va["ci_low"], 6), "val_ci_high": round(r_va["ci_high"], 6),
                "test_auroc": round(float(roc_auc_score(y_te, s_te)), 6),
                "test_ci_low": round(float(np.percentile(b_te, 2.5)), 6), "test_ci_high": round(float(np.percentile(b_te, 97.5)), 6),
                "test_auprc": round(float(average_precision_score(y_te, s_te)), 6),
                "test_tpr_1fpr": round(exp.tpr_at_fpr(y_te, s_te), 6),
                "note": "exploratory_robustness",
            })
            print(f"[7A LAYER] Probe {p_name} L{L:2d} | val={r_va['auroc']:.4f} | test_AB={roc_auc_score(y_te, s_te):.4f}")
    pd.DataFrame(rows).to_csv(S7_OUT / "layer_profile_650M.csv", index=False)


def run_nonlinear_mlp(dev_df, test_df, splits, h5_tr, h5_te):
    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)
    frozen = joblib.load(config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib")

    rows = []
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        L = int(config.FROZEN_LAYER[p_name])
        sub_tr, y_tr, _ = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
        draws_va = exp.cluster_bootstrap_indices(g_va, y_va, config.N_BOOTSTRAP, config.MAIN_SEED)
        Xtr = load_h5_aligned(h5_tr, sub_tr["accession"].tolist(), L)
        Xva = load_h5_aligned(h5_tr, sub_va["accession"].tolist(), L)
        Xte = load_h5_aligned(h5_te, te_accs, L)

        lin = frozen[p_name]["pipe"]
        s_lin_va = lin.predict_proba(Xva)[:, 1]
        s_lin_te = lin.predict_proba(Xte)[:, 1]
        b_lin_va = exp.boot_metrics(y_va, s_lin_va, draws_va)
        b_lin_te = exp.boot_metrics(y_te, s_lin_te, draws_te)

        mlp = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-3, max_iter=300, early_stopping=True, random_state=config.MAIN_SEED)),
        ])
        mlp.fit(Xtr, y_tr)
        s_mlp_va = mlp.predict_proba(Xva)[:, 1]
        s_mlp_te = mlp.predict_proba(Xte)[:, 1]
        b_mlp_va = exp.boot_metrics(y_va, s_mlp_va, draws_va)
        b_mlp_te = exp.boot_metrics(y_te, s_mlp_te, draws_te)

        d_va = b_mlp_va - b_lin_va
        d_te = b_mlp_te - b_lin_te
        rows.append({
            "probe": p_name, "layer": L,
            "lin_val_auroc": round(float(roc_auc_score(y_va, s_lin_va)), 6),
            "mlp_val_auroc": round(float(roc_auc_score(y_va, s_mlp_va)), 6),
            "mlp_minus_lin_val": round(float(d_va.mean()), 6),
            "mlp_minus_lin_val_ci_low": round(float(np.percentile(d_va, 2.5)), 6),
            "mlp_minus_lin_val_ci_high": round(float(np.percentile(d_va, 97.5)), 6),
            "lin_test_auroc": round(float(roc_auc_score(y_te, s_lin_te)), 6),
            "mlp_test_auroc": round(float(roc_auc_score(y_te, s_mlp_te)), 6),
            "mlp_test_ci_low": round(float(np.percentile(b_mlp_te, 2.5)), 6),
            "mlp_test_ci_high": round(float(np.percentile(b_mlp_te, 97.5)), 6),
            "mlp_minus_lin_test": round(float(d_te.mean()), 6),
            "mlp_minus_lin_test_ci_low": round(float(np.percentile(d_te, 2.5)), 6),
            "mlp_minus_lin_test_ci_high": round(float(np.percentile(d_te, 97.5)), 6),
            "note": "nonlinear_upper_bound_exploratory",
        })
        print(f"[7A MLP] Probe {p_name} | lin_te={roc_auc_score(y_te, s_lin_te):.4f} mlp_te={roc_auc_score(y_te, s_mlp_te):.4f} Δ={d_te.mean():+.4f} [{np.percentile(d_te,2.5):+.4f}, {np.percentile(d_te,97.5):+.4f}]")
    pd.DataFrame(rows).to_csv(S7_OUT / "nonlinear_mlp.csv", index=False)


def run_nn_identity_stratified(test_df, h5_te):
    hits_path = config.DATA_DIR / "nn_search_hits.tsv"
    assert hits_path.is_file(), f"缺少 {hits_path}"
    hits = pd.read_csv(hits_path, sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov"])
    max_id_map = hits.groupby("query")["fident"].max().to_dict()
    frozen = joblib.load(config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib")

    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()
    test_df = test_df.copy()
    test_df["max_nn_fident"] = [float(max_id_map.get(a, 0.0)) for a in te_accs]

    bins = [
        ("no_hit_0.0", lambda d: d["max_nn_fident"] == 0.0),
        ("gt0_to_0.30", lambda d: (d["max_nn_fident"] > 0.0) & (d["max_nn_fident"] <= 0.30)),
        ("gt0.30_to_0.40", lambda d: (d["max_nn_fident"] > 0.30) & (d["max_nn_fident"] <= 0.40)),
        ("gt0.40", lambda d: d["max_nn_fident"] > 0.40),
    ]
    rows = []
    for p_name in ("A", "B"):
        fp = frozen[p_name]
        Xte = load_h5_aligned(h5_te, te_accs, int(fp["layer"]))
        scores = fp["pipe"].predict_proba(Xte)[:, 1]
        thr = float(fp["threshold"])
        for bname, fn in bins:
            mask = (test_df["y"] == 0) | ((test_df["y"] == 1) & fn(test_df))
            idx = np.where(mask.to_numpy())[0]
            ys, ss, gs = y_te[idx], scores[idx], g_te[idx]
            n_ab = int((ys == 1).sum())
            if n_ab == 0:
                continue
            ds = exp.cluster_bootstrap_indices(gs, ys, config.N_BOOTSTRAP, config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            rows.append({
                "probe": p_name, "nn_bin": bname, "n_AB": n_ab, "n_Neg": int((ys == 0).sum()),
                "auroc": round(float(roc_auc_score(ys, ss)), 6),
                "ci_low": round(float(np.percentile(bs, 2.5)), 6), "ci_high": round(float(np.percentile(bs, 97.5)), 6),
                "ab_recall_at_thr": round(float((ss[ys == 1] >= thr).mean()), 6),
                "mean_prob_AB": round(float(ss[ys == 1].mean()), 4),
            })
            print(f"[7A NN] Probe {p_name} | {bname:15s} (n_AB={n_ab:4d}) | AUROC={roc_auc_score(ys, ss):.4f} [{np.percentile(bs,2.5):.4f}, {np.percentile(bs,97.5):.4f}] | rec={float((ss[ys==1]>=thr).mean()):.4f}")
    pd.DataFrame(rows).to_csv(S7_OUT / "nn_identity_stratified.csv", index=False)


def run_temporal_and_uniref(test_df, h5_te):
    """查询 AB_only 蛋白的 UniProt date_created 并按 2022-01-01 分层评估；同时抽查 UniRef50 归属。"""
    ab_df = test_df[test_df["y"] == 1].copy()
    ab_accs = ab_df["accession"].tolist()
    date_map: dict[str, str] = {}
    cache_json = config.DATA_DIR / "ab_dates_uniprot.json"
    if cache_json.is_file():
        date_map = json.loads(cache_json.read_text(encoding="utf-8"))
    else:
        r = requests.get(
            "https://rest.uniprot.org/uniprotkb/stream",
            params={
                "query": "(reviewed:true) AND (ft_transmem:*) AND (ft_signal:*) AND (fragment:false) AND (length:[50 TO 1022])",
                "fields": "accession,date_created,date_sequence_modified",
                "format": "tsv",
            },
            timeout=120,
        )
        r.raise_for_status()
        lines = r.text.strip().splitlines()
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) >= 2:
                date_map[parts[0]] = parts[1]
        cache_json.write_text(json.dumps(date_map, indent=2) + "\n", encoding="utf-8")

    # 抽样 100 条查询 UniRef50 是否存在成员记录
    rng = np.random.default_rng(config.MAIN_SEED)
    sample_accs = rng.choice(ab_accs, size=min(100, len(ab_accs)), replace=False).tolist()
    n_in_uniref50 = 0
    n_uniref_checked = 0
    for a in sample_accs:
        try:
            r = requests.get("https://rest.uniprot.org/uniref/search", params={"query": f"uniprot_id:{a} AND identity:0.5", "size": 1}, timeout=15)
            if r.status_code == 200:
                n_uniref_checked += 1
                if r.json().get("results"):
                    n_in_uniref50 += 1
        except Exception:
            pass

    test_df = test_df.copy()
    test_df["date_created"] = [date_map.get(a, "") for a in test_df["accession"]]
    test_df["year_created"] = pd.to_numeric(test_df["date_created"].str[:4], errors="coerce")
    frozen = joblib.load(config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib")
    y_te, g_te, te_accs = test_df["y"].to_numpy(), test_df["cluster_id"].to_numpy(), test_df["accession"].tolist()

    rows = []
    for p_name in ("A", "B"):
        fp = frozen[p_name]
        Xte = load_h5_aligned(h5_te, te_accs, int(fp["layer"]))
        scores = fp["pipe"].predict_proba(Xte)[:, 1]
        thr = float(fp["threshold"])
        for bname, fn in (
            ("created_lt_2022", lambda d: d["year_created"] < 2022),
            ("created_ge_2022", lambda d: d["year_created"] >= 2022),
            ("created_ge_2023", lambda d: d["year_created"] >= 2023),
        ):
            mask = (test_df["y"] == 0) | ((test_df["y"] == 1) & fn(test_df))
            idx = np.where(mask.to_numpy())[0]
            ys, ss, gs = y_te[idx], scores[idx], g_te[idx]
            n_ab = int((ys == 1).sum())
            if n_ab < 5:
                rows.append({"probe": p_name, "subset": bname, "n_AB": n_ab, "n_Neg": int((ys == 0).sum()), "auroc": None, "ci_low": None, "ci_high": None, "ab_recall_at_thr": None, "note": "too_few"})
                continue
            ds = exp.cluster_bootstrap_indices(gs, ys, config.N_BOOTSTRAP, config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            rows.append({
                "probe": p_name, "subset": bname, "n_AB": n_ab, "n_Neg": int((ys == 0).sum()),
                "auroc": round(float(roc_auc_score(ys, ss)), 6),
                "ci_low": round(float(np.percentile(bs, 2.5)), 6), "ci_high": round(float(np.percentile(bs, 97.5)), 6),
                "ab_recall_at_thr": round(float((ss[ys == 1] >= thr).mean()), 6),
                "note": f"uniref50_sample={n_in_uniref50}/{n_uniref_checked}",
            })
            print(f"[7A TEMP] Probe {p_name} | {bname:16s} (n_AB={n_ab:4d}) | AUROC={roc_auc_score(ys, ss):.4f} [{np.percentile(bs,2.5):.4f}, {np.percentile(bs,97.5):.4f}] | rec={float((ss[ys==1]>=thr).mean()):.4f}")
    pd.DataFrame(rows).to_csv(S7_OUT / "uniref_temporal_check.csv", index=False)
    print(f"[7A UNIREF50] 抽样 100 条 AB 蛋白中在 UniRef50 出现: {n_in_uniref50}/{n_uniref_checked}")


def prepare_split_comparison():
    """运行 MMseqs2 40% 聚类并构造 40% 聚类划分 vs 随机划分（含同源族）对照表，写出需补算 650M L8 的新序列清单。"""
    gz_path, release, expected_total = data_mod.download_swissprot()
    df_base, _ = data_mod.load_filter_dedup(gz_path, expected_total, release)
    has_a = df_base["Transmembrane"].notna().to_numpy(dtype=bool)
    has_b = df_base["Signal peptide"].notna().to_numpy(dtype=bool)
    df_base["group"] = np.where(has_a & has_b, "AB", np.where(has_a & ~has_b, "A_only", np.where(~has_a & has_b, "B_only", "Neither")))

    # 读已有 30% 聚类（用于量化随机划分的 30% 簇泄漏率）
    clu30 = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster30", "accession"])
    df_base = pd.merge(df_base, clu30, on="accession", how="inner", validate="one_to_one")
    assert len(df_base) == 452500

    # 运行 40% 聚类
    clu40_tsv = config.DATA_DIR / "mmseqs_clu40_cluster.tsv"
    if not clu40_tsv.is_file():
        tmp_dir = config.PROJECT_ROOT / "tmp" / "mmseqs_clu40_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            data_mod.MMSEQS_BIN, "easy-cluster",
            str(config.DATA_DIR / "swissprot_clean.fasta"),
            str(config.DATA_DIR / "mmseqs_clu40"),
            str(tmp_dir),
            "--min-seq-id", "0.4", "-c", "0.8", "--cov-mode", "0", "--threads", "8",
        ]
        print("[INFO] 运行 MMseqs2 40% 聚类:", " ".join(cmd))
        subprocess.run(cmd, check=True)
    clu40 = pd.read_csv(clu40_tsv, sep="\t", header=None, names=["cluster40", "accession"])
    df_base = pd.merge(df_base, clu40, on="accession", how="inner", validate="one_to_one")
    assert len(df_base) == 452500
    print(f"[OK] MMseqs2 40% 聚类簇数: {df_base['cluster40'].nunique()}")

    rng = np.random.default_rng(config.MAIN_SEED)
    ab_union_len = df_base.loc[df_base["group"].isin(["A_only", "B_only"]), "length"].to_numpy()
    len_edges = np.unique(np.quantile(ab_union_len, np.linspace(0, 1, 11)))
    len_edges[0] = df_base["length"].min() - 1
    len_edges[-1] = df_base["length"].max() + 1

    # 1) 40% 纯净簇代表集：每组 1000 train/pos + 500 neg (A=1000, B=1000, N=1500, AB=1000)
    clu40_ng = df_base.groupby("cluster40")["group"].nunique()
    pure40 = set(clu40_ng[clu40_ng == 1].index)
    d40 = df_base[df_base["cluster40"].isin(pure40)].copy()
    d40["_is_rep"] = (d40["accession"] == d40["cluster40"]).astype(int)
    d40 = d40.sort_values(["cluster40", "_is_rep", "accession"], ascending=[True, False, True]).drop_duplicates(subset=["cluster40"], keep="first").drop(columns=["_is_rep"])
    a40 = data_mod._stratified_sample_n(d40[d40["group"] == "A_only"], 1000, rng, len_edges)
    b40 = data_mod._stratified_sample_n(d40[d40["group"] == "B_only"], 1000, rng, len_edges)
    ab40 = data_mod._stratified_sample_n(d40[d40["group"] == "AB"], 1000, rng, len_edges)
    n40 = data_mod._match_neither_exact(d40[d40["group"] == "Neither"], pd.concat([a40, b40]), 1500, rng, len_edges)
    n40_neg = data_mod._stratified_sample_n(n40, 500, rng, len_edges)
    n40_tr = n40[~n40["accession"].isin(set(n40_neg["accession"]))]
    split40 = {
        "A_train": sorted(a40["accession"].tolist()),
        "B_train": sorted(b40["accession"].tolist()),
        "N_train": sorted(n40_tr["accession"].tolist()),
        "AB_test": sorted(ab40["accession"].tolist()),
        "N_test": sorted(n40_neg["accession"].tolist()),
        "n_pure_clusters_40": int(len(pure40)),
    }

    # 2) 随机划分（允许同源族多成员跨集，作为乐观上界）
    ar = data_mod._stratified_sample_n(df_base[df_base["group"] == "A_only"], 1000, rng, len_edges)
    br = data_mod._stratified_sample_n(df_base[df_base["group"] == "B_only"], 1000, rng, len_edges)
    abr = data_mod._stratified_sample_n(df_base[df_base["group"] == "AB"], 1000, rng, len_edges)
    nr = data_mod._match_neither_exact(df_base[df_base["group"] == "Neither"], pd.concat([ar, br]), 1500, rng, len_edges)
    nr_neg = data_mod._stratified_sample_n(nr, 500, rng, len_edges)
    nr_tr = nr[~nr["accession"].isin(set(nr_neg["accession"]))]
    tr_c30 = set(pd.concat([ar, br, nr_tr])["cluster30"])
    te_ab_leak_frac = float(abr["cluster30"].isin(tr_c30).mean())
    split_rand = {
        "A_train": sorted(ar["accession"].tolist()),
        "B_train": sorted(br["accession"].tolist()),
        "N_train": sorted(nr_tr["accession"].tolist()),
        "AB_test": sorted(abr["accession"].tolist()),
        "N_test": sorted(nr_neg["accession"].tolist()),
        "ab_shared_clu30_with_train_frac": round(te_ab_leak_frac, 4),
    }
    print(f"[7A RAND] 随机划分 AB 测试集中与训练集共享 30% 簇的比例: {te_ab_leak_frac:.4f}")

    # 收集所有需要的 accession，剔除主缓存已有的
    h5_tr, h5_te = _h5_paths_main()
    cached = set()
    for p in (h5_tr, h5_te):
        with h5py.File(p, "r") as f:
            cached |= {a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]}

    needed = set()
    for sp in (split40, split_rand):
        for k in ("A_train", "B_train", "N_train", "AB_test", "N_test"):
            needed |= set(sp[k])
    new_accs = sorted(needed - cached)
    meta_out = {
        "split_40pct": split40,
        "split_random_homolog": split_rand,
        "n_total_unique_needed": len(needed),
        "n_already_cached": len(needed & cached),
        "n_new_to_embed": len(new_accs),
    }
    (config.DATA_DIR / "stage7_split_cmp.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    new_df = df_base[df_base["accession"].isin(set(new_accs))][["accession", "sequence", "length", "group"]]
    out_tsv = config.PROJECT_ROOT / "tmp" / "split_cmp_new_seqs.tsv"
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[OK] split_cmp 需补算 650M L8 新序列: {len(new_df)} 条 -> {out_tsv}")


def run_eval7a():
    S7_OUT.mkdir(parents=True, exist_ok=True)
    dev_df, splits = exp.load_dev_table()
    test_df, y_te, g_te, te_accs = _load_test_ab(splits)
    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)
    h5_tr_main, h5_te_main = _h5_paths_main()

    # 1. 多尺寸模型对比（8M / 35M / 150M / 650M）
    size_rows = []
    # 先加 650M 主结果引用
    fm = pd.read_csv(sorted((config.RESULTS_DIR / "final").glob("run_*/final_metrics.csv"))[-1])
    pt = pd.read_csv(config.RESULTS_DIR / "stage5_probes" / "probes_train.csv")
    s5_rec = json.loads((config.RESULTS_DIR / "stage5_probes" / "run_record.json").read_text(encoding="utf-8"))
    for p_name in ("A", "B"):
        pr = pt[pt["probe"] == p_name].iloc[0]
        fr = fm[(fm["probe"] == p_name) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
        size_rows.append({
            "model": "650M", "probe": p_name, "selected_layer": int(config.FROZEN_LAYER[p_name]),
            "val_auroc": pr["val_auroc"], "test_auroc": fr["auroc"],
            "test_ci_low": fr["ci_low"], "test_ci_high": fr["ci_high"],
            "test_auprc": fr["auprc"], "test_tpr_1fpr": fr["tpr_1fpr"],
            "cos_wA_wB_shared": round(float(s5_rec["cos_wA_wB"]["layer_8"]), 6),
        })

    for mkey, layers in SMALL_MODELS.items():
        h_tr = S7_CACHE / f"esm2_{mkey}_mean_trainval.h5"
        h_te = S7_CACHE / f"esm2_{mkey}_mean_test_AB.h5"
        assert h_tr.is_file() and h_te.is_file(), f"缺少 {mkey} 缓存"
        best_l = {}
        pipes = {}
        for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
            sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
            sub_va, y_va, g_va = exp._subset_binary(dev_df, va_accs, pos_g)
            best_auc, bl = -1.0, layers[0]
            for L in layers:
                Xtr = load_h5_aligned(h_tr, sub_tr["accession"].tolist(), L)
                _, cv_auc, _, _ = exp._select_alpha_and_oof(Xtr, y_tr, g_tr, list(config.ALPHA_GRID), seed=config.MAIN_SEED)
                if cv_auc > best_auc:
                    best_auc, bl = cv_auc, L
            best_l[p_name] = bl
            Xtr = load_h5_aligned(h_tr, sub_tr["accession"].tolist(), bl)
            Xva = load_h5_aligned(h_tr, sub_va["accession"].tolist(), bl)
            Xte = load_h5_aligned(h_te, te_accs, bl)
            res = exp.run_probe(Xtr, y_tr, g_tr, Xva, y_va, seed=config.MAIN_SEED)
            pipes[p_name] = res["pipe"]
            s_te = res["pipe"].predict_proba(Xte)[:, 1]
            b_te = exp.boot_metrics(y_te, s_te, draws_te)
            size_rows.append({
                "model": mkey, "probe": p_name, "selected_layer": bl,
                "val_auroc": round(res["auroc"], 6),
                "test_auroc": round(float(roc_auc_score(y_te, s_te)), 6),
                "test_ci_low": round(float(np.percentile(b_te, 2.5)), 6),
                "test_ci_high": round(float(np.percentile(b_te, 97.5)), 6),
                "test_auprc": round(float(average_precision_score(y_te, s_te)), 6),
                "test_tpr_1fpr": round(exp.tpr_at_fpr(y_te, s_te), 6),
                "cos_wA_wB_shared": None,
            })
            print(f"[7A SIZE] {mkey:4s} Probe {p_name} (L{bl:2d}) | val={res['auroc']:.4f} | test_AB={roc_auc_score(y_te, s_te):.4f} [{np.percentile(b_te,2.5):.4f}, {np.percentile(b_te,97.5):.4f}]")
        if best_l["A"] == best_l["B"]:
            c_val = exp._cosine_sim(pipes["A"].named_steps["clf"].coef_[0], pipes["B"].named_steps["clf"].coef_[0])
            for r in size_rows[-2:]:
                r["cos_wA_wB_shared"] = round(c_val, 6)
    pd.DataFrame(size_rows).to_csv(S7_OUT / "model_sizes.csv", index=False)

    # 2. 池化方式对比（650M L8: mean vs cls vs n_term_70 vs max）
    hp_tr = S7_CACHE / "poolings_L8_trainval.h5"
    hp_te = S7_CACHE / "poolings_L8_test_AB.h5"
    pool_rows = []
    def _load_key(path: Path, accs: list[str], key: str) -> np.ndarray:
        with h5py.File(path, "r") as f:
            raw = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
            a2i = {a: i for i, a in enumerate(raw)}
            mat = f[key][:]
        return mat[np.array([a2i[a] for a in accs], dtype=int)].astype(np.float32)

    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, _ = exp._subset_binary(dev_df, va_accs, pos_g)
        L = int(config.FROZEN_LAYER[p_name])
        Xtr_m = load_h5_aligned(h5_tr_main, sub_tr["accession"].tolist(), L)
        Xva_m = load_h5_aligned(h5_tr_main, sub_va["accession"].tolist(), L)
        Xte_m = load_h5_aligned(h5_te_main, te_accs, L)
        rm = exp.run_probe(Xtr_m, y_tr, g_tr, Xva_m, y_va, seed=config.MAIN_SEED)
        bm_te = exp.boot_metrics(y_te, rm["pipe"].predict_proba(Xte_m)[:, 1], draws_te)
        pool_rows.append({
            "probe": p_name, "pooling": "mean_main", "val_auroc": round(rm["auroc"], 6),
            "test_auroc": round(float(roc_auc_score(y_te, rm["pipe"].predict_proba(Xte_m)[:, 1])), 6),
            "test_ci_low": round(float(np.percentile(bm_te, 2.5)), 6), "test_ci_high": round(float(np.percentile(bm_te, 97.5)), 6),
            "diff_vs_mean": 0.0, "note": "main_preregistered",
        })
        for pk, note in (("cls_8", "official_not_recommended"), ("n_term_70_8", "prereg_alt_pooling"), ("max_8", "prereg_alt_pooling")):
            Xtr_p = _load_key(hp_tr, sub_tr["accession"].tolist(), pk)
            Xva_p = _load_key(hp_tr, sub_va["accession"].tolist(), pk)
            Xte_p = _load_key(hp_te, te_accs, pk)
            rp = exp.run_probe(Xtr_p, y_tr, g_tr, Xva_p, y_va, seed=config.MAIN_SEED)
            sp_te = rp["pipe"].predict_proba(Xte_p)[:, 1]
            bp_te = exp.boot_metrics(y_te, sp_te, draws_te)
            d_pm = bp_te - bm_te
            pool_rows.append({
                "probe": p_name, "pooling": pk.replace("_8", ""), "val_auroc": round(rp["auroc"], 6),
                "test_auroc": round(float(roc_auc_score(y_te, sp_te)), 6),
                "test_ci_low": round(float(np.percentile(bp_te, 2.5)), 6), "test_ci_high": round(float(np.percentile(bp_te, 97.5)), 6),
                "diff_vs_mean": round(float(d_pm.mean()), 6), "note": note,
            })
            print(f"[7A POOL] Probe {p_name} | {pk:12s} | val={rp['auroc']:.4f} | test_AB={roc_auc_score(y_te, sp_te):.4f} | Δ={d_pm.mean():+.4f}")
    pd.DataFrame(pool_rows).to_csv(S7_OUT / "poolings.csv", index=False)

    # 3. 聚类阈值与划分方式对比（30% 主划分 vs 40% 簇划分 vs 随机划分含同源）
    cmp_meta = json.loads((config.DATA_DIR / "stage7_split_cmp.json").read_text(encoding="utf-8"))
    h_new = S7_CACHE / "split_cmp_650M_L8.h5"
    emb_map: dict[str, np.ndarray] = {}
    for p in (h5_tr_main, h5_te_main, h_new):
        with h5py.File(p, "r") as f:
            accs = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
            mat = f["layer_8"][:]
            for a, v in zip(accs, mat):
                emb_map[a] = v.astype(np.float32)

    full_df = pd.read_csv(config.DATA_DIR / "swissprot_2026_04.tsv.gz", sep="\t", compression="gzip", usecols=["Entry"], low_memory=False)
    del full_df
    clu30 = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster30", "accession"])
    a2c30 = dict(zip(clu30["accession"], clu30["cluster30"]))

    split_rows = []
    for p_name in ("A", "B"):
        fr = fm[(fm["probe"] == p_name) & (fm["model"] == "MAIN_esm2_650M")].iloc[0]
        split_rows.append({
            "probe": p_name, "split_scheme": "cluster_30pct_main",
            "n_train_pos": 2000, "n_train_neg": 2000, "n_test_AB": 1658, "n_test_neg": 500,
            "test_auroc": fr["auroc"], "test_ci_low": fr["ci_low"], "test_ci_high": fr["ci_high"],
            "ab_shared_clu30_frac": 0.0,
        })
    for sname in ("split_40pct", "split_random_homolog"):
        sp = cmp_meta[sname]
        for p_name, pos_key in (("A", "A_train"), ("B", "B_train")):
            tr_a = sp[pos_key] + sp["N_train"]
            y_tr = np.array([1] * len(sp[pos_key]) + [0] * len(sp["N_train"]), dtype=int)
            g_tr = np.array([a2c30[a] for a in tr_a])
            te_a = sp["AB_test"] + sp["N_test"]
            y_t = np.array([1] * len(sp["AB_test"]) + [0] * len(sp["N_test"]), dtype=int)
            g_t = np.array([a2c30[a] for a in te_a])
            Xtr = np.stack([emb_map[a] for a in tr_a])
            Xte = np.stack([emb_map[a] for a in te_a])
            draws = exp.cluster_bootstrap_indices(g_t, y_t, config.N_BOOTSTRAP, config.MAIN_SEED)
            res = exp.run_probe(Xtr, y_tr, g_tr, Xte, y_t, seed=config.MAIN_SEED, draws=draws)
            split_rows.append({
                "probe": p_name, "split_scheme": sname,
                "n_train_pos": len(sp[pos_key]), "n_train_neg": len(sp["N_train"]),
                "n_test_AB": len(sp["AB_test"]), "n_test_neg": len(sp["N_test"]),
                "test_auroc": round(res["auroc"], 6), "test_ci_low": round(res["ci_low"], 6), "test_ci_high": round(res["ci_high"], 6),
                "ab_shared_clu30_frac": sp.get("ab_shared_clu30_with_train_frac", 0.0),
            })
            print(f"[7A SPLIT] {sname:22s} Probe {p_name} | test_AB={res['auroc']:.4f} [{res['ci_low']:.4f}, {res['ci_high']:.4f}]")
    pd.DataFrame(split_rows).to_csv(S7_OUT / "split_comparison.csv", index=False)

    rec = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "status": "stage7A_complete",
    }
    (S7_OUT / "run_record_7a.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("[OK] Stage 7A 全部评估完成！")


def main():
    S7_OUT.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("local", "eval7a"), required=True)
    args = ap.parse_args()
    if args.part == "local":
        dev_df, splits = exp.load_dev_table()
        test_df, _, _, _ = _load_test_ab(splits)
        h5_tr, h5_te = _h5_paths_main()
        run_layer_profile_650M(dev_df, test_df, splits, h5_tr, h5_te)
        run_nonlinear_mlp(dev_df, test_df, splits, h5_tr, h5_te)
        run_nn_identity_stratified(test_df, h5_te)
        run_temporal_and_uniref(test_df, h5_te)
        prepare_split_comparison()
    elif args.part == "eval7a":
        run_eval7a()


if __name__ == "__main__":
    main()
