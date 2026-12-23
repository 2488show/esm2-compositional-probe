"""阶段 7B：额外特征对稳健性 / 探索性评估脚本（独立于阶段 6 主结果，不改动 results/final/ 或 config.py）。

用法：
    python stage7b_extra_pairs.py --part prepare        # 构建 3 组独立纯净 30% 簇数据集 + 写出待算 orig 与 B3 TSV
    python stage7b_extra_pairs.py --part select_layers  # 仅在各对 trainval 上选层，输出 B3 所需最小层集合
    python stage7b_extra_pairs.py --part eval           # 逐对独立评估 MAIN + B1–B4 + cos(w_A, w_B) + 探索性判读
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config
import data as data_mod
import experiment as exp

S7_OUT = config.RESULTS_DIR / "stage7_robustness"
S7_CACHE = config.CACHE_DIR / "stage7"
PAIRS_JSON = config.DATA_DIR / "stage7b_pairs.json"
SELECTED_JSON = config.DATA_DIR / "stage7b_selected_layers.json"
LAYERS = [0, 8, 16, 25, 33]


def _main_h5_paths() -> tuple[Path, Path]:
    rev_short = config.ESM2_MODELS[config.MODEL_KEY]["revision"][:8]
    h_tr = config.CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_trainval.h5"
    h_te = config.TEST_AB_CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_test_AB.h5"
    return h_tr, h_te


def _pair_defs(df: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray, np.ndarray]]:
    return [
        ("ActSite_x_SP", "ft_act_site", "ft_signal", df["Active site"].notna().to_numpy(bool), df["Signal peptide"].notna().to_numpy(bool)),
        ("Disulfid_x_TM", "ft_disulfid", "ft_transmem", df["Disulfide bond"].notna().to_numpy(bool), df["Transmembrane"].notna().to_numpy(bool)),
        (
            "ZnBind_x_TM",
            'ft_binding:"Zn(2+)"',
            "ft_transmem",
            df["Binding site"].fillna("").str.contains('/ligand="Zn(2+)"', regex=False).to_numpy(bool),
            df["Transmembrane"].notna().to_numpy(bool),
        ),
    ]


def _cos_sim(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / denom) if denom > 0 else 0.0


def _shuffle_seq_deterministic(acc: str, seq: str, seed_tag: int = 42) -> str:
    seed_int = int.from_bytes(hashlib.sha256(f"{seed_tag}:{acc}".encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed_int)
    chars = list(seq.upper())
    rng.shuffle(chars)
    shuf = "".join(chars)
    assert len(shuf) == len(seq) and Counter(shuf) == Counter(seq.upper()), f"打乱未保持组成: {acc}"
    return shuf


def _load_emb_map(h5_paths: list[Path], layers: list[int], needed: set[str]) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {L: {} for L in layers}
    for p in h5_paths:
        if not p.is_file():
            continue
        with h5py.File(p, "r") as f:
            raw_accs = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
            idx_keep = [i for i, a in enumerate(raw_accs) if a in needed]
            if not idx_keep:
                continue
            idx_arr = np.array(idx_keep, dtype=np.int64)
            accs_keep = [raw_accs[i] for i in idx_keep]
            for L in layers:
                key = f"layer_{L}"
                if key not in f:
                    continue
                mat = f[key][:]
                sub = mat[idx_arr].astype(np.float32)
                assert not np.isnan(sub).any() and not (sub == 0).all(axis=1).any()
                for a, v in zip(accs_keep, sub):
                    out[L][a] = v
    return out


def _stratified_split_holdout(df_sub: pd.DataFrame, n_val: int, rng: np.random.Generator, len_edges: np.ndarray) -> tuple[list[str], list[str]]:
    val_df = data_mod._stratified_sample_n(df_sub, n_val, rng, len_edges)
    val_set = set(val_df["accession"].tolist())
    tr_accs = sorted(df_sub.loc[~df_sub["accession"].isin(val_set), "accession"].tolist())
    return tr_accs, sorted(val_set)


def run_prepare() -> None:
    gz_path, release, expected_total = data_mod.download_swissprot()
    df_base, _ = data_mod.load_filter_dedup(gz_path, expected_total, release)
    clu30 = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster_id", "accession"])
    df_base = pd.merge(df_base, clu30, on="accession", how="inner", validate="one_to_one")
    assert len(df_base) == 452500 and df_base["cluster_id"].nunique() == 65333

    pairs_meta: dict[str, object] = {"release": release, "seed": config.MAIN_SEED, "pairs": {}}
    all_needed: set[str] = set()

    for idx_p, (pname, feat_a, feat_b, has_a, has_b) in enumerate(_pair_defs(df_base)):
        rng = np.random.default_rng(config.MAIN_SEED)
        df_p = df_base[["accession", "cluster_id", "length", "tax_domain"]].copy()
        df_p["group"] = np.where(has_a & has_b, "AB", np.where(has_a & ~has_b, "A_only", np.where(~has_a & has_b, "B_only", "Neither")))

        # 共现 OR（全量 452,500）
        n11 = int((has_a & has_b).sum())
        n10 = int((has_a & ~has_b).sum())
        n01 = int((~has_a & has_b).sum())
        n00 = int((~has_a & ~has_b).sum())
        cooc_or = (n11 * n00) / max(1, n10 * n01)

        # 仅保留纯净 30% 簇，每簇取 1 条代表（优先簇中心代表）
        clu_ng = df_p.groupby("cluster_id")["group"].nunique()
        pure_clus = set(clu_ng[clu_ng == 1].index)
        n_mixed = int((clu_ng > 1).sum())
        d_pure = df_p[df_p["cluster_id"].isin(pure_clus)].copy()
        d_pure["_is_rep"] = (d_pure["accession"] == d_pure["cluster_id"]).astype(int)
        d_pure = d_pure.sort_values(["cluster_id", "_is_rep", "accession"], ascending=[True, False, True]).drop_duplicates(subset=["cluster_id"], keep="first").drop(columns=["_is_rep"])

        pure_counts = {g: int((d_pure["group"] == g).sum()) for g in ("A_only", "B_only", "AB", "Neither")}

        # 长度十分位边界（基于 A_only ∪ B_only 纯簇代表）
        ab_union_len = d_pure.loc[d_pure["group"].isin(["A_only", "B_only"]), "length"].to_numpy()
        len_edges = np.unique(np.quantile(ab_union_len, np.linspace(0, 1, 11)))
        len_edges[0] = d_pure["length"].min() - 1
        len_edges[-1] = d_pure["length"].max() + 1

        a_df = data_mod._stratified_sample_n(d_pure[d_pure["group"] == "A_only"], 1250, rng, len_edges)
        b_df = data_mod._stratified_sample_n(d_pure[d_pure["group"] == "B_only"], 1250, rng, len_edges)
        ab_df = d_pure[d_pure["group"] == "AB"].copy()
        target_df = pd.concat([a_df, b_df], ignore_index=True)

        smd_before = data_mod._compute_smd(target_df, d_pure[d_pure["group"] == "Neither"])
        n_df = data_mod._match_neither_exact(d_pure[d_pure["group"] == "Neither"], target_df, 1750, rng, len_edges)
        smd_after = data_mod._compute_smd(target_df, n_df)
        max_smd_after = max(abs(v) for v in smd_after.values())
        assert max_smd_after < 0.10, f"{pname} 匹配后 max|SMD|={max_smd_after:.4f} >= 0.10"

        a_tr, a_va = _stratified_split_holdout(a_df, 250, rng, len_edges)
        b_tr, b_va = _stratified_split_holdout(b_df, 250, rng, len_edges)
        n_neg_df = data_mod._stratified_sample_n(n_df, 500, rng, len_edges)
        n_neg_set = set(n_neg_df["accession"].tolist())
        n_dev_df = n_df[~n_df["accession"].isin(n_neg_set)]
        n_tr, n_va = _stratified_split_holdout(n_dev_df, 250, rng, len_edges)
        ab_accs = sorted(ab_df["accession"].tolist())
        n_neg_accs = sorted(n_neg_set)

        # 严格检查 4 个子集之间零 30% 簇重叠、N_protein == N_cluster
        a2c = dict(zip(d_pure["accession"], d_pure["cluster_id"]))
        sets = {
            "trainval": a_tr + b_tr + n_tr,
            "val_holdout": a_va + b_va + n_va,
            "AB": ab_accs,
            "final_neg": n_neg_accs,
        }
        all_p = [a for lst in sets.values() for a in lst]
        all_c = [a2c[a] for a in all_p]
        assert len(all_p) == len(set(all_p)), f"{pname} 存在重复 accession!"
        assert len(all_c) == len(set(all_c)), f"{pname} 存在跨集 30% 簇重叠!"
        assert len(a_tr) == 1000 and len(a_va) == 250
        assert len(b_tr) == 1000 and len(b_va) == 250
        assert len(n_tr) == 1000 and len(n_va) == 250 and len(n_neg_accs) == 500

        pairs_meta["pairs"][pname] = {
            "feat_A": feat_a,
            "feat_B": feat_b,
            "cooccurrence_or": round(float(cooc_or), 4),
            "n_mixed_clusters": n_mixed,
            "pure_cluster_pool": pure_counts,
            "max_abs_smd_before": round(max(abs(v) for v in smd_before.values()), 4),
            "max_abs_smd_after": round(max_smd_after, 4),
            "smd_after": {k: round(float(v), 4) for k, v in smd_after.items()},
            "splits": {
                "A_trainval": a_tr, "A_val": a_va,
                "B_trainval": b_tr, "B_val": b_va,
                "N_trainval": n_tr, "N_val": n_va,
                "N_final_neg": n_neg_accs,
                "AB": ab_accs,
            },
            "counts": {
                "trainval": len(sets["trainval"]),
                "val_holdout": len(sets["val_holdout"]),
                "AB": len(ab_accs),
                "final_neg": len(n_neg_accs),
            },
        }
        all_needed |= set(all_p)
        print(
            f"[7B PREP] {pname:14s} | pure_clu={pure_counts} | OR={cooc_or:.3f} | "
            f"max|SMD|={max_smd_after:.4f} | sampled(tr/va/AB/neg)=(3000/750/{len(ab_accs)}/500)"
        )

    # 减去主 650M 缓存已有序列（主缓存已含 0,8,16,25,33 全部 5 层）
    h_tr, h_te = _main_h5_paths()
    cached_main: set[str] = set()
    for p in (h_tr, h_te):
        with h5py.File(p, "r") as f:
            cached_main |= {a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]}

    new_orig_accs = sorted(all_needed - cached_main)
    all_b3_accs = sorted(all_needed)
    pairs_meta["n_total_unique_accessions"] = len(all_needed)
    pairs_meta["n_reused_from_main_cache"] = len(all_needed & cached_main)
    pairs_meta["n_new_orig_to_embed"] = len(new_orig_accs)
    pairs_meta["n_b3_to_embed"] = len(all_b3_accs)
    PAIRS_JSON.write_text(json.dumps(pairs_meta, indent=2) + "\n", encoding="utf-8")

    # 写出新 orig TSV
    tmp_dir = config.PROJECT_ROOT / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sub_orig = df_base[df_base["accession"].isin(set(new_orig_accs))][["accession", "sequence", "length"]].sort_values("accession")
    orig_tsv = tmp_dir / "stage7b_new_orig.tsv"
    sub_orig.to_csv(orig_tsv, sep="\t", index=False)

    # 写出全部 B3 组成保持打乱 TSV（按 accession 确定性种子打乱）
    sub_all = df_base[df_base["accession"].isin(all_needed)][["accession", "sequence", "length"]].sort_values("accession").copy()
    sub_all["sequence"] = [_shuffle_seq_deterministic(a, s, config.MAIN_SEED) for a, s in zip(sub_all["accession"], sub_all["sequence"])]
    b3_tsv = tmp_dir / "stage7b_all_b3.tsv"
    sub_all.to_csv(b3_tsv, sep="\t", index=False)

    print(
        f"[OK] Stage 7B 准备完成 | 3 对去重总计={len(all_needed)} | 复用主缓存={len(all_needed & cached_main)} | "
        f"需补算 orig={len(sub_orig)} -> {orig_tsv} | 需算 B3={len(sub_all)} -> {b3_tsv}"
    )


def _select_layers_core(meta: dict, emb_orig: dict[int, dict[str, np.ndarray]], a2c: dict[str, str]) -> dict:
    selected: dict[str, dict[str, object]] = {}
    needed_layers: set[int] = set()
    for pname, pinfo in meta["pairs"].items():
        sp = pinfo["splits"]
        selected[pname] = {}
        for probe, pos_key in (("A", "A_trainval"), ("B", "B_trainval")):
            accs = sp[pos_key] + sp["N_trainval"]
            y = np.array([1] * len(sp[pos_key]) + [0] * len(sp["N_trainval"]), dtype=int)
            g = np.array([a2c[a] for a in accs])
            best_auc, best_l, best_alpha = -1.0, LAYERS[0], 1.0
            scan = {}
            for L in LAYERS:
                X = np.stack([emb_orig[L][a] for a in accs])
                a_star, cv_auc, _, _ = exp._select_alpha_and_oof(X, y, g, list(config.ALPHA_GRID), seed=config.MAIN_SEED)
                scan[str(L)] = round(float(cv_auc), 6)
                if cv_auc > best_auc:
                    best_auc, best_l, best_alpha = cv_auc, L, a_star
            selected[pname][probe] = {
                "best_layer": int(best_l),
                "best_alpha": float(best_alpha),
                "cv_auroc": round(float(best_auc), 6),
                "layer_scan_cv": scan,
            }
            needed_layers.add(int(best_l))
            print(f"[7B LAYER] {pname:14s} Probe {probe} -> L{best_l:2d} (alpha={best_alpha}, CV={best_auc:.5f})")
    out = {"selected": selected, "needed_b3_layers": sorted(needed_layers)}
    SELECTED_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 已写出选层结果: {SELECTED_JSON} | needed_b3_layers={sorted(needed_layers)}")
    return out


def run_select_layers() -> None:
    meta = json.loads(PAIRS_JSON.read_text(encoding="utf-8"))
    all_needed = {a for pinfo in meta["pairs"].values() for lst in pinfo["splits"].values() for a in lst}
    h_tr, h_te = _main_h5_paths()
    h_new = S7_CACHE / "s7b_650M_orig.h5"
    emb_orig = _load_emb_map([h_tr, h_te, h_new], LAYERS, all_needed)
    for L in LAYERS:
        missing = all_needed - set(emb_orig[L].keys())
        assert not missing, f"orig embedding layer {L} 缺失 {len(missing)} 条!"
    clu30 = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster_id", "accession"])
    a2c = dict(zip(clu30["accession"], clu30["cluster_id"]))
    _select_layers_core(meta, emb_orig, a2c)


def _exploratory_verdict(res_a: dict, res_b: dict, b3_a_d_lo: float, b3_b_d_lo: float, b1_a_d_lo: float, b1_b_d_lo: float, b2_a_d_lo: float, b2_b_d_lo: float, cos_val: float | None) -> str:
    if cos_val is not None and abs(cos_val) > config.COS_FAILURE_THRESHOLD:
        return "Inconclusive_cos_gt_0.8"
    a_auroc_base = (res_a["auroc"] >= 0.70 and res_a["ci_low"] > 0.60 and b3_a_d_lo > 0.05 and b1_a_d_lo > 0.05 and b2_a_d_lo > 0.05)
    b_auroc_base = (res_b["auroc"] >= 0.70 and res_b["ci_low"] > 0.60 and b3_b_d_lo > 0.05 and b1_b_d_lo > 0.05 and b2_b_d_lo > 0.05)
    a_non_deg = ((res_a["d_single_ci_low"] <= 0.0 <= res_a["d_single_ci_high"]) or (res_a["d_single_ci_low"] > -0.10))
    b_non_deg = ((res_b["d_single_ci_low"] <= 0.0 <= res_b["d_single_ci_high"]) or (res_b["d_single_ci_low"] > -0.10))
    a_pass = a_auroc_base and a_non_deg
    b_pass = b_auroc_base and b_non_deg
    a_fail = (res_a["ci_high"] < 0.60)
    b_fail = (res_b["ci_high"] < 0.60)
    if a_pass and b_pass:
        return "Case2_both_decodable_exploratory"
    if a_auroc_base and b_auroc_base and not (a_non_deg and b_non_deg):
        return "Case2_failed_delta_drop_exploratory"
    if a_fail and b_fail:
        return "Case1_neither_decodable_exploratory"
    if (a_pass and b_fail) or (b_pass and a_fail):
        return "Case3_one_decodable_exploratory"
    return "Mixed_borderline_exploratory"


def run_eval() -> None:
    S7_OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(PAIRS_JSON.read_text(encoding="utf-8"))
    all_needed = {a for pinfo in meta["pairs"].values() for lst in pinfo["splits"].values() for a in lst}

    h_tr, h_te = _main_h5_paths()
    h_new = S7_CACHE / "s7b_650M_orig.h5"
    h_b3 = S7_CACHE / "s7b_650M_b3.h5"
    assert h_b3.is_file(), f"缺少 B3 缓存: {h_b3}"

    emb_orig = _load_emb_map([h_tr, h_te, h_new], LAYERS, all_needed)
    for L in LAYERS:
        missing = all_needed - set(emb_orig[L].keys())
        assert not missing, f"orig layer {L} 缺少 {len(missing)} 条!"

    clu30 = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster_id", "accession"])
    a2c = dict(zip(clu30["accession"], clu30["cluster_id"]))

    if SELECTED_JSON.is_file():
        sel_meta = json.loads(SELECTED_JSON.read_text(encoding="utf-8"))
    else:
        sel_meta = _select_layers_core(meta, emb_orig, a2c)

    b3_layers = sel_meta["needed_b3_layers"]
    emb_b3 = _load_emb_map([h_b3], b3_layers, all_needed)
    for L in b3_layers:
        missing = all_needed - set(emb_b3[L].keys())
        assert not missing, f"B3 layer {L} 缺少 {len(missing)} 条!"

    gz_path, release, expected_total = data_mod.download_swissprot()
    df_base, _ = data_mod.load_filter_dedup(gz_path, expected_total, release)
    df_meta = df_base[df_base["accession"].isin(all_needed)][["accession", "sequence", "length", "tax_domain"]].copy().set_index("accession")

    main_rows = []
    base_rows = []
    pair_verdicts = {}

    for pname, pinfo in meta["pairs"].items():
        sp = pinfo["splits"]
        te_accs = sp["AB"] + sp["N_final_neg"]
        y_te = np.array([1] * len(sp["AB"]) + [0] * len(sp["N_final_neg"]), dtype=int)
        g_te = np.array([a2c[a] for a in te_accs])
        draws_te = exp.cluster_bootstrap_indices(g_te, y_te, config.N_BOOTSTRAP, config.MAIN_SEED)

        # 计算 L8 与 L33 的 cos(w_A, w_B)
        cos_by_layer: dict[str, float] = {}
        for cL in sorted({8, 33, sel_meta["selected"][pname]["A"]["best_layer"], sel_meta["selected"][pname]["B"]["best_layer"]}):
            pipes_c = {}
            for probe, pos_key in (("A", "A_trainval"), ("B", "B_trainval")):
                tr_a = sp[pos_key] + sp["N_trainval"]
                y_tr = np.array([1] * len(sp[pos_key]) + [0] * len(sp["N_trainval"]), dtype=int)
                g_tr = np.array([a2c[a] for a in tr_a])
                X_tr = np.stack([emb_orig[cL][a] for a in tr_a])
                a_star, _, _, _ = exp._select_alpha_and_oof(X_tr, y_tr, g_tr, list(config.ALPHA_GRID), seed=config.MAIN_SEED)
                pipe = exp._make_pipe(a_star)
                pipe.fit(X_tr, y_tr)
                pipes_c[probe] = pipe
            cos_by_layer[f"L{cL}"] = round(_cos_sim(pipes_c["A"].named_steps["clf"].coef_[0], pipes_c["B"].named_steps["clf"].coef_[0]), 4)

        res_main: dict[str, dict] = {}
        b_delta_lo: dict[str, dict[str, float]] = {}
        la = int(sel_meta["selected"][pname]["A"]["best_layer"])
        lb = int(sel_meta["selected"][pname]["B"]["best_layer"])
        cos_shared = cos_by_layer.get(f"L{la}") if la == lb else None

        for probe, pos_key, val_pos_key in (("A", "A_trainval", "A_val"), ("B", "B_trainval", "B_val")):
            L = int(sel_meta["selected"][pname][probe]["best_layer"])
            tr_a = sp[pos_key] + sp["N_trainval"]
            va_a = sp[val_pos_key] + sp["N_val"]
            y_tr = np.array([1] * len(sp[pos_key]) + [0] * len(sp["N_trainval"]), dtype=int)
            g_tr = np.array([a2c[a] for a in tr_a])
            y_va = np.array([1] * len(sp[val_pos_key]) + [0] * len(sp["N_val"]), dtype=int)
            g_va = np.array([a2c[a] for a in va_a])
            draws_va = exp.cluster_bootstrap_indices(g_va, y_va, config.N_BOOTSTRAP, config.MAIN_SEED)

            Xtr_m = np.stack([emb_orig[L][a] for a in tr_a])
            Xva_m = np.stack([emb_orig[L][a] for a in va_a])
            Xte_m = np.stack([emb_orig[L][a] for a in te_accs])

            r_va = exp.run_probe(Xtr_m, y_tr, g_tr, Xva_m, y_va, seed=config.MAIN_SEED, draws=draws_va)
            s_te = r_va["pipe"].predict_proba(Xte_m)[:, 1]
            b_te = exp.boot_metrics(y_te, s_te, draws_te)
            te_auc = float(roc_auc_score(y_te, s_te))
            d_single = b_te - r_va["boots"]
            ab_rec = float((s_te[y_te == 1] >= r_va["threshold"]).mean())

            res_main[probe] = {
                "auroc": te_auc,
                "ci_low": float(np.percentile(b_te, 2.5)),
                "ci_high": float(np.percentile(b_te, 97.5)),
                "d_single_ci_low": float(np.percentile(d_single, 2.5)),
                "d_single_ci_high": float(np.percentile(d_single, 97.5)),
                "boots": b_te,
            }

            main_rows.append({
                "pair": pname,
                "feat_A": pinfo["feat_A"],
                "feat_B": pinfo["feat_B"],
                "cooccurrence_or": pinfo["cooccurrence_or"],
                "probe": probe,
                "selected_layer": L,
                "best_alpha": r_va["best_alpha"],
                "n_trainval": len(tr_a),
                "n_val_holdout": len(va_a),
                "n_test_AB": len(sp["AB"]),
                "n_test_neg": len(sp["N_final_neg"]),
                "val_auroc": round(r_va["auroc"], 6),
                "val_ci_low": round(r_va["ci_low"], 6),
                "val_ci_high": round(r_va["ci_high"], 6),
                "test_auroc": round(te_auc, 6),
                "test_ci_low": round(float(np.percentile(b_te, 2.5)), 6),
                "test_ci_high": round(float(np.percentile(b_te, 97.5)), 6),
                "test_auprc": round(float(average_precision_score(y_te, s_te)), 6),
                "test_tpr_1fpr": round(exp.tpr_at_fpr(y_te, s_te), 6),
                "ab_recall_at_thr": round(ab_rec, 6),
                "delta_vs_single": round(float(d_single.mean()), 6),
                "delta_vs_single_ci_low": round(float(np.percentile(d_single, 2.5)), 6),
                "delta_vs_single_ci_high": round(float(np.percentile(d_single, 97.5)), 6),
                "cos_L8": cos_by_layer.get("L8"),
                "cos_L33": cos_by_layer.get("L33"),
                "cos_shared_selected": cos_shared,
                "note": "exploratory_robustness_separate_pair",
            })

            # Baselines B1 / B2 / B3 / B4
            df_tr = df_meta.loc[tr_a].reset_index()
            df_te = df_meta.loc[te_accs].reset_index()
            baselines = [
                ("B1_length", exp.make_length_features(df_tr), exp.make_length_features(df_te), False),
                ("B2_aac", exp.make_comp_features(df_tr["sequence"].tolist()), exp.make_comp_features(df_te["sequence"].tolist()), False),
                ("B3_shuffled_esm2", np.stack([emb_b3[L][a] for a in tr_a]), np.stack([emb_b3[L][a] for a in te_accs]), False),
                ("B4_kmer3", exp.make_3mer_features(df_tr["sequence"].tolist()), exp.make_3mer_features(df_te["sequence"].tolist()), True),
            ]
            b_delta_lo[probe] = {}
            for bname, Xb_tr, Xb_te, is_sp in baselines:
                rb = exp.run_probe(Xb_tr, y_tr, g_tr, Xb_te, y_te, seed=config.MAIN_SEED, is_sparse=is_sp, draws=draws_te)
                diff = b_te - rb["boots"]
                d_lo = float(np.percentile(diff, 2.5))
                d_hi = float(np.percentile(diff, 97.5))
                b_delta_lo[probe][bname] = d_lo
                base_rows.append({
                    "pair": pname,
                    "probe": probe,
                    "layer": L if bname == "B3_shuffled_esm2" else -1,
                    "baseline": bname,
                    "auroc": round(rb["auroc"], 6),
                    "ci_low": round(rb["ci_low"], 6),
                    "ci_high": round(rb["ci_high"], 6),
                    "auprc": round(rb["auprc"], 6),
                    "main_minus_base": round(float(diff.mean()), 6),
                    "diff_ci_low": round(d_lo, 6),
                    "diff_ci_high": round(d_hi, 6),
                    "note": "exploratory_robustness_separate_pair",
                })
                print(
                    f"[7B BASE] {pname:14s} P{probe} L{L:2d} | {bname:16s}={rb['auroc']:.4f} "
                    f"| MAIN-B={diff.mean():+.4f} [{d_lo:+.4f}, {d_hi:+.4f}]"
                )

            print(
                f"[7B MAIN] {pname:14s} P{probe} L{L:2d} | val={r_va['auroc']:.4f} -> "
                f"AB={te_auc:.4f} [{np.percentile(b_te,2.5):.4f}, {np.percentile(b_te,97.5):.4f}] | "
                f"Δ_single={d_single.mean():+.4f} | rec={ab_rec:.4f}"
            )

        verdict = _exploratory_verdict(
            res_main["A"], res_main["B"],
            b_delta_lo["A"]["B3_shuffled_esm2"], b_delta_lo["B"]["B3_shuffled_esm2"],
            b_delta_lo["A"]["B1_length"], b_delta_lo["B"]["B1_length"],
            b_delta_lo["A"]["B2_aac"], b_delta_lo["B"]["B2_aac"],
            cos_shared if cos_shared is not None else cos_by_layer.get("L8"),
        )
        pair_verdicts[pname] = {"verdict": verdict, "cos": cos_by_layer, "cos_shared_selected": cos_shared}
        print(f"[7B VERDICT] {pname:14s} -> {verdict} | cos={cos_by_layer}")

    pd.DataFrame(main_rows).to_csv(S7_OUT / "extra_feature_pairs.csv", index=False)
    pd.DataFrame(base_rows).to_csv(S7_OUT / "extra_feature_pairs_baselines.csv", index=False)
    rec = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(config.PROJECT_ROOT), text=True).strip(),
        "status": "stage7B_complete",
        "pair_verdicts": pair_verdicts,
        "needed_b3_layers": b3_layers,
        "note": "All Stage 7B outputs are exploratory robustness checks separate from Stage 6 primary results.",
    }
    (S7_OUT / "run_record_7b.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("[OK] Stage 7B 全部评估完成！")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("prepare", "select_layers", "eval"), required=True)
    args = ap.parse_args()
    if args.part == "prepare":
        run_prepare()
    elif args.part == "select_layers":
        run_select_layers()
    elif args.part == "eval":
        run_eval()


if __name__ == "__main__":
    main()
