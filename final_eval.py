"""阶段 6 专用最终评估脚本（原则上只运行一次）。

关键约束（CLAUDE.md 红线 1/9/10、运行循环.md 第 5 节、预注册.md G 节）：
- 仅在阶段 6 闸门全部通过且用户明确说“跑”之后执行。
- 运行前必须执行 `git tag final-eval-2026-12-23`。
- 本脚本是全项目中唯一允许读取 `cache/test_AB/` 的脚本。
- 结果只能追加写入 `results/final/run_<timestamp>/`，不得覆盖历史结果。
- 主探针直接加载阶段 5 冻结的 `frozen_probes.joblib`，绝不重新训练主探针。
"""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config
from embed import load_h5_aligned
import experiment as exp

KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def _make_nonloc_confounders(df: pd.DataFrame) -> np.ndarray:
    """不含亚细胞定位注释文本的纯混杂基线特征（长度 + log 长度 + 20 维组成 + 4 分类学域）。"""
    base = np.hstack([df["length"].astype(float).to_numpy().reshape(-1, 1), exp.make_comp_features(df["sequence"].tolist())])
    dom = np.zeros((len(df), len(exp.TAX_DOMAINS)), dtype=np.float64)
    for j, d in enumerate(exp.TAX_DOMAINS):
        dom[:, j] = (df["tax_domain"] == d).astype(float).to_numpy()
    return np.hstack([base, dom])


def _tm_physicochem_stats(sub_df: pd.DataFrame) -> dict[str, list[float]]:
    """计算每个跨膜段的 Kyte–Doolittle 疏水性均值、段长与相对位置（中点 / 蛋白全长）。"""
    hydros, lens, rel_pos = [], [], []
    for rec in sub_df.to_dict(orient="records"):
        seq = str(rec["sequence"]).upper()
        L_seq = len(seq)
        spans, _ = exp.parse_feature_spans(rec["Transmembrane"], "TRANSMEM")
        for a, b in spans:
            if 1 <= a <= b <= L_seq:
                seg = seq[a - 1 : b]
                hydros.append(float(np.mean([KD_SCALE[ch] for ch in seg])))
                lens.append(float(len(seg)))
                rel_pos.append(float(((a + b) / 2.0) / L_seq))
    return {"kd_hydro": hydros, "tm_len": lens, "rel_pos": rel_pos}


def _cohens_d(x1: np.ndarray, x0: np.ndarray) -> float:
    v1, v0 = np.var(x1, ddof=1), np.var(x0, ddof=1)
    sp = np.sqrt((v1 + v0) / 2.0)
    return float((x1.mean() - x0.mean()) / sp) if sp > 0 else 0.0


def main() -> None:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = config.FINAL_RESULTS_DIR / f"run_{ts}"
    assert not out_dir.exists(), f"只追加目录已存在: {out_dir}"

    # 1. 前置检查：冻结探针、预注册时间、隔离缓存存在性
    frozen_path = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
    assert frozen_path.is_file(), f"缺少冻结探针: {frozen_path}"
    frozen_probes = joblib.load(frozen_path)
    stage5_rec = json.loads((config.RESULTS_DIR / "stage5_probes" / "run_record.json").read_text(encoding="utf-8"))

    m_info = config.ESM2_MODELS[config.MODEL_KEY]
    rev_short = m_info["revision"][:8]
    h5_tr_main = config.CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_trainval.h5"
    h5_tr_b3 = config.CACHE_DIR / f"b3_esm2_650M_{rev_short}_mean_trainval.h5"
    h5_tr_b5 = config.CACHE_DIR / "b5_rand_esm2_650M_mean_trainval.h5"
    h5_te_main = config.TEST_AB_CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_test_AB.h5"
    h5_te_b3 = config.TEST_AB_CACHE_DIR / f"b3_esm2_650M_{rev_short}_mean_test_AB.h5"
    h5_te_b5 = config.TEST_AB_CACHE_DIR / "b5_rand_esm2_650M_mean_test_AB.h5"

    prereg_ts = float(
        subprocess.check_output(
            ["git", "log", "--diff-filter=A", "--format=%ct", "-n", "1", "--", "预注册.md"],
            cwd=str(config.PROJECT_ROOT),
            text=True,
        ).strip()
    )
    for p in (h5_tr_main, h5_tr_b3, h5_tr_b5, h5_te_main, h5_te_b3, h5_te_b5):
        assert p.is_file(), f"缺少缓存文件: {p}"
        if "test_AB" in str(p):
            assert p.stat().st_mtime > prereg_ts, f"隔离缓存 mtime 早于 预注册.md: {p}"

    # 2. 加载数据并严格验证 zero overlap
    splits_payload = json.loads((config.DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    full_df = pd.read_csv(config.DATA_DIR / "groups.tsv", sep="\t", low_memory=False)
    dev_df, _ = exp.load_dev_table()

    test_ids = pd.DataFrame({"accession": sorted(splits_payload["test_AB"]["all"])})
    test_df = pd.merge(test_ids, full_df, on="accession", how="inner", validate="one_to_one")
    assert len(test_df) == 2158, f"test_AB 行数异常: {len(test_df)}"
    assert test_df["accession"].is_unique and test_df["cluster_id"].is_unique

    ab_set = set(splits_payload["test_AB"]["AB"])
    neg_set = set(splits_payload["test_AB"]["Neither_final_neg"])
    assert len(ab_set) == 1658 and len(neg_set) == 500 and not (ab_set & neg_set)

    test_df["y"] = test_df["accession"].isin(ab_set).astype(int)
    test_df = test_df.sort_values("accession").reset_index(drop=True)
    y_test = test_df["y"].to_numpy()
    g_test = test_df["cluster_id"].to_numpy()
    te_accs = test_df["accession"].tolist()

    # 显式断言簇零重叠
    main_tr_accs = splits_payload["splits"]["main"]["trainval"]
    main_va_accs = splits_payload["splits"]["main"]["val_holdout"]
    acc2clu = dict(zip(full_df["accession"], full_df["cluster_id"]))
    assert not ({acc2clu[a] for a in te_accs} & {acc2clu[a] for a in main_tr_accs})
    assert not ({acc2clu[a] for a in te_accs} & {acc2clu[a] for a in main_va_accs})

    # 预生成同一套按簇 bootstrap 索引
    draws_test = exp.cluster_bootstrap_indices(g_test, y_test, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)

    # 非 embedding 特征（全部逐样本确定性计算）
    X_len_dev = exp.make_length_features(dev_df)
    X_len_te = exp.make_length_features(test_df)
    X_comp_dev = exp.make_comp_features(dev_df["sequence"].tolist())
    X_comp_te = exp.make_comp_features(test_df["sequence"].tolist())
    X_3mer_dev = exp.make_3mer_features(dev_df["sequence"].tolist())
    X_3mer_te = exp.make_3mer_features(test_df["sequence"].tolist())
    X_conf_dev = exp.make_confounder_features(dev_df)
    X_conf_te = exp.make_confounder_features(test_df)
    X_noloc_dev = _make_nonloc_confounders(dev_df)
    X_noloc_te = _make_nonloc_confounders(test_df)
    dev_acc2row = {a: i for i, a in enumerate(dev_df["accession"].tolist())}

    # 跨膜段数量（为 10.3 预计算）
    tm_counts = []
    for rec in test_df.to_dict(orient="records"):
        if rec["y"] == 1:
            spans, _ = exp.parse_feature_spans(rec["Transmembrane"], "TRANSMEM")
            tm_counts.append(len(spans))
        else:
            tm_counts.append(0)
    test_df["n_tm"] = tm_counts

    metric_rows = []
    seed_rows = []
    ab_summary: dict[str, object] = {"probes": {}, "tm_stratified": {}, "classification": {}}

    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        fp = frozen_probes[p_name]
        L = int(fp["layer"])
        pipe = fp["pipe"]
        thr = float(fp["threshold"])

        # 主模型：直接用已冻结探针预测 test_AB
        X_te_main = load_h5_aligned(h5_te_main, te_accs, L)
        s_main = pipe.predict_proba(X_te_main)[:, 1]
        p_main = (s_main >= thr).astype(int)
        boots_main = exp.boot_metrics(y_test, s_main, draws_test)
        auc_main = float(roc_auc_score(y_test, s_main))
        lo_main, hi_main = float(np.percentile(boots_main, 2.5)), float(np.percentile(boots_main, 97.5))
        auprc_main = float(average_precision_score(y_test, s_main))
        tpr1_main = exp.tpr_at_fpr(y_test, s_main, 0.01)
        mcc_main = float(matthews_corrcoef(y_test, p_main))
        rec_main = float(recall_score(y_test, p_main))
        pre_main = float(precision_score(y_test, p_main))
        fpr_neg = float(p_main[y_test == 0].mean())

        # 单特征留出基准线（10.0）对比
        sub_va, y_va, g_va = exp._subset_binary(dev_df, main_va_accs, pos_g)
        assert len(sub_va) == 1000
        X_va_main = load_h5_aligned(h5_tr_main, sub_va["accession"].tolist(), L)
        s_va = pipe.predict_proba(X_va_main)[:, 1]
        draws_va = exp.cluster_bootstrap_indices(g_va, y_va, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
        boots_va = exp.boot_metrics(y_va, s_va, draws_va)
        diff_vs_single = boots_main - boots_va
        d_single_lo = float(np.percentile(diff_vs_single, 2.5))
        d_single_hi = float(np.percentile(diff_vs_single, 97.5))

        ab_summary["probes"][p_name] = {
            "layer": L,
            "frozen_threshold": round(thr, 4),
            "frozen_alpha": float(fp["best_alpha"]),
            "test_auroc": round(auc_main, 6),
            "test_ci_low": round(lo_main, 6),
            "test_ci_high": round(hi_main, 6),
            "test_auprc": round(auprc_main, 6),
            "test_tpr_1fpr": round(tpr1_main, 6),
            "test_mcc_at_frozen_thr": round(mcc_main, 6),
            "ab_recall_at_frozen_thr": round(rec_main, 6),
            "ab_precision_at_frozen_thr": round(pre_main, 6),
            "neither_fpr_at_frozen_thr": round(fpr_neg, 6),
            "mean_prob_AB": round(float(s_main[y_test == 1].mean()), 4),
            "median_prob_AB": round(float(np.median(s_main[y_test == 1])), 4),
            "mean_prob_Neither": round(float(s_main[y_test == 0].mean()), 4),
            "median_prob_Neither": round(float(np.median(s_main[y_test == 0])), 4),
            "single_feature_val_auroc": round(float(roc_auc_score(y_va, s_va)), 6),
            "single_feature_val_ci_low": round(float(np.percentile(boots_va, 2.5)), 6),
            "single_feature_val_ci_high": round(float(np.percentile(boots_va, 97.5)), 6),
            "delta_test_minus_single_mean": round(float(diff_vs_single.mean()), 6),
            "delta_test_minus_single_ci_low": round(d_single_lo, 6),
            "delta_test_minus_single_ci_high": round(d_single_hi, 6),
        }
        metric_rows.append({
            "probe": p_name, "model": "MAIN_esm2_650M",
            "auroc": round(auc_main, 6), "ci_low": round(lo_main, 6), "ci_high": round(hi_main, 6),
            "auprc": round(auprc_main, 6), "tpr_1fpr": round(tpr1_main, 6),
            "diff_main_minus_base": 0.0, "diff_ci_low": 0.0, "diff_ci_high": 0.0,
            "best_alpha": float(fp["best_alpha"]), "threshold": round(thr, 4),
            "ab_recall_at_thr": round(rec_main, 6), "neither_fpr_at_thr": round(fpr_neg, 6),
        })
        print(
            f"[FINAL MAIN] Probe {p_name} (L{L}) | AUROC={auc_main:.4f} [{lo_main:.4f}, {hi_main:.4f}] "
            f"| AUPRC={auprc_main:.4f} | TPR@1%FPR={tpr1_main:.4f} | AB recall@thr={rec_main:.4f} (FPR_neg={fpr_neg:.4f}) "
            f"| mean_p(AB)={s_main[y_test==1].mean():.4f} vs mean_p(Neg)={s_main[y_test==0].mean():.4f} "
            f"| Δ_vs_single={diff_vs_single.mean():+.4f} [{d_single_lo:+.4f}, {d_single_hi:+.4f}]"
        )

        # B0 随机基线
        rng_b0 = np.random.default_rng(config.MAIN_SEED)
        s_b0 = rng_b0.random(len(y_test))
        b0_boots = exp.boot_metrics(y_test, s_b0, draws_test)
        d0 = boots_main - b0_boots
        metric_rows.append({
            "probe": p_name, "model": "B0_random",
            "auroc": round(float(roc_auc_score(y_test, s_b0)), 6),
            "ci_low": round(float(np.percentile(b0_boots, 2.5)), 6), "ci_high": round(float(np.percentile(b0_boots, 97.5)), 6),
            "auprc": round(float(average_precision_score(y_test, s_b0)), 6), "tpr_1fpr": round(exp.tpr_at_fpr(y_test, s_b0), 6),
            "diff_main_minus_base": round(float(d0.mean()), 6),
            "diff_ci_low": round(float(np.percentile(d0, 2.5)), 6), "diff_ci_high": round(float(np.percentile(d0, 97.5)), 6),
            "best_alpha": None, "threshold": None, "ab_recall_at_thr": None, "neither_fpr_at_thr": None,
        })

        # B1–B5, B7, B7_no_loc（在 main.trainval 上统一走 run_probe，在 test_AB 上评估）
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, main_tr_accs, pos_g)
        assert len(sub_tr) == 4000
        tr_accs = sub_tr["accession"].tolist()
        tr_idx = np.array([dev_acc2row[a] for a in tr_accs], dtype=int)

        X_tr_b3 = load_h5_aligned(h5_tr_b3, tr_accs, L)
        X_te_b3 = load_h5_aligned(h5_te_b3, te_accs, L)
        X_tr_b5 = load_h5_aligned(h5_tr_b5, tr_accs, L)
        X_te_b5 = load_h5_aligned(h5_te_b5, te_accs, L)

        for bname, Xtr_b, Xte_b, is_sp in (
            ("B1_length", X_len_dev[tr_idx], X_len_te, False),
            ("B2_composition", X_comp_dev[tr_idx], X_comp_te, False),
            ("B3_shuffle_esm2", X_tr_b3, X_te_b3, False),
            ("B4_3mer", X_3mer_dev[tr_idx], X_3mer_te, True),
            ("B5_random_init_esm2", X_tr_b5, X_te_b5, False),
            ("B7_confounders", X_conf_dev[tr_idx], X_conf_te, False),
            ("B7_no_loc_confounders", X_noloc_dev[tr_idx], X_noloc_te, False),
        ):
            bres = exp.run_probe(Xtr_b, y_tr, g_tr, Xte_b, y_test, seed=config.MAIN_SEED, is_sparse=is_sp, draws=draws_test)
            diff = boots_main - bres["boots"]
            metric_rows.append({
                "probe": p_name, "model": bname,
                "auroc": round(bres["auroc"], 6), "ci_low": round(bres["ci_low"], 6), "ci_high": round(bres["ci_high"], 6),
                "auprc": round(bres["auprc"], 6), "tpr_1fpr": round(bres["tpr_1fpr"], 6),
                "diff_main_minus_base": round(float(diff.mean()), 6),
                "diff_ci_low": round(float(np.percentile(diff, 2.5)), 6), "diff_ci_high": round(float(np.percentile(diff, 97.5)), 6),
                "best_alpha": bres["best_alpha"], "threshold": round(bres["threshold"], 4),
                "ab_recall_at_thr": round(bres["recall"], 6), "neither_fpr_at_thr": round(float((bres["scores_ev"][y_test == 0] >= bres["threshold"]).mean()), 6),
            })
            print(
                f"[FINAL BASE] Probe {p_name} | {bname:22s} | AUROC={bres['auroc']:.4f} [{bres['ci_low']:.4f}, {bres['ci_high']:.4f}] "
                f"| MAIN-BASE={diff.mean():+.4f} [{np.percentile(diff,2.5):+.4f}, {np.percentile(diff,97.5):+.4f}]"
            )

        # 5 种子评估（MAIN 与 B3）
        for s in config.SEEDS:
            sp_tr = splits_payload["splits"][f"seed_{s}"]["trainval"]
            sub_tr_s, y_tr_s, g_tr_s = exp._subset_binary(dev_df, sp_tr, pos_g)
            tr_a_s = sub_tr_s["accession"].tolist()
            for mname, h5_tr_s, Xte_s in (
                ("MAIN_esm2_650M", h5_tr_main, X_te_main),
                ("B3_shuffle_esm2", h5_tr_b3, X_te_b3),
            ):
                rr = exp.run_probe(load_h5_aligned(h5_tr_s, tr_a_s, L), y_tr_s, g_tr_s, Xte_s, y_test, seed=s)
                seed_rows.append({
                    "probe": p_name, "model": mname, "seed": s, "layer": L,
                    "best_alpha": rr["best_alpha"], "threshold": round(rr["threshold"], 4),
                    "auroc": round(rr["auroc"], 6), "auprc": round(rr["auprc"], 6), "tpr_1fpr": round(rr["tpr_1fpr"], 6),
                })

        # 10.3 预指定分层：单次跨膜 (n_TM==1) vs 多次跨膜 (n_TM>=2)
        strat = {}
        for label, mask in (
            ("single_pass_TM1", (test_df["y"] == 0) | (test_df["n_tm"] == 1)),
            ("multi_pass_TMge2", (test_df["y"] == 0) | (test_df["n_tm"] >= 2)),
        ):
            idx = np.where(mask.to_numpy())[0]
            ys, ss, gs = y_test[idx], s_main[idx], g_test[idx]
            ds = exp.cluster_bootstrap_indices(gs, ys, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
            bs = exp.boot_metrics(ys, ss, ds)
            strat[label] = {
                "n_AB": int((ys == 1).sum()),
                "n_Neg": int((ys == 0).sum()),
                "auroc": round(float(roc_auc_score(ys, ss)), 6),
                "ci_low": round(float(np.percentile(bs, 2.5)), 6),
                "ci_high": round(float(np.percentile(bs, 97.5)), 6),
                "ab_recall_at_thr": round(float(p_main[idx][ys == 1].mean()), 6),
                "mean_prob_AB": round(float(ss[ys == 1].mean()), 4),
            }
        ab_summary["tm_stratified"][p_name] = strat

    # 10.2 第 5 行预计算：A_only vs AB 跨膜段理化性质对比
    a_only_df = full_df[full_df["group"] == "A_only"]
    ab_only_df = test_df[test_df["y"] == 1]
    st_a = _tm_physicochem_stats(a_only_df)
    st_ab = _tm_physicochem_stats(ab_only_df)
    phys = {}
    for k in ("kd_hydro", "tm_len", "rel_pos"):
        x1, x0 = np.array(st_ab[k]), np.array(st_a[k])
        ks = ks_2samp(x1, x0)
        phys[k] = {
            "n_segments_A_only": int(len(x0)),
            "n_segments_AB": int(len(x1)),
            "mean_A_only": round(float(x0.mean()), 4),
            "mean_AB": round(float(x1.mean()), 4),
            "cohens_d": round(_cohens_d(x1, x0), 4),
            "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": float(ks.pvalue),
        }
    ab_summary["tm_physicochem_AB_vs_A_only"] = phys

    # 自动分型核对（严格按 预注册.md G.1 & G.2）
    pa, pb = ab_summary["probes"]["A"], ab_summary["probes"]["B"]
    cos_l8 = float(stage5_rec["cos_wA_wB"]["layer_8"])
    case_two = (
        pa["test_ci_low"] > 0.60
        and pb["test_ci_low"] > 0.60
        and (pa["delta_test_minus_single_ci_low"] > -0.10 or pa["delta_test_minus_single_ci_high"] >= 0)
        and (pb["delta_test_minus_single_ci_low"] > -0.10 or pb["delta_test_minus_single_ci_high"] >= 0)
    )
    case_one = (
        pa["test_ci_high"] < 0.60
        and pb["test_ci_high"] < 0.60
        and pa["single_feature_val_ci_low"] > 0.75
        and pb["single_feature_val_ci_low"] > 0.75
    )
    case_three = (
        (pa["test_ci_low"] > 0.60 and pb["test_ci_high"] < 0.60)
        or (pb["test_ci_low"] > 0.60 and pa["test_ci_high"] < 0.60)
    )
    ab_summary["classification"] = {
        "cos_wA_wB_L8": cos_l8,
        "design_degenerate_abs_cos_gt_0.8": abs(cos_l8) > 0.80,
        "case_two_both_recognized": bool(case_two),
        "case_one_neither_recognized": bool(case_one),
        "case_three_one_recognized": bool(case_three),
    }

    # 只追加写出
    out_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metric_rows).to_csv(out_dir / "final_metrics.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(out_dir / "final_seeds.csv", index=False)
    (out_dir / "ab_predictions_summary.json").write_text(json.dumps(ab_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(config.PROJECT_ROOT), text=True).strip()
    git_tag = subprocess.check_output(["git", "describe", "--tags", "--exact-match"], cwd=str(config.PROJECT_ROOT), text=True).strip() if subprocess.call(["git", "describe", "--tags", "--exact-match"], cwd=str(config.PROJECT_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0 else "none"
    run_rec = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_commit": git_commit,
        "git_tag": git_tag,
        "splits_sha256": splits_payload["splits_sha256"],
        "frozen_layer": config.FROZEN_LAYER,
        "cos_wA_wB_L8": cos_l8,
        "n_test_AB": int((y_test == 1).sum()),
        "n_test_Neither_final_neg": int((y_test == 0).sum()),
        "n_bootstrap": config.N_BOOTSTRAP,
        "output_dir": str(out_dir),
    }
    (out_dir / "run_record.json").write_text(json.dumps(run_rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 阶段 6 最终评估完成并只追加写入: {out_dir}")
    print(json.dumps(ab_summary["classification"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
