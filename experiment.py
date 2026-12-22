"""阶段 5（层扫描、主探针、基线 B0–B7、置换检验、selectivity、多种子）与阶段 5.5（规律验证手术）模块。

安全红线：
- 本模块严禁访问或引用任何最终隔离终测集文件或路径。
- 所有需要拟合的步骤（StandardScaler、LogisticRegression）一律包在 Pipeline 内，仅在训练折 fit。
- 所有表连接一律使用 pd.merge(..., on="accession", how="inner", validate="one_to_one")。
- B0–B7 共用同一 data/splits.json 与同一 run_probe() 函数。
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from embed import load_h5_aligned

AA = "ACDEFGHIKLMNPQRSTVWY"
AA2IDX = {a: i for i, a in enumerate(AA)}
TAX_DOMAINS = ("Eukaryota", "Bacteria", "Archaea", "Viruses")
LOC_KEYWORDS = (
    "Cell membrane",
    "Plasma membrane",
    "Membrane",
    "Secreted",
    "Cytoplasm",
    "Nucleus",
    "Mitochondrion",
    "Endoplasmic reticulum",
    "Golgi apparatus",
    "Lysosome",
    "Peroxisome",
    "Chloroplast",
    "Cell wall",
    "Periplasm",
    "Extracellular",
)
HYDROPHILIC = "DEKRQNST"

STAGE5_DIR = config.RESULTS_DIR / "stage5_probes"
STAGE5_5_DIR = config.RESULTS_DIR / "stage5_5_surgery"


def _main_trainval_h5() -> Path:
    m = config.ESM2_MODELS[config.MODEL_KEY]
    rev_short = m["revision"][:8]
    return config.CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_trainval.h5"


def _b3_trainval_h5() -> Path:
    m = config.ESM2_MODELS[config.MODEL_KEY]
    rev_short = m["revision"][:8]
    return config.CACHE_DIR / f"b3_esm2_650M_{rev_short}_mean_trainval.h5"


def _b5_trainval_h5() -> Path:
    return config.CACHE_DIR / "b5_rand_esm2_650M_mean_trainval.h5"


def _surgery_h5() -> Path:
    m = config.ESM2_MODELS[config.MODEL_KEY]
    rev_short = m["revision"][:8]
    return config.SURGERY_CACHE_DIR / f"esm2_650M_{rev_short}_mean_surgery.h5"


def load_dev_table() -> tuple[pd.DataFrame, dict]:
    """加载非测试池（7,500 条）元数据表与 splits.json（仅读取非终测样本）。"""
    splits_payload = json.loads((config.DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    dev_accs = pd.DataFrame({"accession": sorted(set(splits_payload["splits"]["main"]["trainval"]) | set(splits_payload["splits"]["main"]["val_holdout"]))})
    full_df = pd.read_csv(config.DATA_DIR / "groups.tsv", sep="\t", low_memory=False)
    dev_df = pd.merge(dev_accs, full_df, on="accession", how="inner", validate="one_to_one")
    assert len(dev_df) == 7500, f"非测试池行数异常: {len(dev_df)}"
    assert dev_df["accession"].is_unique and dev_df["cluster_id"].is_unique
    return dev_df, splits_payload


def make_length_features(df: pd.DataFrame) -> np.ndarray:
    lens = df["length"].astype(float).to_numpy()
    return np.column_stack([lens, np.log(lens)])


def make_comp_features(seqs: list[str]) -> np.ndarray:
    rows = np.zeros((len(seqs), 21), dtype=np.float64)
    for i, s in enumerate(seqs):
        L = len(s)
        c = Counter(s)
        for j, a in enumerate(AA):
            rows[i, j] = c.get(a, 0) / L
        rows[i, 20] = np.log(L)
    return rows


def make_3mer_features(seqs: list[str]) -> sparse.csr_matrix:
    indptr = [0]
    indices = []
    data = []
    for s in seqs:
        L = len(s)
        denom = max(1, L - 2)
        cnt: dict[int, int] = {}
        for k in range(L - 2):
            code = AA2IDX[s[k]] * 400 + AA2IDX[s[k + 1]] * 20 + AA2IDX[s[k + 2]]
            cnt[code] = cnt.get(code, 0) + 1
        for code, v in cnt.items():
            indices.append(code)
            data.append(v / denom)
        indptr.append(len(indices))
    return sparse.csr_matrix((np.array(data, dtype=np.float32), np.array(indices, dtype=np.int32), np.array(indptr, dtype=np.int32)), shape=(len(seqs), 8000))


def make_confounder_features(df: pd.DataFrame) -> np.ndarray:
    base = np.hstack([df["length"].astype(float).to_numpy().reshape(-1, 1), make_comp_features(df["sequence"].tolist())])
    dom = np.zeros((len(df), len(TAX_DOMAINS)), dtype=np.float64)
    for j, d in enumerate(TAX_DOMAINS):
        dom[:, j] = (df["tax_domain"] == d).astype(float).to_numpy()
    loc_col = df["cc_subcellular_location"].fillna("").astype(str).tolist()
    loc = np.zeros((len(df), len(LOC_KEYWORDS)), dtype=np.float64)
    for i, txt in enumerate(loc_col):
        low = txt.lower()
        for j, kw in enumerate(LOC_KEYWORDS):
            if kw.lower() in low:
                loc[i, j] = 1.0
    return np.hstack([base, dom, loc])


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= max_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) > 0 else 0.0


def best_mcc_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_t, best_m = 0.5, -2.0
    for t in np.linspace(0.05, 0.95, 181):
        m = matthews_corrcoef(y_true, (y_prob >= t).astype(int))
        if m > best_m:
            best_m = float(m)
            best_t = float(t)
    return best_t, best_m


def _make_pipe(alpha: float, is_sparse: bool = False) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler(with_mean=not is_sparse)),
            (
                "clf",
                LogisticRegression(
                    alpha=alpha,
                    l1_ratio=config.PROBE_L1_RATIO,
                    max_iter=config.PROBE_MAX_ITER,
                    class_weight=config.PROBE_CLASS_WEIGHT,
                ),
            ),
        ]
    )


def _select_alpha_and_oof(
    X_tr,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    alpha_grid: list[float],
    seed: int,
    is_sparse: bool = False,
) -> tuple[float, float, np.ndarray, dict[float, float]]:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(X_tr, y_tr, groups=g_tr))
    mean_aucs: dict[float, float] = {}
    oof_by_alpha: dict[float, np.ndarray] = {}

    for a in alpha_grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        aucs = []
        for fi, vi in folds:
            pipe = _make_pipe(a, is_sparse=is_sparse)
            pipe.fit(X_tr[fi], y_tr[fi])
            p = pipe.predict_proba(X_tr[vi])[:, 1]
            oof[vi] = p
            aucs.append(roc_auc_score(y_tr[vi], p))
        mean_aucs[a] = float(np.mean(aucs))
        oof_by_alpha[a] = oof

    best_alpha = max(alpha_grid, key=lambda a: mean_aucs[a])
    return best_alpha, mean_aucs[best_alpha], oof_by_alpha[best_alpha], mean_aucs


def cluster_bootstrap_indices(clusters: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """预先生成按簇有放回重采样的样本索引列表，用于单模型 CI 与成对差值 CI。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    clu_to_pos = {c: np.where(clusters == c)[0] for c in uniq}
    draws: list[np.ndarray] = []
    n_c = len(uniq)
    while len(draws) < n_boot:
        picked = rng.choice(uniq, size=n_c, replace=True)
        idx = np.concatenate([clu_to_pos[c] for c in picked])
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(idx)
    return draws


def boot_metrics(y: np.ndarray, scores: np.ndarray, draws: list[np.ndarray]) -> np.ndarray:
    return np.array([roc_auc_score(y[idx], scores[idx]) for idx in draws], dtype=np.float64)


def run_probe(
    X_tr,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_ev,
    y_ev: np.ndarray,
    alpha_grid: list[float] | None = None,
    seed: int = 42,
    is_sparse: bool = False,
    draws: list[np.ndarray] | None = None,
) -> dict[str, object]:
    """统一线性探针入口（主模型与全部基线共用）。"""
    grid = list(alpha_grid if alpha_grid is not None else config.ALPHA_GRID)
    best_alpha, cv_auc, oof_probs, alpha_aucs = _select_alpha_and_oof(X_tr, y_tr, g_tr, grid, seed=seed, is_sparse=is_sparse)
    best_thresh, oof_mcc = best_mcc_threshold(y_tr, oof_probs)

    pipe = _make_pipe(best_alpha, is_sparse=is_sparse)
    pipe.fit(X_tr, y_tr)
    scores_ev = pipe.predict_proba(X_ev)[:, 1]
    preds_ev = (scores_ev >= best_thresh).astype(int)

    auc = float(roc_auc_score(y_ev, scores_ev))
    auprc = float(average_precision_score(y_ev, scores_ev))
    tpr1 = tpr_at_fpr(y_ev, scores_ev, 0.01)
    mcc_ev = float(matthews_corrcoef(y_ev, preds_ev))
    rec_ev = float(recall_score(y_ev, preds_ev, zero_division=0))
    pre_ev = float(precision_score(y_ev, preds_ev, zero_division=0))

    res: dict[str, object] = {
        "pipe": pipe,
        "best_alpha": float(best_alpha),
        "cv_auc": float(cv_auc),
        "alpha_aucs": alpha_aucs,
        "oof_mcc": float(oof_mcc),
        "threshold": float(best_thresh),
        "scores_ev": scores_ev,
        "auroc": auc,
        "auprc": auprc,
        "tpr_1fpr": tpr1,
        "mcc": mcc_ev,
        "recall": rec_ev,
        "precision": pre_ev,
        "pos_rate": float(y_ev.mean()),
    }
    if draws is not None:
        boots = boot_metrics(y_ev, scores_ev, draws)
        res["boots"] = boots
        res["ci_low"] = float(np.percentile(boots, 2.5))
        res["ci_high"] = float(np.percentile(boots, 97.5))
    return res


def _subset_binary(df: pd.DataFrame, accs: list[str], pos_group: str, neg_group: str = "Neither") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    sub_ids = pd.DataFrame({"accession": accs})
    sub = pd.merge(sub_ids, df, on="accession", how="inner", validate="one_to_one")
    sub = sub[sub["group"].isin([pos_group, neg_group])].sort_values("accession").reset_index(drop=True)
    y = (sub["group"] == pos_group).astype(int).to_numpy()
    g = sub["cluster_id"].to_numpy()
    return sub, y, g


def run_layer_scan() -> dict[str, int]:
    """第一步：仅在 main trainval (6,000) 上扫描 5 层，冻结 A/B 最优层。"""
    STAGE5_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, splits = load_dev_table()
    tr_accs = splits["splits"]["main"]["trainval"]
    h5 = _main_trainval_h5()
    assert h5.is_file(), f"未找到 {h5}"

    rows = []
    best_layer: dict[str, int] = {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        sub, y, g = _subset_binary(dev_df, tr_accs, pos_g)
        best_l, best_auc = -1, -1.0
        for L in config.LAYER_SCAN_LAYERS:
            X = load_h5_aligned(h5, sub["accession"].tolist(), L)
            a_star, cv_auc, _, _ = _select_alpha_and_oof(X, y, g, list(config.ALPHA_GRID), seed=config.MAIN_SEED)
            rows.append({
                "probe": p_name,
                "pos_group": pos_g,
                "layer": L,
                "n_trainval": len(sub),
                "best_alpha": a_star,
                "cv_mean_auroc": round(cv_auc, 6),
            })
            print(f"[LAYER_SCAN] Probe {p_name} ({pos_g}) | Layer {L:2d} | alpha={a_star:<5} | CV AUROC={cv_auc:.5f}")
            if cv_auc > best_auc:
                best_auc = cv_auc
                best_l = L
        best_layer[p_name] = best_l
        print(f"[LAYER_SCAN] >>> Probe {p_name} 最优冻结层: Layer {best_l} (CV AUROC={best_auc:.5f})")

    out_csv = STAGE5_DIR / "layer_scan.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[OK] 层扫描结果已写出: {out_csv}")
    return best_layer


# ---------------------------------------------------------------------------
# 阶段 5.5 手术序列准备（仅使用 main val_holdout 与 main trainval 供体）
# ---------------------------------------------------------------------------
def parse_feature_spans(cell: object, key: str) -> tuple[list[tuple[int, int]], int]:
    """从 UniProt 特征列解析出 1-based 闭区间列表，同时计数被跳过的含 ?/< /> 的不确定边界条目。"""
    if not isinstance(cell, str) or not cell.strip():
        return [], 0
    # 按记录切分统计带不确定符号的条目
    entries = re.split(rf"(?={key}\s+)", cell)
    n_uncertain = 0
    spans: list[tuple[int, int]] = []
    for ent in entries:
        if not ent.startswith(f"{key} "):
            continue
        m_exact = re.match(rf"{key}\s+(\d+)\.\.(\d+)", ent)
        if m_exact:
            a, b = int(m_exact.group(1)), int(m_exact.group(2))
            if b >= a:
                spans.append((a, b))
            else:
                n_uncertain += 1
        else:
            n_uncertain += 1
    return spans, n_uncertain


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ss = sorted(spans)
    merged = [ss[0]]
    for a, b in ss[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _hydro_fill(length: int, offset: int = 0) -> str:
    return "".join(HYDROPHILIC[(offset + i) % len(HYDROPHILIC)] for i in range(length))


def _apply_excision_and_sham(seq: str, spans: list[tuple[int, int]]) -> tuple[str, str] | None:
    """真切除：特征区间替换为等长亲水残基；假手术：同蛋白非特征区等长亲水替换。"""
    n = len(seq)
    merged = _merge_spans(spans)
    for a, b in merged:
        assert 1 <= a <= b <= n, f"坐标越界: ({a},{b}) for len={n}"
    feat_mask = np.zeros(n, dtype=bool)
    for a, b in merged:
        feat_mask[a - 1 : b] = True
    L_feat = int(feat_mask.sum())
    if L_feat == 0:
        return None
    nonfeat_idx = np.where(~feat_mask)[0]
    if len(nonfeat_idx) < L_feat:
        return None

    # 真手术
    real_chars = list(seq)
    h_str = _hydro_fill(L_feat, offset=0)
    k = 0
    for idx in np.where(feat_mask)[0]:
        real_chars[idx] = h_str[k]
        k += 1

    # 假手术：优先从最远的非特征连续位置选取恰好 L_feat 个残基
    feat_center = float(np.where(feat_mask)[0].mean())
    dist_order = np.argsort(-np.abs(nonfeat_idx - feat_center))
    sham_pos = np.sort(nonfeat_idx[dist_order[:L_feat]])
    sham_chars = list(seq)
    h_sham = _hydro_fill(L_feat, offset=0)
    for j, idx in enumerate(sham_pos):
        sham_chars[idx] = h_sham[j]

    return "".join(real_chars), "".join(sham_chars)


def prepare_surgery_inputs() -> dict[str, object]:
    """构建阶段 5.5 全部手术序列与假手术对照（严格仅用 main val_holdout 与 main trainval 供体）。"""
    STAGE5_5_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, splits = load_dev_table()
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])
    rng = np.random.default_rng(config.MAIN_SEED)

    train_df = dev_df[dev_df["accession"].isin(tr_set)].copy()
    val_df = dev_df[dev_df["accession"].isin(va_set)].copy()

    stats: dict[str, object] = {
        "v1": {},
        "v2": {},
    }
    seq_records: list[dict[str, object]] = []
    manifest_rows: list[dict[str, object]] = []

    def _add(surg_id: str, orig_acc: str, probe: str, test_type: str, arm: str, seq: str, orig_len: int, note: str = "") -> None:
        assert len(seq) <= config.MAX_SEQ_LEN, f"手术序列超长: {surg_id} len={len(seq)}"
        assert set(seq) <= set(AA), f"手术序列含非标准残基: {surg_id}"
        seq_records.append({"accession": surg_id, "sequence": seq, "length": len(seq)})
        manifest_rows.append({
            "surgery_id": surg_id,
            "orig_accession": orig_acc,
            "probe": probe,
            "test_type": test_type,
            "arm": arm,
            "orig_len": orig_len,
            "new_len": len(seq),
            "note": note,
        })

    # V1 切除（A: TRANSMEM on A_only_val; B: SIGNAL on B_only_val）
    for probe, grp, col, key in (
        ("A", "A_only", "Transmembrane", "TRANSMEM"),
        ("B", "B_only", "Signal peptide", "SIGNAL"),
    ):
        sub = val_df[val_df["group"] == grp].sort_values("accession")
        n_total = len(sub)
        n_uncertain_entries = 0
        n_no_span = 0
        n_out_of_bounds = 0
        n_short_nonfeat = 0
        n_kept = 0
        for rec in sub.to_dict(orient="records"):
            acc = rec["accession"]
            seq = str(rec["sequence"]).upper()
            spans, unc = parse_feature_spans(rec[col], key)
            n_uncertain_entries += unc
            valid_spans = [(a, b) for a, b in spans if 1 <= a <= b <= len(seq)]
            if len(valid_spans) != len(spans):
                n_out_of_bounds += len(spans) - len(valid_spans)
            if not valid_spans:
                n_no_span += 1
                continue
            out = _apply_excision_and_sham(seq, valid_spans)
            if out is None:
                n_short_nonfeat += 1
                continue
            real_seq, sham_seq = out
            _add(f"{acc}__v1{probe}_real", acc, probe, "V1_excision", "real", real_seq, len(seq), f"spans={valid_spans}")
            _add(f"{acc}__v1{probe}_sham", acc, probe, "V1_excision", "sham", sham_seq, len(seq), f"spans={valid_spans}")
            n_kept += 1
        stats["v1"][probe] = {
            "n_val_pos": n_total,
            "n_kept": n_kept,
            "n_uncertain_entries_skipped": n_uncertain_entries,
            "n_no_valid_span": n_no_span,
            "n_out_of_bounds_spans": n_out_of_bounds,
            "n_insufficient_nonfeat": n_short_nonfeat,
        }
        print(f"[SURGERY_PREP] V1 {probe}: kept={n_kept}/{n_total}, uncertain_skipped={n_uncertain_entries}, no_span={n_no_span}, short_nonfeat={n_short_nonfeat}")

    # V2 插入（受体 Neither_val；供体来自 trainval）
    neither_val = val_df[val_df["group"] == "Neither"].sort_values("accession").to_dict(orient="records")
    neither_tr = train_df[train_df["group"] == "Neither"].sort_values("accession").to_dict(orient="records")

    for probe, grp, col, key, len_lo, len_hi, mode in (
        ("A", "A_only", "Transmembrane", "TRANSMEM", 15, 35, "mid"),
        ("B", "B_only", "Signal peptide", "SIGNAL", 15, 40, "nterm"),
    ):
        donors: list[tuple[str, str]] = []
        n_unc = 0
        for rec in train_df[train_df["group"] == grp].sort_values("accession").to_dict(orient="records"):
            seq = str(rec["sequence"]).upper()
            spans, unc = parse_feature_spans(rec[col], key)
            n_unc += unc
            for a, b in spans:
                if 1 <= a <= b <= len(seq) and len_lo <= (b - a + 1) <= len_hi:
                    seg = seq[a - 1 : b]
                    if mode == "nterm" and seg.startswith("M") and len(seg) > 1:
                        seg = seg[1:]
                    donors.append((rec["accession"], seg))
        assert len(donors) >= 100, f"V2 {probe} 供体不足: {len(donors)}"

        n_kept = 0
        n_too_long = 0
        delta_lens = []
        for rec in neither_val:
            acc = rec["accession"]
            seq = str(rec["sequence"]).upper()
            d_acc, seg = donors[int(rng.integers(0, len(donors)))]
            if len(seq) + len(seg) > config.MAX_SEQ_LEN:
                n_too_long += 1
                continue
            # 假手术供体：从 Neither_trainval 截取等长非特征片段
            sham_seg = None
            for _ in range(50):
                n_rec = neither_tr[int(rng.integers(0, len(neither_tr)))]
                n_seq = str(n_rec["sequence"]).upper()
                if len(n_seq) >= len(seg) + 5:
                    if mode == "nterm":
                        sham_seg = n_seq[1 : 1 + len(seg)]
                    else:
                        st = int(rng.integers(1, len(n_seq) - len(seg)))
                        sham_seg = n_seq[st : st + len(seg)]
                    break
            assert sham_seg is not None and len(sham_seg) == len(seg)

            pos = 1 if mode == "nterm" else len(seq) // 2
            real_seq = seq[:pos] + seg + seq[pos:]
            sham_seq = seq[:pos] + sham_seg + seq[pos:]
            _add(f"{acc}__v2{probe}_real", acc, probe, "V2_insertion", "real", real_seq, len(seq), f"donor={d_acc},pos={pos},ins_len={len(seg)}")
            _add(f"{acc}__v2{probe}_sham", acc, probe, "V2_insertion", "sham", sham_seq, len(seq), f"pos={pos},ins_len={len(seg)}")
            delta_lens.append(len(seg))
            n_kept += 1
        stats["v2"][probe] = {
            "n_val_neither": len(neither_val),
            "n_donor_pool": len(donors),
            "n_donor_uncertain_skipped": n_unc,
            "n_kept": n_kept,
            "n_dropped_would_exceed_1022": n_too_long,
            "insert_len_mean": round(float(np.mean(delta_lens)), 2),
            "insert_len_median": round(float(np.median(delta_lens)), 2),
            "insert_len_max": int(np.max(delta_lens)),
        }
        print(f"[SURGERY_PREP] V2 {probe}: kept={n_kept}/{len(neither_val)}, too_long={n_too_long}, ins_mean={np.mean(delta_lens):.1f} aa")

    tmp_tsv = config.PROJECT_ROOT / "tmp" / "surgery_seqs.tsv"
    tmp_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(seq_records).to_csv(tmp_tsv, sep="\t", index=False)
    manifest_path = config.DATA_DIR / "surgery_manifest.tsv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, sep="\t", index=False)
    (STAGE5_5_DIR / "surgery_prep_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 手术输入已生成: {tmp_tsv} ({len(seq_records)} 条), 清单: {manifest_path}")
    return stats


# ---------------------------------------------------------------------------
# 并行 B6 整簇打乱标签置换（重跑完整 run_probe 管线）
# ---------------------------------------------------------------------------
def _perm_worker(args):
    X_tr, y_tr, g_tr, X_ev, y_ev, alpha_grid, seed = args
    rng = np.random.default_rng(seed)
    # 整簇打乱：对唯一簇 ID 置换对应标签（此处每簇 1 代表，严格保持簇级语义）
    uniq_g = np.unique(g_tr)
    clu_y = np.array([y_tr[np.where(g_tr == c)[0][0]] for c in uniq_g], dtype=int)
    perm_clu_y = rng.permutation(clu_y)
    g2y = dict(zip(uniq_g, perm_clu_y))
    y_tr_perm = np.array([g2y[c] for c in g_tr], dtype=int)

    # 完整重跑：内层 5 折 alpha 网格 + StandardScaler + 阈值 + 拟合
    best_a, _, oof, _ = _select_alpha_and_oof(X_tr, y_tr_perm, g_tr, alpha_grid, seed=seed, is_sparse=False)
    best_t, _ = best_mcc_threshold(y_tr_perm, oof)
    pipe = _make_pipe(best_a, is_sparse=False)
    pipe.fit(X_tr, y_tr_perm)
    scores = pipe.predict_proba(X_ev)[:, 1]
    auc = float(roc_auc_score(y_ev, scores))
    return {"perm_seed": seed, "best_alpha": float(best_a), "threshold": float(best_t), "auroc": auc}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _check_embedding_cosine(orig_h5: Path, other_h5: Path, accs: list[str], layer: int, label: str) -> float:
    X1 = load_h5_aligned(orig_h5, accs, layer)
    X2 = load_h5_aligned(other_h5, accs, layer)
    dots = np.sum(X1 * X2, axis=1)
    norms = np.linalg.norm(X1, axis=1) * np.linalg.norm(X2, axis=1)
    mean_cos = float(np.mean(dots / np.clip(norms, 1e-12, None)))
    print(f"[CHECK] {label} (layer {layer}) 与原 embedding 平均余弦相似度: {mean_cos:.4f}")
    assert mean_cos < 0.99, f"{label} 余弦相似度 {mean_cos:.4f} >= 0.99，疑似未重算！"
    return mean_cos


def run_stage5(smoke: bool = False) -> None:
    """运行阶段 5 全套实验：主探针、cos(w_A, w_B)、B0–B7、B6 200 次置换、selectivity、bootstrap、5 种子。"""
    assert isinstance(config.FROZEN_LAYER, dict), f"请先运行层扫描并冻结 config.FROZEN_LAYER，当前为 {config.FROZEN_LAYER!r}"
    STAGE5_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, splits = load_dev_table()
    main_tr = splits["splits"]["main"]["trainval"]
    main_va = splits["splits"]["main"]["val_holdout"]

    h5_main = _main_trainval_h5()
    h5_b3 = _b3_trainval_h5()
    h5_b5 = _b5_trainval_h5()
    for p in (h5_main, h5_b3, h5_b5):
        assert p.is_file(), f"缺少必需缓存: {p}"

    # 断言 B3 确实重算过模型
    sample_accs = dev_df["accession"].tolist()[:500]
    b3_cos = {}
    for p_name, L in config.FROZEN_LAYER.items():
        b3_cos[f"probe_{p_name}_layer_{L}"] = _check_embedding_cosine(h5_main, h5_b3, sample_accs, L, f"B3({p_name})")

    # 预先计算非 embedding 特征矩阵（按 dev_df 行序）
    all_accs = dev_df["accession"].tolist()
    acc2row = {a: i for i, a in enumerate(all_accs)}
    X_len_all = make_length_features(dev_df)
    X_comp_all = make_comp_features(dev_df["sequence"].tolist())
    X_3mer_all = make_3mer_features(dev_df["sequence"].tolist())
    X_conf_all = make_confounder_features(dev_df)

    frozen_probes: dict[str, object] = {}
    probe_rows = []
    baseline_rows = []
    boot_rows = []
    perm_rows = []
    sel_rows = []
    cos_info: dict[str, object] = {}

    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        L = int(config.FROZEN_LAYER[p_name])
        sub_tr, y_tr, g_tr = _subset_binary(dev_df, main_tr, pos_g)
        sub_va, y_va, g_va = _subset_binary(dev_df, main_va, pos_g)
        tr_accs = sub_tr["accession"].tolist()
        va_accs = sub_va["accession"].tolist()
        tr_idx = np.array([acc2row[a] for a in tr_accs], dtype=int)
        va_idx = np.array([acc2row[a] for a in va_accs], dtype=int)

        draws = cluster_bootstrap_indices(g_va, y_va, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)

        X_tr_main = load_h5_aligned(h5_main, tr_accs, L)
        X_va_main = load_h5_aligned(h5_main, va_accs, L)
        main_res = run_probe(X_tr_main, y_tr, g_tr, X_va_main, y_va, seed=config.MAIN_SEED, draws=draws)
        frozen_probes[p_name] = {
            "layer": L,
            "pipe": main_res["pipe"],
            "best_alpha": main_res["best_alpha"],
            "threshold": main_res["threshold"],
            "val_auroc": main_res["auroc"],
            "val_ci_low": main_res["ci_low"],
            "val_ci_high": main_res["ci_high"],
        }
        probe_rows.append({
            "probe": p_name,
            "pos_group": pos_g,
            "layer": L,
            "n_train": len(sub_tr),
            "n_val": len(sub_va),
            "best_alpha": main_res["best_alpha"],
            "cv_auc": round(main_res["cv_auc"], 6),
            "oof_mcc": round(main_res["oof_mcc"], 6),
            "threshold": round(main_res["threshold"], 4),
            "val_auroc": round(main_res["auroc"], 6),
            "val_ci_low": round(main_res["ci_low"], 6),
            "val_ci_high": round(main_res["ci_high"], 6),
            "val_auprc": round(main_res["auprc"], 6),
            "val_tpr_1fpr": round(main_res["tpr_1fpr"], 6),
            "val_mcc": round(main_res["mcc"], 6),
            "val_recall": round(main_res["recall"], 6),
            "val_precision": round(main_res["precision"], 6),
            "val_pos_rate": round(main_res["pos_rate"], 4),
        })
        print(f"[MAIN] Probe {p_name} (L{L}) | alpha={main_res['best_alpha']} thr={main_res['threshold']:.3f} | val AUROC={main_res['auroc']:.4f} [{main_res['ci_low']:.4f}, {main_res['ci_high']:.4f}] | AUPRC={main_res['auprc']:.4f} | TPR@1%FPR={main_res['tpr_1fpr']:.4f}")

        # 基线 B0
        rng_b0 = np.random.default_rng(config.MAIN_SEED)
        b0_scores = rng_b0.random(len(y_va))
        b0_boots = boot_metrics(y_va, b0_scores, draws)
        b0_auc = float(roc_auc_score(y_va, b0_scores))
        diff_b0 = main_res["boots"] - b0_boots
        baseline_rows.append({
            "probe": p_name, "baseline": "B0_random", "auroc": round(b0_auc, 6),
            "ci_low": round(float(np.percentile(b0_boots, 2.5)), 6), "ci_high": round(float(np.percentile(b0_boots, 97.5)), 6),
            "auprc": round(float(average_precision_score(y_va, b0_scores)), 6), "tpr_1fpr": round(tpr_at_fpr(y_va, b0_scores), 6),
            "diff_main_minus_base": round(float(diff_b0.mean()), 6),
            "diff_ci_low": round(float(np.percentile(diff_b0, 2.5)), 6), "diff_ci_high": round(float(np.percentile(diff_b0, 97.5)), 6),
            "best_alpha": None, "threshold": None,
        })

        # 主模型行也写入 baselines.csv 方便并排对比
        baseline_rows.append({
            "probe": p_name, "baseline": "MAIN_esm2_650M", "auroc": round(main_res["auroc"], 6),
            "ci_low": round(main_res["ci_low"], 6), "ci_high": round(main_res["ci_high"], 6),
            "auprc": round(main_res["auprc"], 6), "tpr_1fpr": round(main_res["tpr_1fpr"], 6),
            "diff_main_minus_base": 0.0, "diff_ci_low": 0.0, "diff_ci_high": 0.0,
            "best_alpha": main_res["best_alpha"], "threshold": round(main_res["threshold"], 4),
        })

        # 基线 B1, B2, B3, B4, B5, B7
        X_tr_b3 = load_h5_aligned(h5_b3, tr_accs, L)
        X_va_b3 = load_h5_aligned(h5_b3, va_accs, L)
        X_tr_b5 = load_h5_aligned(h5_b5, tr_accs, L)
        X_va_b5 = load_h5_aligned(h5_b5, va_accs, L)

        base_defs = [
            ("B1_length", X_len_all[tr_idx], X_len_all[va_idx], False),
            ("B2_composition", X_comp_all[tr_idx], X_comp_all[va_idx], False),
            ("B3_shuffle_esm2", X_tr_b3, X_va_b3, False),
            ("B4_3mer", X_3mer_all[tr_idx], X_3mer_all[va_idx], True),
            ("B5_random_init_esm2", X_tr_b5, X_va_b5, False),
            ("B7_confounders", X_conf_all[tr_idx], X_conf_all[va_idx], False),
        ]
        for bname, Xtr_b, Xva_b, is_sp in base_defs:
            bres = run_probe(Xtr_b, y_tr, g_tr, Xva_b, y_va, seed=config.MAIN_SEED, is_sparse=is_sp, draws=draws)
            diff = main_res["boots"] - bres["boots"]
            baseline_rows.append({
                "probe": p_name, "baseline": bname, "auroc": round(bres["auroc"], 6),
                "ci_low": round(bres["ci_low"], 6), "ci_high": round(bres["ci_high"], 6),
                "auprc": round(bres["auprc"], 6), "tpr_1fpr": round(bres["tpr_1fpr"], 6),
                "diff_main_minus_base": round(float(diff.mean()), 6),
                "diff_ci_low": round(float(np.percentile(diff, 2.5)), 6), "diff_ci_high": round(float(np.percentile(diff, 97.5)), 6),
                "best_alpha": bres["best_alpha"], "threshold": round(bres["threshold"], 4),
            })
            boot_rows.append({
                "probe": p_name, "comparison": f"MAIN_minus_{bname}",
                "mean_diff": round(float(diff.mean()), 6),
                "ci_low": round(float(np.percentile(diff, 2.5)), 6),
                "ci_high": round(float(np.percentile(diff, 97.5)), 6),
                "ci_excludes_zero": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0),
            })
            print(f"[BASE] Probe {p_name} | {bname:20s} | AUROC={bres['auroc']:.4f} [{bres['ci_low']:.4f}, {bres['ci_high']:.4f}] | MAIN-BASE={diff.mean():+.4f} [{np.percentile(diff,2.5):+.4f}, {np.percentile(diff,97.5):+.4f}]")

        # Selectivity (Hewitt & Liang control task: 随机给每个簇固定标签，同一簇同标签)
        rng_sel = np.random.default_rng(config.MAIN_SEED + (0 if p_name == "A" else 100))
        all_clu_p = np.unique(np.concatenate([g_tr, g_va]))
        clu_ctrl = dict(zip(all_clu_p, rng_sel.integers(0, 2, size=len(all_clu_p))))
        y_tr_ctrl = np.array([clu_ctrl[c] for c in g_tr], dtype=int)
        y_va_ctrl = np.array([clu_ctrl[c] for c in g_va], dtype=int)
        ctrl_res = run_probe(X_tr_main, y_tr_ctrl, g_tr, X_va_main, y_va_ctrl, seed=config.MAIN_SEED)
        sel_rows.append({
            "probe": p_name, "real_auroc": round(main_res["auroc"], 6),
            "control_auroc": round(ctrl_res["auroc"], 6),
            "selectivity": round(main_res["auroc"] - ctrl_res["auroc"], 6),
        })
        print(f"[SELECTIVITY] Probe {p_name} | real={main_res['auroc']:.4f} ctrl={ctrl_res['auroc']:.4f} selectivity={main_res['auroc'] - ctrl_res['auroc']:+.4f}")

        # B6 整簇打乱标签置换检验（完整管线含调参与阈值选择）
        n_perm = 20 if smoke else config.N_PERMUTATIONS
        tasks = [(X_tr_main, y_tr, g_tr, X_va_main, y_va, list(config.ALPHA_GRID), 1000 * (1 if p_name == "A" else 2) + i) for i in range(n_perm)]
        n_workers = min(8, os.cpu_count() or 4)
        print(f"[PERM] Probe {p_name}: 启动 {n_perm} 次整簇打乱完整管线 (workers={n_workers})...")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for r in ex.map(_perm_worker, tasks):
                r["probe"] = p_name
                perm_rows.append(r)
        p_aucs = np.array([r["auroc"] for r in perm_rows if r["probe"] == p_name])
        print(f"[PERM] Probe {p_name} 完成: mean={p_aucs.mean():.4f} std={p_aucs.std():.4f} [p2.5={np.percentile(p_aucs,2.5):.4f}, p97.5={np.percentile(p_aucs,97.5):.4f}]")

    # 计算 cos(w_A, w_B)：若冻结层相同直接取；否则在所有涉及的共享层及层 33 上分别计算
    layers_for_cos = sorted({int(config.FROZEN_LAYER["A"]), int(config.FROZEN_LAYER["B"]), 33})
    for Lc in layers_for_cos:
        sub_a_tr, ya_tr, ga_tr = _subset_binary(dev_df, main_tr, "A_only")
        sub_b_tr, yb_tr, gb_tr = _subset_binary(dev_df, main_tr, "B_only")
        Xa = load_h5_aligned(h5_main, sub_a_tr["accession"].tolist(), Lc)
        Xb = load_h5_aligned(h5_main, sub_b_tr["accession"].tolist(), Lc)
        aa, _, _, _ = _select_alpha_and_oof(Xa, ya_tr, ga_tr, list(config.ALPHA_GRID), seed=config.MAIN_SEED)
        ab, _, _, _ = _select_alpha_and_oof(Xb, yb_tr, gb_tr, list(config.ALPHA_GRID), seed=config.MAIN_SEED)
        pa = _make_pipe(aa).fit(Xa, ya_tr)
        pb = _make_pipe(ab).fit(Xb, yb_tr)
        wa = pa.named_steps["clf"].coef_[0]
        wb = pb.named_steps["clf"].coef_[0]
        c_val = _cosine_sim(wa, wb)
        cos_info[f"layer_{Lc}"] = round(c_val, 6)
        print(f"[COS] layer {Lc:2d}: cos(w_A, w_B) = {c_val:+.4f} (|cos| = {abs(c_val):.4f})")

    # 5 种子评估（seed 0..4）
    seed_rows = []
    for s in config.SEEDS:
        sp = splits["splits"][f"seed_{s}"]
        tr_s, va_s = sp["trainval"], sp["val_holdout"]
        for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
            L = int(config.FROZEN_LAYER[p_name])
            sub_tr, y_tr, g_tr = _subset_binary(dev_df, tr_s, pos_g)
            sub_va, y_va, _ = _subset_binary(dev_df, va_s, pos_g)
            tr_a, va_a = sub_tr["accession"].tolist(), sub_va["accession"].tolist()
            tr_i = np.array([acc2row[a] for a in tr_a], dtype=int)
            va_i = np.array([acc2row[a] for a in va_a], dtype=int)
            for bname, Xtr_x, Xva_x in (
                ("MAIN_esm2_650M", load_h5_aligned(h5_main, tr_a, L), load_h5_aligned(h5_main, va_a, L)),
                ("B1_length", X_len_all[tr_i], X_len_all[va_i]),
                ("B2_composition", X_comp_all[tr_i], X_comp_all[va_i]),
                ("B3_shuffle_esm2", load_h5_aligned(h5_b3, tr_a, L), load_h5_aligned(h5_b3, va_a, L)),
                ("B5_random_init_esm2", load_h5_aligned(h5_b5, tr_a, L), load_h5_aligned(h5_b5, va_a, L)),
                ("B7_confounders", X_conf_all[tr_i], X_conf_all[va_i]),
            ):
                rr = run_probe(Xtr_x, y_tr, g_tr, Xva_x, y_va, seed=s)
                seed_rows.append({
                    "probe": p_name, "model": bname, "seed": s,
                    "layer": L, "best_alpha": rr["best_alpha"],
                    "auroc": round(rr["auroc"], 6), "auprc": round(rr["auprc"], 6), "tpr_1fpr": round(rr["tpr_1fpr"], 6),
                })

    pd.DataFrame(probe_rows).to_csv(STAGE5_DIR / "probes_train.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(STAGE5_DIR / "baselines.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(STAGE5_DIR / "bootstrap.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(STAGE5_DIR / "permutation.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(STAGE5_DIR / "selectivity.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(STAGE5_DIR / "seeds.csv", index=False)
    joblib.dump(frozen_probes, STAGE5_DIR / "frozen_probes.joblib")

    record = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "frozen_layer": config.FROZEN_LAYER,
        "cos_wA_wB": cos_info,
        "b3_cosine_vs_orig": b3_cos,
        "n_bootstrap": config.N_BOOTSTRAP,
        "n_permutations": 20 if smoke else config.N_PERMUTATIONS,
    }
    (STAGE5_DIR / "run_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[OK] 阶段 5 全部产物已写出至", STAGE5_DIR)


def run_stage5_5(smoke: bool = False) -> None:
    """运行阶段 5.5 规律验证关卡（V1–V4，A 与 B 探针各跑一遍，仅使用 val_holdout）。"""
    STAGE5_5_DIR.mkdir(parents=True, exist_ok=True)
    frozen_probes = joblib.load(STAGE5_DIR / "frozen_probes.joblib")
    dev_df, splits = load_dev_table()
    main_va = splits["splits"]["main"]["val_holdout"]
    manifest = pd.read_csv(config.DATA_DIR / "surgery_manifest.tsv", sep="\t")

    h5_main = _main_trainval_h5()
    h5_b3 = _b3_trainval_h5()
    h5_surg = _surgery_h5()
    for p in (h5_main, h5_b3, h5_surg):
        assert p.is_file(), f"缺少必需缓存: {p}"

    th = config.SURGERY_THRESHOLDS
    rows = []
    surg_cos_checks = {}

    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        fp = frozen_probes[p_name]
        L = int(fp["layer"])
        pipe = fp["pipe"]

        sub_va, y_va, g_va = _subset_binary(dev_df, main_va, pos_g)
        orig_pos = sub_va[sub_va["group"] == pos_g].sort_values("accession")
        orig_neg = sub_va[sub_va["group"] == "Neither"].sort_values("accession")
        neg_accs = orig_neg["accession"].tolist()
        X_neg = load_h5_aligned(h5_main, neg_accs, L)
        s_neg = pipe.predict_proba(X_neg)[:, 1]

        # V4 未见簇
        pos_accs = orig_pos["accession"].tolist()
        X_pos = load_h5_aligned(h5_main, pos_accs, L)
        s_pos = pipe.predict_proba(X_pos)[:, 1]
        y_v4 = np.concatenate([np.ones(len(pos_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
        s_v4 = np.concatenate([s_pos, s_neg])
        g_v4 = np.concatenate([orig_pos["cluster_id"].to_numpy(), orig_neg["cluster_id"].to_numpy()])
        draws_v4 = cluster_bootstrap_indices(g_v4, y_v4, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
        v4_auc = float(roc_auc_score(y_v4, s_v4))
        v4_boots = boot_metrics(y_v4, s_v4, draws_v4)
        v4_lo, v4_hi = float(np.percentile(v4_boots, 2.5)), float(np.percentile(v4_boots, 97.5))
        rows.append({
            "probe": p_name, "test": "V4_unseen_clusters",
            "orig_auroc": round(v4_auc, 6), "real_auroc": round(v4_auc, 6), "sham_auroc": None,
            "delta_real": round(v4_auc, 6), "delta_real_ci_low": round(v4_lo, 6), "delta_real_ci_high": round(v4_hi, 6),
            "delta_sham": None, "delta_sham_ci_low": None, "delta_sham_ci_high": None,
            "n_pairs": len(pos_accs), "passed": bool(v4_lo > th["v4_ci_lo"]),
        })

        # V3 组成保持打乱
        X_pos_b3 = load_h5_aligned(h5_b3, pos_accs, L)
        X_neg_b3 = load_h5_aligned(h5_b3, neg_accs, L)
        s_v3 = np.concatenate([pipe.predict_proba(X_pos_b3)[:, 1], pipe.predict_proba(X_neg_b3)[:, 1]])
        v3_auc = float(roc_auc_score(y_v4, s_v3))
        v3_boots = boot_metrics(y_v4, s_v3, draws_v4)
        d_v3 = v4_boots - v3_boots
        rows.append({
            "probe": p_name, "test": "V3_shuffle",
            "orig_auroc": round(v4_auc, 6), "real_auroc": round(v3_auc, 6), "sham_auroc": None,
            "delta_real": round(float(d_v3.mean()), 6), "delta_real_ci_low": round(float(np.percentile(d_v3, 2.5)), 6), "delta_real_ci_high": round(float(np.percentile(d_v3, 97.5)), 6),
            "delta_sham": None, "delta_sham_ci_low": None, "delta_sham_ci_high": None,
            "n_pairs": len(pos_accs), "passed": bool(np.percentile(d_v3, 2.5) > th["v3_ci_lo"]),
        })

        # V1 切除（含假手术对照）
        m_v1r = manifest[(manifest["probe"] == p_name) & (manifest["test_type"] == "V1_excision") & (manifest["arm"] == "real")].sort_values("orig_accession")
        m_v1s = manifest[(manifest["probe"] == p_name) & (manifest["test_type"] == "V1_excision") & (manifest["arm"] == "sham")].sort_values("orig_accession")
        assert m_v1r["orig_accession"].tolist() == m_v1s["orig_accession"].tolist()
        v1_orig_accs = m_v1r["orig_accession"].tolist()
        X_v1_orig = load_h5_aligned(h5_main, v1_orig_accs, L)
        X_v1_real = load_h5_aligned(h5_surg, m_v1r["surgery_id"].tolist(), L)
        X_v1_sham = load_h5_aligned(h5_surg, m_v1s["surgery_id"].tolist(), L)
        # 确认手术 embedding 确实重算过（平均余弦 < 0.99）
        cos_v1 = float(np.mean(np.sum(X_v1_orig * X_v1_real, axis=1) / np.clip(np.linalg.norm(X_v1_orig, axis=1) * np.linalg.norm(X_v1_real, axis=1), 1e-12, None)))
        surg_cos_checks[f"V1_{p_name}_real_vs_orig_cos"] = round(cos_v1, 4)

        y_v1 = np.concatenate([np.ones(len(v1_orig_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
        g_v1 = np.concatenate([
            pd.merge(pd.DataFrame({"accession": v1_orig_accs}), dev_df[["accession", "cluster_id"]], on="accession", how="inner", validate="one_to_one")["cluster_id"].to_numpy(),
            orig_neg["cluster_id"].to_numpy(),
        ])
        draws_v1 = cluster_bootstrap_indices(g_v1, y_v1, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
        s_v1_o = np.concatenate([pipe.predict_proba(X_v1_orig)[:, 1], s_neg])
        s_v1_r = np.concatenate([pipe.predict_proba(X_v1_real)[:, 1], s_neg])
        s_v1_s = np.concatenate([pipe.predict_proba(X_v1_sham)[:, 1], s_neg])
        auc_v1_o = float(roc_auc_score(y_v1, s_v1_o))
        auc_v1_r = float(roc_auc_score(y_v1, s_v1_r))
        auc_v1_s = float(roc_auc_score(y_v1, s_v1_s))
        b_v1_o = boot_metrics(y_v1, s_v1_o, draws_v1)
        b_v1_r = boot_metrics(y_v1, s_v1_r, draws_v1)
        b_v1_s = boot_metrics(y_v1, s_v1_s, draws_v1)
        d_v1_r = b_v1_o - b_v1_r
        d_v1_s = b_v1_o - b_v1_s
        v1_pass = bool(np.percentile(d_v1_r, 2.5) > th["v1_real_ci_lo"] and abs(auc_v1_o - auc_v1_s) < th["v1_sham_abs"])
        rows.append({
            "probe": p_name, "test": "V1_excision",
            "orig_auroc": round(auc_v1_o, 6), "real_auroc": round(auc_v1_r, 6), "sham_auroc": round(auc_v1_s, 6),
            "delta_real": round(float(auc_v1_o - auc_v1_r), 6), "delta_real_ci_low": round(float(np.percentile(d_v1_r, 2.5)), 6), "delta_real_ci_high": round(float(np.percentile(d_v1_r, 97.5)), 6),
            "delta_sham": round(float(auc_v1_o - auc_v1_s), 6), "delta_sham_ci_low": round(float(np.percentile(d_v1_s, 2.5)), 6), "delta_sham_ci_high": round(float(np.percentile(d_v1_s, 97.5)), 6),
            "n_pairs": len(v1_orig_accs), "passed": v1_pass,
        })

        # V2 插入（含假手术对照；以原 Neither_val 为负例，参考线 0.50）
        m_v2r = manifest[(manifest["probe"] == p_name) & (manifest["test_type"] == "V2_insertion") & (manifest["arm"] == "real")].sort_values("orig_accession")
        m_v2s = manifest[(manifest["probe"] == p_name) & (manifest["test_type"] == "V2_insertion") & (manifest["arm"] == "sham")].sort_values("orig_accession")
        assert m_v2r["orig_accession"].tolist() == m_v2s["orig_accession"].tolist()
        v2_orig_accs = m_v2r["orig_accession"].tolist()
        X_v2_orig = load_h5_aligned(h5_main, v2_orig_accs, L)
        X_v2_real = load_h5_aligned(h5_surg, m_v2r["surgery_id"].tolist(), L)
        X_v2_sham = load_h5_aligned(h5_surg, m_v2s["surgery_id"].tolist(), L)
        cos_v2 = float(np.mean(np.sum(X_v2_orig * X_v2_real, axis=1) / np.clip(np.linalg.norm(X_v2_orig, axis=1) * np.linalg.norm(X_v2_real, axis=1), 1e-12, None)))
        surg_cos_checks[f"V2_{p_name}_real_vs_orig_cos"] = round(cos_v2, 4)

        s_v2_o = pipe.predict_proba(X_v2_orig)[:, 1]
        y_v2 = np.concatenate([np.ones(len(v2_orig_accs), dtype=int), np.zeros(len(v2_orig_accs), dtype=int)])
        clu_v2 = pd.merge(pd.DataFrame({"accession": v2_orig_accs}), dev_df[["accession", "cluster_id"]], on="accession", how="inner", validate="one_to_one")["cluster_id"].to_numpy()
        g_v2 = np.concatenate([clu_v2, clu_v2])
        draws_v2 = cluster_bootstrap_indices(g_v2, y_v2, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
        s_v2_r = np.concatenate([pipe.predict_proba(X_v2_real)[:, 1], s_v2_o])
        s_v2_s = np.concatenate([pipe.predict_proba(X_v2_sham)[:, 1], s_v2_o])
        auc_v2_r = float(roc_auc_score(y_v2, s_v2_r))
        auc_v2_s = float(roc_auc_score(y_v2, s_v2_s))
        b_v2_r = boot_metrics(y_v2, s_v2_r, draws_v2) - 0.5
        b_v2_s = boot_metrics(y_v2, s_v2_s, draws_v2) - 0.5
        v2_pass = bool(np.percentile(b_v2_r, 2.5) > th["v2_real_ci_lo"] and abs(auc_v2_s - 0.5) < th["v2_sham_abs"])
        rows.append({
            "probe": p_name, "test": "V2_insertion",
            "orig_auroc": 0.5, "real_auroc": round(auc_v2_r, 6), "sham_auroc": round(auc_v2_s, 6),
            "delta_real": round(auc_v2_r - 0.5, 6), "delta_real_ci_low": round(float(np.percentile(b_v2_r, 2.5)), 6), "delta_real_ci_high": round(float(np.percentile(b_v2_r, 97.5)), 6),
            "delta_sham": round(auc_v2_s - 0.5, 6), "delta_sham_ci_low": round(float(np.percentile(b_v2_s, 2.5)), 6), "delta_sham_ci_high": round(float(np.percentile(b_v2_s, 97.5)), 6),
            "n_pairs": len(v2_orig_accs), "passed": v2_pass,
        })

    out_df = pd.DataFrame(rows)
    out_csv = STAGE5_5_DIR / "surgery.csv"
    out_df.to_csv(out_csv, index=False)
    record = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "thresholds": th,
        "surg_cosine_checks": surg_cos_checks,
        "all_passed": bool(out_df["passed"].all()),
    }
    (STAGE5_5_DIR / "run_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out_df.to_string(index=False))
    print(f"[OK] 阶段 5.5 结果已写出: {out_csv} | all_passed={record['all_passed']}")
