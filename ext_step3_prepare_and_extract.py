"""Extension Step 3A: Build frozen OSF splits (CARBOHYD_Nlinked x SP primary, COILED x TM secondary)
and extract layer-8 ESM-2 650M mean-pooled + residue-level embeddings (reusing existing exact caches).

Strictly adheres to registered OSF preregistration: https://osf.io/kxhsp/overview (2026-12-25T14:24:00Z).
Zero mutation of main-experiment files (data/splits.json, data/groups.tsv, cache/*.h5, results/final/).

Outputs:
  - data/ext_splits.json
  - data/ext_metadata.tsv
  - cache/ext_dev/ext_dev_L8.h5
  - cache/ext_test_AB/ext_test_AB_L8.h5
  - cache/ext_dev/ext_residue_L8.h5
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel, AutoTokenizer

import config
from embed import _pool_layer
from ext_step1_audit import classify_carbohyd_linkage, parse_eco_codes, split_carbohyd_entries

MAIN_GZ = config.DATA_DIR / "swissprot_2026_04.tsv.gz"
EXT_GZ = config.DATA_DIR / "swissprot_2026_04_ext_coiled_carbohyd.tsv.gz"
CLU_TSV = config.DATA_DIR / "mmseqs_clu30_cluster.tsv"
OUT_SPLITS = config.DATA_DIR / "ext_splits.json"
OUT_META = config.DATA_DIR / "ext_metadata.tsv"

EXT_DEV_H5 = config.CACHE_DIR / "ext_dev" / "ext_dev_L8.h5"
EXT_TEST_H5 = config.CACHE_DIR / "ext_test_AB" / "ext_test_AB_L8.h5"
EXT_RES_H5 = config.CACHE_DIR / "ext_dev" / "ext_residue_L8.h5"

EXISTING_DEV_H5 = config.CACHE_DIR / "esm2_t33_650M_UR50D_08e4846e_len50-1022_mean_trainval.h5"
EXISTING_TEST_H5 = config.TEST_AB_CACHE_DIR / "esm2_t33_650M_UR50D_08e4846e_len50-1022_mean_test_AB.h5"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
TAX_DOMAINS = ("Eukaryota", "Bacteria", "Archaea", "Viruses")
ALL_DOMAINS = ("Eukaryota", "Bacteria", "Archaea", "Viruses", "Other")
MAIN_SEED = 42
SEEDS = [0, 1, 2, 3, 4]


def parse_tax_domain(lineage: object) -> str:
    if not isinstance(lineage, str) or not lineage:
        return "Other"
    for dom in TAX_DOMAINS:
        if re.search(rf"\b{dom}\b", lineage):
            return dom
    return "Other"


def extract_nlinked_text(cell: object) -> str:
    entries = split_carbohyd_entries(cell)
    n_entries = [e for e in entries if classify_carbohyd_linkage(e) == "N-linked"]
    return "; ".join(n_entries)


def compute_smd(df1: pd.DataFrame, df2: pd.DataFrame) -> dict[str, float]:
    res: dict[str, float] = {}
    for col, v1, v2 in (
        ("length", df1["length"].astype(float).to_numpy(), df2["length"].astype(float).to_numpy()),
        ("log_length", np.log(df1["length"].astype(float).to_numpy()), np.log(df2["length"].astype(float).to_numpy())),
    ):
        sd = float(np.sqrt(0.5 * (v1.var(ddof=1) + v2.var(ddof=1))))
        res[col] = round((float(v1.mean() - v2.mean()) / sd) if sd > 0 else 0.0, 4)
    d1 = df1["tax_domain"].to_numpy()
    d2 = df2["tax_domain"].to_numpy()
    for dom in ALL_DOMAINS:
        p1 = float((d1 == dom).mean())
        p2 = float((d2 == dom).mean())
        sd = float(np.sqrt(0.5 * (p1 * (1 - p1) + p2 * (1 - p2))))
        res[f"dom_{dom}"] = round(((p1 - p2) / sd) if sd > 0 else 0.0, 4)
    return res


def optimal_1d_caliper_match(pos_df: pd.DataFrame, neg_df: pd.DataFrame, caliper: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Order-invariant minimum-distance 1:1 matching within tax_domain on log(length) inside caliper."""
    p = pos_df.copy().reset_index(drop=True)
    n = neg_df.copy().reset_index(drop=True)
    p["_loglen"] = np.log(p["length"].astype(float))
    n["_loglen"] = np.log(n["length"].astype(float))

    sel_p, sel_n = [], []
    for dom in ALL_DOMAINS:
        pd_ = p[p["tax_domain"] == dom].sort_values(["_loglen", "accession"])
        nd_ = n[n["tax_domain"] == dom].sort_values(["_loglen", "accession"])
        if len(pd_) == 0 or len(nd_) == 0:
            continue
        pv = pd_["_loglen"].to_numpy()
        nv = nd_["_loglen"].to_numpy()
        pi = pd_.index.to_numpy()
        ni = nd_.index.to_numpy()
        # Use nearest available neighbor inside sorted window (order-invariant, zero systematic short-bias)
        used = np.zeros(len(nv), dtype=bool)
        for i in range(len(pv)):
            lo = int(np.searchsorted(nv, pv[i] - caliper, side="left"))
            hi = int(np.searchsorted(nv, pv[i] + caliper, side="right"))
            if lo >= hi:
                continue
            cand = np.arange(lo, hi)
            cand = cand[~used[cand]]
            if len(cand) == 0:
                continue
            j = int(cand[np.argmin(np.abs(nv[cand] - pv[i]))])
            used[j] = True
            sel_p.append(int(pi[i]))
            sel_n.append(int(ni[j]))

    mp = p.loc[sel_p].drop(columns=["_loglen"]).reset_index(drop=True)
    mn = n.loc[sel_n].drop(columns=["_loglen"]).reset_index(drop=True)
    smd_before = compute_smd(pos_df, neg_df)
    smd_after = compute_smd(mp, mn)
    meta = {
        "n_pairs": int(len(mp)),
        "n_pos_before": int(len(pos_df)),
        "n_neg_before": int(len(neg_df)),
        "n_pos_unmatched": int(len(pos_df) - len(mp)),
        "caliper_abs_dloglen": float(caliper),
        "smd_before": smd_before,
        "smd_after": smd_after,
        "max_abs_smd_after": round(max(abs(v) for v in smd_after.values()), 4),
    }
    return mp, mn, meta


def stratified_sample(df: pd.DataFrame, n_target: int, seed: int) -> pd.DataFrame:
    if n_target >= len(df):
        return df.sample(frac=1.0, random_state=seed).sort_values("accession").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    work = df.copy()
    work["_len_bin"] = pd.qcut(work["length"].astype(float), q=10, labels=False, duplicates="drop").astype(str)
    work["_strata"] = work["tax_domain"].astype(str) + "_" + work["_len_bin"]
    vc = work["_strata"].value_counts()
    alloc = (vc / vc.sum() * n_target).round().astype(int)
    alloc = alloc.clip(upper=vc)
    # Adjust rounding residual
    diff = n_target - int(alloc.sum())
    if diff > 0:
        room = (vc - alloc).sort_values(ascending=False)
        for st in room.index:
            add = min(diff, int(room[st]))
            if add > 0:
                alloc[st] += add
                diff -= add
            if diff == 0:
                break
    elif diff < 0:
        for st in alloc.sort_values(ascending=False).index:
            sub = min(-diff, int(alloc[st]))
            if sub > 0:
                alloc[st] -= sub
                diff += sub
            if diff == 0:
                break
    picked = []
    for st, k in alloc.items():
        if k <= 0:
            continue
        sub = work[work["_strata"] == st]
        idx = rng.choice(sub.index.to_numpy(), size=int(k), replace=False)
        picked.append(sub.loc[idx])
    out = pd.concat(picked, ignore_index=True).drop(columns=["_len_bin", "_strata"]).sort_values("accession").reset_index(drop=True)
    assert len(out) == n_target
    return out


def match_neither_to_targets(neither_pool: pd.DataFrame, target_df: pd.DataFrame, n_target: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Sample n_target Neither clusters matching target_df length-decile x tax_domain distribution."""
    rng = np.random.default_rng(seed)
    edges = np.quantile(target_df["length"].astype(float), np.linspace(0, 1, 11))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    tgt_bin = np.digitize(target_df["length"].astype(float), edges[1:-1])
    neg_bin = np.digitize(neither_pool["length"].astype(float), edges[1:-1])

    tgt_st = pd.Series([f"{d}_{b}" for d, b in zip(target_df["tax_domain"], tgt_bin)])
    neg_work = neither_pool.copy().reset_index(drop=True)
    neg_work["_strata"] = [f"{d}_{b}" for d, b in zip(neg_work["tax_domain"], neg_bin)]

    tgt_p = tgt_st.value_counts(normalize=True)
    neg_vc = neg_work["_strata"].value_counts()
    desired = {st: int(round(p * n_target)) for st, p in tgt_p.items()}
    picked_idx = []
    shortfall = 0
    for st, k in desired.items():
        avail = neg_work.index[neg_work["_strata"] == st].to_numpy()
        take = min(k, len(avail))
        if take > 0:
            picked_idx.extend(rng.choice(avail, size=take, replace=False).tolist())
        shortfall += k - take
    rem = n_target - len(picked_idx)
    if rem > 0:
        used = set(picked_idx)
        pool_left = np.array([idx for idx in neg_work.index.to_numpy() if idx not in used])
        picked_idx.extend(rng.choice(pool_left, size=rem, replace=False).tolist())
    elif rem < 0:
        picked_idx = rng.choice(np.array(picked_idx), size=n_target, replace=False).tolist()

    out = neg_work.loc[picked_idx].drop(columns=["_strata"]).sort_values("accession").reset_index(drop=True)
    smd = compute_smd(target_df, out)
    return out, {"n": int(len(out)), "shortfall": int(shortfall), "smd_vs_pos_union": smd, "max_abs_smd": round(max(abs(v) for v in smd.values()), 4)}


def stratified_train_val_split(df: pd.DataFrame, n_train: int, n_val: int, seed: int) -> tuple[list[str], list[str]]:
    assert len(df) == n_train + n_val, f"{len(df)} != {n_train} + {n_val}"
    val_df = stratified_sample(df, n_val, seed=seed)
    val_set = set(val_df["accession"])
    tr_accs = sorted(a for a in df["accession"] if a not in val_set)
    va_accs = sorted(val_set)
    assert len(tr_accs) == n_train and len(va_accs) == n_val
    return tr_accs, va_accs


def parse_spans_generic(cell: object, kind: str, seq_len: int) -> list[tuple[int, int]]:
    if not isinstance(cell, str) or not cell.strip():
        return []
    spans: list[tuple[int, int]] = []
    if kind == "CARBOHYD_Nlinked":
        for e in split_carbohyd_entries(cell):
            if classify_carbohyd_linkage(e) != "N-linked":
                continue
            m = re.match(r"CARBOHYD\s+(\d+)(?:\.\.(\d+))?", e)
            if m:
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else a
                if 1 <= a <= b <= seq_len:
                    spans.append((a, b))
    elif kind == "COILED":
        for m in re.finditer(r"COILED\s+(\d+)\.\.(\d+)", cell):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= seq_len:
                spans.append((a, b))
    elif kind == "TM":
        for m in re.finditer(r"TRANSMEM\s+(\d+)\.\.(\d+)", cell):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= seq_len:
                spans.append((a, b))
    elif kind == "SP":
        for m in re.finditer(r"SIGNAL\s+(\d+)\.\.(\d+)", cell):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= seq_len:
                spans.append((a, b))
    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for a, b in spans[1:]:
        if a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def build_universe_and_splits() -> tuple[pd.DataFrame, dict]:
    print("[INFO] Loading Swiss-Prot 2026_04 + extension annotations + MMseqs2 30% clusters...")
    main_df = pd.read_csv(MAIN_GZ, sep="\t", compression="gzip", low_memory=False)
    ext_df = pd.read_csv(EXT_GZ, sep="\t", compression="gzip", low_memory=False)
    ext_df = ext_df.rename(columns={"Entry": "accession", "Coiled coil": "Coiled_coil", "Glycosylation": "Glycosylation"})
    main_df = main_df.rename(columns={"Entry": "accession", "Entry Name": "id", "Sequence": "sequence", "Length": "length"})

    df = pd.merge(main_df, ext_df, on="accession", how="inner", validate="one_to_one")
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df = df[df["sequence"].str.len().between(50, 1022)].copy()
    df["length"] = df["sequence"].str.len()
    df = df[df["sequence"].apply(lambda s: set(s) <= STANDARD_AA)].copy()
    df["seq_md5"] = df["sequence"].apply(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())
    df = df.drop_duplicates(subset=["seq_md5"], keep="first").reset_index(drop=True)
    assert len(df) == 452500

    clu = pd.read_csv(CLU_TSV, sep="\t", header=None, names=["cluster_id", "accession"])
    df = pd.merge(df, clu, on="accession", how="inner", validate="one_to_one")
    assert len(df) == 452500 and df["cluster_id"].nunique() == 65333

    df["tax_domain"] = df["Taxonomic lineage"].apply(parse_tax_domain)
    df["Glycosylation_Nlinked"] = df["Glycosylation"].apply(extract_nlinked_text)
    df["has_tm"] = df["Transmembrane"].notna() & (df["Transmembrane"].astype(str).str.strip() != "")
    df["has_sp"] = df["Signal peptide"].notna() & (df["Signal peptide"].astype(str).str.strip() != "")
    df["has_coiled"] = df["Coiled_coil"].notna() & (df["Coiled_coil"].astype(str).str.strip() != "")
    df["has_carb_nlinked"] = df["Glycosylation_Nlinked"].str.len() > 0
    df["carb_nlinked_has_eco269"] = df["Glycosylation_Nlinked"].apply(lambda s: "ECO:0000269" in parse_eco_codes(s))

    def _pure_representatives(col_a: str, col_b: str) -> dict[str, pd.DataFrame]:
        a = df[col_a].to_numpy(dtype=bool)
        b = df[col_b].to_numpy(dtype=bool)
        q = np.where(a & b, "AB", np.where(a, "A_only", np.where(b, "B_only", "Neither")))
        tmp = pd.DataFrame({"cluster_id": df["cluster_id"].to_numpy(), "quad": q})
        pure_ids = set(tmp.groupby("cluster_id")["quad"].nunique().pipe(lambda s: s[s == 1]).index)
        sub = df.copy()
        sub["_quad"] = q
        sub = sub[sub["cluster_id"].isin(pure_ids)].copy()
        sub["_is_rep"] = (sub["accession"] == sub["cluster_id"]).astype(int)
        sub = sub.sort_values(["cluster_id", "_is_rep", "accession"], ascending=[True, False, True])
        reps = sub.drop_duplicates(subset=["cluster_id"], keep="first").drop(columns=["_is_rep"]).reset_index(drop=True)
        return {grp: reps[reps["_quad"] == grp].drop(columns=["_quad"]).reset_index(drop=True) for grp in ("A_only", "B_only", "AB", "Neither")}

    # Sanity check TM x SP
    tmsp = _pure_representatives("has_tm", "has_sp")
    assert len(tmsp["A_only"]) == 10579 and len(tmsp["B_only"]) == 7026 and len(tmsp["AB"]) == 1658 and len(tmsp["Neither"]) == 44830
    print("[OK] TM_x_SP pure-cluster sanity check passed.")

    def _build_pair_split(
        pair_name: str,
        col_a: str,
        col_b: str,
        n_a_tr: int,
        n_a_va: int,
        n_b_tr: int,
        n_b_va: int,
        n_n_tr: int,
        n_n_va: int,
        seed_offset: int,
        is_primary: bool,
        eco269_col: str | None = None,
        make_cv5: bool = False,
    ) -> tuple[dict, set[str], set[str]]:
        reps = _pure_representatives(col_a, col_b)
        A_sel = stratified_sample(reps["A_only"], n_a_tr + n_a_va, seed=MAIN_SEED + seed_offset)
        B_sel = stratified_sample(reps["B_only"], n_b_tr + n_b_va, seed=MAIN_SEED + seed_offset + 1)
        pos_union = pd.concat([A_sel, B_sel], ignore_index=True)

        N_dev, n_dev_meta = match_neither_to_targets(reps["Neither"], pos_union, n_n_tr + n_n_va, seed=MAIN_SEED + seed_offset + 2)
        dev_used = set(N_dev["accession"])
        N_pool_test = reps["Neither"][~reps["Neither"]["accession"].isin(dev_used)].reset_index(drop=True)

        AB_all = reps["AB"].sort_values("accession").reset_index(drop=True)
        AB_m, N_test_m, test_match_meta = optimal_1d_caliper_match(AB_all, N_pool_test, caliper=0.15)
        print(f"[{pair_name}] N_dev max|SMD|={n_dev_meta['max_abs_smd']} | test_AB optimal match: {test_match_meta['n_pairs']}/{len(AB_all)} (max|SMD|={test_match_meta['max_abs_smd_after']})")
        assert n_dev_meta["max_abs_smd"] < 0.10, f"{pair_name} N_dev max|SMD| >= 0.10: {n_dev_meta['smd_vs_pos_union']}"

        # Unmatched AB (if any) still recorded for transparency
        matched_ab_accs = AB_m["accession"].tolist()
        matched_neg_accs = N_test_m["accession"].tolist()
        test_ab_unmatched = sorted(set(AB_all["accession"]) - set(matched_ab_accs))

        # Main seed train/val split + 5 seeds [0..4]
        def _split_once(s: int) -> dict:
            a_tr, a_va = stratified_train_val_split(A_sel, n_a_tr, n_a_va, seed=s + seed_offset)
            b_tr, b_va = stratified_train_val_split(B_sel, n_b_tr, n_b_va, seed=s + seed_offset + 10)
            n_tr, n_va = stratified_train_val_split(N_dev, n_n_tr, n_n_va, seed=s + seed_offset + 20)
            return {
                "A_train": a_tr, "A_val": a_va,
                "B_train": b_tr, "B_val": b_va,
                "N_train": n_tr, "N_val": n_va,
            }

        main_sp = _split_once(MAIN_SEED)
        seed_sps = {str(s): _split_once(s) for s in SEEDS}

        # Zero overlap assertions
        dev_accs = set(A_sel["accession"]) | set(B_sel["accession"]) | set(N_dev["accession"])
        test_accs = set(AB_all["accession"]) | set(matched_neg_accs)
        assert dev_accs.isdisjoint(test_accs), f"{pair_name}: dev/test accession overlap!"
        dev_clu = set(df[df["accession"].isin(dev_accs)]["cluster_id"])
        test_clu = set(df[df["accession"].isin(test_accs)]["cluster_id"])
        assert dev_clu.isdisjoint(test_clu), f"{pair_name}: dev/test cluster overlap!"
        dev_md5 = set(df[df["accession"].isin(dev_accs)]["seq_md5"])
        test_md5 = set(df[df["accession"].isin(test_accs)]["seq_md5"])
        assert dev_md5.isdisjoint(test_md5), f"{pair_name}: dev/test seq_md5 overlap!"

        payload: dict = {
            "pair": pair_name,
            "role": "primary" if is_primary else "secondary",
            "pure_counts": {k: int(len(v)) for k, v in reps.items()},
            "A_only_all": sorted(A_sel["accession"]),
            "B_only_all": sorted(B_sel["accession"]),
            "Neither_dev_all": sorted(N_dev["accession"]),
            "Neither_dev_match_meta": n_dev_meta,
            "test_AB_all": sorted(AB_all["accession"]),
            "test_AB_matched_pos": matched_ab_accs,
            "test_AB_matched_neg": matched_neg_accs,
            "test_AB_unmatched_pos": test_ab_unmatched,
            "test_AB_match_meta": test_match_meta,
            "main_split": main_sp,
            "seed_splits": seed_sps,
        }

        if eco269_col is not None:
            pair_map = dict(zip(matched_ab_accs, matched_neg_accs))
            eco_pos = sorted(AB_all[AB_all[eco269_col]]["accession"].tolist())
            eco_pos_m = [a for a in eco_pos if a in pair_map]
            eco_neg_m = [pair_map[a] for a in eco_pos_m]
            payload["eco269_subset"] = {
                "n_pos_total": len(eco_pos),
                "n_pairs_matched": len(eco_pos_m),
                "pos_accs": eco_pos_m,
                "neg_accs": eco_neg_m,
                "restriction": "directional_consistency_only_no_TOST_0.01",
            }
            print(f"[{pair_name}] ECO:0000269 high-conf subset: {len(eco_pos_m)}/{len(eco_pos)} matched pairs")

        if make_cv5:
            cv_df = pd.concat([
                A_sel[["accession", "cluster_id"]].assign(_g="A_only"),
                B_sel[["accession", "cluster_id"]].assign(_g="B_only"),
                N_dev[["accession", "cluster_id"]].assign(_g="Neither_dev"),
                AB_m[["accession", "cluster_id"]].assign(_g="AB"),
                N_test_m[["accession", "cluster_id"]].assign(_g="Neither_test"),
            ], ignore_index=True).sort_values("accession").reset_index(drop=True)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=MAIN_SEED)
            fold_map: dict[str, int] = {}
            for fold, (_, vi) in enumerate(skf.split(cv_df, cv_df["_g"])):
                for acc in cv_df.iloc[vi]["accession"]:
                    fold_map[acc] = int(fold)
            payload["cv5_fold_map"] = fold_map
            print(f"[{pair_name}] Frozen 5-fold cluster-level CV map: {len(fold_map)} pure clusters")

        return payload, dev_accs, test_accs

    carb_sp, carb_dev, carb_test = _build_pair_split(
        "CARBOHYD_Nlinked_x_SP", "has_carb_nlinked", "has_sp",
        1000, 422, 2000, 500, 2000, 500,
        seed_offset=100, is_primary=True, eco269_col="carb_nlinked_has_eco269", make_cv5=False,
    )
    coiled_tm, coil_dev, coil_test = _build_pair_split(
        "COILED_x_TM", "has_coiled", "has_tm",
        2000, 500, 2000, 500, 2000, 500,
        seed_offset=200, is_primary=False, eco269_col=None, make_cv5=True,
    )

    all_needed = sorted(carb_dev | carb_test | coil_dev | coil_test)
    all_dev_union = sorted(carb_dev | coil_dev)
    all_test_union = sorted((carb_test | coil_test) - set(all_dev_union))
    # Keep test_AB_L8 physically containing all test accessions (even if in another pair's dev set, store under ext_test_AB too for clean lookup)
    all_test_exact = sorted(carb_test | coil_test)

    meta_cols = [
        "accession", "id", "length", "sequence", "seq_md5", "cluster_id", "tax_domain",
        "Transmembrane", "Signal peptide", "Coiled_coil", "Glycosylation_Nlinked",
        "has_tm", "has_sp", "has_coiled", "has_carb_nlinked", "carb_nlinked_has_eco269",
        "Keywords", "Subcellular location [CC]", "Organism (ID)", "Protein existence",
    ]
    meta_df = df[df["accession"].isin(all_needed)][meta_cols].sort_values("accession").reset_index(drop=True)
    meta_df.to_csv(OUT_META, sep="\t", index=False)
    print(f"[OK] Saved {OUT_META} ({len(meta_df)} unique proteins)")

    splits_obj = {
        "osf_url": "https://osf.io/kxhsp/overview",
        "osf_timestamp_utc": "2026-12-25T14:24:00Z",
        "main_seed": MAIN_SEED,
        "seeds": SEEDS,
        "pairs": {
            "CARBOHYD_Nlinked_x_SP": carb_sp,
            "COILED_x_TM": coiled_tm,
        },
        "cache_plan": {
            "n_dev_union": len(all_dev_union),
            "n_test_exact": len(all_test_exact),
            "n_total_unique": len(all_needed),
        },
    }
    OUT_SPLITS.write_text(json.dumps(splits_obj, indent=2) + "\n", encoding="utf-8")
    sp_sha = hashlib.sha256(OUT_SPLITS.read_bytes()).hexdigest()
    print(f"[OK] Saved {OUT_SPLITS} (sha256={sp_sha})")
    return meta_df, splits_obj


def _load_existing_l8_lookup() -> dict[str, np.ndarray]:
    lookup: dict[str, np.ndarray] = {}
    for h5p in (EXISTING_DEV_H5, EXISTING_TEST_H5):
        if not h5p.is_file():
            continue
        with h5py.File(h5p, "r") as hf:
            if "layer_8" not in hf:
                continue
            accs = [a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]]
            embs = hf["layer_8"][:]
            for a, v in zip(accs, embs):
                if a not in lookup:
                    lookup[a] = np.asarray(v, dtype=np.float32)
    print(f"[INFO] Loaded {len(lookup)} exact L8 vectors from existing caches for reuse.")
    return lookup


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _batch_size(max_len: int, device: str) -> int:
    if device == "cuda":
        return max(1, min(32, 12288 // max(1, max_len + 2)))
    if device == "mps":
        if max_len > 500:
            return 1
        if max_len > 300:
            return 4
        return 8
    return 4


@torch.no_grad()
def _extract_mean_l8_to_h5(target_df: pd.DataFrame, out_h5: Path, existing_lookup: dict[str, np.ndarray], model_bundle: dict) -> dict:
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    target_accs = target_df["accession"].tolist()
    done_ids: set[str] = set()
    if out_h5.is_file():
        with h5py.File(out_h5, "r") as hf:
            if "accessions" in hf:
                done_ids = {a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]}

    missing_df = target_df[~target_df["accession"].isin(done_ids)].copy()
    reuse_df = missing_df[missing_df["accession"].isin(existing_lookup)]
    compute_df = missing_df[~missing_df["accession"].isin(existing_lookup)].copy()
    print(f"[INFO] {out_h5.name}: target={len(target_accs)} cached={len(done_ids)} reuse={len(reuse_df)} compute={len(compute_df)}")

    mode = "a" if out_h5.is_file() else "w"
    with h5py.File(out_h5, mode) as hf:
        if "accessions" not in hf:
            dt = h5py.string_dtype(encoding="utf-8")
            hf.create_dataset("accessions", shape=(0,), maxshape=(None,), dtype=dt, chunks=(256,))
            hf.create_dataset("embeddings", shape=(0, 1, 1280), maxshape=(None, 1, 1280), dtype="float32", chunks=(128, 1, 1280))
            hf.attrs["layers"] = [8]
            hf.attrs["pooling"] = "mean"
            hf.attrs["repo"] = config.ESM2_MODELS["650M"]["repo"]
            hf.attrs["revision"] = config.ESM2_MODELS["650M"]["revision"]

        ds_a, ds_e = hf["accessions"], hf["embeddings"]

        # 1. Write reused vectors instantly
        if len(reuse_df) > 0:
            r_accs = reuse_df["accession"].tolist()
            r_vecs = np.stack([existing_lookup[a] for a in r_accs], axis=0)[:, None, :]
            cur = ds_a.shape[0]
            ds_a.resize((cur + len(r_accs),))
            ds_e.resize((cur + len(r_accs), 1, 1280))
            ds_a[cur:] = r_accs
            ds_e[cur:] = r_vecs
            hf.flush()
            print(f"[OK] Reused {len(r_accs)} exact L8 vectors into {out_h5.name}")

        # 2. Compute new vectors on device using verified truncated L8
        if len(compute_df) > 0:
            tok, model, device = _ensure_trunc_model(model_bundle)
            comp_sorted = compute_df.sort_values("length").to_dict(orient="records")
            batches: list[list[dict]] = []
            i = 0
            while i < len(comp_sorted):
                bs = _batch_size(comp_sorted[i]["length"], device)
                end = min(len(comp_sorted), i + bs)
                bs_safe = _batch_size(comp_sorted[end - 1]["length"], device)
                end = min(len(comp_sorted), i + bs_safe)
                batches.append(comp_sorted[i:end])
                i = end

            t0 = time.time()
            n_done = 0
            buf_a: list[str] = []
            buf_e: list[np.ndarray] = []
            for b_idx, batch in enumerate(batches, start=1):
                seqs = [r["sequence"] for r in batch]
                accs = [r["accession"] for r in batch]
                enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
                attn = enc["attention_mask"]
                for r_i, s in enumerate(seqs):
                    assert int(attn[r_i].sum().item()) == len(s) + 2
                enc_d = {k: v.to(device) for k, v in enc.items()}
                hs = model(**enc_d, output_hidden_states=True).hidden_states[8]
                pooled = _pool_layer(hs, enc_d["attention_mask"], "mean")
                buf_a.extend(accs)
                buf_e.append(pooled[:, None, :])
                n_done += len(batch)

                if len(buf_a) >= 128 or b_idx == len(batches):
                    arr = np.concatenate(buf_e, axis=0).astype(np.float32)
                    cur = ds_a.shape[0]
                    ds_a.resize((cur + len(buf_a),))
                    ds_e.resize((cur + len(buf_a), 1, 1280))
                    ds_a[cur:] = buf_a
                    ds_e[cur:] = arr
                    hf.flush()
                    buf_a.clear()
                    buf_e.clear()
                    elapsed = time.time() - t0
                    if b_idx % 20 == 0 or b_idx == len(batches) or n_done % 512 < 16:
                        print(f"[PROG] {out_h5.name}: {n_done}/{len(comp_sorted)} ({100*n_done/len(comp_sorted):.1f}%) | {n_done/max(1e-3,elapsed):.1f} seq/s | {elapsed:.1f}s")

                if device == "mps" and b_idx % 20 == 0:
                    torch.mps.empty_cache()

            del batches
            if device == "mps":
                torch.mps.empty_cache()

    with h5py.File(out_h5, "r") as hf:
        final_n = int(hf["accessions"].shape[0])
    assert final_n >= len(target_accs), f"{out_h5.name}: {final_n} < {len(target_accs)}"
    return model_bundle


@torch.no_grad()
def _ensure_trunc_model(bundle: dict):
    if "model" in bundle:
        return bundle["tok"], bundle["model"], bundle["device"]
    device = _select_device()
    spec = config.ESM2_MODELS["650M"]
    repo, revision = spec["repo"], spec["revision"]
    print(f"[INFO] Loading {repo} @ {revision} (local_files_only=True) on device={device} ...")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    model = AutoModel.from_pretrained(repo, revision=revision, local_files_only=True).to(device).eval()

    # Verify truncated L8 matches full 33-layer L8 on 3 short sequences (atol=1e-6)
    test_seqs = ["MKTLLLTLVVVTIVCLDLGYT" * 3, "ACDEFGHIKLMNPQRSTVWY" * 4, "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH"]
    enc_s = {k: v.to(device) for k, v in tok(test_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).items()}
    ref_hs = model(**enc_s, output_hidden_states=True).hidden_states[8].detach().clone()
    model.encoder.layer = model.encoder.layer[:8]
    model.encoder.emb_layer_norm_after = None
    if device == "mps":
        torch.mps.empty_cache()
    trunc_hs = model(**enc_s, output_hidden_states=True).hidden_states[8].detach()
    max_diff = float((trunc_hs - ref_hs).abs().max().item())
    print(f"[TRUNC] 650M L8/33 verified on {device}: max_abs_diff={max_diff:.3e} (atol=1e-6)")
    assert max_diff < 1e-6, f"Truncation mismatch: {max_diff}"
    del ref_hs, trunc_hs, enc_s
    if device == "mps":
        torch.mps.empty_cache()

    bundle["tok"], bundle["model"], bundle["device"] = tok, model, device
    return tok, model, device


@torch.no_grad()
def extract_residue_samples(meta_df: pd.DataFrame, splits: dict, model_bundle: dict) -> None:
    """Extract compact per-residue L8 token vectors for Step 3.1 dilution control (4 features)."""
    if EXT_RES_H5.is_file():
        with h5py.File(EXT_RES_H5, "r") as hf:
            if all(k in hf for k in ("CARBOHYD_Nlinked", "COILED", "TM", "SP")):
                print(f"[INFO] Reusing complete residue cache: {EXT_RES_H5}")
                return

    rng = np.random.default_rng(MAIN_SEED + 301)
    by_acc = meta_df.set_index("accession")
    tok, model, device = _ensure_trunc_model(model_bundle)

    feature_defs = [
        ("CARBOHYD_Nlinked", "Glycosylation_Nlinked", splits["pairs"]["CARBOHYD_Nlinked_x_SP"]["main_split"]["A_train"], splits["pairs"]["CARBOHYD_Nlinked_x_SP"]["main_split"]["A_val"], splits["pairs"]["CARBOHYD_Nlinked_x_SP"]["test_AB_matched_pos"]),
        ("SP", "Signal peptide", splits["pairs"]["CARBOHYD_Nlinked_x_SP"]["main_split"]["B_train"], splits["pairs"]["CARBOHYD_Nlinked_x_SP"]["main_split"]["B_val"], splits["pairs"]["CARBOHYD_Nlinked_x_SP"]["test_AB_matched_pos"]),
        ("COILED", "Coiled_coil", splits["pairs"]["COILED_x_TM"]["main_split"]["A_train"], splits["pairs"]["COILED_x_TM"]["main_split"]["A_val"], splits["pairs"]["COILED_x_TM"]["test_AB_matched_pos"]),
        ("TM", "Transmembrane", splits["pairs"]["COILED_x_TM"]["main_split"]["B_train"], splits["pairs"]["COILED_x_TM"]["main_split"]["B_val"], splits["pairs"]["COILED_x_TM"]["test_AB_matched_pos"]),
    ]

    EXT_RES_H5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(EXT_RES_H5, "w") as hf:
        for fname, col, tr_accs, va_accs, te_accs in feature_defs:
            X_list, y_list, s_list, c_list = [], [], [], []
            for sp_code, acc_pool, n_lim in ((0, tr_accs, 300), (1, va_accs, 150), (2, te_accs, 150)):
                pool = sorted(acc_pool)
                if len(pool) > n_lim:
                    pool = rng.choice(pool, size=n_lim, replace=False).tolist()
                # Process one protein at a time on MPS for simplicity & zero padding waste
                kept_p = 0
                for acc in pool:
                    row = by_acc.loc[acc]
                    seq = str(row["sequence"])
                    spans = parse_spans_generic(row[col], fname, len(seq))
                    if not spans:
                        continue
                    mask = np.zeros(len(seq), dtype=bool)
                    for a, b in spans:
                        mask[a - 1 : b] = True
                    pos_idx = np.where(mask)[0]
                    neg_idx = np.where(~mask)[0]
                    k = min(24, len(pos_idx), len(neg_idx))
                    if k < 1:
                        continue
                    p_sel = rng.choice(pos_idx, size=k, replace=False)
                    n_sel = rng.choice(neg_idx, size=k, replace=False)

                    enc = {kk: vv.to(device) for kk, vv in tok([seq], return_tensors="pt", truncation=True, max_length=1024).items()}
                    hs = model(**enc, output_hidden_states=True).hidden_states[8][0, 1 : 1 + len(seq), :].float().cpu().numpy()
                    X_list.append(hs[np.concatenate([p_sel, n_sel])])
                    y_list.append(np.concatenate([np.ones(k, dtype=np.int8), np.zeros(k, dtype=np.int8)]))
                    s_list.append(np.full(2 * k, sp_code, dtype=np.int8))
                    c_list.append(np.full(2 * k, str(row["cluster_id"]), dtype=object))
                    kept_p += 1
                print(f"[RES] {fname} split={sp_code}: kept={kept_p} proteins")

            grp = hf.create_group(fname)
            grp.create_dataset("X", data=np.concatenate(X_list, axis=0).astype(np.float32))
            grp.create_dataset("y", data=np.concatenate(y_list, axis=0))
            grp.create_dataset("split", data=np.concatenate(s_list, axis=0))
            dt = h5py.string_dtype(encoding="utf-8")
            grp.create_dataset("cluster_id", data=np.concatenate(c_list, axis=0).tolist(), dtype=dt)
            if device == "mps":
                torch.mps.empty_cache()
    print(f"[OK] Saved residue-level L8 cache: {EXT_RES_H5}")


def main() -> None:
    if OUT_SPLITS.is_file() and OUT_META.is_file():
        print(f"[INFO] Reusing existing frozen splits: {OUT_SPLITS}")
        splits = json.loads(OUT_SPLITS.read_text(encoding="utf-8"))
        meta_df = pd.read_csv(OUT_META, sep="\t", low_memory=False)
    else:
        meta_df, splits = build_universe_and_splits()

    p1 = splits["pairs"]["CARBOHYD_Nlinked_x_SP"]
    p2 = splits["pairs"]["COILED_x_TM"]
    dev_accs = set(p1["A_only_all"]) | set(p1["B_only_all"]) | set(p1["Neither_dev_all"]) | set(p2["A_only_all"]) | set(p2["B_only_all"]) | set(p2["Neither_dev_all"])
    test_accs = set(p1["test_AB_all"]) | set(p1["test_AB_matched_neg"]) | set(p2["test_AB_all"]) | set(p2["test_AB_matched_neg"])

    dev_df = meta_df[meta_df["accession"].isin(dev_accs)].reset_index(drop=True)
    test_df = meta_df[meta_df["accession"].isin(test_accs)].reset_index(drop=True)

    existing_lookup = _load_existing_l8_lookup()
    bundle: dict = {}
    bundle = _extract_mean_l8_to_h5(dev_df, EXT_DEV_H5, existing_lookup, bundle)
    bundle = _extract_mean_l8_to_h5(test_df, EXT_TEST_H5, existing_lookup, bundle)
    extract_residue_samples(meta_df, splits, bundle)
    print("[ALL DONE] Step 3A splits and L8 embedding caches ready.")


if __name__ == "__main__":
    main()
