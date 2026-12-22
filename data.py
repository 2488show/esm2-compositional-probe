"""阶段 2（候选特征对统计）与阶段 4（数据下载、过滤、分组、聚类、匹配、划分）。

关键约束（CLAUDE.md 第 6 节 A/B/D）：
- 使用 UniProt stream 接口下载，记录响应头 X-UniProt-Release，断言行数 == X-Total-Results。
- 只使用 CLAUDE.md 9.2 与实时 result-fields 核实过的字段名。
- 每一步过滤必须记录丢弃数量到 data/stage2_filter_stats.csv（阶段 4 另有 filter_stats.csv）。
- 序列按 MD5 去重，accession 唯一，四组间无重叠。
- 所有表连接一律使用 pd.merge(..., on="accession", how="inner", validate="one_to_one")。
- FASTA 头写为 >accession 后再交由 MMseqs2 处理；断言每条蛋白都有簇 ID。
- 本模块阶段 2 严禁计算 embedding、严禁写入 cache/、严禁训练任何探针。
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config

UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
SWISSPROT_QUERY = "(reviewed:true) AND (fragment:false) AND (length:[50 TO 1022])"
SWISSPROT_FIELDS = (
    "accession,id,length,sequence,"
    "ft_transmem,ft_signal,ft_binding,ft_act_site,ft_disulfid,ft_zn_fing,"
    "organism_id,organism_name,lineage,protein_existence,keyword,xref_pfam,cc_subcellular_location"
)
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MMSEQS_BIN = "/opt/homebrew/bin/mmseqs"
TAX_DOMAINS = ("Eukaryota", "Bacteria", "Archaea", "Viruses")


def _read_headers_file(headers_path: Path) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in headers_path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return headers


def download_swissprot() -> tuple[Path, str, int]:
    """下载全量 reviewed 非片段 50–1022 Swiss-Prot 并做响应头行数校验。"""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    headers_path = config.DATA_DIR / "uniprot_headers.txt"

    if headers_path.is_file():
        saved_headers = _read_headers_file(headers_path)
        release = saved_headers.get("x-uniprot-release", "")
        total_str = saved_headers.get("x-total-results", "")
        if release and total_str.isdigit():
            gz_path = config.DATA_DIR / f"swissprot_{release}.tsv.gz"
            if gz_path.is_file() and gz_path.stat().st_size > 0:
                print(f"[INFO] 复用已下载数据: {gz_path} (release={release}, expected={total_str})")
                return gz_path, release, int(total_str)

    print(f"[INFO] 正在查询 UniProt search 获取预期总数: {SWISSPROT_QUERY}")
    r_cnt = requests.head(
        UNIPROT_SEARCH_URL,
        params={"query": SWISSPROT_QUERY, "fields": "accession", "format": "tsv", "size": 1},
        timeout=30,
    )
    r_cnt.raise_for_status()
    search_release = r_cnt.headers.get("X-UniProt-Release")
    total_str = r_cnt.headers.get("X-Total-Results")
    if not search_release or not total_str:
        raise RuntimeError(
            f"search 响应头缺少 X-UniProt-Release 或 X-Total-Results: "
            f"release={search_release!r}, total={total_str!r}"
        )
    expected_total = int(total_str)

    print(f"[INFO] 正在从 UniProt stream 下载: release={search_release}, expected_total={expected_total}")
    resp = requests.get(
        UNIPROT_STREAM_URL,
        params={
            "query": SWISSPROT_QUERY,
            "fields": SWISSPROT_FIELDS,
            "format": "tsv",
            "compressed": "true",
        },
        stream=True,
        timeout=600,
    )
    resp.raise_for_status()

    release = resp.headers.get("X-UniProt-Release") or search_release
    assert release == search_release, f"stream release ({release}) != search release ({search_release})"
    stream_total = resp.headers.get("X-Total-Results")
    if stream_total is not None:
        assert int(stream_total) == expected_total, (
            f"stream X-Total-Results ({stream_total}) != search ({expected_total})"
        )
    gz_path = config.DATA_DIR / f"swissprot_{release}.tsv.gz"
    tmp_path = gz_path.with_suffix(".tsv.gz.part")

    bytes_written = 0
    with tmp_path.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                bytes_written += len(chunk)
    tmp_path.replace(gz_path)

    header_lines = [f"{k}: {v}" for k, v in resp.headers.items()]
    if stream_total is None:
        header_lines.append(f"X-Total-Results: {expected_total}")
    headers_path.write_text("\n".join(header_lines) + "\n", encoding="utf-8")
    print(
        f"[OK] 下载完成: {gz_path} ({bytes_written / 1e6:.2f} MB), "
        f"release={release}, X-Total-Results={expected_total}"
    )

    # 额外记录 _exp 实验证据交集数
    exp_q = "(reviewed:true) AND (ft_transmem_exp:*) AND (ft_signal_exp:*) AND (fragment:false) AND (length:[50 TO 1022])"
    r_exp = requests.head(
        UNIPROT_SEARCH_URL,
        params={"query": exp_q, "fields": "accession", "format": "tsv", "size": 1},
        timeout=30,
    )
    r_exp.raise_for_status()
    exp_info = {
        "release": r_exp.headers.get("X-UniProt-Release"),
        "query": exp_q,
        "total_results": int(r_exp.headers.get("X-Total-Results", "-1")),
    }
    (config.DATA_DIR / "stage2_exp_count.json").write_text(
        json.dumps(exp_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[INFO] _exp 交集数 (TM_exp & SP_exp): {exp_info['total_results']} (release={exp_info['release']})")
    return gz_path, release, expected_total


def parse_tax_domain(lineage: object) -> str:
    """从 UniProt Taxonomic lineage 提取顶级分类学域。"""
    if not isinstance(lineage, str) or not lineage:
        return "Other"
    for dom in TAX_DOMAINS:
        if re.search(rf"\b{dom}\b", lineage):
            return dom
    return "Other"


def load_filter_dedup(gz_path: Path, expected_total: int, release: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载、断言下载完整性、过滤非标准氨基酸与长度、按序列 MD5 去重并记录每步丢弃数。"""
    df = pd.read_csv(gz_path, sep="\t", compression="gzip", low_memory=False)
    n_raw = len(df)
    assert n_raw == expected_total, f"下载行数 ({n_raw}) != X-Total-Results ({expected_total})"
    assert n_raw % 100 != 0, f"下载行数恰好为整百 ({n_raw})，触发截断红旗！"
    assert df["Entry"].is_unique, "原始表 Entry (accession) 不唯一！"
    assert df["Sequence"].notna().all(), "原始表存在缺失序列！"

    steps: list[dict[str, object]] = [
        {"step": "raw_stream_download", "n_before": expected_total, "n_dropped": 0, "n_after": n_raw, "note": f"release={release}"}
    ]

    df = df.rename(columns={"Entry": "accession", "Sequence": "sequence", "Length": "length"})
    df["sequence"] = df["sequence"].astype(str).str.upper()

    # 长度复核
    n_before = len(df)
    seq_len = df["sequence"].str.len()
    len_ok = seq_len.between(50, 1022)
    n_drop_len = int((~len_ok).sum())
    df = df[len_ok].copy()
    df["length"] = df["sequence"].str.len()
    steps.append({"step": "length_50_to_1022", "n_before": n_before, "n_dropped": n_drop_len, "n_after": len(df), "note": "seq len in [50,1022]"})

    # 非标准氨基酸统计与排除
    n_before = len(df)
    nonstd_counts = {aa: int(df["sequence"].str.contains(aa, regex=False).sum()) for aa in ("X", "B", "Z", "U", "O")}
    aa_ok = df["sequence"].apply(lambda s: set(s) <= STANDARD_AA)
    n_drop_aa = int((~aa_ok).sum())
    df = df[aa_ok].copy()
    steps.append({
        "step": "standard_20_aa_only",
        "n_before": n_before,
        "n_dropped": n_drop_aa,
        "n_after": len(df),
        "note": json.dumps(nonstd_counts),
    })

    # MD5 序列去重
    n_before = len(df)
    df["seq_md5"] = df["sequence"].apply(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())
    df = df.drop_duplicates(subset=["seq_md5"], keep="first").reset_index(drop=True)
    n_drop_dup = n_before - len(df)
    steps.append({"step": "dedup_seq_md5", "n_before": n_before, "n_dropped": n_drop_dup, "n_after": len(df), "note": "keep first"})

    assert df["accession"].is_unique, "过滤后 accession 不唯一！"
    assert df["seq_md5"].is_unique, "过滤后 seq_md5 不唯一！"

    # 分类学域
    df["tax_domain"] = df["Taxonomic lineage"].apply(parse_tax_domain)
    domain_counts = df["tax_domain"].value_counts().to_dict()
    print(f"[INFO] 过滤后保留 {len(df)} 条蛋白；分类学域分布: {domain_counts}")

    stats_df = pd.DataFrame(steps)
    stats_path = config.DATA_DIR / "stage2_filter_stats.csv"
    stats_df.to_csv(stats_path, index=False)
    print(f"[OK] 过滤统计已写出: {stats_path}")
    return df, stats_df


def cluster_with_mmseqs(df: pd.DataFrame) -> pd.DataFrame:
    """写 >accession FASTA 并跑 MMseqs2 30% 聚类（min-seq-id=0.3, -c=0.8, --cov-mode=0）。"""
    fasta_path = config.DATA_DIR / "swissprot_clean.fasta"
    clu_prefix = config.DATA_DIR / "mmseqs_clu30"
    clu_tsv = config.DATA_DIR / "mmseqs_clu30_cluster.tsv"
    tmp_dir = config.PROJECT_ROOT / "tmp" / "mmseqs_tmp"

    if not clu_tsv.is_file():
        print(f"[INFO] 写入规范 FASTA: {fasta_path} ({len(df)} 条)")
        with fasta_path.open("w", encoding="utf-8") as f:
            for acc, seq in zip(df["accession"], df["sequence"]):
                f.write(f">{acc}\n{seq}\n")

        tmp_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            MMSEQS_BIN,
            "easy-cluster",
            str(fasta_path),
            str(clu_prefix),
            str(tmp_dir),
            "--min-seq-id",
            "0.3",
            "-c",
            "0.8",
            "--cov-mode",
            "0",
            "--threads",
            "8",
        ]
        print("[INFO] 运行 MMseqs2:", " ".join(cmd))
        res = subprocess.run(cmd, check=True, text=True)
        assert res.returncode == 0
    else:
        print(f"[INFO] 复用已有聚类结果: {clu_tsv}")

    clu = pd.read_csv(clu_tsv, sep="\t", header=None, names=["cluster_id", "accession"])
    assert clu["accession"].is_unique, "聚类表 member (accession) 不唯一！"
    n_before = len(df)
    merged = pd.merge(df, clu, on="accession", how="inner", validate="one_to_one")
    assert len(merged) == n_before, f"merge 后行数不一致: {len(merged)} != {n_before}"
    assert merged["cluster_id"].notna().all(), "存在缺失 cluster_id！"
    print(f"[OK] MMseqs2 30% 聚类完成: {len(merged)} 条蛋白 -> {merged['cluster_id'].nunique()} 个簇")
    return merged


def _compute_smd(g1: pd.DataFrame, g0: pd.DataFrame) -> dict[str, float]:
    """计算 length 与 4 个分类学域虚拟变量的标准化均值差 (SMD)。"""
    smds: dict[str, float] = {}
    x1 = g1["length"].astype(float).to_numpy()
    x0 = g0["length"].astype(float).to_numpy()
    pooled = np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2.0)
    smds["length"] = float((x1.mean() - x0.mean()) / pooled) if pooled > 0 else 0.0

    for dom in TAX_DOMAINS:
        d1 = (g1["tax_domain"] == dom).astype(float).to_numpy()
        d0 = (g0["tax_domain"] == dom).astype(float).to_numpy()
        p1, p0 = d1.mean(), d0.mean()
        pooled_p = np.sqrt((p1 * (1.0 - p1) + p0 * (1.0 - p0)) / 2.0)
        smds[f"domain_{dom}"] = float((p1 - p0) / pooled_p) if pooled_p > 0 else 0.0
    return smds


def _match_neither(df_pair: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict[str, float], dict[str, float], int]:
    """按长度十分位 x tax_domain 对 Neither 组做分层匹配抽样（目标 = A_only ∪ B_only 分布）。"""
    rng = np.random.default_rng(seed)
    target = df_pair[df_pair["group"].isin(["A_only", "B_only"])].copy()
    neither = df_pair[df_pair["group"] == "Neither"].copy()

    smd_before = _compute_smd(target, neither)

    # 使用 target 长度十分位边界分箱
    edges = np.unique(np.quantile(target["length"].to_numpy(), np.linspace(0, 1, 11)))
    edges[0] = min(edges[0], neither["length"].min()) - 1
    edges[-1] = max(edges[-1], neither["length"].max()) + 1
    target["len_bin"] = pd.cut(target["length"], bins=edges, include_lowest=True, labels=False)
    neither["len_bin"] = pd.cut(neither["length"], bins=edges, include_lowest=True, labels=False)

    t_counts = target.groupby(["len_bin", "tax_domain"]).size()
    n_groups = {k: v.index.to_numpy() for k, v in neither.groupby(["len_bin", "tax_domain"])}

    # 计算最大可实现比例 scale（<= 1.0），保证每格按 target 分布比例抽样而不超出 Neither 可用数
    scale = 1.0
    for cell, cnt in t_counts.items():
        avail = len(n_groups.get(cell, []))
        if cnt > 0:
            scale = min(scale, avail / cnt)

    picked_indices: list[np.ndarray] = []
    for cell, cnt in t_counts.items():
        avail_idx = n_groups.get(cell, np.array([], dtype=int))
        k = int(round(cnt * scale))
        if k <= 0 or len(avail_idx) == 0:
            continue
        k = min(k, len(avail_idx))
        chosen = rng.choice(avail_idx, size=k, replace=False)
        picked_indices.append(chosen)

    matched_idx = np.concatenate(picked_indices) if picked_indices else np.array([], dtype=int)
    matched_neither = neither.loc[matched_idx]
    smd_after = _compute_smd(target, matched_neither)
    return matched_neither, smd_before, smd_after, len(matched_neither)


def evaluate_feature_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """评估 4 组预设候选特征对并输出 results/feature_pairs.csv。"""
    candidate_defs = [
        (
            "TM_x_SP",
            "ft_transmem",
            "ft_signal",
            df["Transmembrane"].notna(),
            df["Signal peptide"].notna(),
        ),
        (
            "ActSite_x_SP",
            "ft_act_site",
            "ft_signal",
            df["Active site"].notna(),
            df["Signal peptide"].notna(),
        ),
        (
            "Disulfid_x_TM",
            "ft_disulfid",
            "ft_transmem",
            df["Disulfide bond"].notna(),
            df["Transmembrane"].notna(),
        ),
        (
            "ZnBind_x_TM",
            'ft_binding:"Zn(2+)"',
            "ft_transmem",
            df["Binding site"].fillna("").str.contains('/ligand="Zn(2+)"', regex=False),
            df["Transmembrane"].notna(),
        ),
    ]

    rows: list[dict[str, object]] = []
    for pair_name, feat_a_name, feat_b_name, mask_a, mask_b in candidate_defs:
        has_a = mask_a.to_numpy(dtype=bool)
        has_b = mask_b.to_numpy(dtype=bool)
        group = np.where(
            has_a & has_b,
            "AB",
            np.where(has_a & ~has_b, "A_only", np.where(~has_a & has_b, "B_only", "Neither")),
        )
        df_pair = df[["accession", "cluster_id", "length", "tax_domain"]].copy()
        df_pair["group"] = group

        n_prot = {g: int((df_pair["group"] == g).sum()) for g in ("A_only", "B_only", "AB", "Neither")}
        n_clu = {
            g: int(df_pair.loc[df_pair["group"] == g, "cluster_id"].nunique())
            for g in ("A_only", "B_only", "AB", "Neither")
        }

        # 统计跨组混合簇与纯净簇
        clu_ngroups = df_pair.groupby("cluster_id")["group"].nunique()
        n_mixed_clu = int((clu_ngroups > 1).sum())
        pure_clu_ids = set(clu_ngroups[clu_ngroups == 1].index)
        df_pure = df_pair[df_pair["cluster_id"].isin(pure_clu_ids)]
        n_pure_clu = {
            g: int(df_pure.loc[df_pure["group"] == g, "cluster_id"].nunique())
            for g in ("A_only", "B_only", "AB", "Neither")
        }
        n_pure_prot = {g: int((df_pure["group"] == g).sum()) for g in ("A_only", "B_only", "AB", "Neither")}

        # 共现比 OR = (AB * Neither) / (A_only * B_only)
        denom = n_prot["A_only"] * n_prot["B_only"]
        cooc_or = float((n_prot["AB"] * n_prot["Neither"]) / denom) if denom > 0 else float("inf")

        # Neither 匹配与 SMD
        _, smd_before, smd_after, n_neither_matched = _match_neither(df_pair, seed=config.MAIN_SEED)
        max_smd_before = max(abs(v) for v in smd_before.values())
        max_smd_after = max(abs(v) for v in smd_after.values())

        min_prot = min(n_prot.values())
        min_clu = min(n_clu.values())
        min_pure_clu = min(n_pure_clu.values())
        pass_all = (min_prot >= 200) and (min_clu >= 50) and (max_smd_after < 0.1)

        row: dict[str, object] = {
            "pair": pair_name,
            "feat_A": feat_a_name,
            "feat_B": feat_b_name,
            "n_prot_A_only": n_prot["A_only"],
            "n_prot_B_only": n_prot["B_only"],
            "n_prot_AB": n_prot["AB"],
            "n_prot_Neither": n_prot["Neither"],
            "n_clu_A_only": n_clu["A_only"],
            "n_clu_B_only": n_clu["B_only"],
            "n_clu_AB": n_clu["AB"],
            "n_clu_Neither": n_clu["Neither"],
            "n_mixed_clusters": n_mixed_clu,
            "n_pure_prot_A_only": n_pure_prot["A_only"],
            "n_pure_prot_B_only": n_pure_prot["B_only"],
            "n_pure_prot_AB": n_pure_prot["AB"],
            "n_pure_prot_Neither": n_pure_prot["Neither"],
            "n_pure_clu_A_only": n_pure_clu["A_only"],
            "n_pure_clu_B_only": n_pure_clu["B_only"],
            "n_pure_clu_AB": n_pure_clu["AB"],
            "n_pure_clu_Neither": n_pure_clu["Neither"],
            "cooccurrence_or": round(cooc_or, 4),
            "n_neither_matched": n_neither_matched,
            "max_abs_smd_before": round(max_smd_before, 4),
            "max_abs_smd_after": round(max_smd_after, 4),
            "smd_len_before": round(smd_before["length"], 4),
            "smd_len_after": round(smd_after["length"], 4),
            "smd_euk_after": round(smd_after["domain_Eukaryota"], 4),
            "smd_bac_after": round(smd_after["domain_Bacteria"], 4),
            "smd_arc_after": round(smd_after["domain_Archaea"], 4),
            "smd_vir_after": round(smd_after["domain_Viruses"], 4),
            "min_prot_ge_200": min_prot >= 200,
            "min_clu_ge_50": min_clu >= 50,
            "min_pure_clu_ge_50": min_pure_clu >= 50,
            "smd_after_lt_0.1": max_smd_after < 0.1,
            "pass_all": pass_all,
        }
        rows.append(row)
        print(
            f"[PAIR] {pair_name:14s} | prot(A,B,AB,N)=({n_prot['A_only']},{n_prot['B_only']},{n_prot['AB']},{n_prot['Neither']}) "
            f"| pure_clu=({n_pure_clu['A_only']},{n_pure_clu['B_only']},{n_pure_clu['AB']},{n_pure_clu['Neither']}) "
            f"| OR={cooc_or:.3f} | max|SMD|: {max_smd_before:.3f} -> {max_smd_after:.3f} | pass={pass_all}"
        )

    out_df = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RESULTS_DIR / "feature_pairs.csv"
    out_df.to_csv(out_path, index=False)
    print(f"[OK] 候选特征对统计已写出: {out_path}")
    return out_df


def run_stage2_feature_pairs(smoke: bool = False) -> None:
    """阶段 2：统计候选特征对的四组蛋白数、MMseqs2 簇数、共现 OR 与匹配后 SMD。"""
    # 硬检查：阶段 2 绝不产生任何 cache 文件
    cache_entries = [p.name for p in config.CACHE_DIR.iterdir() if p.name != ".gitkeep"]
    assert not cache_entries, f"阶段 2 之前 cache/ 必须为空，当前含: {cache_entries}"

    gz_path, release, expected_total = download_swissprot()
    df, _ = load_filter_dedup(gz_path, expected_total, release)
    if smoke:
        df = df.sample(n=min(1000, len(df)), random_state=config.MAIN_SEED).reset_index(drop=True)
        df["cluster_id"] = "smoke_" + df["accession"]
        print(f"[SMOKE] 仅抽样 {len(df)} 条跳过 MMseqs2")
    else:
        df = cluster_with_mmseqs(df)
    evaluate_feature_pairs(df)


def _stratified_sample_n(df_sub: pd.DataFrame, n_target: int, rng: np.random.Generator, len_edges: np.ndarray) -> pd.DataFrame:
    """按 (len_bin, tax_domain) 比例分层无放回抽样恰好 n_target 条。"""
    assert n_target <= len(df_sub), f"目标抽样数 ({n_target}) 超过可用数 ({len(df_sub)})"
    tmp = df_sub.copy()
    tmp["_len_bin"] = pd.cut(tmp["length"], bins=len_edges, include_lowest=True, labels=False)
    grouped = {k: g.index.to_numpy() for k, g in tmp.groupby(["_len_bin", "tax_domain"], observed=True)}
    counts = {k: len(v) for k, v in grouped.items()}
    total = sum(counts.values())
    exact = {k: (v / total) * n_target for k, v in counts.items()}
    alloc = {k: min(counts[k], int(np.floor(exact[k]))) for k in counts}
    rem = n_target - sum(alloc.values())
    if rem > 0:
        order = sorted(counts.keys(), key=lambda k: (exact[k] - np.floor(exact[k]), counts[k] - alloc[k]), reverse=True)
        while rem > 0:
            progressed = False
            for k in order:
                if rem == 0:
                    break
                if alloc[k] < counts[k]:
                    alloc[k] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
    picked = [rng.choice(grouped[k], size=alloc[k], replace=False) for k in sorted(alloc.keys()) if alloc[k] > 0]
    chosen_idx = np.concatenate(picked)
    assert len(chosen_idx) == n_target, f"实际抽样数 ({len(chosen_idx)}) != 目标 ({n_target})"
    return df_sub.loc[chosen_idx].copy()


def _match_neither_exact(
    neither_df: pd.DataFrame, target_df: pd.DataFrame, n_target: int, rng: np.random.Generator, len_edges: np.ndarray
) -> pd.DataFrame:
    """按 target_df 的 (len_bin, tax_domain) 分布匹配抽样恰好 n_target 条 Neither。"""
    t = target_df.copy()
    n = neither_df.copy()
    t["_len_bin"] = pd.cut(t["length"], bins=len_edges, include_lowest=True, labels=False)
    n["_len_bin"] = pd.cut(n["length"], bins=len_edges, include_lowest=True, labels=False)
    t_counts = t.groupby(["_len_bin", "tax_domain"], observed=True).size().to_dict()
    n_groups = {k: g.index.to_numpy() for k, g in n.groupby(["_len_bin", "tax_domain"], observed=True)}
    t_total = sum(t_counts.values())
    exact = {k: (v / t_total) * n_target for k, v in t_counts.items()}
    alloc = {k: min(len(n_groups.get(k, [])), int(np.floor(exact[k]))) for k in t_counts}
    rem = n_target - sum(alloc.values())
    if rem > 0:
        order = sorted(
            t_counts.keys(),
            key=lambda k: (exact[k] - np.floor(exact[k]), len(n_groups.get(k, [])) - alloc[k]),
            reverse=True,
        )
        while rem > 0:
            progressed = False
            for k in order:
                if rem == 0:
                    break
                if alloc[k] < len(n_groups.get(k, [])):
                    alloc[k] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
    picked = [rng.choice(n_groups[k], size=alloc[k], replace=False) for k in sorted(alloc.keys()) if alloc[k] > 0]
    chosen_idx = np.concatenate(picked)
    assert len(chosen_idx) == n_target, f"Neither 匹配数 ({len(chosen_idx)}) != 目标 ({n_target})"
    return neither_df.loc[chosen_idx].copy()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_nn_identity(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    """用 MMseqs2 easy-search 计算 test_AB 对 main trainval 的最高序列一致性分布（只用序列，不碰 embedding）。"""
    q_fa = config.DATA_DIR / "nn_search_query.fasta"
    t_fa = config.DATA_DIR / "nn_search_target.fasta"
    out_tsv = config.DATA_DIR / "nn_search_hits.tsv"
    tmp_dir = config.PROJECT_ROOT / "tmp" / "mmseqs_nn_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with q_fa.open("w", encoding="utf-8") as f:
        for acc, seq in zip(test_df["accession"], test_df["sequence"]):
            f.write(f">{acc}\n{seq}\n")
    with t_fa.open("w", encoding="utf-8") as f:
        for acc, seq in zip(train_df["accession"], train_df["sequence"]):
            f.write(f">{acc}\n{seq}\n")

    cmd = [
        MMSEQS_BIN,
        "easy-search",
        str(q_fa),
        str(t_fa),
        str(out_tsv),
        str(tmp_dir),
        "--format-output",
        "query,target,fident,alnlen,qcov,tcov",
        "--min-seq-id",
        "0.0",
        "--threads",
        "8",
        "-e",
        "10",
    ]
    print("[INFO] 计算 test_AB 对 main trainval 最近邻一致性:", " ".join(cmd))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    max_id = {acc: 0.0 for acc in test_df["accession"]}
    n_hits = 0
    if out_tsv.is_file() and out_tsv.stat().st_size > 0:
        hits = pd.read_csv(out_tsv, sep="\t", header=None, names=["query", "target", "fident", "alnlen", "qcov", "tcov"])
        n_hits = len(hits)
        for q, val in hits.groupby("query")["fident"].max().items():
            if q in max_id:
                max_id[q] = float(val)

    vals = np.array(list(max_id.values()), dtype=float)
    ab_accs = set(test_df.loc[test_df["group"] == "AB", "accession"])
    ab_vals = np.array([max_id[a] for a in ab_accs], dtype=float)

    def _summ(arr: np.ndarray) -> dict[str, float]:
        return {
            "n": int(len(arr)),
            "frac_no_hit": round(float((arr == 0.0).mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.quantile(arr, 0.90)), 4),
            "p95": round(float(np.quantile(arr, 0.95)), 4),
            "max": round(float(arr.max()), 4),
            "frac_gt_0.30": round(float((arr > 0.30).mean()), 4),
            "frac_gt_0.40": round(float((arr > 0.40).mean()), 4),
        }

    stats = {"n_raw_hits": n_hits, "test_AB_all": _summ(vals), "AB_only": _summ(ab_vals)}
    out_json = config.DATA_DIR / "nn_identity_stats.json"
    out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 最近邻一致性统计已写出: {out_json} -> {stats['AB_only']}")
    return stats


def run_stage4_data(smoke: bool = False) -> None:
    """阶段 4：构建 TM_x_SP 纯净簇代表集、匹配 Neither、写出 groups.tsv、splits.json、embedding 输入清单与最近邻一致性统计。"""
    assert config.FEATURE_PAIR_NAME == "TM_x_SP", f"意外的特征对: {config.FEATURE_PAIR_NAME}"
    assert config.UNIPROT_RELEASE == "2026_04"

    gz_path, release, expected_total = download_swissprot()
    df, stage2_stats = load_filter_dedup(gz_path, expected_total, release)
    df = cluster_with_mmseqs(df)

    steps = stage2_stats.to_dict(orient="records")
    steps.append({"step": "mmseqs2_30pct_cluster", "n_before": len(df), "n_dropped": 0, "n_after": len(df), "note": f"clusters={df['cluster_id'].nunique()}"})

    # 分配四组标签
    has_a = df["Transmembrane"].notna().to_numpy(dtype=bool)
    has_b = df["Signal peptide"].notna().to_numpy(dtype=bool)
    df["group"] = np.where(has_a & has_b, "AB", np.where(has_a & ~has_b, "A_only", np.where(~has_a & has_b, "B_only", "Neither")))

    # 排除跨组混合簇
    n_before = len(df)
    clu_ngroups = df.groupby("cluster_id")["group"].nunique()
    pure_clu_ids = set(clu_ngroups[clu_ngroups == 1].index)
    n_mixed_clu = int((clu_ngroups > 1).sum())
    df = df[df["cluster_id"].isin(pure_clu_ids)].copy()
    steps.append({
        "step": "drop_mixed_clusters",
        "n_before": n_before,
        "n_dropped": n_before - len(df),
        "n_after": len(df),
        "note": f"dropped_mixed_clusters={n_mixed_clu}, kept_pure_clusters={len(pure_clu_ids)}",
    })

    # 每纯簇选 1 条代表（优先 accession == cluster_id，否则字典序首条）
    n_before = len(df)
    df["_is_rep"] = (df["accession"] == df["cluster_id"]).astype(int)
    df = df.sort_values(["cluster_id", "_is_rep", "accession"], ascending=[True, False, True])
    df = df.drop_duplicates(subset=["cluster_id"], keep="first").drop(columns=["_is_rep"]).reset_index(drop=True)
    assert len(df) == len(pure_clu_ids), f"代表数 ({len(df)}) != 纯簇数 ({len(pure_clu_ids)})"
    steps.append({"step": "one_rep_per_pure_cluster", "n_before": n_before, "n_dropped": n_before - len(df), "n_after": len(df), "note": "prefer cluster representative"})

    # 构建抽样（先算 Neither 匹配前的 SMD）
    rng = np.random.default_rng(config.MAIN_SEED)
    a_pool = df[df["group"] == "A_only"].copy()
    b_pool = df[df["group"] == "B_only"].copy()
    ab_pool = df[df["group"] == "AB"].copy()
    n_pool = df[df["group"] == "Neither"].copy()

    ab_union_len = pd.concat([a_pool["length"], b_pool["length"]]).to_numpy()
    len_edges = np.unique(np.quantile(ab_union_len, np.linspace(0, 1, 11)))
    len_edges[0] = min(len_edges[0], df["length"].min()) - 1
    len_edges[-1] = max(len_edges[-1], df["length"].max()) + 1

    smd_before_all = _compute_smd(pd.concat([a_pool, b_pool]), n_pool)

    a_sel = _stratified_sample_n(a_pool, config.GROUP_SAMPLE_SIZES["A_only"], rng, len_edges)
    b_sel = _stratified_sample_n(b_pool, config.GROUP_SAMPLE_SIZES["B_only"], rng, len_edges)
    ab_sel = ab_pool.copy()  # 全量 1,658
    target_sel = pd.concat([a_sel, b_sel], ignore_index=True)
    n_sel = _match_neither_exact(n_pool, target_sel, config.GROUP_SAMPLE_SIZES["Neither"], rng, len_edges)

    smd_after_all = _compute_smd(target_sel, n_sel)
    smd_after_a = _compute_smd(a_sel, n_sel)
    smd_after_b = _compute_smd(b_sel, n_sel)
    max_smd_after = max(abs(v) for v in smd_after_all.values())
    assert max_smd_after < 0.10, f"匹配后 max|SMD|={max_smd_after:.4f} >= 0.10！"

    smd_rows = []
    for k in smd_before_all:
        smd_rows.append({
            "covariate": k,
            "smd_before_union": round(smd_before_all[k], 4),
            "smd_after_union": round(smd_after_all[k], 4),
            "smd_after_vs_A_only": round(smd_after_a[k], 4),
            "smd_after_vs_B_only": round(smd_after_b[k], 4),
        })
    pd.DataFrame(smd_rows).to_csv(config.DATA_DIR / "smd_table.csv", index=False)

    final_df = pd.concat([a_sel, b_sel, n_sel, ab_sel], ignore_index=True)
    steps.append({
        "step": "stratified_sample_and_match",
        "n_before": len(df),
        "n_dropped": len(df) - len(final_df),
        "n_after": len(final_df),
        "note": f"A={len(a_sel)},B={len(b_sel)},N={len(n_sel)},AB={len(ab_sel)},max_abs_smd={max_smd_after:.4f}",
    })
    pd.DataFrame(steps).to_csv(config.DATA_DIR / "filter_stats.csv", index=False)

    # 硬断言：唯一性、无重叠、样本量门槛
    assert final_df["accession"].is_unique, "final_df accession 不唯一！"
    assert final_df["seq_md5"].is_unique, "final_df seq_md5 不唯一！"
    assert final_df["cluster_id"].is_unique, "final_df cluster_id 不唯一！"
    for g in ("A_only", "B_only", "AB", "Neither"):
        cnt = int((final_df["group"] == g).sum())
        assert cnt >= config.MIN_GROUP_PROTEINS, f"{g} 蛋白数 {cnt} < {config.MIN_GROUP_PROTEINS}"
        assert cnt >= config.MIN_GROUP_CLUSTERS, f"{g} 簇数 {cnt} < {config.MIN_GROUP_CLUSTERS}"

    # 写出 data/groups.tsv
    final_df = final_df.rename(columns={"Entry Name": "id", "Organism (ID)": "organism_id", "Protein existence": "protein_existence", "Subcellular location [CC]": "cc_subcellular_location"})
    keep_cols = [
        "accession", "id", "length", "sequence", "seq_md5", "cluster_id", "tax_domain", "group",
        "Transmembrane", "Signal peptide", "cc_subcellular_location", "organism_id", "protein_existence",
    ]
    groups_path = config.DATA_DIR / "groups.tsv"
    final_df[keep_cols].to_csv(groups_path, sep="\t", index=False)
    groups_sha = _sha256_file(groups_path)
    print(f"[OK] data/groups.tsv 已写出: {len(final_df)} 行 (sha256={groups_sha[:12]}...)")

    # 划分：固定 test_AB = 全量 AB (1658) + 分层 Neither_final_neg (500)
    rng_split = np.random.default_rng(config.MAIN_SEED)
    n_final_neg = _stratified_sample_n(n_sel, config.NEITHER_FINAL_NEG_N, rng_split, len_edges)
    n_final_neg_set = set(n_final_neg["accession"])
    n_dev = n_sel[~n_sel["accession"].isin(n_final_neg_set)].copy()
    assert len(n_dev) == 2500

    test_ab_accs = sorted(ab_sel["accession"].tolist())
    neither_final_neg_accs = sorted(n_final_neg["accession"].tolist())
    test_ab_all_accs = sorted(test_ab_accs + neither_final_neg_accs)
    test_ab_set = set(test_ab_all_accs)

    # 非测试池（7,500）：对 main (42) 和 seed_0..4 做 80/20 分层按簇划分
    splits_dict: dict[str, dict[str, list[str]]] = {}
    for split_name, seed in [("main", config.MAIN_SEED)] + [(f"seed_{s}", s) for s in config.SEEDS]:
        r = np.random.default_rng(seed)
        tr_list: list[str] = []
        va_list: list[str] = []
        for g_df in (a_sel, b_sel, n_dev):
            n_val = int(round(len(g_df) * config.VAL_HOLDOUT_FRAC))
            va_g = _stratified_sample_n(g_df, n_val, r, len_edges)
            va_set_g = set(va_g["accession"])
            tr_g = g_df[~g_df["accession"].isin(va_set_g)]
            tr_list.extend(tr_g["accession"].tolist())
            va_list.extend(va_g["accession"].tolist())
        tr_list.sort()
        va_list.sort()
        assert len(tr_list) == 6000 and len(va_list) == 1500
        assert not (set(tr_list) & set(va_list))
        assert not (set(tr_list) & test_ab_set)
        assert not (set(va_list) & test_ab_set)
        splits_dict[split_name] = {"trainval": tr_list, "val_holdout": va_list}

    splits_payload: dict[str, object] = {
        "release": release,
        "feature_pair": config.FEATURE_PAIR_NAME,
        "groups_tsv_sha256": groups_sha,
        "counts": {
            "A_only": len(a_sel),
            "B_only": len(b_sel),
            "Neither_dev": len(n_dev),
            "Neither_final_neg": len(n_final_neg),
            "AB": len(ab_sel),
            "trainval_total": 7500,
            "test_AB_total": len(test_ab_all_accs),
        },
        "test_AB": {
            "AB": test_ab_accs,
            "Neither_final_neg": neither_final_neg_accs,
            "all": test_ab_all_accs,
        },
        "splits": splits_dict,
    }
    canon = json.dumps(splits_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    splits_payload["splits_sha256"] = hashlib.sha256(canon).hexdigest()
    splits_path = config.DATA_DIR / "splits.json"
    splits_path.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] data/splits.json 已写出 (splits_sha256={str(splits_payload['splits_sha256'])[:12]}...)")

    # 写出两个物理隔离的 embedding 输入 TSV
    dev_df = final_df[~final_df["accession"].isin(test_ab_set)][["accession", "sequence", "length", "group"]]
    test_df = final_df[final_df["accession"].isin(test_ab_set)][["accession", "sequence", "length", "group"]]
    assert len(dev_df) == 7500 and len(test_df) == 2158
    dev_df.to_csv(config.DATA_DIR / "embed_input_trainval.tsv", sep="\t", index=False)
    test_df.to_csv(config.DATA_DIR / "embed_input_test_AB.tsv", sep="\t", index=False)
    print(f"[OK] 已写出物理隔离输入: trainval={len(dev_df)}, test_AB={len(test_df)}")

    # 计算 test_AB 对 main trainval 的最近邻一致性分布
    main_tr_set = set(splits_dict["main"]["trainval"])
    main_tr_df = dev_df[dev_df["accession"].isin(main_tr_set)]
    _compute_nn_identity(main_tr_df, test_df)
