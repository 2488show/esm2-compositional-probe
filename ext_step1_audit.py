"""Extension Step 1: ECO evidence audit, CARBOHYD N-linked filtering, and MMseqs2 30% pure-cluster power gate.

Standalone script — zero mutation of existing main-experiment files, cache/, results/final/,
or data/swissprot_2026_04.tsv.gz. Does NOT compute embeddings or train probes.

Outputs:
  - data/swissprot_2026_04_ext_coiled_carbohyd.tsv.gz
  - data/uniprot_ext_headers.txt
  - results/extension/eco_audit.csv
  - results/extension/cluster_counts.csv
  - results/extension/step1_report.json
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config

UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
SWISSPROT_QUERY = "(reviewed:true) AND (fragment:false) AND (length:[50 TO 1022])"
EXT_FIELDS = "accession,ft_coiled,ft_carbohyd"
EXPECTED_RELEASE = "2026_04"
EXPECTED_TOTAL = 538507
EXPECTED_CLEAN = 452500
EXPECTED_CLUSTERS = 65333
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

MAIN_GZ = config.DATA_DIR / "swissprot_2026_04.tsv.gz"
CLU_TSV = config.DATA_DIR / "mmseqs_clu30_cluster.tsv"
EXT_GZ = config.DATA_DIR / "swissprot_2026_04_ext_coiled_carbohyd.tsv.gz"
EXT_HEADERS = config.DATA_DIR / "uniprot_ext_headers.txt"
OUT_DIR = config.RESULTS_DIR / "extension"

PRED_CODES = {"ECO:0000255", "ECO:0000256", "ECO:0000259", "ECO:0000244"}
HOM_CODES = {"ECO:0000250", "ECO:0000312"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_ext_annotations() -> tuple[Path, dict[str, str]]:
    """Download ft_coiled and ft_carbohyd for the exact UniProt 2026_04 cohort."""
    if EXT_GZ.is_file() and EXT_GZ.stat().st_size > 0 and EXT_HEADERS.is_file():
        hdrs = {}
        for line in EXT_HEADERS.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
        if hdrs.get("x-uniprot-release") == EXPECTED_RELEASE and hdrs.get("x-total-results") == str(EXPECTED_TOTAL):
            print(f"[INFO] Reusing existing extension annotations: {EXT_GZ}")
            return EXT_GZ, hdrs

    print(f"[INFO] Checking UniProt release & count via HEAD: {SWISSPROT_QUERY}")
    r_cnt = requests.head(
        UNIPROT_SEARCH_URL,
        params={"query": SWISSPROT_QUERY, "fields": EXT_FIELDS, "format": "tsv", "size": 1},
        timeout=30,
    )
    r_cnt.raise_for_status()
    release = r_cnt.headers.get("X-UniProt-Release", "")
    total_str = r_cnt.headers.get("X-Total-Results", "")
    print(f"[INFO] HEAD headers: X-UniProt-Release={release!r}, X-Total-Results={total_str!r}")
    if release != EXPECTED_RELEASE or total_str != str(EXPECTED_TOTAL):
        raise RuntimeError(
            f"UniProt release/count mismatch! Expected release={EXPECTED_RELEASE!r}, total={EXPECTED_TOTAL}; "
            f"got release={release!r}, total={total_str!r}. Stopping to avoid mixing releases."
        )

    print(f"[INFO] Streaming {EXT_FIELDS} from UniProt...")
    resp = requests.get(
        UNIPROT_STREAM_URL,
        params={"query": SWISSPROT_QUERY, "fields": EXT_FIELDS, "format": "tsv", "compressed": "true"},
        stream=True,
        timeout=600,
    )
    resp.raise_for_status()
    stream_rel = resp.headers.get("X-UniProt-Release", release)
    stream_tot = resp.headers.get("X-Total-Results", total_str)
    if stream_rel != EXPECTED_RELEASE or stream_tot != str(EXPECTED_TOTAL):
        raise RuntimeError(
            f"Stream header mismatch! Got release={stream_rel!r}, total={stream_tot!r}."
        )

    tmp_path = EXT_GZ.with_suffix(".tsv.gz.part")
    bytes_written = 0
    with tmp_path.open("wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)
                bytes_written += len(chunk)
    tmp_path.replace(EXT_GZ)

    header_lines = [f"{k}: {v}" for k, v in resp.headers.items()]
    if "X-Total-Results" not in resp.headers:
        header_lines.append(f"X-Total-Results: {stream_tot}")
    EXT_HEADERS.write_text("\n".join(header_lines) + "\n", encoding="utf-8")
    print(f"[OK] Downloaded {EXT_GZ} ({bytes_written / 1e6:.2f} MB), release={stream_rel}, total={stream_tot}")
    return EXT_GZ, {k.lower(): v for k, v in resp.headers.items()} | {"x-total-results": str(stream_tot), "x-uniprot-release": stream_rel}


def split_carbohyd_entries(cell: object) -> list[str]:
    if not isinstance(cell, str) or not cell.strip():
        return []
    parts = [p.strip().rstrip(";").strip() for p in re.split(r"(?=CARBOHYD\s+\d)", cell) if p.strip()]
    return [p for p in parts if p.startswith("CARBOHYD")]


def classify_carbohyd_linkage(entry: str) -> str:
    m = re.search(r'/note="([^"]*)"', entry, flags=re.I)
    note = (m.group(1) if m else entry).lower()
    if "n-linked" in note:
        return "N-linked"
    if "o-linked" in note:
        return "O-linked"
    if "c-linked" in note:
        return "C-linked"
    if "s-linked" in note:
        return "S-linked"
    return "other"


def extract_nlinked_text(cell: object) -> str:
    entries = split_carbohyd_entries(cell)
    n_entries = [e for e in entries if classify_carbohyd_linkage(e) == "N-linked"]
    return "; ".join(n_entries)


def parse_eco_codes(cell: object) -> set[str]:
    if not isinstance(cell, str) or not cell:
        return set()
    return set(re.findall(r"ECO:\d+", cell))


def audit_eco_series(label: str, subset_name: str, series: pd.Series) -> dict:
    n_pos = int(len(series))
    code_counter: Counter = Counter()
    has_269 = 0
    has_255 = 0
    only_pred = 0
    has_hom = 0
    only_hom = 0
    has_other = 0
    no_eco = 0

    for cell in series:
        codes = parse_eco_codes(cell)
        if not codes:
            no_eco += 1
            continue
        for c in codes:
            code_counter[c] += 1
        c269 = "ECO:0000269" in codes
        c255 = "ECO:0000255" in codes
        cpred = bool(codes & PRED_CODES)
        chom = bool(codes & HOM_CODES)
        if c269:
            has_269 += 1
        if c255:
            has_255 += 1
        if (not c269) and cpred:
            only_pred += 1
        if chom:
            has_hom += 1
        if (not c269) and (not cpred) and chom:
            only_hom += 1
        if codes - {"ECO:0000269"} - PRED_CODES - HOM_CODES:
            has_other += 1

    def pct(k: int) -> float:
        return round(100.0 * k / max(1, n_pos), 2)

    return {
        "feature": label,
        "subset": subset_name,
        "n_pos": n_pos,
        "has_eco_269_exp": has_269,
        "pct_eco_269_exp": pct(has_269),
        "only_pred_255_family": only_pred,
        "pct_only_pred_255_family": pct(only_pred),
        "has_eco_255": has_255,
        "pct_has_eco_255": pct(has_255),
        "has_eco_250_312_hom": has_hom,
        "pct_has_eco_250_312_hom": pct(has_hom),
        "only_hom_250_312": only_hom,
        "pct_only_hom_250_312": pct(only_hom),
        "has_eco_305_303_other": has_other,
        "pct_has_eco_305_303_other": pct(has_other),
        "no_eco": no_eco,
        "pct_no_eco": pct(no_eco),
        "top_eco_codes": "; ".join(f"{k}:{v}" for k, v in code_counter.most_common(8)),
    }


def compute_quadrant_and_clusters(df_raw: pd.DataFrame, df_clu: pd.DataFrame, pair_name: str, col_a: str, col_b: str) -> dict:
    ra = df_raw[col_a].to_numpy(dtype=bool)
    rb = df_raw[col_b].to_numpy(dtype=bool)
    raw_A_only = int((ra & ~rb).sum())
    raw_B_only = int((~ra & rb).sum())
    raw_AB = int((ra & rb).sum())
    raw_N = int((~ra & ~rb).sum())

    a = df_clu[col_a].to_numpy(dtype=bool)
    b = df_clu[col_b].to_numpy(dtype=bool)
    cl_A_only = int((a & ~b).sum())
    cl_B_only = int((~a & b).sum())
    cl_AB = int((a & b).sum())
    cl_N = int((~a & ~b).sum())

    labels = np.where(a & b, "AB", np.where(a, "A_only", np.where(b, "B_only", "Neither")))
    tmp = pd.DataFrame({"cluster_id": df_clu["cluster_id"].to_numpy(), "quad": labels})
    n_unique_q = tmp.groupby("cluster_id")["quad"].nunique()
    mixed_ids = set(n_unique_q[n_unique_q > 1].index)
    is_mixed = tmp["cluster_id"].isin(mixed_ids).to_numpy()

    n_mixed_clusters = int(len(mixed_ids))
    n_mixed_proteins = int(is_mixed.sum())
    n_AB_in_mixed = int(((labels == "AB") & is_mixed).sum())
    frac_AB_dropped = round(n_AB_in_mixed / max(1, cl_AB), 4)

    pure = tmp[~is_mixed].drop_duplicates(subset=["cluster_id"])
    pure_vc = pure["quad"].value_counts().to_dict()
    pA = int(pure_vc.get("A_only", 0))
    pB = int(pure_vc.get("B_only", 0))
    pAB = int(pure_vc.get("AB", 0))
    pN = int(pure_vc.get("Neither", 0))

    or_val = round((pAB * pN) / max(1, pA * pB), 4)
    min_quad = min(pA, pB, pAB, pN)
    # Test-set pure cluster checks (full AB held out as in main experiment vs 20%/30% split)
    gate_200_full_AB = pAB >= 200
    gate_400_full_AB = pAB >= 400
    gate_200_20pct = min(pA, pB, pAB, pN) * 0.20 >= 200
    gate_200_30pct = min(pA, pB, pAB, pN) * 0.30 >= 200

    return {
        "pair": pair_name,
        "raw_n": int(len(df_raw)),
        "raw_A_only": raw_A_only,
        "raw_B_only": raw_B_only,
        "raw_AB": raw_AB,
        "raw_Neither": raw_N,
        "clean_n": int(len(df_clu)),
        "clean_A_only": cl_A_only,
        "clean_B_only": cl_B_only,
        "clean_AB": cl_AB,
        "clean_Neither": cl_N,
        "total_clusters": int(df_clu["cluster_id"].nunique()),
        "n_mixed_clusters": n_mixed_clusters,
        "n_mixed_proteins": n_mixed_proteins,
        "n_AB_in_mixed": n_AB_in_mixed,
        "frac_AB_dropped": frac_AB_dropped,
        "pure_A_only": pA,
        "pure_B_only": pB,
        "pure_AB": pAB,
        "pure_Neither": pN,
        "cooccurrence_or": or_val,
        "min_pure_quad": min_quad,
        "gate_full_AB_ge_200_main": bool(gate_200_full_AB),
        "gate_full_AB_ge_400_tost001": bool(gate_400_full_AB),
        "gate_20pct_all_quads_ge_200": bool(gate_200_20pct),
        "gate_30pct_all_quads_ge_200": bool(gate_200_30pct),
        "note": (
            "PASS_tost001" if gate_400_full_AB else ("PASS_main_only_lt400" if gate_200_full_AB else "UNDERPOWERED_lt200")
        ),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_gz, hdrs = download_ext_annotations()
    ext_sha256 = sha256_file(ext_gz)
    print(f"[INFO] SHA-256({ext_gz.name}) = {ext_sha256}")

    print("[INFO] Loading extension TSV...")
    ext_df = pd.read_csv(ext_gz, sep="\t", compression="gzip", low_memory=False)
    print(f"[INFO] Extension TSV columns: {list(ext_df.columns)} | rows={len(ext_df)}")
    assert len(ext_df) == EXPECTED_TOTAL, f"Expected {EXPECTED_TOTAL} rows, got {len(ext_df)}"
    assert ext_df["Entry"].is_unique, "Extension Entry column not unique!"

    # Locate exact column names
    coiled_col = next((c for c in ext_df.columns if "coiled" in c.lower()), None)
    carb_col = next((c for c in ext_df.columns if "glyco" in c.lower() or "carbo" in c.lower()), None)
    if not coiled_col or not carb_col:
        raise RuntimeError(f"Could not locate coiled/glycosylation columns in {list(ext_df.columns)}")
    print(f"[INFO] Using columns: coiled={coiled_col!r}, carbohyd={carb_col!r}")

    ext_df = ext_df.rename(columns={"Entry": "accession", coiled_col: "Coiled_coil", carb_col: "Glycosylation"})

    print("[INFO] Loading main Swiss-Prot 2026_04 TSV...")
    main_df = pd.read_csv(
        MAIN_GZ,
        sep="\t",
        compression="gzip",
        usecols=["Entry", "Sequence", "Length", "Transmembrane", "Signal peptide"],
        low_memory=False,
    )
    assert len(main_df) == EXPECTED_TOTAL
    assert set(main_df["Entry"]) == set(ext_df["accession"]), "Accession mismatch between main and ext TSVs!"
    main_df = main_df.rename(columns={"Entry": "accession", "Sequence": "sequence", "Length": "length"})

    # Merge on raw 538,507 universe first
    raw_df = pd.merge(main_df, ext_df, on="accession", how="inner", validate="one_to_one")
    raw_df["sequence"] = raw_df["sequence"].astype(str).str.upper()

    # Step 1.2: CARBOHYD linkage breakdown on raw 538,507 universe
    print("[INFO] Parsing CARBOHYD entries and linkage types...")
    linkage_entry_counts: Counter = Counter()
    linkage_protein_counts: Counter = Counter()
    n_carb_raw = 0
    n_nlinked_raw = 0
    nlinked_texts = []
    has_carb_all = []
    has_carb_nlinked = []
    for cell in raw_df["Glycosylation"]:
        entries = split_carbohyd_entries(cell)
        if not entries:
            has_carb_all.append(False)
            has_carb_nlinked.append(False)
            nlinked_texts.append("")
            continue
        n_carb_raw += 1
        has_carb_all.append(True)
        types_seen = set()
        n_entries = []
        for e in entries:
            lt = classify_carbohyd_linkage(e)
            linkage_entry_counts[lt] += 1
            types_seen.add(lt)
            if lt == "N-linked":
                n_entries.append(e)
        for lt in types_seen:
            linkage_protein_counts[lt] += 1
        if n_entries:
            n_nlinked_raw += 1
            has_carb_nlinked.append(True)
            nlinked_texts.append("; ".join(n_entries))
        else:
            has_carb_nlinked.append(False)
            nlinked_texts.append("")

    raw_df["has_tm"] = raw_df["Transmembrane"].notna() & (raw_df["Transmembrane"].astype(str).str.strip() != "")
    raw_df["has_sp"] = raw_df["Signal peptide"].notna() & (raw_df["Signal peptide"].astype(str).str.strip() != "")
    raw_df["has_coiled"] = raw_df["Coiled_coil"].notna() & (raw_df["Coiled_coil"].astype(str).str.strip() != "")
    raw_df["has_carb_all"] = has_carb_all
    raw_df["has_carb_nlinked"] = has_carb_nlinked
    raw_df["Glycosylation_Nlinked"] = nlinked_texts

    # Reconstruct exact 452,500 clean deduplicated universe (identical to data.py::load_filter_dedup)
    len_ok = raw_df["sequence"].str.len().between(50, 1022)
    df = raw_df[len_ok].copy()
    aa_ok = df["sequence"].apply(lambda s: set(s) <= STANDARD_AA)
    df = df[aa_ok].copy()
    df["seq_md5"] = df["sequence"].apply(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())
    df = df.drop_duplicates(subset=["seq_md5"], keep="first").reset_index(drop=True)
    assert len(df) == EXPECTED_CLEAN, f"Expected {EXPECTED_CLEAN} clean proteins, got {len(df)}"

    # Merge MMseqs2 30% clusters
    clu = pd.read_csv(CLU_TSV, sep="\t", header=None, names=["cluster_id", "accession"])
    assert clu["accession"].is_unique
    df_clu = pd.merge(df, clu, on="accession", how="inner", validate="one_to_one")
    assert len(df_clu) == EXPECTED_CLEAN
    assert df_clu["cluster_id"].nunique() == EXPECTED_CLUSTERS

    # Step 1.3: Pure cluster counts + sanity check TM x SP
    cc_rows = [
        compute_quadrant_and_clusters(raw_df, df_clu, "TM_x_SP_sanity", "has_tm", "has_sp"),
        compute_quadrant_and_clusters(raw_df, df_clu, "COILED_x_TM", "has_coiled", "has_tm"),
        compute_quadrant_and_clusters(raw_df, df_clu, "CARBOHYD_all_x_SP", "has_carb_all", "has_sp"),
        compute_quadrant_and_clusters(raw_df, df_clu, "CARBOHYD_Nlinked_x_SP", "has_carb_nlinked", "has_sp"),
    ]
    tmsp = cc_rows[0]
    assert (
        tmsp["pure_A_only"] == 10579
        and tmsp["pure_B_only"] == 7026
        and tmsp["pure_AB"] == 1658
        and tmsp["pure_Neither"] == 44830
    ), f"TM_x_SP sanity check FAILED: {tmsp}"
    print("[OK] TM_x_SP sanity check matched main experiment (10579 / 7026 / 1658 / 44830).")

    cc_df = pd.DataFrame(cc_rows)
    cc_df.to_csv(OUT_DIR / "cluster_counts.csv", index=False)

    # Helper to extract pure-cluster AB subset for ECO audit
    def _pure_ab_df(col_a: str, col_b: str) -> pd.DataFrame:
        a = df_clu[col_a].to_numpy(dtype=bool)
        b = df_clu[col_b].to_numpy(dtype=bool)
        labels = np.where(a & b, "AB", np.where(a, "A_only", np.where(b, "B_only", "Neither")))
        tmp = pd.DataFrame({"cluster_id": df_clu["cluster_id"].to_numpy(), "quad": labels})
        pure_ids = set(tmp.groupby("cluster_id")["quad"].nunique().pipe(lambda s: s[s == 1]).index)
        mask = (labels == "AB") & tmp["cluster_id"].isin(pure_ids).to_numpy()
        return df_clu[mask].drop_duplicates(subset=["cluster_id"])

    coiled_tm_ab = _pure_ab_df("has_coiled", "has_tm")
    carb_sp_ab = _pure_ab_df("has_carb_nlinked", "has_sp")

    # Step 1.1: ECO audit
    eco_rows = [
        audit_eco_series("COILED", "clean_452500_all_pos", df_clu[df_clu["has_coiled"]]["Coiled_coil"]),
        audit_eco_series("CARBOHYD_Nlinked", "clean_452500_all_pos", df_clu[df_clu["has_carb_nlinked"]]["Glycosylation_Nlinked"]),
        audit_eco_series("CARBOHYD_all", "clean_452500_all_pos", df_clu[df_clu["has_carb_all"]]["Glycosylation"]),
        audit_eco_series("TM", "clean_452500_all_pos", df_clu[df_clu["has_tm"]]["Transmembrane"]),
        audit_eco_series("SP", "clean_452500_all_pos", df_clu[df_clu["has_sp"]]["Signal peptide"]),
        audit_eco_series("COILED", "pure_cluster_AB_COILED_x_TM", coiled_tm_ab["Coiled_coil"]),
        audit_eco_series("TM", "pure_cluster_AB_COILED_x_TM", coiled_tm_ab["Transmembrane"]),
        audit_eco_series("CARBOHYD_Nlinked", "pure_cluster_AB_CARBOHYD_Nlinked_x_SP", carb_sp_ab["Glycosylation_Nlinked"]),
        audit_eco_series("SP", "pure_cluster_AB_CARBOHYD_Nlinked_x_SP", carb_sp_ab["Signal peptide"]),
    ]
    eco_df = pd.DataFrame(eco_rows)
    eco_df.to_csv(OUT_DIR / "eco_audit.csv", index=False)

    coiled_eco = eco_rows[0]
    gate_1_1_triggered = (coiled_eco["pct_has_eco_255"] > 80.0) or (coiled_eco["pct_only_pred_255_family"] > 80.0)

    # Also compute clean CARBOHYD N-linked linkage counts
    clean_carb_protein_counts: Counter = Counter()
    for cell in df_clu[df_clu["has_carb_all"]]["Glycosylation"]:
        types_seen = {classify_carbohyd_linkage(e) for e in split_carbohyd_entries(cell)}
        for lt in types_seen:
            clean_carb_protein_counts[lt] += 1

    # Also check how many N-linked sites per protein (clean)
    n_nlinked_clean = int(df_clu["has_carb_nlinked"].sum())
    n_carb_clean = int(df_clu["has_carb_all"].sum())

    report = {
        "uniprot_release": hdrs.get("x-uniprot-release"),
        "x_total_results": int(hdrs.get("x-total-results", 0)),
        "ext_file": str(EXT_GZ.name),
        "ext_sha256": ext_sha256,
        "mmseqs_params": "mmseqs2 18-8cc5c easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 0",
        "carbohyd_filter": {
            "rule": "Split Glycosylation field into individual CARBOHYD annotations; retain only entries whose /note contains 'N-linked' (case-insensitive). ECO codes extracted strictly from retained N-linked entries.",
            "raw_538507_any_carbohyd_proteins": n_carb_raw,
            "raw_538507_nlinked_proteins": n_nlinked_raw,
            "raw_538507_dropped_non_nlinked": n_carb_raw - n_nlinked_raw,
            "raw_linkage_entry_counts": dict(linkage_entry_counts),
            "raw_linkage_protein_counts_overlapping": dict(linkage_protein_counts),
            "clean_452500_any_carbohyd_proteins": n_carb_clean,
            "clean_452500_nlinked_proteins": n_nlinked_clean,
            "clean_452500_dropped_non_nlinked": n_carb_clean - n_nlinked_clean,
            "clean_linkage_protein_counts_overlapping": dict(clean_carb_protein_counts),
        },
        "decision_gate_1_1_coiled_eco": {
            "threshold_pct": 80.0,
            "coiled_pct_has_eco_255": coiled_eco["pct_has_eco_255"],
            "coiled_pct_only_pred_255_family": coiled_eco["pct_only_pred_255_family"],
            "coiled_pct_eco_269_exp": coiled_eco["pct_eco_269_exp"],
            "triggered_gt_80pct": bool(gate_1_1_triggered),
        },
        "decision_gate_1_3_power": {
            row["pair"]: {
                "pure_A_only": row["pure_A_only"],
                "pure_B_only": row["pure_B_only"],
                "pure_AB": row["pure_AB"],
                "pure_Neither": row["pure_Neither"],
                "gate_full_AB_ge_200_main": row["gate_full_AB_ge_200_main"],
                "gate_full_AB_ge_400_tost001": row["gate_full_AB_ge_400_tost001"],
                "note": row["note"],
            }
            for row in cc_rows[1:]
        },
    }
    (OUT_DIR / "step1_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== STEP 1.1: ECO AUDIT (clean 452,500 + pure AB) ===")
    print(eco_df[["feature", "subset", "n_pos", "pct_eco_269_exp", "pct_has_eco_255", "pct_only_pred_255_family", "pct_only_hom_250_312", "pct_no_eco", "top_eco_codes"]].to_string(index=False))
    print(f"\n[GATE 1.1] COILED has_eco_255={coiled_eco['pct_has_eco_255']}%, only_pred_255_family={coiled_eco['pct_only_pred_255_family']}%, exp_269={coiled_eco['pct_eco_269_exp']}% | TRIGGERED (>80%)? {gate_1_1_triggered}")

    print("\n=== STEP 1.2: CARBOHYD N-LINKED FILTER ===")
    print(f"Raw 538,507: any={n_carb_raw}, N-linked={n_nlinked_raw} (dropped non-N-linked={n_carb_raw - n_nlinked_raw})")
    print(f"Clean 452,500: any={n_carb_clean}, N-linked={n_nlinked_clean} (dropped non-N-linked={n_carb_clean - n_nlinked_clean})")
    print(f"Raw linkage protein counts (overlapping): {dict(linkage_protein_counts)}")
    print(f"Raw linkage entry counts: {dict(linkage_entry_counts)}")

    print("\n=== STEP 1.3: MMSEQS2 30% PURE-CLUSTER COUNTS & POWER GATE ===")
    print(cc_df[["pair", "raw_AB", "clean_AB", "frac_AB_dropped", "pure_A_only", "pure_B_only", "pure_AB", "pure_Neither", "cooccurrence_or", "note"]].to_string(index=False))
    print(f"\n[OK] Saved outputs to {OUT_DIR}/{{eco_audit.csv, cluster_counts.csv, step1_report.json}}")


if __name__ == "__main__":
    main()
