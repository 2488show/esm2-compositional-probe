"""Stage 11 Step 2: Build strict zero-overlap pure-cluster cohorts for OSF v2 Track B (1.2).

Cross-references:
  - data/pdbtm_opm/uniprot_pdb_annotated.tsv  (OPM type_id==1 transmembrane structures!)
  - data/swissprot_2026_04.tsv.gz             (feature-level ECO:0000269 on Signal peptide / Transmembrane)
  - data/mmseqs_clu30_cluster.tsv             (30%-identity clusters from Act I)
  - data/splits.json                          (EXCLUDES ALL clusters in main.trainval OR val_holdout!)

Writes:
  - data/pdbtm_opm/indep_sequences.tsv
  - data/pdbtm_opm/indep_cohorts.json
  - results/stage11_indep_labels/cohort_power_summary.csv
  - results/stage11_indep_labels/cohort_manifest.json (with SHA-256 checksums)
"""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from stage8_wave5_polish import _optimal_1d_caliper_match
from stage8_wave5_specificity import _tax_domain

OUT_DATA = config.DATA_DIR / "pdbtm_opm"
OUT_RES = config.RESULTS_DIR / "stage11_indep_labels"
AA_OK = set("ACDEFGHIKLMNPQRSTVWY")
_ECO_269_RE = re.compile(r"ECO:0000269")
_ECO_255_RE = re.compile(r"ECO:0000255")


def _has_feature_eco(val, pat: re.Pattern) -> bool:
    if pd.isna(val) or not str(val).strip():
        return False
    return bool(pat.search(str(val)))


def _nonempty(val) -> bool:
    return (not pd.isna(val)) and bool(str(val).strip())


def _pick_rep(df_grp: pd.DataFrame) -> pd.DataFrame:
    """Frozen OSF Q9 cluster-representative rule: prefer accession == cluster_id, else lex first."""
    d = df_grp.copy()
    d["_is_rep"] = (d["accession"] == d["cluster_id"]).astype(int)
    d = d.sort_values(["cluster_id", "_is_rep", "accession"], ascending=[True, False, True])
    return d.drop_duplicates("cluster_id", keep="first").drop(columns=["_is_rep"]).reset_index(drop=True)


def _power_tier(n_pairs: int) -> str:
    if n_pairs >= 400:
        return "EQUIV_ALLOWED_n>=400"
    if n_pairs >= 200:
        return "PRIMARY_NO_EQUIV_200<=n<400"
    return "DESCRIPTIVE_ONLY_n<200"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    OUT_RES.mkdir(parents=True, exist_ok=True)
    # 1. Load OPM annotated PDB-linked UniProt table
    opm_tsv = OUT_DATA / "uniprot_pdb_annotated.tsv"
    assert opm_tsv.is_file(), f"Missing {opm_tsv}! Run prep_pdbtm_opm.py --execute first."
    opm_df = pd.read_csv(opm_tsv, sep="\t", low_memory=False).rename(columns={"Entry": "accession"})
    opm_cols = ["accession", "in_opm_any", "in_opm_tm", "in_opm_alpha_tm", "in_opm_beta_tm", "in_opm_monotopic_only", "opm_tm_pdbs"]
    opm_map = opm_df[opm_cols].drop_duplicates("accession")

    # 2. Load Swiss-Prot 2026_04 baseline + MMseqs2 30% clusters
    sp_df = pd.read_csv(config.DATA_DIR / "swissprot_2026_04.tsv.gz", sep="\t", compression="gzip", low_memory=False)
    sp_df = sp_df.rename(columns={
        "Entry": "accession", "Entry Name": "id", "Length": "length",
        "Sequence": "sequence", "Taxonomic lineage": "lineage",
        "Subcellular location [CC]": "cc_subcellular_location",
        "Organism (ID)": "organism_id", "Protein existence": "protein_existence",
    })
    sp_df["sequence"] = sp_df["sequence"].astype(str).str.upper()
    sp_df = sp_df[sp_df["sequence"].map(lambda s: 50 <= len(s) <= 1022 and set(s) <= AA_OK)].copy()
    sp_df["seq_md5"] = sp_df["sequence"].map(lambda s: hashlib.md5(s.encode("ascii")).hexdigest())
    sp_df = sp_df.drop_duplicates("seq_md5").reset_index(drop=True)

    clu_df = pd.read_csv(config.DATA_DIR / "mmseqs_clu30_cluster.tsv", sep="\t", header=None, names=["cluster_id", "accession"])
    sp_df = sp_df.merge(clu_df, on="accession", how="inner")
    sp_df = sp_df.merge(opm_map, on="accession", how="left")
    for c in ("in_opm_any", "in_opm_tm", "in_opm_alpha_tm", "in_opm_beta_tm", "in_opm_monotopic_only"):
        sp_df[c] = sp_df[c].fillna(False).astype(bool)
    sp_df["has_pdb"] = sp_df["in_opm_any"] | sp_df["accession"].isin(set(opm_df["accession"]))

    # Feature flags
    sp_df["uni_tm"] = sp_df["Transmembrane"].map(_nonempty)
    sp_df["uni_sp"] = sp_df["Signal peptide"].map(_nonempty)
    sp_df["uni_tm_eco269"] = sp_df["Transmembrane"].map(lambda v: _has_feature_eco(v, _ECO_269_RE))
    sp_df["uni_sp_eco269"] = sp_df["Signal peptide"].map(lambda v: _has_feature_eco(v, _ECO_269_RE))
    sp_df["uni_tm_eco255"] = sp_df["Transmembrane"].map(lambda v: _has_feature_eco(v, _ECO_255_RE))
    sp_df["uni_sp_eco255"] = sp_df["Signal peptide"].map(lambda v: _has_feature_eco(v, _ECO_255_RE))

    # Derive tax_domain consistent with Act I groups.tsv
    def _dom(s) -> str:
        st = str(s)
        for d in ("Eukaryota", "Bacteria", "Archaea", "Viruses"):
            if d in st:
                return d
        return "Other"
    if "lineage" in sp_df.columns:
        sp_df["tax_domain"] = sp_df["lineage"].map(_dom)
    else:
        grp_dom = pd.read_csv(config.DATA_DIR / "groups.tsv", sep="\t", usecols=["accession", "tax_domain"])
        sp_df = sp_df.merge(grp_dom, on="accession", how="left")
        sp_df["tax_domain"] = sp_df["tax_domain"].fillna("Other")

    # 3. Strict zero-leakage cluster exclusion against main.trainval + val_holdout
    splits = json.loads((config.DATA_DIR / "splits.json").read_text(encoding="utf-8"))
    acc2clu = dict(zip(sp_df["accession"], sp_df["cluster_id"]))
    dev_accs = set(splits["splits"]["main"]["trainval"]) | set(splits["splits"]["main"]["val_holdout"])
    te_accs = set(splits["test_AB"]["all"])
    dev_clus = {acc2clu[a] for a in dev_accs if a in acc2clu}
    te_clus = {acc2clu[a] for a in te_accs if a in acc2clu}

    # Also compute exact disagreement table across ALL PDB-linked zero-dev-overlap proteins (before quadrant drop)
    sp_nodev = sp_df[~sp_df["cluster_id"].isin(dev_clus)].copy().reset_index(drop=True)
    sp_nodev["in_test_AB_cluster"] = sp_nodev["cluster_id"].isin(te_clus)

    # Pure-cluster representative per independent label category:
    #   OPM_TM_only:       in_opm_tm & ~uni_sp
    #   OPM_AlphaTM_only:  in_opm_alpha_tm & ~uni_sp
    #   SP_ECO269_only:    uni_sp_eco269 & ~uni_tm & ~in_opm_tm
    #   AB_OPM_TM_x_SP:    in_opm_tm & uni_sp
    #   AB_OPM_TM_x_SP269: in_opm_tm & uni_sp_eco269
    #   PDB_Neither:       has_pdb & ~in_opm_any & ~uni_tm & ~uni_sp
    #   Swiss_Neither:     ~uni_tm & ~uni_sp & ~in_opm_any
    #   Disagree_OPMpos_Unineg: in_opm_tm & ~uni_tm
    #   Disagree_OPMneg_Unipos: has_pdb & ~in_opm_any & uni_tm_eco255 & ~uni_tm_eco269
    pools = {
        "OPM_TM_only": _pick_rep(sp_nodev[sp_nodev["in_opm_tm"] & ~sp_nodev["uni_sp"]]),
        "OPM_AlphaTM_only": _pick_rep(sp_nodev[sp_nodev["in_opm_alpha_tm"] & ~sp_nodev["uni_sp"]]),
        "SP_ECO269_only": _pick_rep(sp_nodev[sp_nodev["uni_sp_eco269"] & ~sp_nodev["uni_tm"] & ~sp_nodev["in_opm_tm"]]),
        "AB_OPM_TM_x_SP": _pick_rep(sp_nodev[sp_nodev["in_opm_tm"] & sp_nodev["uni_sp"]]),
        "AB_OPM_TM_x_SP269": _pick_rep(sp_nodev[sp_nodev["in_opm_tm"] & sp_nodev["uni_sp_eco269"]]),
        "PDB_Neither": _pick_rep(sp_nodev[sp_nodev["has_pdb"] & ~sp_nodev["in_opm_any"] & ~sp_nodev["uni_tm"] & ~sp_nodev["uni_sp"]]),
        "Swiss_Neither": _pick_rep(sp_nodev[~sp_nodev["uni_tm"] & ~sp_nodev["uni_sp"] & ~sp_nodev["in_opm_any"]]),
        "Disagree_OPMpos_Unineg": _pick_rep(sp_nodev[sp_nodev["in_opm_tm"] & ~sp_nodev["uni_tm"]]),
        "Disagree_OPMneg_Unipos": _pick_rep(sp_nodev[sp_nodev["has_pdb"] & ~sp_nodev["in_opm_any"] & sp_nodev["uni_tm_eco255"] & ~sp_nodev["uni_tm_eco269"]]),
    }

    # Ensure zero cluster overlap between positive & negative inside every pairwise comparison!
    def _make_pair(name: str, pos_k: str, neg_k: str, role: str, cap_neg: int | None = None, novel_only: bool = False) -> tuple[dict, dict]:
        pf = pools[pos_k].copy()
        nf = pools[neg_k].copy()
        if novel_only:
            pf = pf[~pf["in_test_AB_cluster"]].reset_index(drop=True)
            nf = nf[~nf["in_test_AB_cluster"]].reset_index(drop=True)
        # Drop any shared clusters across pos/neg
        shared = set(pf["cluster_id"]) & set(nf["cluster_id"])
        if shared:
            pf = pf[~pf["cluster_id"].isin(shared)].reset_index(drop=True)
            nf = nf[~nf["cluster_id"].isin(shared)].reset_index(drop=True)
        if cap_neg is not None and len(nf) > cap_neg:
            nf = nf.sample(n=cap_neg, random_state=config.MAIN_SEED).sort_values("accession").reset_index(drop=True)
        mp, mn, mm = _optimal_1d_caliper_match(pf, nf, 0.15)
        info = {
            "cohort": name, "role": role, "pos_pool": pos_k, "neg_pool": neg_k,
            "novel_no_test_AB": novel_only,
            "n_pos_raw": int(len(pf)), "n_neg_raw": int(len(nf)),
            "n_pairs_matched": int(mm["n_pairs"]),
            "max_abs_smd_after": float(mm["max_abs_smd_after"]),
            "power_tier": _power_tier(int(mm["n_pairs"])),
            "pos_accs_raw": pf["accession"].tolist(),
            "neg_accs_raw": nf["accession"].tolist(),
            "pos_accs_matched": mp["accession"].tolist(),
            "neg_accs_matched": mn["accession"].tolist(),
        }
        row = {k: v for k, v in info.items() if not k.endswith("_accs_raw") and not k.endswith("_accs_matched")}
        return info, row

    pair_specs = [
        ("C1_OPM_TM_vs_PDB_Neither", "OPM_TM_only", "PDB_Neither", "P4_struct_TM_vs_PDB_neg", 4000, False),
        ("C1a_OPM_AlphaTM_vs_PDB_Neither", "OPM_AlphaTM_only", "PDB_Neither", "P4_alpha_TM_vs_PDB_neg", 4000, False),
        ("C1_NOVEL_OPM_TM_vs_PDB_Neither", "OPM_TM_only", "PDB_Neither", "sensitivity_no_testAB", 4000, True),
        ("C2_SP_ECO269_vs_Swiss_Neither", "SP_ECO269_only", "Swiss_Neither", "P4_exp_SP_vs_Neither", 6000, False),
        ("C2b_SP_ECO269_vs_PDB_Neither", "SP_ECO269_only", "PDB_Neither", "P4_exp_SP_vs_PDB_neg", 4000, False),
        ("C3_BLEED_A_SP_ECO269_vs_Neither", "SP_ECO269_only", "Swiss_Neither", "P3_bleed_A_exp_SP", 4000, False),
        ("C3_BLEED_B_OPM_TM_vs_PDB_Neither", "OPM_TM_only", "PDB_Neither", "P3_bleed_B_struct_TM", 4000, False),
        ("C3_OPP_OPM_TM_vs_SP_ECO269", "OPM_TM_only", "SP_ECO269_only", "P1_direct_struct_vs_exp", None, False),
        ("C4_AB_OPM_TM_x_SP_vs_PDB_Neither", "AB_OPM_TM_x_SP", "PDB_Neither", "P2_TOST_AB_struct_bg", 4000, False),
        ("C4_NOVEL_AB_OPM_x_SP_vs_PDB_Neither", "AB_OPM_TM_x_SP", "PDB_Neither", "sensitivity_no_testAB", 4000, True),
        ("C4_OPP_A_AB_OPM_vs_SP_ECO269", "AB_OPM_TM_x_SP", "SP_ECO269_only", "P1_TM_specificity", None, False),
        ("C4_OPP_B_AB_OPM_vs_OPM_TM_only", "AB_OPM_TM_x_SP", "OPM_TM_only", "P1_SP_specificity", None, False),
        ("C4b_AB_OPM_x_SP269_vs_PDB_Neither", "AB_OPM_TM_x_SP269", "PDB_Neither", "P4_dual_exp_descriptive", 2000, False),
    ]

    cohorts = {}
    power_rows = []
    needed_accs = set()
    for name, pk, nk, role, cap, nov in pair_specs:
        info, row = _make_pair(name, pk, nk, role, cap_neg=cap, novel_only=nov)
        cohorts[name] = info
        power_rows.append(row)
        needed_accs.update(info["pos_accs_raw"])
        needed_accs.update(info["neg_accs_raw"])

    # Also include disagreement proteins for C5
    for dk in ("Disagree_OPMpos_Unineg", "Disagree_OPMneg_Unipos"):
        needed_accs.update(pools[dk]["accession"].tolist())

    seq_df = sp_nodev[sp_nodev["accession"].isin(needed_accs)].sort_values("accession").drop_duplicates("accession").reset_index(drop=True)
    seq_cols = [
        "accession", "id", "length", "sequence", "seq_md5", "cluster_id", "tax_domain",
        "in_test_AB_cluster", "has_pdb", "in_opm_any", "in_opm_tm", "in_opm_alpha_tm", "in_opm_beta_tm",
        "in_opm_monotopic_only", "uni_tm", "uni_sp", "uni_tm_eco269", "uni_sp_eco269", "uni_tm_eco255", "uni_sp_eco255",
    ]
    seq_tsv = OUT_DATA / "indep_sequences.tsv"
    seq_df[seq_cols].to_csv(seq_tsv, sep="\t", index=False)

    cohorts_payload = {
        "osf_url": "https://osf.io/8tbes/overview",
        "osf_timestamp_utc": "2026-12-26T09:10:36Z",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_overlap_with": "main.trainval AND val_holdout (cluster_id level; MMseqs2 30%)",
        "pool_counts": {k: int(len(v)) for k, v in pools.items()},
        "disagreement_accs": {
            "OPMpos_Unineg": pools["Disagree_OPMpos_Unineg"]["accession"].tolist(),
            "OPMneg_Unipos": pools["Disagree_OPMneg_Unipos"]["accession"].tolist(),
        },
        "cohorts": cohorts,
    }
    coh_json = OUT_DATA / "indep_cohorts.json"
    coh_json.write_text(json.dumps(cohorts_payload, indent=2) + "\n", encoding="utf-8")

    pdf = pd.DataFrame(power_rows)
    pdf.to_csv(OUT_RES / "cohort_power_summary.csv", index=False)

    manifest = {
        "osf_url": "https://osf.io/8tbes/overview",
        "osf_timestamp_utc": "2026-12-26T09:10:36Z",
        "n_unique_sequences_to_embed": int(len(seq_df)),
        "indep_sequences_sha256": _sha256(seq_tsv),
        "indep_cohorts_sha256": _sha256(coh_json),
        "pool_counts": cohorts_payload["pool_counts"],
        "build_meta": json.loads((OUT_DATA / "build_meta.json").read_text(encoding="utf-8")),
    }
    (OUT_RES / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[OK] Built independent cohorts! Unique seqs to embed = {len(seq_df)}")
    print("Pool counts:", json.dumps(cohorts_payload["pool_counts"], indent=2))
    print(pdf[["cohort", "n_pos_raw", "n_neg_raw", "n_pairs_matched", "max_abs_smd_after", "power_tier"]].to_string(index=False))


if __name__ == "__main__":
    main()
