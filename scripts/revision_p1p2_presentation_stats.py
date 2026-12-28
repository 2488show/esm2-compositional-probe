"""Derived presentation-only statistics for the P1/P2 revision.

Read-only on all frozen inputs. Does NOT run models, embeddings, or experiments.
Computes:
  1. Exact ECO numerator/denominator counts for the 1,658-protein TM x SP AB cohort
     and coiled-coil cohorts (cross-checked against eco_audit.csv).
  2. Woolf log-Wald 95% CI for the pre-existing Fisher exact OR = 25.04 row, using
     exact integer counts parsed from the frozen enrichment CSV note and verified
     against its stored OR and Fisher p-value.
  3. Canonical vs sensitivity alpha=1.0 CI provenance (seed, sequential draw order,
     script/checkpoint SHA-256, archived git commit, deterministic run locator).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, norm

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "revision_p1p2"

AA_OK = set("ACDEFGHIKLMNPQRSTVWY")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pct(num: int, den: int) -> float:
    return 100.0 * num / den


def compute() -> dict:
    # 1. Clean universe + exact TM x SP test_AB AB cohort
    sp = pd.read_csv(ROOT / "data" / "swissprot_2026_04.tsv.gz", sep="\t", compression="gzip", low_memory=False)
    sp = sp.rename(columns={"Entry": "accession", "Sequence": "sequence"})
    sp["sequence"] = sp["sequence"].astype(str).str.upper()
    sp = sp[sp["sequence"].map(lambda s: 50 <= len(s) <= 1022 and set(s) <= AA_OK)].copy()
    sp["seq_md5"] = sp["sequence"].map(lambda s: hashlib.md5(s.encode("ascii")).hexdigest())
    clean = sp.drop_duplicates("seq_md5").reset_index(drop=True)
    assert len(clean) == 452_500, f"Clean universe mismatch: {len(clean)}"

    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    ab_ids = splits["test_AB"]["AB"]
    ab = clean[clean["accession"].isin(set(ab_ids))].copy()
    assert len(ab) == 1_658, f"AB cohort mismatch: {len(ab)}"

    ab_eco: dict[str, dict] = {}
    for key, col in (("TM", "Transmembrane"), ("SP", "Signal peptide")):
        ser = ab[col].fillna("").astype(str)
        n = int(len(ser))
        has_255 = ser.str.contains("ECO:0000255")
        has_269 = ser.str.contains("ECO:0000269")
        non_269 = ser.str.len().gt(0) & ~has_269
        ab_eco[key] = {
            "cohort": "pure-cluster TM x SP test_AB AB",
            "n": n,
            "has_eco_255": int(has_255.sum()),
            "pct_eco_255": _pct(int(has_255.sum()), n),
            "has_eco_269": int(has_269.sum()),
            "pct_eco_269": _pct(int(has_269.sum()), n),
            "lacks_eco_269": int(non_269.sum()),
            "pct_lacks_eco_269": _pct(int(non_269.sum()), n),
        }

    eco_csv = pd.read_csv(ROOT / "results" / "extension" / "eco_audit.csv")
    coiled: dict[str, dict] = {}
    for label, subset in (
        ("clean_452500_universe_coiled_positive", "clean_452500_all_pos"),
        ("pure_cluster_coiled_AB", "pure_cluster_AB_COILED_x_TM"),
    ):
        r = eco_csv[(eco_csv["feature"] == "COILED") & (eco_csv["subset"] == subset)].iloc[0]
        n_pos = int(r["n_pos"])
        n255 = int(r["has_eco_255"])
        n269 = int(r["has_eco_269_exp"])
        assert round(_pct(n255, n_pos), 2) == round(float(r["pct_has_eco_255"]), 2)
        assert round(_pct(n269, n_pos), 2) == round(float(r["pct_eco_269_exp"]), 2)
        coiled[label] = {
            "universe_n": 452_500 if subset == "clean_452500_all_pos" else None,
            "n": n_pos,
            "has_eco_255": n255,
            "pct_eco_255": _pct(n255, n_pos),
            "has_eco_269": n269,
            "pct_eco_269": _pct(n269, n_pos),
        }

    # 2. Exact OR 2x2 and Woolf 95% CI (presentation-only interval on unchanged OR)
    enr = pd.read_csv(ROOT / "results" / "stage10_error_analysis" / "enrichment.csv")
    r = enr[(enr["cohort"] == "A_only_ProbeB_FP_ESM2") & (enr["feature"] == "tm_sa_note_explicit")].iloc[0]
    m_note = re.search(r"err=(\d+)/(\d+),\s*ok=(\d+)/(\d+)", str(r["note"]))
    assert m_note, f"Unexpected enrichment note format: {r['note']}"
    a, n_err, c, n_ok = (int(g) for g in m_note.groups())
    assert n_err == int(r["n_err"]) and n_ok == int(r["n_ok"])
    b, d = n_err - a, n_ok - c
    fish = fisher_exact([[a, b], [c, d]])
    assert math.isclose(float(fish.statistic), float(r["effect"]), rel_tol=1e-5)  # effect stored to 4 dp
    assert math.isclose(float(fish.pvalue), float(r["p_value"]), rel_tol=1e-9)
    or_val = a * d / (b * c)
    se_log = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z975 = float(norm.ppf(0.975))
    or_lo = math.exp(math.log(or_val) - z975 * se_log)
    or_hi = math.exp(math.log(or_val) + z975 * se_log)

    # 3. Canonical vs sensitivity alpha=1.0 CI provenance
    eras_dir = ROOT / "results" / "extension" / "erasure"
    es = pd.read_csv(eras_dir / "erasure_summary.csv")
    ed = pd.read_csv(eras_dir / "erasure_dose_response.csv")
    pair_ci = {}
    for feat in ("TM", "SP"):
        sr = es[(es["feature"] == feat) & (es["condition"] == "leace_a1.0")].iloc[0]
        dr = ed[(ed["feature"] == feat) & (ed["method"] == "leace") & (ed["alpha"] == 1.0)].iloc[0]
        assert math.isclose(float(sr["mean_ddlogp"]), float(dr["mean_ddlogp"]), abs_tol=1e-12)
        pair_ci[feat] = {
            "point": float(sr["mean_ddlogp"]),
            "canonical_ci95": [float(sr["ci95_lo"]), float(sr["ci95_hi"])],
            "sensitivity_ci95": [float(dr["ci95_lo"]), float(dr["ci95_hi"])],
            "n_prot": int(sr["n_prot"]),
        }

    script_path = ROOT / "ext_step4_erasure.py"
    ckpt_tm = eras_dir / "checkpoint_TM.csv"
    ckpt_sp = eras_dir / "checkpoint_SP.csv"
    script_sha = _sha256(script_path)
    ckpt_tm_sha = _sha256(ckpt_tm)
    ckpt_sp_sha = _sha256(ckpt_sp)
    try:
        commit_full = subprocess.check_output(
            ["git", "rev-parse", "9101dee"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        commit_full = "9101dee6e0244a51364d42eff07a968047d71501"
    run_locator = (
        "ERASE-SENS-742-"
        + hashlib.sha256(
            f"{script_sha}|{ckpt_tm_sha}|{ckpt_sp_sha}|seed=742|dose_loop_first_pass".encode()
        ).hexdigest()[:12]
    )

    out = {
        "ab_eco": ab_eco,
        "coiled_eco": coiled,
        "signal_anchor_or": {
            "a_err_pos": a,
            "b_err_neg": b,
            "c_ok_pos": c,
            "d_ok_neg": d,
            "n_err": n_err,
            "n_ok": n_ok,
            "or": or_val,
            "woolf_ci95": [or_lo, or_hi],
            "fisher_p": float(fish.pvalue),
            "method": "Woolf log-Wald 95% CI on exact 2x2 counts; Fisher exact two-sided p unchanged",
        },
        "ci_provenance": {
            "canonical_file": "results/extension/erasure/erasure_summary.csv",
            "sensitivity_file": "results/extension/erasure/erasure_dose_response.csv",
            "function": "ext_step4_erasure.py::summarize_erasure",
            "seed": 742,
            "seed_formula": "MAIN_SEED (42) + 700 = 742; np.random.default_rng(742)",
            "n_boot": 2000,
            "rng_note": (
                "One shared default_rng(742) stream iterating features in sorted order (SP then TM): "
                "within each feature, methods run in order leace then rank1; for each method the 4 dose "
                "draws (alpha=0.5, 1.0, 1.5, 2.0) are immediately followed by that method's own alpha=1.0 "
                "summary draw (5th call in its method block, so leace summary precedes rank1 dose draws); "
                "prior feature draws also advance the stream. Identical point means in the dose-loop row "
                "(2nd draw of block) and summary endpoint (5th draw of block) receive distinct draws."
            ),
            "script_sha256": script_sha,
            "checkpoint_TM_sha256": ckpt_tm_sha,
            "checkpoint_SP_sha256": ckpt_sp_sha,
            "archive_git_commit": commit_full,
            "run_id_note": (
                "Original script wrote no run_id field; run_locator below is a deterministic "
                "post-hoc provenance identifier of script + checkpoints + seed + draw order."
            ),
            "run_locator": run_locator,
            "endpoints": pair_ci,
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "presentation_stats.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    res = compute()
    print(json.dumps(res, indent=2))
