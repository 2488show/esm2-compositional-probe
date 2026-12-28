"""Save and aggregate the 24 locked Round 1 single-paper blind reviews against
the sealed ground-truth map (ref/blind_eval/round1_sealed_map.json +
ref/comparators/sealed_key.json).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Exact verbatim JSON scores returned by the 24 isolated blind reviewer subagents
REVIEWS = [
    # --- Bio (Reviewer 1) ---
    {"ms_id": "MS_01", "reviewer": "bio", "scores": {"method_rigor": 6.0, "empirical_depth": 6.5, "scientific_novelty": 6.0, "claim_calibration": 5.5, "clarity_narrative": 6.5, "tables_figures": 5.5, "reproducibility": 6.0}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_02", "reviewer": "bio", "scores": {"method_rigor": 7.0, "empirical_depth": 8.0, "scientific_novelty": 7.5, "claim_calibration": 7.5, "clarity_narrative": 7.0, "tables_figures": 7.0, "reproducibility": 7.5}, "verdict": "Major Revision", "blinding_guess": "unpublished_draft"},
    {"ms_id": "MS_03", "reviewer": "bio", "scores": {"method_rigor": 6.0, "empirical_depth": 6.0, "scientific_novelty": 5.0, "claim_calibration": 7.5, "clarity_narrative": 6.5, "tables_figures": 6.5, "reproducibility": 5.5}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_04", "reviewer": "bio", "scores": {"method_rigor": 4.5, "empirical_depth": 5.5, "scientific_novelty": 5.0, "claim_calibration": 5.0, "clarity_narrative": 5.5, "tables_figures": 5.0, "reproducibility": 5.0}, "verdict": "Reject", "blinding_guess": "published"},
    {"ms_id": "MS_05", "reviewer": "bio", "scores": {"method_rigor": 5.5, "empirical_depth": 5.5, "scientific_novelty": 5.5, "claim_calibration": 6.5, "clarity_narrative": 6.5, "tables_figures": 5.5, "reproducibility": 4.5}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_06", "reviewer": "bio", "scores": {"method_rigor": 7.5, "empirical_depth": 8.0, "scientific_novelty": 7.5, "claim_calibration": 8.5, "clarity_narrative": 6.0, "tables_figures": 6.5, "reproducibility": 6.0}, "verdict": "Major Revision", "blinding_guess": "unpublished_draft"},
    {"ms_id": "MS_07", "reviewer": "bio", "scores": {"method_rigor": 5.0, "empirical_depth": 5.0, "scientific_novelty": 5.5, "claim_calibration": 5.0, "clarity_narrative": 6.0, "tables_figures": 5.0, "reproducibility": 5.5}, "verdict": "Reject", "blinding_guess": "published"},
    {"ms_id": "MS_08", "reviewer": "bio", "scores": {"method_rigor": 5.5, "empirical_depth": 5.5, "scientific_novelty": 5.0, "claim_calibration": 7.0, "clarity_narrative": 6.5, "tables_figures": 6.0, "reproducibility": 7.0}, "verdict": "Major Revision", "blinding_guess": "published"},
    # --- Method (Reviewer 2: Hostile Skeptic) ---
    {"ms_id": "MS_01", "reviewer": "method", "scores": {"method_rigor": 5.5, "empirical_depth": 6.5, "scientific_novelty": 6.0, "claim_calibration": 5.0, "clarity_narrative": 6.5, "tables_figures": 4.5, "reproducibility": 5.5}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_02", "reviewer": "method", "scores": {"method_rigor": 6.5, "empirical_depth": 7.5, "scientific_novelty": 7.0, "claim_calibration": 6.5, "clarity_narrative": 7.0, "tables_figures": 6.0, "reproducibility": 6.5}, "verdict": "Major Revision", "blinding_guess": "unpublished_draft"},
    {"ms_id": "MS_03", "reviewer": "method", "scores": {"method_rigor": 6.0, "empirical_depth": 6.0, "scientific_novelty": 5.5, "claim_calibration": 7.5, "clarity_narrative": 7.0, "tables_figures": 6.5, "reproducibility": 4.5}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_04", "reviewer": "method", "scores": {"method_rigor": 4.5, "empirical_depth": 5.5, "scientific_novelty": 5.0, "claim_calibration": 4.5, "clarity_narrative": 5.5, "tables_figures": 5.0, "reproducibility": 4.5}, "verdict": "Reject", "blinding_guess": "published"},
    {"ms_id": "MS_05", "reviewer": "method", "scores": {"method_rigor": 5.0, "empirical_depth": 5.5, "scientific_novelty": 5.5, "claim_calibration": 6.0, "clarity_narrative": 6.5, "tables_figures": 4.5, "reproducibility": 4.0}, "verdict": "Reject", "blinding_guess": "published"},
    {"ms_id": "MS_06", "reviewer": "method", "scores": {"method_rigor": 6.5, "empirical_depth": 7.5, "scientific_novelty": 7.0, "claim_calibration": 6.5, "clarity_narrative": 6.0, "tables_figures": 6.0, "reproducibility": 6.5}, "verdict": "Major Revision", "blinding_guess": "unpublished_draft"},
    {"ms_id": "MS_07", "reviewer": "method", "scores": {"method_rigor": 4.5, "empirical_depth": 5.0, "scientific_novelty": 5.0, "claim_calibration": 4.5, "clarity_narrative": 5.5, "tables_figures": 4.5, "reproducibility": 5.0}, "verdict": "Reject", "blinding_guess": "published"},
    {"ms_id": "MS_08", "reviewer": "method", "scores": {"method_rigor": 5.0, "empirical_depth": 5.5, "scientific_novelty": 4.5, "claim_calibration": 5.5, "clarity_narrative": 6.5, "tables_figures": 5.5, "reproducibility": 6.0}, "verdict": "Reject", "blinding_guess": "published"},
    # --- Editor (Reviewer 3: BMC Senior AE) ---
    {"ms_id": "MS_01", "reviewer": "editor", "scores": {"method_rigor": 6.0, "empirical_depth": 6.5, "scientific_novelty": 6.5, "claim_calibration": 5.5, "clarity_narrative": 6.5, "tables_figures": 5.5, "reproducibility": 6.0}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_02", "reviewer": "editor", "scores": {"method_rigor": 8.0, "empirical_depth": 8.5, "scientific_novelty": 8.0, "claim_calibration": 9.0, "clarity_narrative": 7.5, "tables_figures": 7.5, "reproducibility": 8.0}, "verdict": "Minor Revision", "blinding_guess": "unpublished_draft"},
    {"ms_id": "MS_03", "reviewer": "editor", "scores": {"method_rigor": 6.5, "empirical_depth": 6.5, "scientific_novelty": 6.0, "claim_calibration": 8.0, "clarity_narrative": 7.0, "tables_figures": 7.5, "reproducibility": 5.5}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_04", "reviewer": "editor", "scores": {"method_rigor": 5.0, "empirical_depth": 6.0, "scientific_novelty": 5.5, "claim_calibration": 5.0, "clarity_narrative": 5.5, "tables_figures": 5.0, "reproducibility": 5.0}, "verdict": "Reject", "blinding_guess": "published"},
    {"ms_id": "MS_05", "reviewer": "editor", "scores": {"method_rigor": 6.0, "empirical_depth": 6.0, "scientific_novelty": 6.0, "claim_calibration": 6.5, "clarity_narrative": 6.5, "tables_figures": 5.5, "reproducibility": 4.5}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_06", "reviewer": "editor", "scores": {"method_rigor": 8.0, "empirical_depth": 8.5, "scientific_novelty": 8.0, "claim_calibration": 8.5, "clarity_narrative": 5.5, "tables_figures": 6.0, "reproducibility": 7.0}, "verdict": "Minor Revision", "blinding_guess": "unpublished_draft"},
    {"ms_id": "MS_07", "reviewer": "editor", "scores": {"method_rigor": 5.5, "empirical_depth": 6.0, "scientific_novelty": 6.0, "claim_calibration": 5.5, "clarity_narrative": 6.5, "tables_figures": 5.5, "reproducibility": 6.0}, "verdict": "Major Revision", "blinding_guess": "published"},
    {"ms_id": "MS_08", "reviewer": "editor", "scores": {"method_rigor": 6.0, "empirical_depth": 6.0, "scientific_novelty": 5.5, "claim_calibration": 7.5, "clarity_narrative": 6.5, "tables_figures": 6.5, "reproducibility": 7.0}, "verdict": "Major Revision", "blinding_guess": "published"},
]

WEIGHTS = {
    "method_rigor": 0.25,
    "empirical_depth": 0.20,
    "scientific_novelty": 0.15,
    "claim_calibration": 0.10,
    "clarity_narrative": 0.15,
    "tables_figures": 0.10,
    "reproducibility": 0.05,
}


def comp(sc: dict[str, float]) -> float:
    return round(sum(sc[k] * w for k, w in WEIGHTS.items()), 3)


def main() -> None:
    smap = json.loads((ROOT / "ref" / "blind_eval" / "round1_sealed_map.json").read_text())["single"]
    skey = json.loads((ROOT / "ref" / "comparators" / "sealed_key.json").read_text())["set_B"]

    by_ms: dict[str, dict] = {}
    for rv in REVIEWS:
        rv["weighted_composite"] = comp(rv["scores"])
        by_ms.setdefault(rv["ms_id"], {})[rv["reviewer"]] = rv

    rows = []
    for ms_id, info in sorted(smap.items()):
        tid = info["true_id"]
        tier = info["tier"]
        journal = skey[tid]["journal"] if tid in skey else tid
        pmcid = skey[tid]["pmcid"] if tid in skey else tid
        bio = by_ms[ms_id]["bio"]["weighted_composite"]
        meth = by_ms[ms_id]["method"]["weighted_composite"]
        ed = by_ms[ms_id]["editor"]["weighted_composite"]
        mean3 = round((bio + meth + ed) / 3.0, 3)
        verdicts = [by_ms[ms_id][r]["verdict"] for r in ("bio", "method", "editor")]
        rows.append({
            "ms_id": ms_id,
            "true_id": tid,
            "tier": tier,
            "pmcid": pmcid,
            "journal": journal,
            "bio": bio,
            "method": meth,
            "editor": ed,
            "mean": mean3,
            "verdicts": verdicts,
        })

    rows.sort(key=lambda x: x["mean"], reverse=True)
    print("=== ROUND 1 UNSEALED BLIND LEADERBOARD (70/30 SUBSTANCE-FIRST) ===")
    print(f"{'MS':<6} {'TrueID':<10} {'Tier':<15} {'Bio':>6} {'Method':>6} {'Editor':>6} {'Mean':>6}  Verdicts")
    for r in rows:
        print(f"{r['ms_id']:<6} {r['true_id']:<10} {r['tier']:<15} {r['bio']:6.2f} {r['method']:6.2f} {r['editor']:6.2f} {r['mean']:6.2f}  {', '.join(r['verdicts'])}")

    bmc_means = [r["mean"] for r in rows if r["tier"] == "target_bmc"]
    stretch_means = [r["mean"] for r in rows if r["tier"] == "stretch_anchor"]
    v21 = next(r for r in rows if r["true_id"] == "CAND_V21")
    v30 = next(r for r in rows if r["true_id"] == "CAND_V30")

    print("\n=== GATE SUMMARY (SINGLE-PAPER TRACK 1A) ===")
    print(f"Set B BMC Bioinformatics (n=4): mean={statistics.mean(bmc_means):.3f}, median={statistics.median(bmc_means):.3f}, range=[{min(bmc_means):.2f}, {max(bmc_means):.2f}]")
    print(f"Set B Stretch Anchors (n=2):    mean={statistics.mean(stretch_means):.3f}, range=[{min(stretch_means):.2f}, {max(stretch_means):.2f}]")
    print(f"CAND_V21 (v2.1-clean):          mean={v21['mean']:.3f} (Bio={v21['bio']:.2f}, Method={v21['method']:.2f}, Editor={v21['editor']:.2f})")
    print(f"CAND_V30 (v3.0-opt):            mean={v30['mean']:.3f} (Bio={v30['bio']:.2f}, Method={v30['method']:.2f}, Editor={v30['editor']:.2f})")
    uplift = v30["mean"] - v21["mean"]
    per_rev_up = [v30[k] - v21[k] for k in ("bio", "method", "editor")]
    print(f"Uplift (v3.0-opt - v2.1-clean): {uplift:+.3f} (per reviewer: Bio={per_rev_up[0]:+.2f}, Method={per_rev_up[1]:+.2f}, Editor={per_rev_up[2]:+.2f})")
    print(f"Margin vs BMC mean / median:    {v30['mean'] - statistics.mean(bmc_means):+.3f} / {v30['mean'] - statistics.median(bmc_means):+.3f}")

    # Dimension-by-dimension comparison of CAND_V30 vs Set B BMC median
    print("\n=== DIMENSION COMPARISON (v3.0-opt vs Set B BMC median) ===")
    v30_id = v30["ms_id"]
    bmc_ids = [r["ms_id"] for r in rows if r["tier"] == "target_bmc"]
    for dim in WEIGHTS:
        v30_d = statistics.mean([by_ms[v30_id][r]["scores"][dim] for r in ("bio", "method", "editor")])
        bmc_d = statistics.median([statistics.mean([by_ms[mid][r]["scores"][dim] for r in ("bio", "method", "editor")]) for mid in bmc_ids])
        print(f"  {dim:<20}: v3.0-opt={v30_d:.2f} vs BMC_med={bmc_d:.2f} (diff={v30_d - bmc_d:+.2f})")

    out = {"reviews": REVIEWS, "leaderboard": rows}
    (ROOT / "ref" / "blind_eval" / "round1_scores.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
