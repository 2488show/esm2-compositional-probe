"""Prepare strictly blinded, opaque-ID evaluation pools for Phase 4 dual-track review
WITHOUT printing comparator identities or leaking sealed_key metadata to stdout.

Outputs:
1. ref/blind_eval/round1/MS_01.md .. MS_08.md
   - Shuffled union of Set B (6 comparators: 4 BMC + 2 Stretch), v2.1-clean, v3.0-opt.
   - Replaces '# <OLD_ID>:' header with '# MS_0k:' so filenames and headers are 100% uniform.
2. ref/blind_eval/round1_pairs/PAIR_01/{A,B}.md .. PAIR_08/{A,B}.md
   - Position-swapped (AB and BA) pairs comparing v3.0-opt against each of the 4 BMC
     Bioinformatics Set B comparators (8 ordered pairs total, shuffled order).
3. ref/blind_eval/round1_sealed_map.json
   - Sealed ground-truth mapping (do NOT read until after all reviewers finish!).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP_DIR = ROOT / "ref" / "comparators"
OUT_DIR = ROOT / "ref" / "blind_eval"


def _rewrite_header(text: str, new_id: str) -> str:
    return re.sub(r"^#\s+[A-Z0-9_]+:\s*", f"# {new_id}: ", text, count=1)


def main() -> None:
    sealed_key = json.loads((COMP_DIR / "sealed_key.json").read_text(encoding="utf-8"))
    set_b = sealed_key["set_B"]

    items = []
    for oid, meta in sorted(set_b.items()):
        p = ROOT / meta["file"]
        items.append({
            "true_id": oid,
            "kind": "comparator",
            "tier": meta["tier"],
            "src": str(p.relative_to(ROOT)),
            "text": p.read_text(encoding="utf-8"),
        })

    for tid, path in (
        ("CAND_V21", ROOT / "ref" / "v2.1-clean" / "v2.1_clean_blind.md"),
        ("CAND_V30", ROOT / "ref" / "v3.0-opt" / "v3.0_opt_blind.md"),
    ):
        items.append({
            "true_id": tid,
            "kind": "candidate",
            "tier": tid,
            "src": str(path.relative_to(ROOT)),
            "text": path.read_text(encoding="utf-8"),
        })

    rng = random.Random(20261226)
    rng.shuffle(items)

    r1_dir = OUT_DIR / "round1"
    r1_dir.mkdir(parents=True, exist_ok=True)
    single_map = {}
    word_counts = []
    for idx, it in enumerate(items, start=1):
        ms_id = f"MS_{idx:02d}"
        txt = _rewrite_header(it["text"], ms_id)
        out_p = r1_dir / f"{ms_id}.md"
        out_p.write_text(txt, encoding="utf-8")
        wc = len(txt.split())
        word_counts.append((ms_id, wc))
        single_map[ms_id] = {
            "true_id": it["true_id"],
            "kind": it["kind"],
            "tier": it["tier"],
            "words": wc,
        }

    # Build position-swapped AB & BA pairs: CAND_V30 vs all 4 target_bmc Set B papers
    v30_text = (ROOT / "ref" / "v3.0-opt" / "v3.0_opt_blind.md").read_text(encoding="utf-8")
    bmc_oids = [oid for oid, meta in sorted(set_b.items()) if meta["tier"] == "target_bmc"]
    assert len(bmc_oids) == 4, f"Expected 4 target_bmc papers in Set B, got {len(bmc_oids)}"

    pair_specs = []
    for oid in bmc_oids:
        comp_txt = (ROOT / set_b[oid]["file"]).read_text(encoding="utf-8")
        pair_specs.append(("CAND_V30", v30_text, oid, comp_txt, "AB"))
        pair_specs.append((oid, comp_txt, "CAND_V30", v30_text, "BA"))
    rng.shuffle(pair_specs)

    pairs_dir = OUT_DIR / "round1_pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    pair_map = {}
    for idx, (id_a, txt_a, id_b, txt_b, orient) in enumerate(pair_specs, start=1):
        pid = f"PAIR_{idx:02d}"
        pdir = pairs_dir / pid
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "Paper_A.md").write_text(_rewrite_header(txt_a, "Paper_A"), encoding="utf-8")
        (pdir / "Paper_B.md").write_text(_rewrite_header(txt_b, "Paper_B"), encoding="utf-8")
        pair_map[pid] = {"A": id_a, "B": id_b, "orientation": orient}

    (OUT_DIR / "round1_sealed_map.json").write_text(
        json.dumps({"single": single_map, "pairs": pair_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Prepared {len(single_map)} isolated manuscripts in ref/blind_eval/round1/ (MS_01..MS_{len(single_map):02d})")
    print("     Word count summary (opaque IDs only):", ", ".join(f"{k}={w}w" for k, w in word_counts))
    print(f"[OK] Prepared {len(pair_map)} position-swapped pairs in ref/blind_eval/round1_pairs/ (PAIR_01..PAIR_{len(pair_map):02d})")


if __name__ == "__main__":
    main()
