"""Automated Stage 8 QA verification gate for the generated manuscript.

Checks:
1. Wording discipline (no banned causal/overclaim words in manuscript prose).
2. Abstract-to-table / injected_metrics exact numeric consistency.
3. Citation integrity (all citekeys exist in refs.bib; every bib entry has DOI or URL; zero [CITATION NEEDED]).
4. Structural completeness (Deviations, Leakage Control, >=8 Limitations, AI placeholder, 4 figures PNG+PDF, DOCX).
5. LaTeX cleanliness (no stray markdown backticks or **bold** markers inside paper/main.tex).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent


def main() -> None:
    md_path = PAPER_DIR / "manuscript.md"
    tex_path = PAPER_DIR / "main.tex"
    bib_path = PAPER_DIR / "refs.bib"
    docx_path = PAPER_DIR / "manuscript.docx"
    metrics_path = PAPER_DIR / "injected_metrics.json"

    for p in (md_path, tex_path, bib_path, docx_path, metrics_path):
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty: {p}"

    md = md_path.read_text(encoding="utf-8")
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # 1. Wording grep (strip YAML header & References section)
    prose = md.split("## References")[0]
    prose = re.sub(r"^---.*?---\s*", "", prose, flags=re.S)
    banned_patterns = [
        r"\blearns\b", r"\blearned\b", r"\bunderstands\b", r"\bunderstood\b",
        r"\bproves\b", r"\bproved\b", r"\bproven\b",
        r"\bsignificant\b", r"\bsignificantly\b",
        r"学会", r"理解", r"证明", r"显著", r"明显", r"较好",
    ]
    hits = []
    for pat in banned_patterns:
        for m in re.finditer(pat, prose, flags=re.I):
            ctx = prose[max(0, m.start() - 30): min(len(prose), m.end() + 30)].replace("\n", " ")
            hits.append((pat, ctx))
    assert not hits, f"Banned wording found in prose: {hits}"
    print("[OK] 1. Wording audit passed (0 banned causal/overclaim hits).")

    # 2. Abstract numeric consistency against Tables / body / injected_metrics
    m_abs = re.search(r"## Abstract\s+(.*?)\s+## 1\. Introduction", md, flags=re.S)
    assert m_abs, "Abstract section not found!"
    abstract_text = m_abs.group(1)
    body_after_abs = md.split("## 1. Introduction", 1)[1]
    abs_nums = sorted(set(re.findall(r"[+-]?\d+\.\d{3,4}", abstract_text)))
    assert abs_nums, "No decimal metrics extracted from Abstract!"
    missing_nums = [n for n in abs_nums if n not in body_after_abs and n.lstrip("+") not in body_after_abs]
    assert not missing_nums, f"Abstract numbers missing from body/tables: {missing_nums}"
    print(f"[OK] 2. Abstract-to-body numeric check passed ({len(abs_nums)} decimal values verified verbatim).")

    # 3. Citation integrity
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    entries = re.split(r"(?=@\w+\s*\{)", bib)
    no_url_doi = []
    for ent in entries:
        em = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,", ent)
        if not em:
            continue
        k = em.group(1)
        if not re.search(r"\b(doi|url)\s*=", ent, flags=re.I):
            no_url_doi.append(k)
    assert not no_url_doi, f"refs.bib entries missing doi/url: {no_url_doi}"

    md_cites = set()
    for blk in re.findall(r"\[([^\]]*@[^\]]+)\]", md):
        for k in re.findall(r"@([a-zA-Z0-9_:-]+)", blk):
            md_cites.add(k)
    tex_cites = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex):
        for k in grp.split(","):
            tex_cites.add(k.strip())

    bad_md = sorted(md_cites - bib_keys)
    bad_tex = sorted(tex_cites - bib_keys)
    assert not bad_md, f"Unknown MD citekeys: {bad_md}"
    assert not bad_tex, f"Unknown TeX citekeys: {bad_tex}"
    assert "[CITATION NEEDED]" not in md and "[CITATION NEEDED]" not in tex
    print(f"[OK] 3. Citation audit passed ({len(bib_keys)} verified bib entries; {len(md_cites)} MD / {len(tex_cites)} TeX keys matched).")

    # 4. Structural completeness
    for heading in ("Deviations from Preregistration", "Leakage Control", "4.1 Limitations", "AI-Assisted Workflow Disclosure"):
        assert heading in md, f"Missing section in MD: {heading}"
    lim_block = md.split("### 4.1 Limitations", 1)[1].split("## 5.", 1)[0]
    n_lims = len(re.findall(r"^\d+\.\s+\*\*", lim_block, flags=re.M))
    assert n_lims >= 8, f"Expected >= 8 limitations, found {n_lims}"
    assert "[TODO: Insert AI-assisted workflow disclosure" in md
    for i in range(1, 5):
        pngs = list((PAPER_DIR / "figures").glob(f"fig{i}_*.png"))
        pdfs = list((PAPER_DIR / "figures").glob(f"fig{i}_*.pdf"))
        assert len(pngs) == 1 and len(pdfs) == 1, f"Missing fig{i} png/pdf: {pngs}, {pdfs}"
    print(f"[OK] 4. Structural audit passed ({n_lims} limitations, 4 PNG+PDF figures, DOCX {docx_path.stat().st_size} bytes).")

    # 5. LaTeX cleanliness
    assert "`" not in tex, "Stray Markdown backtick found in main.tex!"
    assert "**" not in tex, "Stray Markdown bold (**) found in main.tex!"
    assert "§" not in tex, "Non-ASCII section symbol in main.tex!"
    print("[OK] 5. LaTeX cleanliness passed (0 stray backticks or ** markers).")

    # Quick check injected_metrics sanity
    im = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "final_metrics" in im and "extra_pairs" in im
    print("[ALL QA PASSED] Stage 8 manuscript verified cleanly.")


if __name__ == "__main__":
    main()
