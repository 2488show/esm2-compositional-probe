"""Automated QA verification gate for the Wave 5 revised manuscript.

Checks:
1. Wording discipline (no banned causal/overclaim words, no 'double dissociation', no 'preregistered' in Title/Abstract).
2. Abstract-to-body/table exact decimal numeric consistency.
3. Citation integrity (all citekeys exist in refs.bib; >=36 entries, every entry has DOI or URL; zero [CITATION NEEDED]; no 'et al. \\citep{' misuse).
4. Structural completeness (Deviations, Leakage Control, Cross-Feature Specificity, >=12 Limitations, honest AI disclosure, full 64-char splits_sha256, 4 PNG+PDF figures, DOCX, sequential Tables 1..9).
5. LaTeX cleanliness (ASCII-only main.tex, no bare '_' in text mode, no stray Markdown backticks or '**', no double-numbered sections, balanced braces and begin/end environments).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent


def _strip_tex_protected(tex_line: str) -> str:
    s = re.sub(r"\$[^$]*\$", "", tex_line)
    s = re.sub(r"\\(?:label|ref|eqref|citet|citep|cite|includegraphics|url|bibliography|bibliographystyle)(?:\[[^\]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\href\{[^}]*\}", "", s)
    return s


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
    yaml_hdr = re.match(r"^---(.*?)---\s*", prose, flags=re.S)
    title_str = yaml_hdr.group(1) if yaml_hdr else ""
    prose_body = re.sub(r"^---.*?---\s*", "", prose, flags=re.S)
    banned_patterns = [
        r"\blearns\b", r"\blearned\b", r"\bunderstands\b", r"\bunderstood\b",
        r"\bproves\b", r"\bproved\b", r"\bproven\b",
        r"\bsignificant\b", r"\bsignificantly\b",
        r"\badditive encoding\b", r"\blinearly additive\b",
        r"\bdouble[- ]dissociation\b",
        r"\buninvolved reviewer\b",
        r"\bnecessarily fall near\b",
        r"\bMLP upper bound\b", r"\bnonlinear upper bound\b",
        r"学会", r"理解", r"证明", r"显著", r"明显", r"较好",
    ]
    hits = []
    for pat in banned_patterns:
        for m in re.finditer(pat, title_str + "\n" + prose_body, flags=re.I):
            txt = title_str + "\n" + prose_body
            ctx = txt[max(0, m.start() - 35): min(len(txt), m.end() + 35)].replace("\n", " ")
            hits.append((pat, ctx))
    assert not hits, f"Banned wording found: {hits}"

    # Check 'preregistered' does not appear in Title or Abstract
    m_abs = re.search(r"## Abstract\s+(.*?)\s+## 1\. Introduction", md, flags=re.S)
    assert m_abs, "Abstract section not found!"
    abstract_text = m_abs.group(1)
    assert "preregistered" not in title_str.lower(), f"'preregistered' found in YAML header/title: {title_str}"
    assert "preregistered" not in abstract_text.lower(), "'preregistered' found in Abstract!"
    print("[OK] 1. Wording audit passed (0 banned hits; no 'double dissociation'; no 'preregistered' in Title/Abstract).")

    # 2. Abstract numeric consistency against body/tables
    body_after_abs = md.split("## 1. Introduction", 1)[1]
    abs_nums = sorted(set(re.findall(r"[+-]?\d+\.\d{3,4}", abstract_text)))
    assert abs_nums, "No decimal metrics extracted from Abstract!"
    missing_nums = [n for n in abs_nums if n not in body_after_abs and n.lstrip("+") not in body_after_abs]
    assert not missing_nums, f"Abstract numbers missing from body/tables: {missing_nums}"
    print(f"[OK] 2. Abstract-to-body numeric check passed ({len(abs_nums)} decimal values verified verbatim).")

    # 3. Citation integrity
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    assert len(bib_keys) >= 36, f"Expected >=36 refs.bib entries, found {len(bib_keys)}"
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
        for k in re.findall(r"@([a-zA-Z][a-zA-Z0-9_:-]*)", blk):
            md_cites.add(k)
    for k in re.findall(r"(?<![a-zA-Z0-9._-])@([a-zA-Z][a-zA-Z0-9_:-]*)", prose_body):
        md_cites.add(k)
    tex_cites = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", tex):
        for k in grp.split(","):
            tex_cites.add(k.strip())

    bad_md = sorted(md_cites - bib_keys)
    bad_tex = sorted(tex_cites - bib_keys)
    assert not bad_md, f"Unknown MD citekeys: {bad_md}"
    assert not bad_tex, f"Unknown TeX citekeys: {bad_tex}"
    assert "et al. \\citep{" not in tex and "et al.~\\citep{" not in tex
    assert "[CITATION NEEDED]" not in md and "[CITATION NEEDED]" not in tex
    print(f"[OK] 3. Citation audit passed ({len(bib_keys)} bib entries; {len(md_cites)} MD / {len(tex_cites)} TeX keys matched).")

    # 4. Structural completeness & sequential Tables 1..9
    for heading in (
        "Deviations from Timestamped Internal Protocol",
        "Cross-Feature Specificity",
        "Leakage Control",
        "4.1 Limitations",
        "AI-Assisted Workflow Disclosure",
        "6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277",
    ):
        assert heading in md, f"Missing required element in MD: {heading}"

    lim_block = md.split("### 4.1 Limitations", 1)[1].split("## 5.", 1)[0]
    n_lims = len(re.findall(r"^\d+\.\s+\*\*", lim_block, flags=re.M))
    assert n_lims >= 12, f"Expected >= 12 limitations, found {n_lims}"
    assert "[TODO: Insert AI-assisted workflow disclosure" not in md, "AI disclosure should now be filled honestly!"

    md_tab_nums = [int(x) for x in re.findall(r"^\*\*Table (\d+)\.\*\*", md, flags=re.M)]
    assert md_tab_nums == list(range(1, 10)), f"Expected MD Tables 1..9 sequentially, got {md_tab_nums}"
    tex_tab_labels = [int(x) for x in re.findall(r"\\label\{tab:(\d+)\}", tex)]
    assert tex_tab_labels == list(range(1, 10)), f"Expected TeX tab labels 1..9 sequentially, got {tex_tab_labels}"

    for i in range(1, 5):
        pngs = list((PAPER_DIR / "figures").glob(f"fig{i}_*.png"))
        pdfs = list((PAPER_DIR / "figures").glob(f"fig{i}_*.pdf"))
        assert len(pngs) == 1 and len(pdfs) == 1, f"Missing fig{i} png/pdf: {pngs}, {pdfs}"
        assert f"figures/{pngs[0].name}" in md
        assert f"figures/{pdfs[0].name}" in tex
    print(f"[OK] 4. Structural audit passed ({n_lims} limitations, sequential Tables 1-9, 4 PNG+PDF figures, DOCX {docx_path.stat().st_size} bytes).")

    # 5. LaTeX cleanliness
    assert "`" not in tex, "Stray Markdown backtick found in main.tex!"
    assert "**" not in tex, "Stray Markdown bold (**) found in main.tex!"
    non_ascii = [(i + 1, ch, line.strip()[:80]) for i, line in enumerate(tex.splitlines()) for ch in line if ord(ch) > 127]
    assert not non_ascii, f"Non-ASCII characters found in main.tex (first 5): {non_ascii[:5]}"
    double_num = re.findall(r"\\(?:section|subsection)\{\d+(?:\.\d+)?\.?\s+", tex)
    assert not double_num, f"Double-numbered LaTeX section headings found: {double_num}"

    bare_under = []
    for i, line in enumerate(tex.splitlines(), start=1):
        if line.lstrip().startswith("%"):
            continue
        cleaned = _strip_tex_protected(line)
        if re.search(r"(?<!\\)_", cleaned):
            bare_under.append((i, line.strip()[:100]))
    assert not bare_under, f"Bare unescaped '_' in text mode in main.tex: {bare_under[:10]}"

    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"Mismatched \\end{{{env}}} (stack={stack})"
            stack.pop()
    assert not stack, f"Unclosed LaTeX environments: {stack}"

    tex_no_esc = re.sub(r"\\[{}]", "", tex)
    assert tex_no_esc.count("{") == tex_no_esc.count("}")
    for pkg in (r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", r"\usepackage{textcomp}", r"\begin{abstract}"):
        assert pkg in tex, f"Missing expected LaTeX element: {pkg}"
    print("[OK] 5. LaTeX cleanliness passed (ASCII-only, 0 bare '_', 0 double-numbered sections, balanced braces/envs).")

    im = json.loads(metrics_path.read_text(encoding="utf-8"))
    for k in ("final_metrics", "extra_pairs", "b8_hydro", "s7b_b8_eco", "ab_rematched", "nn_s75", "wave2_surgery", "wave5_specificity", "wave5_ab_ablation", "wave5_polish"):
        assert k in im, f"Missing key in injected_metrics.json: {k}"
    # Assert zero local absolute paths leaked into paper outputs or stage8_revision JSONs
    for check_p in [metrics_path, md_path, tex_path, *sorted((PAPER_DIR.parent / "results" / "stage8_revision").glob("*.json"))]:
        txt = check_p.read_text(encoding="utf-8")
        assert "/Users/" not in txt, f"Local /Users/ path leaked into {check_p.name}!"
    assert "[Verify final disclosure wording" not in md, "Leftover bracketed [Verify...] marker in AI disclosure!"
    print("[OK] 6. Privacy/path check passed (0 '/Users/' paths in paper/ and results/stage8_revision/).")
    print("[ALL QA PASSED] Wave 5.5 revised manuscript verified cleanly.")


if __name__ == "__main__":
    main()
