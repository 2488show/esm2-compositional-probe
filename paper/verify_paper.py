"""Automated QA verification gate for the thesis-driven 8-10 page main paper
and companion Supplementary Information.

Checks:
1. Wording discipline (no banned causal/overclaim words, no 'double dissociation',
   no 'preregistered' or 'leakage-controlled' in Title/Abstract, no 'Stage X'/'Wave Y'
   experimental-log jargon in main paper prose, 0 '[TODO' strings across main + SI).
2. Abstract word count <= 200 and Abstract-to-body/table exact decimal consistency.
3. Citation integrity across BOTH main and supplementary documents (>=37 entries,
   incl. belrose2023leace, every entry has DOI or URL, zero [CITATION NEEDED],
   no 'et al. \\citep{' misuse).
4. Structural completeness (main Tables 1..3 & Figs 1..3; SI Tables S1..S8
   & Figs S1..S3; >=8 Limitations; '245' present and '398' absent from main text;
   full 64-char hashes in SI; honest AI disclosure).
5. LaTeX cleanliness on BOTH main.tex and supplementary.tex (ASCII-only, 0 bare '_',
   0 stray Markdown backticks or '**', 0 double-numbered sections, balanced braces/envs).
6. Privacy/path check (0 local user-home paths in paper/ and results/extension/ + stage8_revision/).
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


def _check_tex_clean(tex: str, name: str) -> None:
    assert "`" not in tex, f"Stray Markdown backtick found in {name}!"
    assert "**" not in tex, f"Stray Markdown bold (**) found in {name}!"
    non_ascii = [(i + 1, ch, line.strip()[:80]) for i, line in enumerate(tex.splitlines()) for ch in line if ord(ch) > 127]
    assert not non_ascii, f"Non-ASCII characters found in {name} (first 5): {non_ascii[:5]}"
    double_num = re.findall(r"\\(?:section|subsection)\{\d+(?:\.\d+)?\.?\s+", tex)
    assert not double_num, f"Double-numbered LaTeX section headings found in {name}: {double_num}"

    bare_under = []
    for i, line in enumerate(tex.splitlines(), start=1):
        if line.lstrip().startswith("%"):
            continue
        cleaned = _strip_tex_protected(line)
        if re.search(r"(?<!\\)_", cleaned):
            bare_under.append((i, line.strip()[:100]))
    assert not bare_under, f"Bare unescaped '_' in text mode in {name}: {bare_under[:10]}"

    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"Mismatched \\end{{{env}}} in {name} (stack={stack})"
            stack.pop()
    assert not stack, f"Unclosed LaTeX environments in {name}: {stack}"

    tex_no_esc = re.sub(r"\\[{}]", "", tex)
    assert tex_no_esc.count("{") == tex_no_esc.count("}"), f"Unbalanced braces in {name}"
    for pkg in (r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}", r"\usepackage{textcomp}"):
        assert pkg in tex, f"Missing expected LaTeX element in {name}: {pkg}"


def _extract_cites_md(text: str) -> set[str]:
    prose = text.split("## References")[0]
    prose_body = re.sub(r"^---.*?---\s*", "", prose, flags=re.S)
    cites = set()
    for blk in re.findall(r"\[([^\]]*@[^\]]+)\]", prose_body):
        for k in re.findall(r"@([a-zA-Z][a-zA-Z0-9_:-]*)", blk):
            cites.add(k)
    for k in re.findall(r"(?<![a-zA-Z0-9._-])@([a-zA-Z][a-zA-Z0-9_:-]*)", prose_body):
        cites.add(k)
    return cites


def _extract_cites_tex(text: str) -> set[str]:
    cites = set()
    for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", text):
        for k in grp.split(","):
            cites.add(k.strip())
    return cites


def main() -> None:
    md_path = PAPER_DIR / "manuscript.md"
    tex_path = PAPER_DIR / "main.tex"
    si_md_path = PAPER_DIR / "supplementary.md"
    si_tex_path = PAPER_DIR / "supplementary.tex"
    bib_path = PAPER_DIR / "refs.bib"
    docx_path = PAPER_DIR / "manuscript.docx"
    metrics_path = PAPER_DIR / "injected_metrics.json"

    for p in (md_path, tex_path, si_md_path, si_tex_path, bib_path, docx_path, metrics_path):
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty: {p}"

    md = md_path.read_text(encoding="utf-8")
    tex = tex_path.read_text(encoding="utf-8")
    si_md = si_md_path.read_text(encoding="utf-8")
    si_tex = si_tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # 1. Wording audit + zero TODOs
    for p_name, content in (("manuscript.md", md), ("main.tex", tex), ("supplementary.md", si_md), ("supplementary.tex", si_tex)):
        assert "[TODO" not in content and "TODO:" not in content, f"Leftover TODO found in {p_name}!"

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
        r"\bStage\s+\d", r"\bWave\s+\d",
        r"学会", r"理解", r"证明", r"显著", r"明显", r"较好",
    ]
    hits = []
    txt = title_str + "\n" + prose_body
    for pat in banned_patterns:
        for m in re.finditer(pat, txt, flags=re.I):
            ctx = txt[max(0, m.start() - 35): min(len(txt), m.end() + 35)].replace("\n", " ")
            hits.append((pat, ctx))
    assert not hits, f"Banned wording / diary jargon found in main paper: {hits}"

    m_abs = re.search(r"## Abstract\s+(.*?)\s+## 1\. Introduction", md, flags=re.S)
    assert m_abs, "Abstract section not found!"
    abstract_text = m_abs.group(1)
    for forbidden in ("preregistered", "leakage-controlled"):
        assert forbidden not in title_str.lower(), f"'{forbidden}' found in main YAML header/title!"
        assert forbidden not in abstract_text.lower(), f"'{forbidden}' found in main Abstract!"
    print("[OK] 1. Wording audit passed (0 banned/diary hits, 0 TODOs, no 'preregistered'/'leakage-controlled' in Title/Abstract).")

    # 2. Abstract word count <= 200 & numeric consistency
    abs_clean = re.sub(r"[`*]", "", abstract_text)
    abs_words = [w for w in abs_clean.split() if w]
    assert len(abs_words) <= 200, f"Abstract exceeds 200 words: {len(abs_words)} words!"
    body_after_abs = md.split("## 1. Introduction", 1)[1]
    abs_nums = sorted(set(re.findall(r"[+-]?\d+\.\d{3,4}", abstract_text)))
    assert abs_nums, "No decimal metrics extracted from Abstract!"
    missing_nums = [n for n in abs_nums if n not in body_after_abs and n.lstrip("+") not in body_after_abs]
    assert not missing_nums, f"Abstract numbers missing from body/tables: {missing_nums}"
    print(f"[OK] 2. Abstract check passed ({len(abs_words)} words <= 200; {len(abs_nums)} decimal values verified verbatim).")

    # 3. Citation integrity (main + SI, ZERO unused bib entries)
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    assert len(bib_keys) == 36, f"Expected exactly 36 cleaned refs.bib entries, found {len(bib_keys)}"
    for req_k in ("belrose2023leace", "elnaggar2023ankh", "lomize2012opm"):
        assert req_k in bib_keys, f"Missing {req_k} in refs.bib!"
    no_url_doi = []
    for ent in re.split(r"(?=@\w+\s*\{)", bib):
        em = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,", ent)
        if em and not re.search(r"\b(doi|url)\s*=", ent, flags=re.I):
            no_url_doi.append(em.group(1))
    assert not no_url_doi, f"refs.bib entries missing doi/url: {no_url_doi}"

    c_main_md = _extract_cites_md(md)
    c_main_tex = _extract_cites_tex(tex)
    c_si_md = _extract_cites_md(si_md)
    c_si_tex = _extract_cites_tex(si_tex)
    all_bad = {}
    for label, ks in (
        ("main.md", c_main_md),
        ("main.tex", c_main_tex),
        ("si.md", c_si_md),
        ("si.tex", c_si_tex),
    ):
        bad = sorted(ks - bib_keys)
        if bad:
            all_bad[label] = bad
    assert not all_bad, f"Unknown citekeys: {all_bad}"
    cited_all = c_main_tex | c_si_tex
    assert not (bib_keys - cited_all), f"Uncited refs.bib entries (all): {sorted(bib_keys - cited_all)}"
    assert not (bib_keys - c_main_tex), f"Uncited refs.bib entries (main.tex): {sorted(bib_keys - c_main_tex)}"
    for txt_c in (md, tex, si_md, si_tex):
        assert "et al. \\citep{" not in txt_c and "et al.~\\citep{" not in txt_c
        assert "[CITATION NEEDED]" not in txt_c
    print(f"[OK] 3. Citation audit passed ({len(bib_keys)}/{len(bib_keys)} bib entries cited in main.tex; 0 unused; main + SI matched).")

    # 4. Structural completeness
    for h in (
        "High Linear-Probe Accuracy Overstates Compositional Representations in Protein Language Models",
        "Mamutijiang Saimaiti",
        "https://osf.io/kxhsp/overview",
        "https://osf.io/8tbes/overview",
        "4.1 Four Actionable Standards",
        "4.2 Limitations",
        "AI-Assisted Workflow Disclosure",
    ):
        assert h in md, f"Missing required element in main manuscript: {h}"

    # Check >= 10 Limitations items
    m_lim = re.search(r"### 4\.2 Limitations\s+(.*?)\s+### 4\.3 Declarations", md, flags=re.S)
    assert m_lim, "Limitations section not found!"
    lim_items = re.findall(r"^\d+\.\s+", m_lim.group(1), flags=re.M)
    assert len(lim_items) >= 10, f"Expected >=10 Limitations items, found {len(lim_items)}"

    # Check 245 vs 398
    assert "245" in md, "Expected matched ECO:0000269 count 245 in main manuscript!"
    assert "398" not in md, "Pre-representative count '398' must NOT appear in main manuscript!"
    assert "6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277" in si_md, "Missing splits_sha256 in SI!"
    assert "85ec7cd9c30aca077a64e54bfa4dcd9b160bba13d44d35ab46517dac8d0cf75a" in si_md, "Missing ext_splits.json sha256 in SI!"

    assert [int(x) for x in re.findall(r"^\*\*Table (\d+)\.\*\*", md, flags=re.M)] == [1, 2, 3, 4], "Main MD tables != 1..4"
    assert [int(x) for x in re.findall(r"\\label\{tab:(\d+)\}", tex)] == [1, 2, 3, 4], "Main TeX tables != 1..4"
    assert [int(x) for x in re.findall(r"\\label\{fig:(\d+)\}", tex)] == [1, 2, 3, 4], "Main TeX figs != 1..4"

    assert re.findall(r"^\*\*Table (S\d+)\.\*\*", si_md, flags=re.M) == [f"S{i}" for i in range(1, 15)], "SI MD tables != S1..S14"
    assert re.findall(r"\\label\{tab:(S\d+)\}", si_tex) == [f"S{i}" for i in range(1, 15)], "SI TeX tables != S1..S14"
    assert re.findall(r"\\label\{fig:(S\d+)\}", si_tex) == ["S1", "S2", "S3", "S4"], "SI TeX figs != S1..S4"

    for stem in (
        "fig1_main_baselines_surgery",
        "fig2_locality_gradient",
        "fig3_leace_erasure",
        "fig4_osf_v2_indep_benchmark",
        "fig2_leakage_controls",
        "fig3_robustness_scaling_layers_poolings",
        "fig4_extra_feature_pairs",
        "fig_error_cases",
    ):
        assert (PAPER_DIR / "figures" / f"{stem}.png").is_file()
        assert (PAPER_DIR / "figures" / f"{stem}.pdf").is_file()
    print(f"[OK] 4. Structural audit passed (main Tables 1-4 & Figs 1-4; {len(lim_items)} Limitations; SI Tables S1-S14 & Figs S1-S4; DOCX {docx_path.stat().st_size} bytes).")

    # 5. LaTeX cleanliness (main + SI)
    _check_tex_clean(tex, "main.tex")
    _check_tex_clean(si_tex, "supplementary.tex")
    print("[OK] 5. LaTeX cleanliness passed on main.tex and supplementary.tex (ASCII-only, 0 bare '_', balanced braces/envs).")

    # 6. Privacy/path check
    im = json.loads(metrics_path.read_text(encoding="utf-8"))
    for k in (
        "final_metrics", "b8_hydro", "ext_step1", "ext_gradient", "ext_erasure",
        "stage9_t5", "stage10_small_cnn", "stage10_ankh",
        "stage10_residue_vs_mean", "stage10_cross_erasure",
        "stage10_error_analysis", "stage11_indep",
    ):
        assert k in im, f"Missing key in injected_metrics.json: {k}"
    home_prefix = "/" + "Users/"
    check_files = [
        metrics_path, md_path, tex_path, si_md_path, si_tex_path,
        *sorted((PAPER_DIR.parent / "results" / "stage8_revision").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "extension").rglob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage9_t5").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage10_small_cnn").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage10_ankh").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage10_residue_vs_mean").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage10_cross_erasure").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage10_error_analysis").glob("*.json")),
        *sorted((PAPER_DIR.parent / "results" / "stage11_indep_labels").glob("*.json")),
    ]
    for check_p in check_files:
        assert home_prefix not in check_p.read_text(encoding="utf-8"), f"Local user-home path leaked into {check_p.name}!"
    print("[OK] 6. Privacy/path check passed (0 local user-home paths in paper/, stage8-11, and extension/).")
    print("[ALL QA PASSED] Thesis-driven main paper and Supplementary Information verified cleanly.")


if __name__ == "__main__":
    main()
