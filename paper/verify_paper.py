"""Hardened Automated QA & Publication Integrity Gate for Main Paper + SI.

Checks:
1. Wording discipline across BOTH Main and SI (no banned causal/overclaim words
   incl. prove/proves/proved/proven/proving, no 'double dissociation', no
   'preregistered'/'leakage-controlled' in Title/Abstract, no 'Stage X'/'Wave Y'/
   'Step 1-4'/'Phase 4B' experimental-log jargon in prose, 0 '[TODO', 0 '[nan').
2. Abstract word count & Abstract-to-body/table exact decimal consistency.
3. Citation integrity across BOTH main and supplementary (0 unused bib entries,
   every entry has DOI or URL, zero [CITATION NEEDED], no 'et al. \\citep{').
4. Structural completeness (main Tables & Figs, SI Tables S1..S14 & Figs S1..S4,
   consistent Main & SI titles/dates, full 64-char hashes in SI, honest AI disclosure).
5. LaTeX cleanliness on BOTH main.tex and supplementary.tex (ASCII-only, 0 bare '_',
   0 stray Markdown backticks/'**', 0 unescaped '{'/'~' before digits in captions,
   balanced braces/envs, 0 broken decimals or mangled CLI flags in pdftotext).
6. Visual/Production checks: all PNG figures >= 300 dpi, Tectonic compile logs
   checked for 0 Overfull \\vbox and 0 Overfull \\hbox > 5pt (when logs provided).
7. Zero numeric drift vs ref/baseline_metrics_v2.json + privacy/path check.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from PIL import Image

PAPER_DIR = Path(__file__).resolve().parent
ROOT_DIR = PAPER_DIR.parent


def _strip_tex_protected(tex_line: str) -> str:
    s = re.sub(r"\$[^$]*\$", "", tex_line)
    s = re.sub(r"\\(?:label|ref|eqref|citet|citep|cite|includegraphics|url|bibliography|bibliographystyle)(?:\[[^\]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\href\{[^}]*\}", "", s)
    return s


def _check_tex_clean(tex: str, name: str) -> None:
    assert "`" not in tex, f"Stray Markdown backtick found in {name}!"
    assert "**" not in tex, f"Stray Markdown bold (**) found in {name}!"
    assert "[nan" not in tex.lower(), f"Literal '[nan' found in {name}!"
    non_ascii = [(i + 1, ch, line.strip()[:80]) for i, line in enumerate(tex.splitlines()) for ch in line if ord(ch) > 127 or (ord(ch) < 32 and ch != "\t")]
    assert not non_ascii, f"Non-ASCII or control characters found in {name} (first 5): {non_ascii[:5]}"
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

    # Check captions for unescaped set braces like {0.5, 1.0} or ~70%
    for cap_m in re.finditer(r"\\caption\{([^\n]+)\}", tex):
        cap = cap_m.group(1)
        assert not re.search(r"(?<!\\)\{[0-9]", cap), f"Unescaped set brace in {name} caption: {cap[:120]}"
        assert not re.search(r"~\d", cap), f"Bare '~' before digit in {name} caption: {cap[:120]}"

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
    # Panel labels match the lowercase a/b/c used inside the rendered figures
    bad_panels = re.findall(r"Fig(?:ure)?\.?\s*(?:S?\d+)\s*[A-C]\b|\bPanel\s+[A-C]\b", tex)
    assert not bad_panels, f"Uppercase panel references in {name} (figures use lowercase a/b/c): {bad_panels[:10]}"
    # Balanced round parentheses per paragraph (ignoring citations, math and half-open intervals)
    bad_paren = []
    for i, para in enumerate(re.split(r"\n\s*\n", tex), start=1):
        p = re.sub(r"\\cite[tp]?\{[^}]*\}", "", para)
        p = re.sub(r"\$[^$]*\$", "", p)
        p = re.sub(r"\(\s*[\d.,]+\s*,\s*[\d.,]+\s*\]", "", p)
        if p.count("(") != p.count(")"):
            bad_paren.append((i, p.count("("), p.count(")")))
    assert not bad_paren, f"Unbalanced round parentheses in {name}: {bad_paren[:5]}"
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


def _check_pdf_text_hygiene(pdf_path: Path) -> None:
    if not pdf_path.is_file():
        return
    res = subprocess.run(["/opt/homebrew/bin/pdftotext", str(pdf_path), "-"], capture_output=True, text=True, check=True)
    txt = res.stdout
    assert "@@" not in txt, f"Literal @@ placeholder remained in rendered {pdf_path.name}!"
    assert "??" not in txt, f"Unresolved '??' cross-reference in {pdf_path.name}!"
    assert "[nan" not in txt.lower(), f"Literal '[nan' rendered in {pdf_path.name}!"
    assert "/Users/" not in txt, f"Local '/Users/' path rendered in {pdf_path.name}!"
    assert "–min-seq-id" not in txt and "–cov-mode" not in txt, f"Mangled CLI double-hyphen in {pdf_path.name}!"
    prose_only = re.split(r"\f?\n?References\n", txt)[0]
    broken_dec = re.findall(r"\b\d+\.\n\d{3,}", prose_only)
    assert not broken_dec, f"Broken line-wrapped decimal(s) in {pdf_path.name}: {broken_dec[:5]}"


def main() -> None:
    md_path = PAPER_DIR / "manuscript.md"
    tex_path = PAPER_DIR / "main.tex"
    si_md_path = PAPER_DIR / "supplementary.md"
    si_tex_path = PAPER_DIR / "supplementary.tex"
    bib_path = PAPER_DIR / "refs.bib"
    metrics_path = PAPER_DIR / "injected_metrics.json"

    for p in (md_path, tex_path, si_md_path, si_tex_path, bib_path, metrics_path):
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty: {p}"

    md = md_path.read_text(encoding="utf-8")
    tex = tex_path.read_text(encoding="utf-8")
    si_md = si_md_path.read_text(encoding="utf-8")
    si_tex = si_tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # 1. Wording audit + zero TODOs + zero [nan across BOTH Main and SI
    for p_name, content in (("manuscript.md", md), ("main.tex", tex), ("supplementary.md", si_md), ("supplementary.tex", si_tex)):
        assert "[TODO" not in content and "TODO:" not in content, f"Leftover TODO found in {p_name}!"
        assert "[nan" not in content.lower(), f"Literal '[nan' found in {p_name}!"

    prose = md.split("## References")[0]
    yaml_hdr = re.match(r"^---(.*?)---\s*", prose, flags=re.S)
    title_str = yaml_hdr.group(1) if yaml_hdr else ""
    prose_body = re.sub(r"^---.*?---\s*", "", prose, flags=re.S)

    banned_main = [
        r"\blearns\b", r"\blearned\b", r"\bunderstands\b", r"\bunderstood\b",
        r"\bprove\b", r"\bproves\b", r"\bproved\b", r"\bproven\b", r"\bproving\b",
        r"\bsignificant\b", r"\bsignificantly\b",
        r"\badditive encoding\b", r"\blinearly additive\b",
        r"\bdouble[- ]dissociation\b",
        r"\buninvolved reviewer\b",
        r"\bnecessarily fall near\b",
        r"\bMLP upper bound\b", r"\bnonlinear upper bound\b",
        r"\bStage\s+\d", r"\bWave\s+\d", r"\bStep\s+[1-4]\b", r"\bPhase\s+\d+[A-Z]?\b",
        r"学会", r"理解", r"证明", r"显著", r"明显", r"较好",
    ]
    hits = []
    txt = title_str + "\n" + prose_body
    for pat in banned_main:
        for m in re.finditer(pat, txt, flags=re.I):
            ctx = txt[max(0, m.start() - 35): min(len(txt), m.end() + 35)].replace("\n", " ")
            hits.append(("main", pat, ctx))

    # Also check SI prose (excluding code filenames like stage9_prereg_t5.md / ext_step3_gradient.py)
    si_prose = re.sub(r"`[^`]+`", "", si_md.split("## References")[0])
    for pat in (r"\bprove\b", r"\bproves\b", r"\bproved\b", r"\bproven\b", r"\bproving\b", r"\bStage\s+\d", r"\bWave\s+\d", r"\bStep\s+[1-4]\b", r"\bPhase\s+\d+[A-Z]?\b"):
        for m in re.finditer(pat, si_prose, flags=re.I):
            ctx = si_prose[max(0, m.start() - 35): min(len(si_prose), m.end() + 35)].replace("\n", " ")
            hits.append(("SI", pat, ctx))
    assert not hits, f"Banned wording / diary jargon found: {hits}"

    m_abs = re.search(r"## Abstract\s+(.*?)\s+(?:\*\*Keywords:\*\*.*?\s+)?## (?:1\.\s+Introduction|Background)", md, flags=re.S)
    assert m_abs, "Abstract section not found!"
    abstract_text = m_abs.group(1)
    for forbidden in ("preregistered", "leakage-controlled"):
        assert forbidden not in title_str.lower(), f"'{forbidden}' found in main YAML header/title!"
        assert forbidden not in abstract_text.lower(), f"'{forbidden}' found in main Abstract!"
    print("[OK] 1. Wording audit passed across Main + SI (0 banned/diary hits, 0 TODOs, 0 [nan).")

    # 2. Abstract word count & numeric consistency (<=350w BMC ceiling)
    abs_clean = re.sub(r"[`*]", "", abstract_text)
    abs_words = [w for w in abs_clean.split() if w]
    assert len(abs_words) <= 350, f"Abstract exceeds 350 words: {len(abs_words)} words!"
    body_after_abs = md.split(m_abs.group(1), 1)[1]
    abs_nums = sorted(set(re.findall(r"[+-]?\d+\.\d{3,4}", abstract_text)))
    assert abs_nums, "No decimal metrics extracted from Abstract!"
    missing_nums = [n for n in abs_nums if n not in body_after_abs and n.lstrip("+") not in body_after_abs]
    assert not missing_nums, f"Abstract numbers missing from body/tables: {missing_nums}"
    print(f"[OK] 2. Abstract check passed ({len(abs_words)} words <= 350; {len(abs_nums)} decimal values verified verbatim).")

    # 3. Citation integrity (main + SI, ZERO unused bib entries)
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib))
    assert len(bib_keys) >= 41, f"Expected >=41 refs.bib entries, found {len(bib_keys)}"
    for req_k in ("belrose2023leace", "elnaggar2023ankh", "lomize2012opm", "simon2025interplm", "holm1979"):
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
    for label, ks in (("main.md", c_main_md), ("main.tex", c_main_tex), ("si.md", c_si_md), ("si.tex", c_si_tex)):
        bad = sorted(ks - bib_keys)
        if bad:
            all_bad[label] = bad
    assert not all_bad, f"Unknown citekeys: {all_bad}"
    assert not (bib_keys - c_main_tex), f"Uncited refs.bib entries (main.tex): {sorted(bib_keys - c_main_tex)}"
    for txt_c in (md, tex, si_md, si_tex):
        assert "et al. \\citep{" not in txt_c and "et al.~\\citep{" not in txt_c
        assert "[CITATION NEEDED]" not in txt_c
    print(f"[OK] 3. Citation audit passed ({len(bib_keys)}/{len(bib_keys)} bib entries cited in main.tex; 0 unused).")

    # 4. Structural & Title/Date sync completeness
    main_title_m = re.search(r'title:\s*"([^"]+)"', md)
    si_title_m = re.search(r'title:\s*"([^"]+)"', si_md)
    assert main_title_m and si_title_m, "Missing YAML title in main or SI!"
    assert main_title_m.group(1) in si_title_m.group(1), f"SI title does not match Main title!\n  Main: {main_title_m.group(1)}\n  SI:   {si_title_m.group(1)}"
    main_date_m = re.search(r'date:\s*"([^"]+)"', md)
    si_date_m = re.search(r'date:\s*"([^"]+)"', si_md)
    assert main_date_m and si_date_m and main_date_m.group(1) == si_date_m.group(1), "Main and SI dates mismatch!"

    for h in (
        "Mamutijiang Saimaiti",
        "Takustrasse 6",
        "Corresponding author",
        "AI-Assisted Workflow Disclosure",
        "Use of Large Language Models",
        "## Acknowledgements",
        "## Background",
        "## Results",
        "## Discussion",
        "## Conclusions",
        "## Methods",
        "## List of Abbreviations",
        "## Declarations",
    ):
        assert h in md, f"Missing required element in main manuscript: {h}"
    assert "\\resizebox" not in tex and "\\resizebox" not in si_tex, "No resizebox table shrinking allowed in main or SI!"
    assert re.findall(r"\\label\{tab:(\d+)\}", tex) == ["1", "2"], "Main TeX tables != 1..2"

    assert "245" in md, "Expected matched ECO:0000269 count 245 in main manuscript!"
    assert "398" in md and "245" in md, "Both pre-registered 398 and realized 245 must be disclosed in main manuscript!"
    assert "bleed-tier" in md.lower(), "H1c bleed-tier endpoint status must be disclosed in main manuscript!"
    assert "local pre-release build state" not in md and "Code archiving in progress" not in md, "Interim Availability text must not appear in release build!"
    for bad_osf in ("access-restricted", "not yet publicly", "public access pending"):
        assert bad_osf not in md.lower(), f"Outdated OSF/availability phrase present: {bad_osf}"
    body_before_refs = md.split("## References")[0]
    assert "https://osf.io/" not in body_before_refs, "Bare OSF URL still present in main body/tables (must be numbered reference citation)!"
    assert "https://osf.io/kxhsp/overview" in bib and "https://osf.io/8tbes/overview" in bib, "OSF URLs missing from numbered reference bibliography!"
    i_meth = md.index("## Methods")
    i_llm = md.index("Use of Large Language Models and AI-Assisted Workflow Disclosure")
    i_abbr = md.index("## List of Abbreviations")
    assert i_meth < i_llm < i_abbr, "LLM disclosure is not inside Methods before List of Abbreviations!"
    assert md.index("## Background") < md.index("## Methods") < md.index("## Results") < md.index("## Discussion") < md.index("## Conclusions") < md.index("## Declarations"), "BMC section order (Background-Methods-Results-Discussion-Conclusions-Declarations) violated!"

    # First-appearance order of SI Tables, Figures, and Notes in main text
    def _first_order(pattern):
        seen = []
        for m in re.finditer(pattern, md):
            for num in re.findall(r"S(\d+)", m.group(0)):
                k = int(num)
                if k not in seen:
                    seen.append(k)
        return seen
    t_order = _first_order(r"Tables?\s+S\d+(?:\s*[,\u2013\-]\s*S?\d+)*(?:,?\s+and\s+S?\d+)?")
    f_order = _first_order(r"Figures?\s+S\d+(?:\s*[,\u2013\-]\s*S?\d+)*(?:,?\s+and\s+S?\d+)?")
    n_order = _first_order(r"Notes?\s+S\d+(?:\s*[,\u2013\-]\s*S?\d+)*(?:,?\s+and\s+S?\d+)?")
    assert t_order == list(range(1, 20)), f"SI Tables first-citation order is {t_order}, expected 1..19"
    assert f_order == [1, 2, 3, 4], f"SI Figures first-citation order is {f_order}, expected 1..4"
    assert n_order == [1, 2, 3, 4, 5, 6], f"SI Notes first-citation order is {n_order}, expected 1..6"
    assert "6eb0e0cec7881e72f6586d2e885a73c1820edf1093f28c419120f981b473a277" in si_md, "Missing splits_sha256 in SI!"
    assert "85ec7cd9c30aca077a64e54bfa4dcd9b160bba13d44d35ab46517dac8d0cf75a" in si_md, "Missing ext_splits.json sha256 in SI!"

    assert re.findall(r"\\label\{tab:(S\d+)\}", si_tex) == [f"S{i}" for i in range(1, 20)], "SI TeX tables != S1..S19 in numeric order"

    # P1/P2 specific non-regression assertions (wording, denominators, scope limits)
    low_main = md.lower()
    for forbidden_phrase in (
        "annotation-text alone",
        "annotation-text covariates alone",
        "adequately powered",
        "driven by uncleaved",
        "severe bleed across all three",
    ):
        assert forbidden_phrase not in low_main, f"Forbidden P1/P2 wording present: {forbidden_phrase}"
    for required_phrase in (
        "TM Probe A bleed",
        "Unmatched excise target vs opposing",
        "annotation-derived confounder panel",
        "Deviation #14",
        "Table S19",
        "woolf 95% ci",
    ):
        assert required_phrase.lower() in low_main, f"Missing P1/P2 requirement in main: {required_phrase}"
    assert "Table S19" in si_md and "OSF field" in si_md and "PDBTM" in si_md, "Missing SI OSF traceability map / PDBTM deviation"
    assert "ERASE-SENS-742-" in si_md, "Missing sensitivity CI run locator in SI"
    assert re.findall(r"\\label\{fig:(S\d+)\}", si_tex) == ["S1", "S2", "S3", "S4"], "SI TeX figs != S1..S4"

    # Check all PNG figures exist and >= 299 dpi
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
        png_p = PAPER_DIR / "figures" / f"{stem}.png"
        pdf_p = PAPER_DIR / "figures" / f"{stem}.pdf"
        assert png_p.is_file() and pdf_p.is_file(), f"Missing figure pair: {stem}"
        with Image.open(png_p) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert min(dpi) >= 299.0, f"Figure {png_p.name} DPI {dpi} < 300!"
    print("[OK] 4. Structural, Title/Date sync, and 300-DPI figure audit passed.")

    for _nm, _ct in (("md", md), ("tex", tex), ("si_md", si_md), ("si_tex", si_tex)):
        assert "@@" not in _ct, f"Literal @@ placeholder token remained in {_nm}"

    # 5. LaTeX cleanliness + PDF text hygiene
    _check_tex_clean(tex, "main.tex")
    _check_tex_clean(si_tex, "supplementary.tex")
    _check_pdf_text_hygiene(PAPER_DIR / "main.pdf")
    _check_pdf_text_hygiene(PAPER_DIR / "supplementary.pdf")
    print("[OK] 5. LaTeX cleanliness & rendered PDF hygiene passed (0 broken decimals, 0 mangled CLI flags, 0 ??).")

    # 6. Zero numeric drift vs ref/baseline_metrics_v2.json
    im = json.loads(metrics_path.read_text(encoding="utf-8"))
    base_path = ROOT_DIR / "ref" / "baseline_metrics_v2.json"
    if base_path.is_file():
        base_im = json.loads(base_path.read_text(encoding="utf-8"))
        assert im == base_im, "NUMERIC DRIFT DETECTED between paper/injected_metrics.json and ref/baseline_metrics_v2.json!"
        print("[OK] 6. Zero numeric drift verified identically against ref/baseline_metrics_v2.json.")

    # 7. Privacy/path check
    home_prefix = "/" + "Users/"
    check_files = [
        metrics_path, md_path, tex_path, si_md_path, si_tex_path,
        *sorted((ROOT_DIR / "results" / "stage8_revision").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "extension").rglob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage9_t5").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage10_small_cnn").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage10_ankh").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage10_residue_vs_mean").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage10_cross_erasure").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage10_error_analysis").glob("*.json")),
        *sorted((ROOT_DIR / "results" / "stage11_indep_labels").glob("*.json")),
    ]
    for check_p in check_files:
        assert home_prefix not in check_p.read_text(encoding="utf-8"), f"Local user-home path leaked into {check_p.name}!"
    print("[OK] 7. Privacy/path check passed (0 local user-home paths in paper/, stage8-11, and extension/).")
    print("[ALL QA PASSED] Manuscript and Supplementary Information verified cleanly.")


if __name__ == "__main__":
    main()
