"""Phase 2: Stratified, Disjoint Competitor Sampling & Quarantine Pipeline.

Queries Europe PMC Open Access REST API for 2023-2026 peer-reviewed Research /
Methodology articles on protein language model (PLM) representation evaluation,
probing, embeddings, benchmarking, generalization, or leakage:
  - Target journal: BMC Bioinformatics (Research Articles only; excludes Software,
    Database, Webserver, Review, Editorial, Comment)
  - Stretch-tier anchors: Bioinformatics (OUP), NAR Genomics and Bioinformatics,
    PLOS Computational Biology

Deterministically splits (seed=42) BEFORE any full-text inspection by the
optimizing agent:
  - Set A (Calibration): 5 BMC Bioinformatics articles -> ref/comparators/set_A/
  - Set B (Quarantined Blind Eval): 4 BMC + 2 Stretch -> ref/comparators/blind_set_B/
  - Set C (Quarantined Reserve): 2 BMC -> ref/comparators/blind_set_C/

Set B and Set C prose are NEVER printed to stdout; only Set A metadata/paths
and aggregate counts/validation diagnostics are printed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP_DIR = ROOT / "ref" / "comparators"
XML_DIR = COMP_DIR / "xml"
SETA_DIR = COMP_DIR / "set_A"
SETB_DIR = COMP_DIR / "blind_set_B"
SETC_DIR = COMP_DIR / "blind_set_C"

USER_AGENT = "esm2-compositional-probe-audit/1.0 (academic research)"

EXCLUDE_TITLE_RE = re.compile(
    r"\b(webserver|web server|database|software|package|toolkit|portal|platform|pipeline|"
    r"review|survey|editorial|commentary|correction|erratum|retraction|protocol|atlas|"
    r"suite|app|application note|browser|viewer|repository|resource|docking|drug-target|"
    r"drug target|small molecule|ligand|antibody|peptide design|de novo design|generative)\b",
    flags=re.I,
)

# Prefer empirical probing / embedding / representation / benchmark / leakage / membrane / localization
INCLUDE_PREF_RE = re.compile(
    r"(protein language model|ESM-?2|ESM-?1b|ProtT5|ProtTrans|Ankh|probing|embedding|"
    r"representation|benchmark|generalization|leakage|transmembrane|signal peptide|"
    r"subcellular localization|homology|transfer learning|interpretability|explainab)",
    flags=re.I,
)


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _search_epmc(query: str, page_size: int = 100) -> list[dict]:
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query="
        + urllib.parse.quote(query)
        + f"&format=json&pageSize={page_size}&resultType=core&sort_cited=n"
    )
    data = json.loads(_http_get(url).decode("utf-8"))
    return data.get("resultList", {}).get("result", [])


def _is_valid_research_article(rec: dict, target_journals: set[str]) -> bool:
    jtitle = (rec.get("journalInfo", {}).get("journal", {}).get("title") or "").strip()
    if jtitle.lower() not in target_journals:
        return False
    pmcid = rec.get("pmcid")
    if not pmcid or not rec.get("isOpenAccess") == "Y":
        return False
    ptypes = [p.lower() for p in (rec.get("pubTypeList", {}).get("pubType") or [])]
    if any(b in p for p in ptypes for b in ("review", "editorial", "erratum", "retraction", "comment", "letter", "news")):
        return False
    title = (rec.get("title") or "").strip()
    if not title or EXCLUDE_TITLE_RE.search(title):
        return False
    # Exclude obvious tool-name colon announcements ("FooBar: a tool/method/predictor for...")
    if re.match(r"^[A-Za-z0-9_-]{2,18}:\s+(a|an)\s+(novel\s+|new\s+|fast\s+|deep\s+|machine\s+|hybrid\s+|unified\s+)?(tool|software|method|model|framework|predictor|classifier|server|web|deep|graph)", title, re.I):
        return False
    abstract = rec.get("abstractText") or ""
    if len(abstract) < 400:
        return False
    blob = title + " " + abstract
    if not INCLUDE_PREF_RE.search(blob):
        return False
    return True


def _relevance_score(rec: dict) -> float:
    title = (rec.get("title") or "").lower()
    abstract = (rec.get("abstractText") or "").lower()
    score = 0.0
    for kw, w in [
        ("protein language model", 4.0),
        ("esm-2", 3.5), ("esm2", 3.5), ("prott5", 3.5), ("ankh", 3.5), ("prottrans", 2.5),
        ("probing", 4.5), ("linear probe", 5.0), ("representation", 3.0), ("embedding", 2.5),
        ("benchmark", 3.0), ("leakage", 5.0), ("generalization", 3.5), ("homology", 3.0),
        ("interpretability", 4.0), ("baseline", 3.0), ("ablation", 2.5),
        ("transmembrane", 3.0), ("signal peptide", 3.0), ("localization", 2.0),
        ("secondary structure", 1.5), ("function prediction", 1.5),
        ("bias", 2.5), ("shortcut", 4.0), ("evaluation", 2.5), ("systematic", 2.0),
        ("comparative", 2.5), ("comparison", 2.0), ("assessing", 2.5), ("evaluating", 2.5),
    ]:
        if kw in title:
            score += w * 1.8
        elif kw in abstract:
            score += w
    return score


def _elem_text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _parse_jats_xml(xml_bytes: bytes) -> dict | None:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None
    if root.tag.split("}")[-1] == "pmc-articleset":
        art = root.find("./article")
        if art is None:
            return None
        root = art
    atype = (root.attrib.get("article-type") or "").lower()
    if atype in ("review-article", "editorial", "correction", "retraction", "letter", "book-review", "brief-report"):
        return None
    # Check primary heading subject categories only (avoid PLOS taxonomy substring false-positives)
    bad_exact = {"software", "database", "review", "correspondence", "comment", "correction", "methodology software", "database article", "software article"}
    for sg in root.findall(".//article-categories/subj-group"):
        sg_type = (sg.attrib.get("subj-group-type") or "").lower()
        for s in sg.findall("./subject"):
            st = _elem_text(s).lower()
            if st in bad_exact or (sg_type == "heading" and any(b in st for b in ("software", "database", "review"))):
                return None

    title = _elem_text(root.find(".//title-group/article-title"))
    if not title:
        return None

    # Abstract
    abs_el = root.find(".//article-meta/abstract")
    abs_parts = []
    if abs_el is not None:
        secs = abs_el.findall("./sec")
        if secs:
            for s in secs:
                st = _elem_text(s.find("./title"))
                ps = " ".join(_elem_text(p) for p in s.findall(".//p"))
                abs_parts.append(f"**{st}:** {ps}" if st else ps)
        else:
            abs_parts.append(" ".join(_elem_text(p) for p in abs_el.findall(".//p")))
        if not any(abs_parts):
            abs_parts = [_elem_text(abs_el)]
    abstract = "\n\n".join(p for p in abs_parts if p).strip()
    if len(abstract) < 300:
        return None

    # Body sections
    body = root.find(".//body")
    if body is None:
        return None
    sections: list[tuple[str, str]] = []
    skip_sec_re = re.compile(
        r"\b(declaration|acknowledg|funding|competing interest|ethics|availability|"
        r"author.*contribution|consent|abbreviation|supplementary|additional file|"
        r"footnote|reference|associated data|supporting information)\b",
        flags=re.I,
    )
    for sec in body.findall("./sec"):
        stitle = _elem_text(sec.find("./title")) or "Section"
        if skip_sec_re.search(stitle):
            continue
        paras = []
        def _collect_sec(node: ET.Element, depth: int = 0) -> None:
            for child in node:
                tag = child.tag.split("}")[-1]
                if tag == "p":
                    t = _elem_text(child)
                    if t:
                        paras.append(t)
                elif tag == "sec":
                    sub_t = _elem_text(child.find("./title"))
                    if sub_t and not skip_sec_re.search(sub_t):
                        paras.append(f"{'#' * min(4, 3 + depth)} {sub_t}")
                        _collect_sec(child, depth + 1)
                elif tag == "list":
                    for li in child.findall(".//list-item"):
                        t = _elem_text(li)
                        if t:
                            paras.append(f"- {t}")
        _collect_sec(sec)
        content = "\n\n".join(paras).strip()
        if content:
            sections.append((stitle, content))

    total_body_words = sum(len(c.split()) for _, c in sections)
    if total_body_words < 2000 or len(sections) < 3:
        return None

    # Tables (convert JATS table-wrap to markdown)
    tables_md = []
    for tw in root.findall(".//table-wrap"):
        lbl = _elem_text(tw.find("./label"))
        cap = _elem_text(tw.find("./caption"))
        tbl = tw.find(".//table")
        if tbl is None:
            continue
        rows_out = []
        for tr in tbl.findall(".//tr"):
            cells = [_elem_text(c).replace("|", "/") for c in tr if c.tag.split("}")[-1] in ("th", "td")]
            if cells:
                rows_out.append(cells)
        if not rows_out:
            continue
        ncol = max(len(r) for r in rows_out)
        norm_rows = [r + [""] * (ncol - len(r)) for r in rows_out[:35]]
        lines = [f"**{lbl}.** {cap}" if lbl else f"**Table.** {cap}", ""]
        lines.append("| " + " | ".join(norm_rows[0]) + " |")
        lines.append("| " + " | ".join(["---"] * ncol) + " |")
        for rr in norm_rows[1:]:
            lines.append("| " + " | ".join(rr) + " |")
        tables_md.append("\n".join(lines))

    figs_md = []
    for fg in root.findall(".//fig"):
        lbl = _elem_text(fg.find("./label"))
        cap = _elem_text(fg.find("./caption"))
        if cap:
            figs_md.append(f"**{lbl}.** {cap}" if lbl else cap)

    refs = []
    for ref in root.findall(".//ref-list/ref"):
        rt = _elem_text(ref)
        if rt:
            refs.append(rt)

    subjects = [_elem_text(s) for s in root.findall(".//article-categories//subject")]
    return {
        "article_type": atype,
        "subjects": subjects,
        "title": title,
        "abstract": abstract,
        "sections": sections,
        "tables": tables_md,
        "figures": figs_md,
        "references": refs,
        "body_words": total_body_words,
        "n_tables": len(tables_md),
        "n_figs": len(figs_md),
        "n_refs": len(refs),
    }


def _canonical_bucket(stitle: str) -> str:
    s = stitle.lower()
    if any(k in s for k in ("background", "introduction")):
        return "Background"
    if any(k in s for k in ("result", "experiment", "evaluation", "finding", "analysis", "performance", "benchmark")):
        return "Results"
    if "discussion" in s:
        return "Discussion"
    if any(k in s for k in ("conclusion", "summary")):
        return "Conclusions"
    if any(k in s for k in ("method", "material", "dataset", "data", "implementation", "experimental setup")):
        return "Methods"
    return "Results"


def _scrub_blind_text(text: str) -> str:
    # Normalize URLs, DOIs, emails, git/OSF/Zenodo identifiers
    s = re.sub(r"https?://[^\s\)\]\>,;]+", "[URL]", text)
    s = re.sub(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", "[DOI]", s)
    s = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL]", s)
    s = re.sub(r"\bORCID[:\s]*\d{4}-\d{4}-\d{4}-\d{3}[0-9X]\b", "[ORCID]", s, flags=re.I)
    # Normalize release tags & 4-digit years (1900-2099) WITHOUT touching decimal digits like 0.1946
    s = re.sub(r"\b20[12]\d_[01]\d\b", "[REL]", s)
    s = re.sub(r"\b20[12]\d-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z?)?\b", "[DATE]", s)
    s = re.sub(r"(?<![.\d])(?:19|20)\d{2}\b", "[YEAR]", s)
    # Normalize BMC vs generic supplementary labels
    s = re.sub(r"\bAdditional\s+[Ff]ile\s+\d+\b", "Supplementary Information", s)
    s = re.sub(r"\bSupplementary\s+(?:Material|Information|Data|File)\s*\d*\b", "Supplementary Information", s, flags=re.I)
    # Normalize journal names if self-mentioned
    s = re.sub(r"\b(BMC Bioinformatics|Springer Nature|PLOS Computational Biology|NAR Genomics and Bioinformatics|Oxford Bioinformatics)\b", "[JOURNAL]", s, flags=re.I)
    # Normalize OSF/Git commit hashes
    s = re.sub(r"\b[0-9a-f]{7,64}\b", lambda m: "[HASH]" if (re.search(r"[a-f]", m.group(0)) and re.search(r"\d", m.group(0))) else m.group(0), s)
    return s


def render_canonical_md(parsed: dict, blind: bool = False, ms_id: str | None = None) -> str:
    # Canonical section order: Background -> Results -> Discussion -> Conclusions -> Methods
    order = ["Background", "Results", "Discussion", "Conclusions", "Methods"]
    buckets: dict[str, list[str]] = {k: [] for k in order}
    for stitle, content in parsed["sections"]:
        b = _canonical_bucket(stitle)
        if stitle.lower() != b.lower():
            buckets[b].append(f"### {stitle}\n\n{content}")
        else:
            buckets[b].append(content)

    parts = []
    header = f"# {ms_id}: {parsed['title']}" if (blind and ms_id) else f"# {parsed['title']}"
    parts.append(header)
    parts.append(f"\n## Abstract\n\n{parsed['abstract']}")
    for b in order:
        if buckets[b]:
            parts.append(f"\n## {b}\n\n" + "\n\n".join(buckets[b]))
    if parsed["tables"]:
        parts.append("\n## Tables\n\n" + "\n\n".join(parsed["tables"]))
    if parsed["figures"]:
        parts.append("\n## Figure Legends\n\n" + "\n\n".join(f"- {f}" for f in parsed["figures"]))
    # Include reference count summary (and first 35 refs scrubbed) without leaking journal style
    if parsed["references"]:
        ref_lines = [f"[{i+1}] {r}" for i, r in enumerate(parsed["references"][:45])]
        parts.append(f"\n## References (Total: {parsed['n_refs']})\n\n" + "\n".join(ref_lines))

    out = "\n".join(parts).strip() + "\n"
    if blind:
        out = _scrub_blind_text(out)
    return out


def _first_author_key(rec: dict) -> str:
    auths = rec.get("authorList", {}).get("author") or []
    if not auths:
        return rec.get("pmcid", "")
    last = auths[-1].get("lastName") or auths[0].get("lastName") or ""
    return last.lower().strip()


def check_osf_live() -> dict:
    res = {}
    for slug in ("kxhsp", "8tbes"):
        url = f"https://osf.io/{slug}/overview"
        api_url = f"https://api.osf.io/v2/registrations/{slug}/"
        for label, u in ((f"{slug}_web", url), (f"{slug}_api", api_url)):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=15) as r:
                    res[label] = r.status
            except urllib.error.HTTPError as e:
                res[label] = e.code
            except Exception as e:
                res[label] = str(e)
    return res


def main() -> None:
    for d in (COMP_DIR, XML_DIR, SETA_DIR, SETB_DIR, SETC_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("[0] Checking live OSF registration visibility...")
    osf_status = check_osf_live()
    print("    OSF HTTP status:", json.dumps(osf_status))

    # 1. Query BMC Bioinformatics
    bmc_queries = [
        'JOURNAL:"BMC Bioinformatics" AND PUB_YEAR:[2023 TO 2026] AND OPEN_ACCESS:y AND ("protein language model" OR "ESM-2" OR "ProtT5" OR "Ankh") AND ("probing" OR "embedding" OR "representation" OR "benchmark" OR "generalization" OR "leakage" OR "transmembrane" OR "signal peptide" OR "localization")',
        'JOURNAL:"BMC Bioinformatics" AND PUB_YEAR:[2023 TO 2026] AND OPEN_ACCESS:y AND ("protein language models" OR "ESM-2" OR "ProtTrans" OR "ProtT5")',
    ]
    bmc_pool: dict[str, dict] = {}
    for q in bmc_queries:
        for rec in _search_epmc(q, page_size=100):
            if _is_valid_research_article(rec, {"bmc bioinformatics"}):
                bmc_pool[rec["pmcid"]] = rec
        time.sleep(0.3)

    # 2. Query Stretch-tier OA journals
    stretch_journals = {
        "bioinformatics",
        "bioinformatics (oxford, england)",
        "nar genomics and bioinformatics",
        "plos computational biology",
    }
    stretch_queries = [
        '(JOURNAL:"Bioinformatics" OR JOURNAL:"NAR Genomics and Bioinformatics" OR JOURNAL:"PLOS Computational Biology") AND PUB_YEAR:[2023 TO 2026] AND OPEN_ACCESS:y AND ("protein language model" OR "ESM-2" OR "ProtT5") AND ("probing" OR "representation" OR "embedding" OR "leakage" OR "generalization" OR "benchmark" OR "interpretability")',
    ]
    stretch_pool: dict[str, dict] = {}
    for q in stretch_queries:
        for rec in _search_epmc(q, page_size=100):
            if _is_valid_research_article(rec, stretch_journals):
                stretch_pool[rec["pmcid"]] = rec
        time.sleep(0.3)

    print(f"[1] Filtered metadata candidates: BMC={len(bmc_pool)}, Stretch={len(stretch_pool)}")

    # Batch-fetch XMLs fast via NCBI E-utilities efetch (15 IDs per request)
    def _batch_fetch_ncbi(pmcids: list[str]) -> None:
        missing = [p for p in pmcids if not (XML_DIR / f"{p}.xml").is_file()]
        for st in range(0, len(missing), 15):
            chunk = missing[st : st + 15]
            ids = ",".join(p.replace("PMC", "") for p in chunk)
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={ids}&retmode=xml"
            try:
                raw = _http_get(url, timeout=25)
                root = ET.fromstring(raw)
                for art in root.findall("./article"):
                    pmcid_el = None
                    for pt in ("pmcid", "pmc", "pmc-uid"):
                        cand_el = art.find(f".//article-meta/article-id[@pub-id-type='{pt}']")
                        if cand_el is not None and cand_el.text:
                            pmcid_el = cand_el
                            break
                    if pmcid_el is None:
                        continue
                    pid = pmcid_el.text.strip()
                    if not pid.startswith("PMC"):
                        pid = "PMC" + pid
                    # Only save if XML actually contains full text <body> (some NCBI OA records omit body)
                    if art.find(".//body") is not None:
                        (XML_DIR / f"{pid}.xml").write_bytes(ET.tostring(art, encoding="utf-8", xml_declaration=True))
                time.sleep(0.4)
            except Exception as e:
                print(f"    [WARN] NCBI efetch batch failed ({e}); skipping chunk")

    def _collect_valid(pool: dict[str, dict], target_n: int, label: str) -> list[dict]:
        ranked = sorted(pool.values(), key=_relevance_score, reverse=True)
        # Pre-select top unique-author candidates and batch fetch XMLs in 1-2 requests!
        cand = []
        seen_authors: set[str] = set()
        for rec in ranked:
            akey = _first_author_key(rec)
            if akey and akey in seen_authors:
                continue
            seen_authors.add(akey)
            cand.append(rec)
            if len(cand) >= target_n * 3:
                break
        _batch_fetch_ncbi([r["pmcid"] for r in cand])
        valid = []
        for rec in cand:
            if len(valid) >= target_n:
                break
            pmcid = rec["pmcid"]
            xml_path = XML_DIR / f"{pmcid}.xml"
            if not xml_path.is_file():
                continue
            parsed = _parse_jats_xml(xml_path.read_bytes())
            if parsed is None:
                continue
            valid.append({
                "pmcid": pmcid,
                "doi": rec.get("doi", ""),
                "journal": (rec.get("journalInfo", {}).get("journal", {}).get("title") or "").strip(),
                "year": rec.get("pubYear", ""),
                "title": parsed["title"],
                "subjects": parsed["subjects"],
                "relevance": round(_relevance_score(rec), 2),
                "body_words": parsed["body_words"],
                "n_tables": parsed["n_tables"],
                "n_figs": parsed["n_figs"],
                "n_refs": parsed["n_refs"],
                "parsed": parsed,
            })
        print(f"    Collected {len(valid)}/{target_n} valid full-text XML articles for {label}")
        return valid

    bmc_valid = _collect_valid(bmc_pool, target_n=11, label="BMC_Bioinformatics")
    stretch_valid = _collect_valid(stretch_pool, target_n=3, label="Stretch_Tier")

    assert len(bmc_valid) >= 9, f"Need >=9 valid BMC articles for Set A/B/C, got {len(bmc_valid)}"
    assert len(stretch_valid) >= 2, f"Need >=2 valid Stretch articles, got {len(stretch_valid)}"

    # Deterministic quarantine split BEFORE any human/agent inspects full text
    rng = random.Random(42)
    bmc_shuffled = list(bmc_valid)
    rng.shuffle(bmc_shuffled)
    stretch_shuffled = list(stretch_valid)
    rng.shuffle(stretch_shuffled)

    n_a = min(5, max(4, len(bmc_shuffled) - 6))
    n_b_bmc = 4
    set_a = bmc_shuffled[:n_a]
    set_b = bmc_shuffled[n_a : n_a + n_b_bmc] + stretch_shuffled[:2]
    set_c = bmc_shuffled[n_a + n_b_bmc : n_a + n_b_bmc + 2]

    # Save Set A readable Markdown (for Phase 3 calibration)
    for idx, item in enumerate(set_a, start=1):
        md_txt = render_canonical_md(item["parsed"], blind=False)
        out_p = SETA_DIR / f"A{idx}_{item['pmcid']}.md"
        out_p.write_text(md_txt, encoding="utf-8")
        item["file"] = str(out_p.relative_to(ROOT))

    # Save Set B & Set C STRICTLY BLINDED with opaque IDs
    rng.shuffle(set_b)
    sealed_key = {"seed": 42, "set_B": {}, "set_C": {}}
    for idx, item in enumerate(set_b, start=1):
        oid = f"COMP_B{idx}"
        md_txt = render_canonical_md(item["parsed"], blind=True, ms_id=oid)
        out_p = SETB_DIR / f"{oid}.md"
        out_p.write_text(md_txt, encoding="utf-8")
        sha = hashlib.sha256(md_txt.encode("utf-8")).hexdigest()
        sealed_key["set_B"][oid] = {
            "pmcid": item["pmcid"],
            "doi": item["doi"],
            "journal": item["journal"],
            "year": item["year"],
            "tier": "target_bmc" if item["journal"].lower() == "bmc bioinformatics" else "stretch_anchor",
            "title": item["title"],
            "body_words": item["body_words"],
            "n_tables": item["n_tables"],
            "n_figs": item["n_figs"],
            "n_refs": item["n_refs"],
            "blind_sha256": sha,
            "file": str(out_p.relative_to(ROOT)),
        }

    for idx, item in enumerate(set_c, start=1):
        oid = f"COMP_C{idx}"
        md_txt = render_canonical_md(item["parsed"], blind=True, ms_id=oid)
        out_p = SETC_DIR / f"{oid}.md"
        out_p.write_text(md_txt, encoding="utf-8")
        sha = hashlib.sha256(md_txt.encode("utf-8")).hexdigest()
        sealed_key["set_C"][oid] = {
            "pmcid": item["pmcid"],
            "doi": item["doi"],
            "journal": item["journal"],
            "year": item["year"],
            "tier": "target_bmc",
            "title": item["title"],
            "body_words": item["body_words"],
            "n_tables": item["n_tables"],
            "n_figs": item["n_figs"],
            "n_refs": item["n_refs"],
            "blind_sha256": sha,
            "file": str(out_p.relative_to(ROOT)),
        }

    # Write sealed key (do NOT read until Phase 4 unblinding!)
    (COMP_DIR / "sealed_key.json").write_text(json.dumps(sealed_key, indent=2) + "\n", encoding="utf-8")

    # Write public manifest (exposes Set A details + ONLY aggregate counts/IDs for Set B/C)
    manifest = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_seed": 42,
        "osf_live_status": osf_status,
        "set_A_calibration": [
            {k: v for k, v in item.items() if k != "parsed"} for item in set_a
        ],
        "set_B_quarantined_summary": {
            "count": len(set_b),
            "target_bmc_count": sum(1 for x in sealed_key["set_B"].values() if x["tier"] == "target_bmc"),
            "stretch_anchor_count": sum(1 for x in sealed_key["set_B"].values() if x["tier"] == "stretch_anchor"),
            "opaque_ids": sorted(sealed_key["set_B"].keys()),
        },
        "set_C_reserve_summary": {
            "count": len(set_c),
            "opaque_ids": sorted(sealed_key["set_C"].keys()),
        },
    }
    (COMP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== Phase 2 Quarantine Complete ===")
    print("Set A (Calibration - open for Phase 3):")
    for item in manifest["set_A_calibration"]:
        print(f"  {item['pmcid']} ({item['year']}, {item['body_words']}w, {item['n_tables']}T/{item['n_figs']}F/{item['n_refs']}R): {item['title']}")
    print("Set B (Quarantined Blind Eval):", manifest["set_B_quarantined_summary"])
    print("Set C (Quarantined Reserve):", manifest["set_C_reserve_summary"])


if __name__ == "__main__":
    main()
