"""Convert a project manuscript.md + refs.bib into the EXACT canonical blinded
Markdown schema used by scripts/fetch_comparators.py for Set B & Set C comparators.

Guarantees:
- Identical section ordering: Abstract -> Background -> Results -> Discussion ->
  Conclusions -> Methods -> Tables -> Figure Legends -> References (Total: N)
- Converts Pandoc [@key1; @key2] citations to sequential Vancouver [1, 2] numbers
  and renders the References section from refs.bib (matching JATS comparator format).
- Strips YAML metadata, author/ORCID, Declarations, Acknowledgements, AI disclosure,
  List of Abbreviations, inline Markdown images, URLs, DOIs, emails, 4-digit years,
  release tags, journal names, and hashes via fetch_comparators._scrub_blind_text().
- Performs a strict leakage self-check asserting zero residual identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_comparators as fc  # noqa: E402


def _parse_bib(bib_path: Path) -> dict[str, str]:
    txt = bib_path.read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for ent in re.split(r"(?=@\w+\s*\{)", txt):
        m = re.match(r"@\w+\s*\{\s*([^,\s]+)\s*,(.*)\}\s*$", ent.strip(), flags=re.S)
        if not m:
            continue
        key, body = m.group(1).strip(), m.group(2)

        def _field(name: str) -> str:
            fm = re.search(rf"\b{name}\s*=\s*(\{{(?:[^{{}}]|(?:\{{[^{{}}]*\}}))*\}}|\"[^\"]*\")", body, flags=re.I | re.S)
            if not fm:
                return ""
            val = fm.group(1).strip()
            if (val.startswith("{") and val.endswith("}")) or (val.startswith('"') and val.endswith('"')):
                val = val[1:-1]
            val = re.sub(r"[{}]", "", val)
            val = re.sub(r"\s+", " ", val).strip()
            return val

        authors = _field("author")
        title = _field("title")
        venue = _field("journal") or _field("booktitle") or _field("archivePrefix") or ""
        year = _field("year")
        vol = _field("volume")
        pages = _field("pages")
        doi = _field("doi")
        ref_str = f"{authors}. {title}. {venue}. {year}"
        if vol:
            ref_str += f";{vol}"
        if pages:
            ref_str += f":{pages}"
        ref_str += "."
        if doi:
            ref_str += f" doi: {doi}."
        out[key] = ref_str
    return out


def _convert_citations(text: str, bib_map: dict[str, str]) -> tuple[str, list[str]]:
    order: list[str] = []
    key_to_num: dict[str, int] = {}

    def _num(k: str) -> int:
        if k not in key_to_num:
            order.append(k)
            key_to_num[k] = len(order)
        return key_to_num[k]

    def _fmt_nums(nums: list[int]) -> str:
        s_nums = sorted(set(nums))
        ranges = []
        i = 0
        while i < len(s_nums):
            j = i
            while j + 1 < len(s_nums) and s_nums[j + 1] == s_nums[j] + 1:
                j += 1
            if j - i >= 2:
                ranges.append(f"{s_nums[i]}–{s_nums[j]}")
            elif j - i == 1:
                ranges.append(f"{s_nums[i]}, {s_nums[j]}")
            else:
                ranges.append(str(s_nums[i]))
            i = j + 1
        return "[" + ", ".join(ranges) + "]"

    def _repl_bracket(m: re.Match) -> str:
        inner = m.group(1)
        keys = re.findall(r"@([a-zA-Z][a-zA-Z0-9_:-]*)", inner)
        if not keys:
            return m.group(0)
        return _fmt_nums([_num(k) for k in keys])

    out = re.sub(r"\[([^\]]*@[a-zA-Z][^\]]*)\]", _repl_bracket, text)
    # Also handle bare @key if any
    out = re.sub(r"(?<![a-zA-Z0-9._-])@([a-zA-Z][a-zA-Z0-9_:-]*)", lambda m: f"[{_num(m.group(1))}]", out)
    refs = [bib_map.get(k, k) for k in order]
    return out, refs


def _extra_scrub(text: str) -> str:
    s = fc._scrub_blind_text(text)
    # Scrub author/affiliation/repo/OSF identifiers specifically so zero identity leaks
    for pat, rep in (
        (r"\bMamutijiang\s+Saimaiti\b", "[AUTHOR]"),
        (r"\bFreie\s+Universit[aä]t\s+Berlin\b", "[INSTITUTION]"),
        (r"\b2488show\b", "[USER]"),
        (r"\bkxhsp\b", "[REG1]"),
        (r"\b8tbes\b", "[REG2]"),
        (r"\bOSF\s+v[12]\b", "registered study"),
        (r"\ban\s+OSF\b", "a registered"),
        (r"\bOSF\b", "registry"),
        (r"\bZenodo\b", "archival repository"),
        (r"\bGitHub\b", "public repository"),
        (r"\bGoogle\s+Antigravity\b", "[TOOL]"),
        (r"\bSpringer\s+Nature\b", "[PUBLISHER]"),
        (r"\btaodor24/esm2-composition-probe\b", "[REF_REPO]"),
    ):
        s = re.sub(pat, rep, s, flags=re.I)
    # Strip backticks for plain reading parity with JATS comparators
    s = s.replace("`", "")
    # Collapse excess blank lines
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def blind_manuscript(md_path: Path, bib_path: Path, ms_id: str) -> str:
    raw = md_path.read_text(encoding="utf-8")
    bib_map = _parse_bib(bib_path)

    # Extract title from YAML frontmatter
    title = "Untitled Manuscript"
    m_yaml = re.match(r"^---(.*?)---\s*", raw, flags=re.S)
    body_raw = raw
    if m_yaml:
        tm = re.search(r'^title:\s*"(.+)"\s*$', m_yaml.group(1), flags=re.M)
        if tm:
            title = tm.group(1).strip()
        body_raw = raw[m_yaml.end():]

    # Split into ## sections
    sec_splits = re.split(r"(?m)^##\s+(.+)$", body_raw)
    raw_sections: list[tuple[str, str]] = []
    for i in range(1, len(sec_splits), 2):
        stitle = sec_splits[i].strip()
        scontent = sec_splits[i + 1].strip() if i + 1 < len(sec_splits) else ""
        raw_sections.append((stitle, scontent))

    skip_top_re = re.compile(
        r"\b(references?|declarations?|abbreviations?|supplementary information|acknowledg|"
        r"funding|competing interests?|ethics|availability|author.*contributions?|consent)\b",
        flags=re.I,
    )

    abstract = ""
    tables_md: list[str] = []
    figs_md: list[str] = []
    order = ["Background", "Results", "Discussion", "Conclusions", "Methods"]
    buckets: dict[str, list[str]] = {k: [] for k in order}

    for stitle, scontent in raw_sections:
        clean_title = re.sub(r"^\d+(?:\.\d+)?\.?\s*", "", stitle).strip()
        if clean_title.lower() == "abstract":
            abstract = scontent.strip()
            continue
        if skip_top_re.search(clean_title):
            continue

        # Strip any ### Declarations / ### Competing interests subsections inside Discussion
        sub_parts = re.split(r"(?m)^###\s+(.+)$", scontent)
        kept_chunks = [sub_parts[0]]
        for j in range(1, len(sub_parts), 2):
            sub_t = sub_parts[j].strip()
            sub_b = sub_parts[j + 1] if j + 1 < len(sub_parts) else ""
            if skip_top_re.search(sub_t):
                continue
            sub_t_clean = re.sub(r"^\d+(?:\.\d+)?\.?\s*", "", sub_t).strip()
            kept_chunks.append(f"\n### {sub_t_clean}\n{sub_b}")
        sec_text = "\n".join(kept_chunks).strip()

        # Extract inline Markdown figures ![caption](path)
        def _pop_fig(m: re.Match) -> str:
            cap = m.group(1).strip()
            cap = re.sub(r"^(?:Figure|Fig\.?)\s+(\d+)\.?\s*", r"**Fig. \1.** ", cap)
            figs_md.append(cap)
            return ""

        sec_text = re.sub(r"!\[([^\]]+)\]\([^)]+\)", _pop_fig, sec_text)

        # Extract inline Markdown tables (**Table N.** caption + GFM lines)
        lines = sec_text.splitlines()
        cleaned_lines = []
        idx = 0
        while idx < len(lines):
            ln = lines[idx]
            if re.match(r"^\*\*Table\s+\d+\.?\*\*", ln.strip()):
                cap_line = ln.strip()
                idx += 1
                while idx < len(lines) and not lines[idx].strip():
                    idx += 1
                tbl_lines = []
                while idx < len(lines) and lines[idx].lstrip().startswith("|"):
                    tbl_lines.append(lines[idx].strip())
                    idx += 1
                if tbl_lines:
                    tables_md.append(cap_line + "\n\n" + "\n".join(tbl_lines))
                    continue
                else:
                    cleaned_lines.append(cap_line)
                    continue
            cleaned_lines.append(ln)
            idx += 1
        sec_text = "\n".join(cleaned_lines).strip()
        if not sec_text:
            continue

        b = fc._canonical_bucket(clean_title)
        buckets[b].append(sec_text)

    # Assemble canonical markdown BEFORE citation conversion so citation order matches reading order
    parts = [f"# {ms_id}: {title}", f"\n## Abstract\n\n{abstract}"]
    for b in order:
        if buckets[b]:
            parts.append(f"\n## {b}\n\n" + "\n\n".join(buckets[b]))
    if tables_md:
        parts.append("\n## Tables\n\n" + "\n\n".join(tables_md))
    if figs_md:
        parts.append("\n## Figure Legends\n\n" + "\n\n".join(f"- {f}" for f in figs_md))

    assembled = "\n".join(parts).strip()
    assembled_num, refs = _convert_citations(assembled, bib_map)
    if refs:
        ref_lines = [f"[{i+1}] {r}" for i, r in enumerate(refs[:45])]
        assembled_num += f"\n\n## References (Total: {len(refs)})\n\n" + "\n".join(ref_lines)

    blinded = _extra_scrub(assembled_num).strip() + "\n"

    # Strict self-check for zero leakage tokens
    for leak_pat in (
        r"Mamutijiang|Saimaiti|Freie Universit|mamutijias|0009-0002-6208|2488show",
        r"kxhsp|8tbes|Antigravity|Gemini",
        r"https?://",
        r"\b20[12]\d_[01]\d\b",
        r"(?<![.\d])(?:19|20)\d{2}\b",
        r"\[@[a-zA-Z]",
    ):
        hits = re.findall(leak_pat, blinded, flags=re.I)
        assert not hits, f"BLINDING LEAKAGE DETECTED ({leak_pat}): {hits[:5]}"
    return blinded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--bib", default=ROOT / "paper" / "refs.bib", type=Path)
    ap.add_argument("--ms-id", required=True)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    out_txt = blind_manuscript(args.input, args.bib, args.ms_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(out_txt, encoding="utf-8")
    sha = hashlib.sha256(out_txt.encode("utf-8")).hexdigest()[:16]
    words = len(out_txt.split())
    print(f"[OK] Blinded {args.input.name} -> {args.output} ({words} words, sha256={sha}...)")


if __name__ == "__main__":
    main()
