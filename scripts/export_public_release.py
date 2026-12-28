"""Read-only public/Zenodo release export helper.

Creates a clean release directory (default: tmp/public_release_export/) without
mutating any frozen files under results/final/** or git history. Specifically:
  - Copies paper/, scripts/, root *.py, *.md (public docs), data/splits.json,
    data/ext_splits.json, data/RAW_DATA_SHA256SUMS.txt, and results/
  - Excludes cache/*.h5, data/pdbtm_opm/, ref/, tmp/, .venv/, .git/
  - Sanitizes local user-home paths (e.g., results/final/.../run_record.json)
    ONLY inside the exported copy and verifies zero /Users/ leaks.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def export_release(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy top-level code & public metadata files
    for pat in ("*.py", "README.md", "CLAUDE.md", "env.lock", "env_colab.lock", "osf_preregistration*.md", "stage*_prereg*.md", "偏离记录.md", ".gitignore"):
        for p in ROOT.glob(pat):
            if p.is_file():
                shutil.copy2(p, out_dir / p.name)

    # Copy paper/, scripts/, results/ (exclude internal audit notes and scratch pdftotext dumps)
    scratch_txt = {"main.txt", "supplementary.txt", "main_r4.txt", "supplementary_r4.txt", "main_r5.txt"}

    def _ignore(dirpath, names):
        ignored = set(shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.h5", "audit", "submission_package", "revision_p1p2_delivery", "*.tar.gz", "*.aux", "*.bbl", "*.blg", "*.out", "*_inspect", "main_zh.*", "P1_P2_Revision_Ledger.md", "build_p1p2_ledger.py", "extract_ledger_snapshot.py")(dirpath, names))
        if Path(dirpath).name == "paper":
            ignored |= {n for n in names if n in scratch_txt}
        return ignored

    for sub in ("paper", "scripts", "results"):
        shutil.copytree(ROOT / sub, out_dir / sub, ignore=_ignore)

    # Copy public data manifests only (no raw FASTA/TSV/pdbtm_opm)
    (out_dir / "data").mkdir(exist_ok=True)
    for fname in ("splits.json", "ext_splits.json", "RAW_DATA_SHA256SUMS.txt", "filter_stats.csv", "stage7b_pairs.json", "uniprot_ext_headers.txt"):
        src = ROOT / "data" / fname
        if src.is_file():
            shutil.copy2(src, out_dir / "data" / fname)


    # Write a release manifest note; OSF preregistration markdown files are kept byte-identical (SHA-256 match)
    notes = (
        "# Public Release Notes\n\n"
        "This archive accompanies the manuscript and is exported from the public repository. "
        "Original OSF preregistration markdown files (`osf_preregistration_*.md`, `stage*_prereg_*.md`) are copied byte-for-byte so their SHA-256 hashes match OSF registered metadata; "
        "any registration-time status banner inside them (for example an early 'currently private' draft note) reflects the state at registration time, not current accessibility. "
        "Both OSF registrations (https://osf.io/kxhsp/overview and https://osf.io/8tbes/overview) and the GitHub repository are publicly accessible.\n"
    )
    (out_dir / "RELEASE_NOTES.md").write_text(notes, encoding="utf-8")

    # Sanitize local user-home path ONLY inside exported copy
    home_prefix = str(ROOT)
    user_re = re.compile(r"/Users/[^/\s\"']+/Downloads/esm2-compositional-probe")
    sanitized = 0
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".tsv", ".txt", ".md", ".tex", ".py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            new_txt = txt.replace(home_prefix, ".").replace(str(ROOT.parent), ".")
            new_txt = user_re.sub(".", new_txt)
            if new_txt != txt:
                p.write_text(new_txt, encoding="utf-8")
                sanitized += 1

    # Verify zero /Users/ leaks in exported text files
    leaks = []
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".tsv", ".txt", ".md", ".tex", ".py"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "/Users/" in txt and "stage11_eval_indep_labels.py" not in p.name and "verify_paper.py" not in p.name and "export_public_release.py" not in p.name:
                leaks.append(str(p.relative_to(out_dir)))
    assert not leaks, f"Local path leak remains in export: {leaks}"
    print(f"[OK] Exported clean public release to {out_dir} (sanitized {sanitized} file(s); 0 /Users/ leaks; frozen repo untouched).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "tmp" / "public_release_export")
    args = ap.parse_args()
    export_release(args.out)
