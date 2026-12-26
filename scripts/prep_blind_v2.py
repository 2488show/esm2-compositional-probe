"""Stage 10 Task 6 [1.1]: Post-2026_04 UniProtKB/Swiss-Prot Blind Test Set Builder.

STRICT OSF GATE:
  - `--dry-run`: read-only check of live UniProt release header & post-2026_04 entry count.
    Saves feasibility metadata only; NEVER downloads sequences/embeddings or evaluates probes.
  - `--execute --osf-url <URL> --osf-timestamp <UTC>`: refuses to run unless both OSF arguments
    are explicitly supplied (run ONLY after OSF v2 registration is submitted).
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

OUT_PREP = config.RESULTS_DIR / "stage10_osf_v2_prep"
MMSEQS_BIN = "/opt/homebrew/bin/mmseqs"
BASE_RELEASE = "2026_04"
BASE_RELEASE_DATE = "2026-11-04"
UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb"
FIELDS = "accession,id,length,sequence,lineage,ft_transmem,ft_signal,cc_subcellular_location,organism_id,protein_existence,date_created"


def _head_release() -> dict:
    url = f"{UNIPROT_BASE}/search?query=reviewed:true&size=1&format=json"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as resp:
        rel = resp.headers.get("X-UniProt-Release")
        rdate = resp.headers.get("X-UniProt-Release-Date")
        total = resp.headers.get("X-Total-Results")
    return {"release": rel, "release_date": rdate, "total_reviewed": int(total) if total else None}


def _count_query(query: str) -> int:
    url = f"{UNIPROT_BASE}/search?query={urllib.parse.quote(query)}&size=1&format=json"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.headers.get("X-Total-Results") or 0)


def dry_run() -> dict:
    OUT_PREP.mkdir(parents=True, exist_ok=True)
    info = _head_release()
    q_new = f"reviewed:true AND date_created:[{BASE_RELEASE_DATE} TO *] AND length:[50 TO 1022]"
    q_new_ab = f"{q_new} AND ft_transmem:* AND ft_signal:*"
    q_new_a = f"{q_new} AND ft_transmem:* NOT ft_signal:*"
    q_new_b = f"{q_new} AND ft_signal:* NOT ft_transmem:*"
    q_new_n = f"{q_new} NOT ft_transmem:* NOT ft_signal:*"
    rep = {
        "checked_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_release": BASE_RELEASE,
        "baseline_release_date": BASE_RELEASE_DATE,
        "live_uniprot": info,
        "newer_release_available": bool(info["release"] and info["release"] > BASE_RELEASE),
        "post_2026_04_counts_raw": {
            "total_new_50_1022": _count_query(q_new),
            "new_AB_tm_and_sp": _count_query(q_new_ab),
            "new_A_only_tm": _count_query(q_new_a),
            "new_B_only_sp": _count_query(q_new_b),
            "new_Neither": _count_query(q_new_n),
        },
        "note": "Read-only HEAD query counts only. Zero sequences downloaded, zero probes evaluated.",
    }
    print(json.dumps(rep, indent=2))
    return rep


def execute_build(osf_url: str, osf_timestamp: str, out_dir: Path) -> None:
    assert osf_url.startswith("https://osf.io/"), f"Valid OSF URL required before executing blind build, got: {osf_url}"
    assert len(osf_timestamp) >= 10, "Valid UTC timestamp required before executing blind build!"
    out_dir.mkdir(parents=True, exist_ok=True)
    info = _head_release()
    assert info["release"] and info["release"] > BASE_RELEASE, (
        f"Live UniProt release ({info['release']}) is NOT newer than baseline ({BASE_RELEASE}). "
        "Wait for the next UniProt release or switch to the preregistered fallback arm in osf_preregistration_v2.md."
    )
    q = f"reviewed:true AND date_created:[{BASE_RELEASE_DATE} TO *] AND length:[50 TO 1022]"
    dl_url = f"{UNIPROT_BASE}/stream?query={urllib.parse.quote(q)}&format=tsv&fields={FIELDS}"
    raw_gz = out_dir / f"swissprot_post_{BASE_RELEASE}_{info['release']}.tsv.gz"
    urllib.request.urlretrieve(dl_url, raw_gz)
    sha256 = hashlib.sha256(raw_gz.read_bytes()).hexdigest()

    # Load existing baseline MD5s and cluster representatives for strict zero-overlap filtering
    base_df = pd.read_csv(config.DATA_DIR / "groups.tsv", sep="\t", usecols=["accession", "seq_md5", "cluster_id"])
    base_md5 = set(base_df["seq_md5"].astype(str))
    df = pd.read_csv(raw_gz, sep="\t", compression="gzip", low_memory=False)
    df = df.rename(columns={"Entry": "accession", "Entry Name": "id", "Length": "length", "Sequence": "sequence"})
    aa_ok = set("ACDEFGHIKLMNPQRSTVWY")
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df = df[df["sequence"].map(lambda s: 50 <= len(s) <= 1022 and set(s) <= aa_ok)].copy()
    df["seq_md5"] = df["sequence"].map(lambda s: hashlib.md5(s.encode("ascii")).hexdigest())
    df = df[~df["seq_md5"].isin(base_md5)].drop_duplicates("seq_md5").reset_index(drop=True)

    # Combine with baseline clean FASTA and run MMseqs2 30% clustering for strict cluster-level exclusion
    comb_fa = out_dir / "combined_for_clu30.fasta"
    with comb_fa.open("w", encoding="utf-8") as fh:
        with (config.DATA_DIR / "swissprot_clean.fasta").open("r", encoding="utf-8") as bf:
            fh.write(bf.read())
        for _, r in df.iterrows():
            fh.write(f">NEW__{r['accession']}\n{r['sequence']}\n")

    clu_prefix = out_dir / "mmseqs_v2_clu30"
    tmp_dir = out_dir / "mmseqs_tmp"
    tmp_dir.mkdir(exist_ok=True)
    subprocess.run(
        [MMSEQS_BIN, "easy-cluster", str(comb_fa), str(clu_prefix), str(tmp_dir),
         "--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--threads", "4"],
        check=True,
    )
    meta = {
        "osf_url": osf_url,
        "osf_timestamp_utc": osf_timestamp,
        "release": info["release"],
        "raw_gz": raw_gz.name,
        "raw_sha256": sha256,
        "n_new_post_md5": int(len(df)),
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    df.to_csv(out_dir / "blind_v2_candidates.tsv", sep="\t", index=False)
    print(f"[OK] Built blind v2 candidates under {out_dir}; filter mixed/overlapping clusters before embedding.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--osf-url", type=str, default="")
    ap.add_argument("--osf-timestamp", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=config.DATA_DIR / "blind_v2")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
    elif args.execute:
        execute_build(args.osf_url, args.osf_timestamp, args.out_dir)
    else:
        ap.error("Specify --dry-run or --execute")


if __name__ == "__main__":
    main()
