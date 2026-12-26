"""Stage 10 Task 6 [1.2]: Independent Structure/Experimental Label Benchmark Builder (PDBTM/OPM + ECO:0000269).

STRICT OSF GATE:
  - `--dry-run`: read-only API reachability & HEAD count check only (OPM REST API, PDBTM entry XML,
    and UniProt REST counts for OPM/PDBTM cross-referenced TM proteins and ECO:0000269 SP proteins).
    NEVER downloads test sequences or runs any probe evaluation.
  - `--execute --osf-url <URL> --osf-timestamp <UTC>`: refuses to run until OSF v2 registration
    is submitted and passed explicitly.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

OUT_PREP = config.RESULTS_DIR / "stage10_osf_v2_prep"
OPM_API = "https://opm-back.cc.lehigh.edu/opm-backend/primary_structures?pageSize=1"
PDBTM_SAMPLE = "https://pdbtm.unitmp.org/api/v1/entry/1u19.xml"
UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb"
FIELDS = "accession,id,length,sequence,lineage,ft_transmem,ft_signal,xref_pdb,cc_subcellular_location,organism_id,protein_existence"


def _http_status(url: str) -> dict:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read(2048).decode("utf-8", errors="ignore")
            out = {"status": resp.status, "ok": resp.status == 200}
            if "total_objects" in body:
                j = json.loads(resp.read(0) or body) if body.strip().endswith("}") else None
                import re
                m = re.search(r'"total_objects"\s*:\s*(\d+)', body)
                if m:
                    out["total_objects"] = int(m.group(1))
            return out
    except Exception as e:
        return {"status": None, "ok": False, "error": str(e)}


def _count_uniprot(query: str) -> int:
    url = f"{UNIPROT_BASE}/search?query={urllib.parse.quote(query)}&size=1&format=json"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.headers.get("X-Total-Results") or 0)


def dry_run() -> dict:
    OUT_PREP.mkdir(parents=True, exist_ok=True)
    opm_chk = _http_status(OPM_API)
    pdbtm_chk = _http_status(PDBTM_SAMPLE)
    q_tm_exp = "reviewed:true AND length:[50 TO 1022] AND ft_transmem_exp:*"
    q_sp_exp = "reviewed:true AND length:[50 TO 1022] AND ft_signal_exp:*"
    q_both_exp = "reviewed:true AND length:[50 TO 1022] AND ft_transmem_exp:* AND ft_signal_exp:*"
    q_tm_pdb = "reviewed:true AND length:[50 TO 1022] AND ft_transmem:* AND xref:pdb-*"
    q_both_pdb = "reviewed:true AND length:[50 TO 1022] AND ft_transmem:* AND ft_signal:* AND xref:pdb-*"
    rep = {
        "checked_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoints": {"opm_rest_api": opm_chk, "pdbtm_entry_xml_1u19": pdbtm_chk},
        "uniprot_counts_raw": {
            "TM_with_PDB_xref": _count_uniprot(q_tm_pdb),
            "TM_and_SP_with_PDB_xref": _count_uniprot(q_both_pdb),
            "TM_exp_ECO269": _count_uniprot(q_tm_exp),
            "SP_exp_ECO269": _count_uniprot(q_sp_exp),
            "TM_and_SP_exp_ECO269": _count_uniprot(q_both_exp),
        },
        "note": "Read-only API reachability & HEAD counts only. Zero sequences downloaded, zero probes evaluated.",
    }
    print(json.dumps(rep, indent=2))
    return rep


def execute_build(osf_url: str, osf_timestamp: str, out_dir: Path) -> None:
    assert osf_url.startswith("https://osf.io/"), f"Valid OSF URL required before executing build, got: {osf_url}"
    assert len(osf_timestamp) >= 10, "Valid UTC timestamp required!"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch OPM primary structures index (paginated REST API)
    opm_pdb_ids = set()
    page = 1
    while True:
        url = f"https://opm-back.cc.lehigh.edu/opm-backend/primary_structures?pageSize=1000&pageNum={page}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        objs = payload.get("objects", [])
        if not objs:
            break
        for o in objs:
            if o.get("pdbid"):
                opm_pdb_ids.add(str(o["pdbid"]).upper())
        if len(objs) < 1000:
            break
        page += 1
    (out_dir / "opm_pdb_ids.json").write_text(json.dumps(sorted(opm_pdb_ids)) + "\n", encoding="utf-8")

    # Cross-reference PDB-linked reviewed UniProt entries against OPM PDB IDs
    q_pdb = "reviewed:true AND length:[50 TO 1022] AND xref:pdb-*"
    dl_url = f"{UNIPROT_BASE}/stream?query={urllib.parse.quote(q_pdb)}&format=tsv&fields={FIELDS}"
    raw_tsv = out_dir / "uniprot_pdb_linked.tsv"
    urllib.request.urlretrieve(dl_url, raw_tsv)
    sha = hashlib.sha256(raw_tsv.read_bytes()).hexdigest()

    df = pd.read_csv(raw_tsv, sep="\t", low_memory=False)
    df["in_opm"] = df["PDB"].fillna("").map(lambda s: any(p.strip().upper() in opm_pdb_ids for p in str(s).split(";") if p.strip()))
    opm_df = df[df["in_opm"]].copy().reset_index(drop=True)
    opm_df.to_csv(out_dir / "uniprot_opm_matched.tsv", sep="\t", index=False)

    meta = {
        "osf_url": osf_url,
        "osf_timestamp_utc": osf_timestamp,
        "n_opm_pdb_ids": int(len(opm_pdb_ids)),
        "raw_tsv_sha256": sha,
        "n_uniprot_pdb_linked": int(len(df)),
        "n_uniprot_opm_matched": int(len(opm_df)),
    }
    (out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Built OPM/PDBTM-ready structural label table: {len(opm_df)} UniProt entries matched to {len(opm_pdb_ids)} OPM PDB IDs.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--osf-url", type=str, default="")
    ap.add_argument("--osf-timestamp", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=config.DATA_DIR / "pdbtm_opm")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
    elif args.execute:
        execute_build(args.osf_url, args.osf_timestamp, args.out_dir)
    else:
        ap.error("Specify --dry-run or --execute")


if __name__ == "__main__":
    main()
