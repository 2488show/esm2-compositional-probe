"""Stage 11 Step 3: Extract frozen-layer float32 embeddings for the 7,580-sequence OSF v2 Track B union.

Registration: https://osf.io/8tbes/overview (2026-12-26T09:10:36Z)

Builds the deterministic union of:
  - all pos_accs_matched & neg_accs_matched across all 13 cohorts (6,198 unique seqs)
  - all disagreement_accs (1,830 unique seqs)
  => 7,580 unique sequences total.

Supports running one model per invocation (recommended for clean VRAM/MPS memory release):
  - esm2   : biohub/esm2_t33_650M_UR50D @ 08e4846e, truncated to 8/33 blocks -> layer_8 (dim 1280)
  - prott5 : Rostlab/prot_t5_xl_half_uniref50-enc @ 94a6abc0, truncated to 6/24 blocks -> layer_6 (dim 1024)
  - ankh   : ElnaggarLab/ankh-base @ d99cb6b9, truncated to 24/48 blocks -> layer_12, layer_24 (dim 768)

All models run strictly in float32, eval(), no_grad(), with:
  - SHA revision check (falls back to local_files_only=True if offline when cached)
  - 1-sequence truncation parity check (asserts max_abs_diff <= 1e-5 vs full forward)
  - token-count assertions (excluding special/pad tokens)
  - finiteness assertions (no NaN/Inf)
  - length-sorted batching, periodic HDF5 flush, and automatic resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
import config_models as cm
import embed
import embed_ankh as ea
import embed_t5 as et5

INDEP_DIR = config.DATA_DIR / "pdbtm_opm"
CACHE_DIR = config.CACHE_DIR / "indep_v2"


def get_target_accs(cohorts_json: Path = INDEP_DIR / "indep_cohorts.json") -> list[str]:
    d = json.loads(cohorts_json.read_text(encoding="utf-8"))
    matched = set()
    for v in d["cohorts"].values():
        matched.update(v["pos_accs_matched"])
        matched.update(v["neg_accs_matched"])
    dis = set()
    for v in d["disagreement_accs"].values():
        dis.update(v)
    return sorted(matched | dis)


def load_target_df(seq_tsv: Path, target_accs: list[str], limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(seq_tsv, sep="\t", usecols=["accession", "sequence"])
    df = df[df["accession"].isin(set(target_accs))].copy()
    assert len(df) == len(target_accs), f"Sequence count mismatch: found {len(df)} != target {len(target_accs)}"
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df["length"] = df["sequence"].str.len()
    df = df.sort_values(["length", "accession"], ascending=[True, True]).reset_index(drop=True)
    if limit is not None:
        df = df.head(limit).copy()
    return df


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _read_done_and_init_h5(
    out_h5: Path,
    layers: list[int],
    hidden_size: int,
    attrs: dict[str, object],
) -> set[str]:
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    str_dt = h5py.string_dtype(encoding="utf-8")
    done: set[str] = set()
    with h5py.File(out_h5, "a") as hf:
        if "accessions" in hf:
            raw = hf["accessions"][:]
            done = {a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in raw}
        else:
            for k, v in attrs.items():
                hf.attrs[k] = v
            hf.create_dataset("accessions", shape=(0,), maxshape=(None,), dtype=str_dt, chunks=True)
            for L in layers:
                hf.create_dataset(
                    f"layer_{L}",
                    shape=(0, hidden_size),
                    maxshape=(None, hidden_size),
                    dtype=np.float32,
                    chunks=(128, hidden_size),
                )
    return done


def _flush_h5(
    out_h5: Path,
    layers: list[int],
    hidden_size: int,
    buf_accs: list[str],
    buf_vecs: dict[int, list[np.ndarray]],
) -> None:
    if not buf_accs:
        return
    with h5py.File(out_h5, "a") as hf:
        ds_a = hf["accessions"]
        old_n = ds_a.shape[0]
        new_n = old_n + len(buf_accs)
        ds_a.resize((new_n,))
        ds_a[old_n:new_n] = np.array(buf_accs, dtype=object)
        for L in layers:
            arr = np.concatenate(buf_vecs[L], axis=0).astype(np.float32)
            assert arr.shape == (len(buf_accs), hidden_size)
            assert np.isfinite(arr).all(), f"Non-finite values detected in layer_{L}!"
            ds_x = hf[f"layer_{L}"]
            ds_x.resize((new_n, hidden_size))
            ds_x[old_n:new_n] = arr
        hf.flush()


def _verify_sha_or_offline(repo: str, expected_rev: str) -> tuple[str, bool]:
    """Verify HF repo SHA online; fall back to local_files_only=True only if network unavailable."""
    from huggingface_hub import HfApi

    try:
        actual = HfApi().model_info(repo).sha
        assert actual == expected_rev, f"SHA mismatch for {repo}: actual={actual} != expected={expected_rev}"
        return actual, False
    except AssertionError:
        raise
    except Exception as exc:
        print(f"[WARN] Online SHA check failed for {repo} ({type(exc).__name__}: {exc}); falling back to local_files_only=True", flush=True)
        return expected_rev, True


def extract_esm2(
    df: pd.DataFrame,
    out_h5: Path,
    device: str,
    batch_size: int,
    flush_every: int,
) -> None:
    from transformers import AutoModel, AutoTokenizer

    spec = config.ESM2_MODELS["650M"]
    repo, rev = spec["repo"], spec["revision"]
    actual_sha, local_only = _verify_sha_or_offline(repo, rev)

    tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=local_only)
    model = AutoModel.from_pretrained(repo, revision=rev, torch_dtype=torch.float32, local_files_only=local_only)
    model = model.eval().to(device)
    hidden_size = int(model.config.hidden_size)
    assert hidden_size == 1280

    # 1-seq truncation parity check before physically truncating to L8/33
    sample_seq = str(df.iloc[0]["sequence"])[:120]
    enc0 = {
        k: v.to(device)
        for k, v in tok([sample_seq], return_tensors="pt", padding=True, truncation=True, max_length=1024).items()
    }
    with torch.no_grad():
        ref = model(**enc0, output_hidden_states=True).hidden_states[8].detach().clone()
    model.encoder.layer = torch.nn.ModuleList(list(model.encoder.layer[:8]))
    model.encoder.emb_layer_norm_after = torch.nn.Identity()
    with torch.no_grad():
        tr = model(**enc0, output_hidden_states=True).hidden_states[8].detach()
    tdiff = float((tr - ref).abs().max().item())
    del ref, tr, enc0
    assert tdiff <= 1e-5, f"ESM-2 L8 truncation parity failed: max_abs_diff={tdiff:.3e}"
    print(f"[ESM2-L8] device={device} dtype=float32 sha={actual_sha[:8]} local_only={local_only} trunc_max_abs_diff={tdiff:.3e}", flush=True)

    attrs = {
        "repo": repo,
        "revision": rev,
        "actual_sha": actual_sha,
        "pooling": "mean",
        "max_len": 1024,
        "hidden_size": hidden_size,
        "dtype": "float32",
        "device": device,
        "truncated_layers": 8,
    }
    done = _read_done_and_init_h5(out_h5, [8], hidden_size, attrs)
    todo = df[~df["accession"].isin(done)].reset_index(drop=True)
    print(f"[ESM2-L8] target={len(df)} already_done={len(done)} todo={len(todo)} bs={batch_size}", flush=True)
    if len(todo) == 0:
        return

    t0 = time.time()
    buf_a: list[str] = []
    buf_x: dict[int, list[np.ndarray]] = {8: []}
    processed = 0
    recs = todo.to_dict(orient="records")

    with torch.no_grad():
        for st in range(0, len(recs), batch_size):
            b = recs[st : st + batch_size]
            accs = [str(r["accession"]) for r in b]
            seqs = [str(r["sequence"]) for r in b]
            enc = {
                k: v.to(device)
                for k, v in tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).items()
            }
            attn = enc["attention_mask"]
            for i, s in enumerate(seqs):
                n_tok = int(attn[i].sum().item())
                assert n_tok == min(len(s) + 2, 1024), f"ESM-2 token count mismatch: {n_tok} vs {min(len(s)+2, 1024)}"
            hs = model(**enc, output_hidden_states=True).hidden_states[8]
            pooled = embed._pool_layer(hs, attn, "mean", None)
            assert np.isfinite(pooled).all(), "ESM-2 non-finite pooled embedding!"
            buf_a.extend(accs)
            buf_x[8].append(pooled)
            processed += len(b)
            if len(buf_a) >= flush_every or st + batch_size >= len(recs):
                _flush_h5(out_h5, [8], hidden_size, buf_a, buf_x)
                elapsed = max(1e-6, time.time() - t0)
                print(
                    f"[ESM2-L8] {len(done) + processed}/{len(df)} ({100.0 * (len(done) + processed) / len(df):.1f}%) | "
                    f"rate={processed / elapsed:.2f} seq/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )
                buf_a = []
                buf_x = {8: []}
    print(f"[OK] ESM2-L8 complete: {out_h5} in {time.time() - t0:.1f}s", flush=True)


def extract_prott5(
    df: pd.DataFrame,
    out_h5: Path,
    device: str,
    batch_size: int,
    flush_every: int,
) -> None:
    repo = cm.PROTT5_MODEL["repo"]
    rev = cm.PROTT5_MODEL["revision"]
    actual_sha, local_only = _verify_sha_or_offline(repo, rev)

    tok, model, dev, loaded_sha = et5.load_t5_encoder(
        repo=repo,
        revision=rev,
        device=device,
        dtype=torch.float32,
        verify_sha=not local_only,
        local_files_only=local_only,
    )
    hidden_size = int(model.config.d_model)
    assert hidden_size == 1024

    # 1-seq truncation parity check before physically truncating to L6/24
    sample_seq = str(df.iloc[0]["sequence"])[:120]
    enc0 = tok(
        [et5.preprocess_t5_sequence(sample_seq)],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=cm.MAX_TOKEN_LEN,
    ).to(dev)
    with torch.no_grad():
        ref = model(**enc0, output_hidden_states=True).hidden_states[6].detach().clone()
    model.encoder.block = torch.nn.ModuleList(list(model.encoder.block[:6]))
    model.encoder.final_layer_norm = torch.nn.Identity()
    with torch.no_grad():
        tr = model(**enc0, output_hidden_states=True).hidden_states[6].detach()
    tdiff = float((tr - ref).abs().max().item())
    del ref, tr, enc0
    assert tdiff <= 1e-5, f"ProtT5 L6 truncation parity failed: max_abs_diff={tdiff:.3e}"
    print(f"[T5-L6] device={dev} dtype=float32 sha={loaded_sha[:8]} local_only={local_only} trunc_max_abs_diff={tdiff:.3e}", flush=True)

    attrs = {
        "repo": repo,
        "revision": rev,
        "actual_sha": actual_sha,
        "pooling": "mean",
        "max_len": cm.MAX_TOKEN_LEN,
        "hidden_size": hidden_size,
        "dtype": "float32",
        "device": dev,
        "truncated_layers": 6,
    }
    done = _read_done_and_init_h5(out_h5, [6], hidden_size, attrs)
    todo = df[~df["accession"].isin(done)].reset_index(drop=True)
    print(f"[T5-L6] target={len(df)} already_done={len(done)} todo={len(todo)} bs={batch_size}", flush=True)
    if len(todo) == 0:
        return

    t0 = time.time()
    buf_a: list[str] = []
    buf_x: dict[int, list[np.ndarray]] = {6: []}
    processed = 0
    recs = todo.to_dict(orient="records")

    with torch.no_grad():
        for st in range(0, len(recs), batch_size):
            b = recs[st : st + batch_size]
            accs = [str(r["accession"]) for r in b]
            raw_seqs = [str(r["sequence"]) for r in b]
            lens = [min(len(s), cm.MAX_TOKEN_LEN - 1) for s in raw_seqs]
            enc = tok(
                [et5.preprocess_t5_sequence(s) for s in raw_seqs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=cm.MAX_TOKEN_LEN,
            ).to(dev)
            hs = model(**enc, output_hidden_states=True).hidden_states[6]
            pooled = et5.pool_t5_layer(hs, enc["attention_mask"], lens, tok.eos_token_id, enc["input_ids"])
            assert np.isfinite(pooled).all(), "ProtT5 non-finite pooled embedding!"
            buf_a.extend(accs)
            buf_x[6].append(pooled)
            processed += len(b)
            if len(buf_a) >= flush_every or st + batch_size >= len(recs):
                _flush_h5(out_h5, [6], hidden_size, buf_a, buf_x)
                elapsed = max(1e-6, time.time() - t0)
                print(
                    f"[T5-L6] {len(done) + processed}/{len(df)} ({100.0 * (len(done) + processed) / len(df):.1f}%) | "
                    f"rate={processed / elapsed:.2f} seq/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )
                buf_a = []
                buf_x = {6: []}
    print(f"[OK] T5-L6 complete: {out_h5} in {time.time() - t0:.1f}s", flush=True)


def extract_ankh(
    df: pd.DataFrame,
    out_h5: Path,
    device: str,
    batch_size: int,
    flush_every: int,
) -> None:
    repo = cm.ANKH_MODEL["repo"]
    rev = cm.ANKH_MODEL["revision"]
    actual_sha, local_only = _verify_sha_or_offline(repo, rev)

    tok, model, dev, loaded_sha = ea.load_ankh_encoder(
        repo=repo,
        revision=rev,
        device=device,
        dtype=torch.float32,
        verify_sha=not local_only,
        local_files_only=local_only,
    )
    hidden_size = int(model.config.d_model)
    assert hidden_size == 768

    # 1-seq truncation parity check on BOTH L12 and L24 before physically truncating to 24/48 blocks
    sample_seq = str(df.iloc[0]["sequence"])[:120]
    enc0 = ea.tokenize_ankh_batch(tok, [sample_seq], max_token_len=cm.MAX_TOKEN_LEN).to(dev)
    with torch.no_grad():
        full_hs = model(**enc0, output_hidden_states=True).hidden_states
        ref12 = full_hs[12].detach().clone()
        ref24 = full_hs[24].detach().clone()
    del full_hs
    model.encoder.block = torch.nn.ModuleList(list(model.encoder.block[:24]))
    model.encoder.final_layer_norm = torch.nn.Identity()
    with torch.no_grad():
        tr_hs = model(**enc0, output_hidden_states=True).hidden_states
        tr12 = tr_hs[12].detach()
        tr24 = tr_hs[24].detach()
    d12 = float((tr12 - ref12).abs().max().item())
    d24 = float((tr24 - ref24).abs().max().item())
    del ref12, ref24, tr12, tr24, tr_hs, enc0
    assert d12 <= 1e-5, f"Ankh L12 truncation parity failed: max_abs_diff={d12:.3e}"
    assert d24 <= 1e-5, f"Ankh L24 truncation parity failed: max_abs_diff={d24:.3e}"
    print(
        f"[ANKH-L12+24] device={dev} dtype=float32 sha={loaded_sha[:8]} local_only={local_only} "
        f"trunc_d12={d12:.3e} trunc_d24={d24:.3e}",
        flush=True,
    )

    attrs = {
        "repo": repo,
        "revision": rev,
        "actual_sha": actual_sha,
        "pooling": "mean",
        "max_len": cm.MAX_TOKEN_LEN,
        "hidden_size": hidden_size,
        "dtype": "float32",
        "device": dev,
        "truncated_layers": 24,
    }
    done = _read_done_and_init_h5(out_h5, [12, 24], hidden_size, attrs)
    todo = df[~df["accession"].isin(done)].reset_index(drop=True)
    print(f"[ANKH-L12+24] target={len(df)} already_done={len(done)} todo={len(todo)} bs={batch_size}", flush=True)
    if len(todo) == 0:
        return

    t0 = time.time()
    buf_a: list[str] = []
    buf_x: dict[int, list[np.ndarray]] = {12: [], 24: []}
    processed = 0
    recs = todo.to_dict(orient="records")

    with torch.no_grad():
        for st in range(0, len(recs), batch_size):
            b = recs[st : st + batch_size]
            accs = [str(r["accession"]) for r in b]
            raw_seqs = [str(r["sequence"]) for r in b]
            lens = [min(len(s), cm.MAX_TOKEN_LEN - 1) for s in raw_seqs]
            enc = ea.tokenize_ankh_batch(tok, raw_seqs, max_token_len=cm.MAX_TOKEN_LEN).to(dev)
            hs = model(**enc, output_hidden_states=True).hidden_states
            p12 = et5.pool_t5_layer(hs[12], enc["attention_mask"], lens, tok.eos_token_id, enc["input_ids"])
            p24 = et5.pool_t5_layer(hs[24], enc["attention_mask"], lens, tok.eos_token_id, enc["input_ids"])
            assert np.isfinite(p12).all() and np.isfinite(p24).all(), "Ankh non-finite pooled embedding!"
            buf_a.extend(accs)
            buf_x[12].append(p12)
            buf_x[24].append(p24)
            processed += len(b)
            if len(buf_a) >= flush_every or st + batch_size >= len(recs):
                _flush_h5(out_h5, [12, 24], hidden_size, buf_a, buf_x)
                elapsed = max(1e-6, time.time() - t0)
                print(
                    f"[ANKH-L12+24] {len(done) + processed}/{len(df)} ({100.0 * (len(done) + processed) / len(df):.1f}%) | "
                    f"rate={processed / elapsed:.2f} seq/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )
                buf_a = []
                buf_x = {12: [], 24: []}
    print(f"[OK] ANKH-L12+24 complete: {out_h5} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["esm2", "prott5", "ankh", "all"], required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--flush-every", type=int, default=256)
    ap.add_argument("--seq-tsv", type=Path, default=INDEP_DIR / "indep_sequences.tsv")
    ap.add_argument("--cohorts-json", type=Path, default=INDEP_DIR / "indep_cohorts.json")
    ap.add_argument("--out-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--export-tsv", type=Path, default=None)
    args = ap.parse_args()

    target_accs = get_target_accs(args.cohorts_json)
    df = load_target_df(args.seq_tsv, target_accs, limit=args.limit)
    print(f"[INFO] Target union sequences: {len(df)} (full union={len(target_accs)})", flush=True)

    if args.export_tsv is not None:
        args.export_tsv.parent.mkdir(parents=True, exist_ok=True)
        df[["accession", "sequence"]].to_csv(args.export_tsv, sep="\t", index=False)
        print(f"[OK] Exported TSV to {args.export_tsv} ({len(df)} rows)", flush=True)
        if args.model == "all" and args.limit == 0:
            return

    dev = pick_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ("esm2", "all"):
        extract_esm2(df, args.out_dir / "esm2_650M_L8_indep.h5", dev, args.batch_size, args.flush_every)
    if args.model in ("prott5", "all"):
        extract_prott5(df, args.out_dir / "prott5_L6_indep.h5", dev, args.batch_size, args.flush_every)
    if args.model in ("ankh", "all"):
        extract_ankh(df, args.out_dir / "ankh_L12_L24_indep.h5", dev, args.batch_size, args.flush_every)


if __name__ == "__main__":
    main()
