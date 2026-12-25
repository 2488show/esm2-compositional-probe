"""Decoupled ProtT5-XL-U50 encoder embedding extraction module (Stage 9).

Strictly does NOT modify embed.py or config.py.
Output HDF5 schema is 100% compatible with embed.load_h5_aligned:
  - datasets: accessions (utf-8 str), layer_{L} (float32, N x 1024)
  - attrs: repo, revision, actual_sha, pooling, random_init, max_len, hidden_size, dtype, tokenizer_legacy

Key T5 details:
  - T5Tokenizer with explicit legacy=True
  - Sequence uppercased, [UZOB] -> X, residues space-separated
  - Trailing </s> only (NO <cls>); runtime assertion len(non_pad_tokens) == len(seq) + 1
  - output_hidden_states=True returns 25 tensors (0..24);
    hidden_states[24] INCLUDES final_layer_norm, while hidden_states[1..23] DO NOT.
  - Supports --shuffled (B3, rng seed 42 preserving exact AA Counter) and --random-init (B5)
    and --truncate-layer K (Tier 1 forward truncation with parity assertion).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

import config_models as cm

_RARE_RE = re.compile(r"[UZOB]")


def preprocess_t5_sequence(seq: str) -> str:
    """Uppercase, map U/Z/O/B -> X, and space-separate individual residues."""
    s = _RARE_RE.sub("X", str(seq).upper())
    return " ".join(s)


def shuffle_sequences_b3(seqs: list[str], seed: int = 42) -> list[str]:
    """Exact same composition-preserving shuffle rule as scripts/prep_b3.py (seed=42)."""
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for s_raw in seqs:
        s = str(s_raw).upper()
        arr = list(s)
        cand = s
        for _ in range(10):
            rng.shuffle(arr)
            cand = "".join(arr)
            if cand != s:
                break
        assert Counter(cand) == Counter(s), "B3 shuffle broke amino-acid composition!"
        assert cand != s, "B3 shuffle produced identical sequence!"
        out.append(cand)
    return out


@torch.no_grad()
def pool_t5_layer(
    h: torch.Tensor,
    attn_mask: torch.Tensor,
    seq_lens: list[int],
    eos_token_id: int | None = None,
    input_ids: torch.Tensor | None = None,
) -> np.ndarray:
    """Mean-pool true residue tokens only, strictly excluding trailing </s> and <pad>.

    Returns float32 numpy array of shape (B, H).
    """
    B, T, H = h.shape
    device = h.device
    assert B == len(seq_lens), f"Batch size mismatch: {B} vs {len(seq_lens)}"
    mask = attn_mask.clone()
    eos_idx = attn_mask.sum(1) - 1  # position of trailing </s>
    if eos_token_id is not None and input_ids is not None:
        for i in range(B):
            ei = int(eos_idx[i].item())
            assert int(input_ids[i, ei].item()) == eos_token_id, (
                f"Expected </s> ({eos_token_id}) at index {ei}, got {int(input_ids[i, ei].item())}"
            )
    mask[torch.arange(B, device=device), eos_idx] = 0
    valid_counts = mask.sum(1)
    for i, sl in enumerate(seq_lens):
        vc = int(valid_counts[i].item())
        assert vc == sl, f"T5 pooled token count mismatch: valid={vc} != len(seq)={sl}"
    m = mask.unsqueeze(-1).to(h.dtype)
    denom = m.sum(1).clamp(min=1)
    out = (h * m).sum(1) / denom
    return out.float().cpu().numpy()


def load_t5_encoder(
    repo: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    dtype: torch.dtype = torch.float32,
    random_init: bool = False,
    random_seed: int = 42,
    verify_sha: bool = True,
    local_files_only: bool = False,
):
    """Load T5Tokenizer (legacy=True) and T5EncoderModel with strict revision SHA verification."""
    from huggingface_hub import HfApi
    from transformers import T5Config, T5EncoderModel, T5Tokenizer

    repo = repo or cm.PROTT5_MODEL["repo"]
    revision = revision or cm.PROTT5_MODEL["revision"]
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if verify_sha and not local_files_only:
        actual_sha = HfApi().model_info(repo).sha
        assert actual_sha == revision, f"ProtT5 SHA mismatch: actual={actual_sha} != expected={revision}"
    else:
        actual_sha = revision

    tok = T5Tokenizer.from_pretrained(
        repo, revision=revision, legacy=True, local_files_only=local_files_only, do_lower_case=False
    )
    if random_init:
        cfg = T5Config.from_pretrained(repo, revision=revision, local_files_only=local_files_only)
        torch.manual_seed(random_seed)
        model = T5EncoderModel(cfg).to(dtype=dtype)
        # Assert random init weights differ from pretrained checkpoint
        ref = T5EncoderModel.from_pretrained(repo, revision=revision, local_files_only=local_files_only)
        wq_rand = model.encoder.block[0].layer[0].SelfAttention.q.weight.detach().float()
        wq_ref = ref.encoder.block[0].layer[0].SelfAttention.q.weight.detach().float()
        assert not torch.allclose(wq_rand, wq_ref), "Random-init ProtT5 weights match pretrained!"
        del ref
        print("[OK] Verified B5 random-init ProtT5 weights != pretrained weights")
    else:
        model = T5EncoderModel.from_pretrained(repo, revision=revision, local_files_only=local_files_only)
        model = model.to(dtype=dtype)

    model = model.to(device).eval()
    return model, tok, actual_sha, device


@torch.no_grad()
def truncate_t5_encoder(model, target_layer: int, sample_enc: dict[str, torch.Tensor]) -> float:
    """Truncate T5 encoder in-place to output hidden_states[target_layer] and verify parity.

    Note: In T5EncoderModel, hidden_states[0] is embed_tokens output,
    hidden_states[1..23] are encoder.block outputs WITHOUT final_layer_norm,
    and hidden_states[24] IS passed through final_layer_norm.
    """
    num_layers = int(model.config.num_layers)
    assert 0 <= target_layer <= num_layers, f"Layer out of range: {target_layer} (0..{num_layers})"
    ref_hs = model(**sample_enc, output_hidden_states=True).hidden_states[target_layer].detach().clone()

    if target_layer == 0:
        trunc_hs = model.encoder.embed_tokens(sample_enc["input_ids"])
        # Mark embedding-only mode via attribute
        model._t5_embed_only = True
    else:
        model._t5_embed_only = False
        if target_layer < num_layers:
            model.encoder.block = model.encoder.block[:target_layer]
            model.encoder.final_layer_norm = torch.nn.Identity()
        out = model(**sample_enc, output_hidden_states=False)
        trunc_hs = out.last_hidden_state

    diff = float((ref_hs.float() - trunc_hs.float()).abs().max().item())
    assert diff < 1e-4, f"ProtT5 truncation parity failed at L{target_layer}: max_abs_diff={diff:.3e}"
    print(f"[TRUNC] ProtT5 truncated to L{target_layer}/{num_layers} | final_norm={'ON' if target_layer==num_layers else 'OFF'} | max_abs_diff={diff:.3e}")
    return diff


def _select_dtype(dtype_str: str) -> torch.dtype:
    mapping = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16}
    assert dtype_str in mapping, f"Unsupported dtype: {dtype_str}"
    return mapping[dtype_str]


def _default_batch_size(max_seq_len: int, device: str, requested: int | None) -> int:
    if requested is not None and requested > 0:
        return requested
    if device == "cuda":
        return max(1, min(16, 4096 // max(1, max_seq_len + 1)))
    if device == "mps":
        if max_seq_len > 600:
            return 1
        if max_seq_len > 300:
            return 2
        return 4
    return 2


def extract_t5_to_h5(
    input_tsv: str | Path,
    out_h5: str | Path,
    layers: list[int] | None = None,
    repo: str | None = None,
    revision: str | None = None,
    max_len: int = 1024,
    batch_size: int | None = None,
    flush_every: int = 256,
    dtype_str: str = "float32",
    random_init: bool = False,
    random_seed: int = 42,
    shuffled: bool = False,
    shuffled_tsv: str | Path | None = None,
    truncate_layer: int | None = None,
    device: str | None = None,
    verify_sha: bool = True,
    local_files_only: bool = False,
    meta_out: str | Path | None = None,
) -> dict[str, object]:
    """Extract ProtT5-XL mean-pooled embeddings to an HDF5 file compatible with embed.load_h5_aligned."""
    t0 = time.time()
    repo = repo or cm.PROTT5_MODEL["repo"]
    revision = revision or cm.PROTT5_MODEL["revision"]
    layers = list(layers) if layers is not None else list(cm.T5_LAYER_GRID)
    if truncate_layer is not None:
        assert truncate_layer == max(layers), f"truncate_layer={truncate_layer} must equal max(layers)={max(layers)}, got {layers}"

    input_tsv = Path(input_tsv)
    out_h5 = Path(out_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_tsv, sep="\t")
    assert {"accession", "sequence"}.issubset(df.columns), f"Missing columns in {input_tsv}: {df.columns}"
    assert df["accession"].is_unique, f"Duplicate accessions in {input_tsv}!"
    orig_seqs = df["sequence"].astype(str).str.upper().tolist()

    if shuffled:
        if shuffled_tsv is not None and Path(shuffled_tsv).is_file():
            sdf = pd.read_csv(shuffled_tsv, sep="\t")
            assert list(sdf["accession"]) == list(df["accession"]), "shuffled_tsv accession order mismatch!"
            use_seqs = sdf["sequence"].astype(str).str.upper().tolist()
            for o, s in zip(orig_seqs, use_seqs):
                assert Counter(o) == Counter(s) and o != s, "shuffled_tsv failed exact composition/diff check!"
            print(f"[INFO] Loaded verified B3 shuffled sequences from {shuffled_tsv} ({len(use_seqs)} seqs)")
        else:
            use_seqs = shuffle_sequences_b3(orig_seqs, seed=42)
            print(f"[INFO] Generated B3 shuffled sequences with seed=42 ({len(use_seqs)} seqs)")
        df = df.copy()
        df["sequence"] = use_seqs
    else:
        df = df.copy()
        df["sequence"] = orig_seqs

    df["length"] = df["sequence"].str.len()
    assert int(df["length"].max()) <= max_len - 1, f"Sequence exceeds max_len-1 ({max_len-1}): {df['length'].max()}"

    dtype = _select_dtype(dtype_str)
    model, tok, actual_sha, device = load_t5_encoder(
        repo=repo,
        revision=revision,
        device=device,
        dtype=dtype,
        random_init=random_init,
        random_seed=random_seed,
        verify_sha=verify_sha,
        local_files_only=local_files_only,
    )
    hidden_size = int(model.config.d_model)
    num_layers = int(model.config.num_layers)
    assert hidden_size == 1024, f"Unexpected ProtT5 d_model: {hidden_size}"
    for L in layers:
        assert 0 <= L <= num_layers, f"Layer out of bounds: {L}"

    print(
        f"[INFO] ProtT5={repo} rev={revision[:8]} device={device} dtype={dtype_str} "
        f"layers={layers} shuffled={shuffled} random_init={random_init} truncate={truncate_layer}"
    )

    # Check existing resume progress
    done: set[str] = set()
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(out_h5, "a") as f:
        if "accessions" in f:
            raw_accs = f["accessions"][:]
            done = {a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in raw_accs}
        else:
            f.create_dataset("accessions", shape=(0,), maxshape=(None,), dtype=str_dt, chunks=True)
            for L in layers:
                f.create_dataset(
                    f"layer_{L}",
                    shape=(0, hidden_size),
                    maxshape=(None, hidden_size),
                    dtype="float32",
                    chunks=(min(256, max(1, len(df))), hidden_size),
                )
            f.attrs["repo"] = repo
            f.attrs["revision"] = revision
            f.attrs["actual_sha"] = actual_sha
            f.attrs["pooling"] = "mean"
            f.attrs["random_init"] = bool(random_init)
            f.attrs["shuffled"] = bool(shuffled)
            f.attrs["max_len"] = int(max_len)
            f.attrs["hidden_size"] = hidden_size
            f.attrs["dtype"] = dtype_str
            f.attrs["tokenizer_legacy"] = True
            f.attrs["device"] = device

    todo = df[~df["accession"].isin(done)].sort_values("length", ascending=False).reset_index(drop=True)
    print(f"[INFO] Target={len(df)} cached={len(done)} todo={len(todo)}")

    trunc_diff = None
    if truncate_layer is not None and len(todo) > 0:
        s0_txt = preprocess_t5_sequence(todo.iloc[0]["sequence"][: min(120, int(todo.iloc[0]["length"]))])
        s0_enc = {k: v.to(device) for k, v in tok([s0_txt], return_tensors="pt", padding=True, truncation=True, max_length=max_len).items()}
        trunc_diff = truncate_t5_encoder(model, truncate_layer, s0_enc)
        with h5py.File(out_h5, "a") as f:
            f.attrs["trunc_max_abs_diff"] = float(trunc_diff)

    def _flush(buf_accs: list[str], buf_vecs: dict[int, list[np.ndarray]]) -> None:
        if not buf_accs:
            return
        n_new = len(buf_accs)
        with h5py.File(out_h5, "a") as f:
            old_n = f["accessions"].shape[0]
            f["accessions"].resize((old_n + n_new,))
            f["accessions"][old_n : old_n + n_new] = np.array(buf_accs, dtype=object)
            for L in layers:
                arr = np.concatenate(buf_vecs[L], axis=0).astype(np.float32)
                f[f"layer_{L}"].resize((old_n + n_new, hidden_size))
                f[f"layer_{L}"][old_n : old_n + n_new, :] = arr
            f.flush()
        buf_accs.clear()
        for L in layers:
            buf_vecs[L].clear()

    buf_accs: list[str] = []
    buf_vecs: dict[int, list[np.ndarray]] = {L: [] for L in layers}
    checked_last_hs = False
    i = 0
    n_todo = len(todo)
    last_log = 0
    cur_bs_override: int | None = batch_size

    with torch.no_grad():
        while i < n_todo:
            max_l = int(todo.iloc[i]["length"])
            bs = _default_batch_size(max_l, device, cur_bs_override)
            chunk = todo.iloc[i : i + bs]
            seqs = chunk["sequence"].tolist()
            seq_lens = [len(s) for s in seqs]
            accs = chunk["accession"].tolist()
            txts = [preprocess_t5_sequence(s) for s in seqs]

            enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=max_len, add_special_tokens=True)
            for sl, ids in zip(seq_lens, enc["input_ids"]):
                n_tok = int((ids != tok.pad_token_id).sum())
                assert n_tok == sl + 1, f"T5 tokenization error: len={sl} n_tok={n_tok} (expected {sl+1})"
            enc_d = {k: v.to(device) for k, v in enc.items()}

            try:
                if truncate_layer is not None:
                    if getattr(model, "_t5_embed_only", False):
                        h_out = model.encoder.embed_tokens(enc_d["input_ids"])
                        vec = pool_t5_layer(h_out, enc_d["attention_mask"], seq_lens, eos_token_id=tok.eos_token_id, input_ids=enc_d["input_ids"])
                        assert vec.shape == (len(seqs), hidden_size)
                        assert not np.isnan(vec).any(), f"NaN in layer {truncate_layer}!"
                        assert not (vec == 0).all(axis=1).any(), f"All-zero row in layer {truncate_layer}!"
                        batch_res = {truncate_layer: vec}
                        del h_out
                    elif len(layers) == 1:
                        h_out = model(**enc_d, output_hidden_states=False).last_hidden_state
                        vec = pool_t5_layer(h_out, enc_d["attention_mask"], seq_lens, eos_token_id=tok.eos_token_id, input_ids=enc_d["input_ids"])
                        assert vec.shape == (len(seqs), hidden_size)
                        assert not np.isnan(vec).any(), f"NaN in layer {truncate_layer}!"
                        assert not (vec == 0).all(axis=1).any(), f"All-zero row in layer {truncate_layer}!"
                        batch_res = {truncate_layer: vec}
                        del h_out
                    else:
                        out = model(**enc_d, output_hidden_states=True)
                        hs = out.hidden_states
                        batch_res = {}
                        for L in layers:
                            vec = pool_t5_layer(hs[L], enc_d["attention_mask"], seq_lens, eos_token_id=tok.eos_token_id, input_ids=enc_d["input_ids"])
                            assert vec.shape == (len(seqs), hidden_size)
                            assert not np.isnan(vec).any(), f"NaN in layer {L}!"
                            assert not (vec == 0).all(axis=1).any(), f"All-zero row in layer {L}!"
                            batch_res[L] = vec
                        del out, hs
                else:
                    out = model(**enc_d, output_hidden_states=True)
                    hs = out.hidden_states
                    assert len(hs) == num_layers + 1, f"Expected {num_layers+1} hidden_states, got {len(hs)}"
                    if not checked_last_hs:
                        assert torch.allclose(hs[-1].float(), out.last_hidden_state.float(), atol=1e-5), "hs[-1] != last_hidden_state!"
                        checked_last_hs = True
                    batch_res = {}
                    for L in layers:
                        vec = pool_t5_layer(hs[L], enc_d["attention_mask"], seq_lens, eos_token_id=tok.eos_token_id, input_ids=enc_d["input_ids"])
                        assert vec.shape == (len(seqs), hidden_size)
                        assert not np.isnan(vec).any(), f"NaN in layer {L}!"
                        assert not (vec == 0).all(axis=1).any(), f"All-zero row in layer {L}!"
                        batch_res[L] = vec
                    del out, hs
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower() and not isinstance(e, torch.cuda.OutOfMemoryError):
                    raise
                if device == "cuda":
                    torch.cuda.empty_cache()
                elif device == "mps":
                    torch.mps.empty_cache()
                if bs <= 1:
                    raise
                cur_bs_override = max(1, bs // 2)
                print(f"[WARN] OOM at i={i}, max_l={max_l} -> lowering batch_size={cur_bs_override}")
                continue

            buf_accs.extend(accs)
            for L in layers:
                buf_vecs[L].append(batch_res[L])
            i += len(chunk)

            if len(buf_accs) >= flush_every:
                _flush(buf_accs, buf_vecs)
                if device == "mps":
                    torch.mps.empty_cache()

            if (i - last_log) >= 50 or i == n_todo:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0.0
                print(f"[PROG] {len(done)+i}/{len(df)} ({(len(done)+i)/len(df):.1%}) | rate={rate:.2f} seq/s | elapsed={elapsed:.1f}s")
                last_log = i

    _flush(buf_accs, buf_vecs)

    # Final full validation
    with h5py.File(out_h5, "r") as f:
        saved_accs = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
        assert len(saved_accs) == len(df) and len(set(saved_accs)) == len(df)
        assert set(saved_accs) == set(df["accession"].tolist())
        for L in layers:
            arr = f[f"layer_{L}"][:]
            assert arr.shape == (len(df), hidden_size)
            assert not np.isnan(arr).any()
            assert not (arr == 0).all(axis=1).any()

    elapsed_s = float(time.time() - t0)
    summary = {
        "input_tsv": str(input_tsv),
        "out_h5": str(out_h5),
        "repo": repo,
        "revision": revision,
        "actual_sha": actual_sha,
        "layers": layers,
        "pooling": "mean",
        "random_init": bool(random_init),
        "shuffled": bool(shuffled),
        "truncate_layer": truncate_layer,
        "trunc_max_abs_diff": trunc_diff,
        "n_sequences": int(len(df)),
        "hidden_size": hidden_size,
        "device": device,
        "dtype": dtype_str,
        "tokenizer_legacy": True,
        "elapsed_sec": round(elapsed_s, 2),
        "rate_seq_per_sec": round(float(n_todo) / elapsed_s if elapsed_s > 0 else 0.0, 3),
    }
    if meta_out:
        Path(meta_out).parent.mkdir(parents=True, exist_ok=True)
        Path(meta_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Verified {out_h5} | {len(df)} x {hidden_size} x {len(layers)} layers | {elapsed_s:.1f}s ({summary['rate_seq_per_sec']:.2f} seq/s)")
    return summary


def _cli() -> None:
    ap = argparse.ArgumentParser(description="ProtT5-XL-U50 embedding extraction CLI (Stage 9)")
    ap.add_argument("--input-tsv", required=True)
    ap.add_argument("--out-h5", required=True)
    ap.add_argument("--layers", default=",".join(str(x) for x in cm.T5_LAYER_GRID))
    ap.add_argument("--repo", default=cm.PROTT5_MODEL["repo"])
    ap.add_argument("--revision", default=cm.PROTT5_MODEL["revision"])
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--flush-every", type=int, default=256)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--random-seed", type=int, default=42)
    ap.add_argument("--shuffled", action="store_true")
    ap.add_argument("--shuffled-tsv", default=None)
    ap.add_argument("--truncate-layer", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-verify-sha", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--meta-out", default=None)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
    extract_t5_to_h5(
        input_tsv=args.input_tsv,
        out_h5=args.out_h5,
        layers=layers,
        repo=args.repo,
        revision=args.revision,
        max_len=args.max_len,
        batch_size=args.batch_size,
        flush_every=args.flush_every,
        dtype_str=args.dtype,
        random_init=args.random_init,
        random_seed=args.random_seed,
        shuffled=args.shuffled,
        shuffled_tsv=args.shuffled_tsv,
        truncate_layer=args.truncate_layer,
        device=args.device,
        verify_sha=not args.no_verify_sha,
        local_files_only=args.local_files_only,
        meta_out=args.meta_out,
    )


if __name__ == "__main__":
    _cli()
