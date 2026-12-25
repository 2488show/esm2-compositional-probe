"""Decoupled Ankh-base encoder embedding extraction module (Stage 10).

Strictly does NOT modify embed.py or config.py.
Output HDF5 schema is 100% compatible with embed.load_h5_aligned:
  - datasets: accessions (utf-8 str), layer_{L} (float32, N x 768)
  - attrs: repo, revision, actual_sha, pooling, random_init, max_len, hidden_size, dtype

Key Ankh details (ElnaggarLab/ankh-base @ d99cb6b966530dfc2ae96bc69d9255c2a07308b0):
  - T5EncoderModel, num_layers = 48 (hidden_states has 49 tensors: 0..48), hidden_size = 768.
  - hidden_states[48] INCLUDES final_layer_norm; hidden_states[1..47] DO NOT.
  - Official Ankh tokenization: uppercase, [UZOB] -> X, pass list(seq) with is_split_into_words=True.
  - Trailing </s> only (NO <cls>); runtime assertion len(non_pad_tokens) == len(seq) + 1.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

import config_models as cm
from embed_t5 import pool_t5_layer, shuffle_sequences_b3

_RARE_RE = re.compile(r"[UZOB]")


def preprocess_ankh_sequence(seq: str) -> list[str]:
    """Uppercase, map U/Z/O/B -> X, return list of single-character amino-acid tokens."""
    s = _RARE_RE.sub("X", str(seq).upper())
    return list(s)


def load_ankh_encoder(
    repo: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    dtype: torch.dtype = torch.float32,
    verify_sha: bool = True,
    local_files_only: bool = False,
):
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import PreTrainedTokenizerFast, T5EncoderModel

    repo = repo or cm.ANKH_MODEL["repo"]
    revision = revision or cm.ANKH_MODEL["revision"]
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if verify_sha and not local_files_only:
        actual_sha = HfApi().model_info(repo).sha
        assert actual_sha == revision, f"Ankh SHA mismatch: actual={actual_sha} != expected={revision}"
    else:
        actual_sha = revision

    tok_file = hf_hub_download(repo, "tokenizer.json", revision=revision, local_files_only=local_files_only)
    tok = PreTrainedTokenizerFast(tokenizer_file=tok_file, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    model = T5EncoderModel.from_pretrained(
        repo, revision=revision, torch_dtype=dtype, local_files_only=local_files_only
    )
    model = model.eval().to(device)
    print(f"[INFO] Loaded Ankh {repo}@{actual_sha[:8]} on device={device} dtype={dtype} layers={len(model.encoder.block)} d={model.config.d_model}")
    return tok, model, device, actual_sha


def tokenize_ankh_batch(tok, seqs: list[str], max_token_len: int = cm.MAX_TOKEN_LEN):
    """Official Ankh batch tokenization via tokenizer.json (zero synthetic <unk> tokens, exact len(seq)+1)."""
    char_lists = [preprocess_ankh_sequence(s) for s in seqs]
    enc = tok(
        char_lists,
        add_special_tokens=True,
        is_split_into_words=True,
        padding=True,
        truncation=True,
        max_length=max_token_len,
        return_tensors="pt",
    )
    attn = enc["attention_mask"]
    unk_id = tok.unk_token_id
    for i, s in enumerate(seqs):
        n_tok = int(attn[i].sum().item())
        exp_tok = min(len(s) + 1, max_token_len)
        assert n_tok == exp_tok, f"Ankh token count mismatch for seq len {len(s)}: got {n_tok}, expected {exp_tok}"
        assert int(enc["input_ids"][i, n_tok - 1].item()) == tok.eos_token_id, "Expected trailing </s>"
        assert not bool((enc["input_ids"][i, :n_tok] == unk_id).any().item()), "Unexpected <unk> token in Ankh input!"
    return enc


@torch.no_grad()
def forward_ankh_truncated(model, enc_dev: dict, truncate_layer: int) -> torch.Tensor:
    """Run Ankh encoder strictly through block[:truncate_layer]. Applies final_layer_norm IFF truncate_layer == num_layers."""
    n_blocks = len(model.encoder.block)
    assert 0 <= truncate_layer <= n_blocks
    if truncate_layer == n_blocks:
        return model(input_ids=enc_dev["input_ids"], attention_mask=enc_dev["attention_mask"]).last_hidden_state
    orig_blocks = model.encoder.block
    orig_norm = model.encoder.final_layer_norm
    try:
        model.encoder.block = torch.nn.ModuleList(list(orig_blocks[:truncate_layer]))
        model.encoder.final_layer_norm = torch.nn.Identity()
        out = model(input_ids=enc_dev["input_ids"], attention_mask=enc_dev["attention_mask"]).last_hidden_state
    finally:
        model.encoder.block = orig_blocks
        model.encoder.final_layer_norm = orig_norm
    return out


def _read_existing_accessions(h5_path: Path) -> set[str]:
    if not h5_path.is_file():
        return set()
    with h5py.File(h5_path, "r") as hf:
        if "accessions" not in hf:
            return set()
        return {a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]}


def _append_h5(h5_path: Path, accs: list[str], layer_arrays: dict[int, np.ndarray], attrs: dict) -> None:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    dt_str = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "a") as hf:
        if "accessions" not in hf:
            hf.create_dataset("accessions", data=np.array(accs, dtype=object), maxshape=(None,), dtype=dt_str, chunks=True)
            for L, arr in layer_arrays.items():
                hf.create_dataset(
                    f"layer_{L}", data=arr.astype(np.float32),
                    maxshape=(None, arr.shape[1]), dtype=np.float32,
                    chunks=(min(128, max(1, len(arr))), arr.shape[1]),
                )
            for k, v in attrs.items():
                hf.attrs[k] = v
        else:
            ds_a = hf["accessions"]
            old = ds_a.shape[0]
            new = old + len(accs)
            ds_a.resize((new,))
            ds_a[old:new] = np.array(accs, dtype=object)
            for L, arr in layer_arrays.items():
                ds_l = hf[f"layer_{L}"]
                ds_l.resize((new, arr.shape[1]))
                ds_l[old:new] = arr.astype(np.float32)
        hf.flush()


@torch.no_grad()
def extract_ankh_to_h5(
    records: list[dict],
    out_h5: Path,
    layers: list[int],
    tok,
    model,
    device: str,
    actual_sha: str,
    batch_size: int = 8,
    shuffled: bool = False,
    truncate_layer: int | None = None,
    flush_every: int = 256,
    dtype_str: str = "float32",
) -> None:
    done = _read_existing_accessions(out_h5)
    todo = [r for r in records if r["accession"] not in done]
    print(f"[INFO] {out_h5.name}: total={len(records)} cached={len(done)} todo={len(todo)} layers={layers} bs={batch_size} shuffled={shuffled} trunc={truncate_layer}")
    if not todo:
        return

    # Sort by length for minimal padding
    todo = sorted(todo, key=lambda r: len(r["sequence"]))
    if shuffled:
        seqs_raw = [r["sequence"] for r in todo]
        seqs_proc = shuffle_sequences_b3(seqs_raw, seed=cm.MAIN_SEED)
        todo = [{"accession": r["accession"], "sequence": sq} for r, sq in zip(todo, seqs_proc)]

    attrs = {
        "repo": cm.ANKH_MODEL["repo"],
        "revision": cm.ANKH_MODEL["revision"],
        "actual_sha": actual_sha,
        "pooling": "mean",
        "random_init": False,
        "shuffled_b3": bool(shuffled),
        "max_len": cm.MAX_SEQ_LEN,
        "hidden_size": int(model.config.d_model),
        "dtype": dtype_str,
    }

    t0 = time.time()
    buf_accs: list[str] = []
    buf_layers: dict[int, list[np.ndarray]] = {L: [] for L in layers}
    n_done = 0

    for st in range(0, len(todo), batch_size):
        batch = todo[st : st + batch_size]
        b_accs = [r["accession"] for r in batch]
        b_seqs = [str(r["sequence"]) for r in batch]
        seq_lens = [min(len(s), cm.MAX_TOKEN_LEN - 1) for s in b_seqs]
        enc = tokenize_ankh_batch(tok, b_seqs, max_token_len=cm.MAX_TOKEN_LEN)
        enc_dev = {k: v.to(device) for k, v in enc.items()}

        if truncate_layer is not None and len(layers) == 1 and layers[0] == truncate_layer:
            hs_k = forward_ankh_truncated(model, enc_dev, truncate_layer)
            pooled = pool_t5_layer(hs_k, enc_dev["attention_mask"], seq_lens, eos_token_id=tok.eos_token_id, input_ids=enc_dev["input_ids"])
            assert np.isfinite(pooled).all(), f"Non-finite values at truncated L{truncate_layer}!"
            buf_layers[truncate_layer].append(pooled)
        else:
            out = model(input_ids=enc_dev["input_ids"], attention_mask=enc_dev["attention_mask"], output_hidden_states=True)
            hs = out.hidden_states
            for L in layers:
                pooled = pool_t5_layer(hs[L], enc_dev["attention_mask"], seq_lens, eos_token_id=tok.eos_token_id, input_ids=enc_dev["input_ids"])
                assert np.isfinite(pooled).all(), f"Non-finite values at Ankh L{L}!"
                buf_layers[L].append(pooled)
        buf_accs.extend(b_accs)
        n_done += len(batch)

        if len(buf_accs) >= flush_every or (st + batch_size >= len(todo)):
            cat_layers = {L: np.vstack(buf_layers[L]) for L in layers}
            _append_h5(out_h5, buf_accs, cat_layers, attrs)
            el = time.time() - t0
            print(f"[PROG] {out_h5.name}: {n_done}/{len(todo)} ({100*n_done/len(todo):.1f}%) | {n_done/max(1e-6, el):.2f} seq/s | elapsed={el:.1f}s", flush=True)
            buf_accs = []
            buf_layers = {L: [] for L in layers}

    print(f"[OK] Finished {out_h5.name} ({len(todo)} new seqs) in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Ankh-base embeddings to HDF5")
    ap.add_argument("--input-tsv", type=Path, required=True)
    ap.add_argument("--out-h5", type=Path, required=True)
    ap.add_argument("--layers", type=str, default="0,12,24,36,48")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp32")
    ap.add_argument("--shuffled", action="store_true")
    ap.add_argument("--truncate-layer", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-verify-sha", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input_tsv, sep="\t")
    if args.limit > 0:
        df = df.head(args.limit)
    records = df[["accession", "sequence"]].to_dict(orient="records")
    layers = [int(x) for x in args.layers.split(",")]
    dt = torch.float16 if args.dtype == "fp16" else torch.float32
    tok, model, device, sha = load_ankh_encoder(dtype=dt, verify_sha=not args.no_verify_sha)
    extract_ankh_to_h5(
        records, args.out_h5, layers, tok, model, device, sha,
        batch_size=args.batch_size, shuffled=args.shuffled,
        truncate_layer=args.truncate_layer, dtype_str=args.dtype,
    )


if __name__ == "__main__":
    main()
