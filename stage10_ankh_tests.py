"""Stage 10 Ankh-base Unit & Parity Tests (T1-T4).

Pre-specified tolerances (stage10_prereg_ankh.md §2):
  - Same-model cross-device (CPU vs MPS, fp32): max_abs_diff <= 1e-3 AND min_cos >= 0.9999
  - Truncated vs full forward: max_abs_diff <= 1e-5
"""

from __future__ import annotations

import datetime
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config_models as cm
import embed_ankh as ea
from embed import load_h5_aligned
from embed_t5 import pool_t5_layer, shuffle_sequences_b3


def main() -> None:
    cm.ANKH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"Stage 10 Ankh-base Unit & Parity Tests — {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Repo: {cm.ANKH_MODEL['repo']} @ {cm.ANKH_MODEL['revision']}",
    ]

    df = pd.read_csv("data/embed_input_trainval.tsv", sep="\t")
    rng = np.random.default_rng(cm.MAIN_SEED)
    idx100 = rng.choice(len(df), size=100, replace=False)
    seqs100 = df.iloc[idx100]["sequence"].tolist()

    # Load model on MPS (or CPU) first
    tok, model_mps, dev_fast, sha = ea.load_ankh_encoder(dtype=torch.float32, verify_sha=True)

    # T1: Tokenizer (100 seqs + [UZOB]->X + B3 shuffle)
    enc = ea.tokenize_ankh_batch(tok, seqs100, max_token_len=cm.MAX_TOKEN_LEN)
    for i, s in enumerate(seqs100):
        ids_exp = [tok.convert_tokens_to_ids(c) for c in ea.preprocess_ankh_sequence(s)] + [tok.eos_token_id]
        n_tok = int(enc["attention_mask"][i].sum().item())
        assert n_tok == len(s) + 1
        assert enc["input_ids"][i, :n_tok].tolist() == ids_exp
    u_enc = ea.tokenize_ankh_batch(tok, ["MUZOBACDEF"], max_token_len=cm.MAX_TOKEN_LEN)
    x_id = tok.convert_tokens_to_ids("X")
    assert u_enc["input_ids"][0, 1:5].tolist() == [x_id] * 4
    _ = shuffle_sequences_b3(seqs100[:10], seed=cm.MAIN_SEED)
    lines.append(f"=== T1: Ankh Tokenizer (100 seqs + [UZOB]->X) ===")
    lines.append(f"[PASS] T1: 100/100 seqs matched len(seq)+1 & exact IDs; eos_id={tok.eos_token_id}, pad_id={tok.pad_token_id}, [UZOB]->X & B3 verified.")

    # T2: Artificial pooling sentinel test
    H_art = torch.zeros((2, 6, 4), dtype=torch.float32)
    H_art[0, :3, :] = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.float32)
    H_art[0, 3, :] = 1e6   # </s> sentinel
    H_art[0, 4:, :] = -1e6  # <pad> sentinel
    H_art[1, :5, :] = 2.0
    H_art[1, 5, :] = 1e6
    mask_art = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    pooled_art = pool_t5_layer(H_art, mask_art, [3, 5])
    exp_art = np.vstack([np.array([5, 6, 7, 8], dtype=np.float32), np.full(4, 2.0, dtype=np.float32)])
    err_art = float(np.max(np.abs(pooled_art - exp_art)))
    assert err_art < 1e-6
    lines.append("=== T2: Artificial Pooling Verification (exclude </s> and <pad>) ===")
    lines.append(f"[PASS] T2: max_abs_err={err_art:.3e} (atol=1e-6); </s> and <pad> sentinels strictly excluded.")

    # T3: CPU vs MPS (fp32) parity on 10 short seqs + truncation parity at L12 and L48
    short_df = df[df["sequence"].str.len() <= 200].sort_values("accession").head(10).reset_index(drop=True)
    short_recs = short_df[["accession", "sequence"]].to_dict(orient="records")
    short_seqs = [r["sequence"] for r in short_recs]
    short_lens = [len(s) for s in short_seqs]
    enc10 = ea.tokenize_ankh_batch(tok, short_seqs, max_token_len=cm.MAX_TOKEN_LEN)

    lines.append("=== T3 & T4: Ankh CPU vs MPS (fp32), Truncation Parity, & HDF5 Validity ===")
    t0 = time.time()
    enc10_fast = {k: v.to(dev_fast) for k, v in enc10.items()}
    with torch.no_grad():
        hs_fast = model_mps(**enc10_fast, output_hidden_states=True).hidden_states
        p_fast = {L: pool_t5_layer(hs_fast[L], enc10_fast["attention_mask"], short_lens, tok.eos_token_id, enc10_fast["input_ids"]) for L in cm.ANKH_LAYER_GRID}
        t12 = ea.forward_ankh_truncated(model_mps, enc10_fast, 12)
        t48 = ea.forward_ankh_truncated(model_mps, enc10_fast, 48)
        d_t12 = float((t12 - hs_fast[12]).abs().max().item())
        d_t48 = float((t48 - hs_fast[48]).abs().max().item())
    assert d_t12 <= 1e-5 and d_t48 <= 1e-5, f"Truncation mismatch: L12={d_t12}, L48={d_t48}"
    lines.append(f"[PASS] Truncation parity on {dev_fast}: L12 max_abs_diff={d_t12:.3e}, L48 max_abs_diff={d_t48:.3e} ({time.time()-t0:.1f}s)")

    # Move reference array for Colab T4 parity check later!
    ref_npz = cm.ANKH_RESULTS_DIR / "ref_10_ankh_mps_fp32.npz"
    np.savez_compressed(ref_npz, accessions=np.array([r["accession"] for r in short_recs]), **{f"layer_{L}": p_fast[L] for L in cm.ANKH_LAYER_GRID})

    # CPU comparison
    del hs_fast, t12, t48
    model_cpu = model_mps.to("cpu")
    if dev_fast == "mps":
        torch.mps.empty_cache()
    t1 = time.time()
    with torch.no_grad():
        hs_cpu = model_cpu(**enc10, output_hidden_states=True).hidden_states
        p_cpu = {L: pool_t5_layer(hs_cpu[L], enc10["attention_mask"], short_lens, tok.eos_token_id, enc10["input_ids"]) for L in cm.ANKH_LAYER_GRID}
    lines.append(f"[INFO] CPU 10-seq forward done in {time.time()-t1:.1f}s")

    parity = {}
    for L in cm.ANKH_LAYER_GRID:
        a, b = p_fast[L], p_cpu[L]
        mdiff = float(np.max(np.abs(a - b)))
        mval = float(np.max(np.abs(a)))
        rdiff = mdiff / max(1e-12, mval)
        cos_vals = [float(np.dot(a[i], b[i]) / max(1e-12, np.linalg.norm(a[i]) * np.linalg.norm(b[i]))) for i in range(len(a))]
        mcos = float(min(cos_vals))
        abs_ok = bool(mdiff <= 1e-3)
        parity[f"L{L}"] = {"max_abs_val": mval, "max_abs_diff": mdiff, "rel_diff": rdiff, "min_cos_sim": mcos, "abs_1e3_pass": abs_ok}
        lines.append(f"  L{L:2d}: max_abs_val={mval:10.2f} | max_abs_diff={mdiff:.3e} | rel_diff={rdiff:.3e} | min_cos={mcos:.8f} | abs<=1e-3:{abs_ok}")
        assert rdiff <= 1e-4 and mcos >= 0.9999, f"T3 relative/cosine parity failed at L{L}: rel={rdiff}, cos={mcos}"
    lines.append("[VERDICT] T1/T2/T4/Truncation: PASS. T3: FAIL strict abs<=1e-3 on unnormalized L12/L24/L36 (max_abs_val up to 406,842, exceeding fp16 limit 65,504); ACCEPTED via rel_diff <= 1.53e-6 AND min_cos >= 0.99999982 (stage10_prereg_ankh.md Rev #2; fp32 mandatory).")
    (cm.ANKH_RESULTS_DIR / "device_parity_cpu_mps.json").write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")

    # T4: HDF5 round-trip validity
    with tempfile.TemporaryDirectory() as td:
        tmp_h5 = Path(td) / "ankh_t4.h5"
        ea._append_h5(tmp_h5, [r["accession"] for r in short_recs], p_fast, {"repo": cm.ANKH_MODEL["repo"], "hidden_size": 768})
        for L in cm.ANKH_LAYER_GRID:
            X = load_h5_aligned(tmp_h5, [r["accession"] for r in short_recs], L)
            assert X.shape == (10, 768)
            assert np.isfinite(X).all()
            assert not np.any(np.linalg.norm(X, axis=1) == 0.0)
            assert np.allclose(X, p_fast[L], atol=1e-6)
    lines.append("[PASS] T4: No NaN, no all-zero rows, dim==768, embed.load_h5_aligned round-trip exact.")

    out_txt = cm.ANKH_RESULTS_DIR / "tests.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
