"""Wave 2 validation-only surgery controls for ESM-2 650M (truncated L8, Apple M2 MPS / CPU / CUDA).

Never accesses test_AB. Reads strictly from trainval/val_holdout splits, Stage 5.5 surgery_manifest.tsv,
and results/stage5_probes/frozen_probes.joblib.

Control arms (all evaluated at frozen Layer 8 with B=2000 cluster bootstrap):
  1. B_v1_pos_sham_neither (n=500 Neither val): replace residues 1..L_sp with DEKRQNST (L_sp sampled from B V1 span lengths).
  2. B_v1_met1_only (n=496 B_only val): replace only residue 1 (M -> D; note count starting with M).
  3. B_v1_gs_real / B_v1_gs_sham (n=496 each): replace exact V1 real/sham positions with uncharged GSGSGS... filler.
  4. A_v1_gs_real / A_v1_gs_sham (n=413 each): replace exact V1 real/sham positions with uncharged GSGSGS... filler.
  5. A_v2_shuf_donor / B_v2_shuf_donor (n=497 each): insert composition-preserving shuffled real donor at exact same pos.

Also records 200-permutation mean selectivity for Stage 5 control tasks (A: 0.4831, B: 0.4842).

MPS OOM hygiene (16 GB Apple M2):
  - Set PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 before running.
  - Batch size = 1 for seq len > 500, <= 4 for len > 300, <= 8 otherwise.
  - torch.mps.empty_cache() every 20 batches.
  - Resumable HDF5 cache at cache/stage8_wave2/wave2_surgery_L8.h5.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import time
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

import config
from embed import _pool_layer
from experiment import (
    HYDROPHILIC,
    _hydro_fill,
    _merge_spans,
    boot_metrics,
    cluster_bootstrap_indices,
    load_dev_table,
    load_h5_aligned,
    parse_feature_spans,
)

OUT_DIR = config.RESULTS_DIR / "stage8_revision"
CACHE_DIR = config.CACHE_DIR / "stage8_wave2"
H5_PATH = CACHE_DIR / "wave2_surgery_L8.h5"
H5_MAIN = config.CACHE_DIR / "esm2_t33_650M_UR50D_08e4846e_len50-1022_mean_trainval.h5"
H5_SURG_S55 = config.SURGERY_CACHE_DIR / "esm2_650M_08e4846e_mean_surgery.h5"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
S5_PERM = config.RESULTS_DIR / "stage5_probes" / "permutation.csv"
S5_SEL = config.RESULTS_DIR / "stage5_probes" / "selectivity.csv"
S55_MANIFEST = config.DATA_DIR / "surgery_manifest.tsv"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def _gs_fill(length: int) -> str:
    return "".join("GS"[i % 2] for i in range(length))


def _apply_excision_and_sham_gs(seq: str, spans: list[tuple[int, int]]) -> tuple[str, str]:
    n = len(seq)
    merged = _merge_spans(spans)
    feat_mask = np.zeros(n, dtype=bool)
    for a, b in merged:
        feat_mask[a - 1 : b] = True
    L_feat = int(feat_mask.sum())
    nonfeat_idx = np.where(~feat_mask)[0]
    assert L_feat > 0 and len(nonfeat_idx) >= L_feat

    filler = _gs_fill(L_feat)
    real_chars = list(seq)
    for k, idx in enumerate(np.where(feat_mask)[0]):
        real_chars[idx] = filler[k]

    feat_center = float(np.where(feat_mask)[0].mean())
    dist_order = np.argsort(-np.abs(nonfeat_idx - feat_center))
    sham_pos = np.sort(nonfeat_idx[dist_order[:L_feat]])
    sham_chars = list(seq)
    for j, idx in enumerate(sham_pos):
        sham_chars[idx] = filler[j]

    return "".join(real_chars), "".join(sham_chars)


def _deranged_shuffle(seg: str, rng: np.random.Generator) -> str:
    chars = list(seg)
    orig = seg
    for _ in range(20):
        arr = chars.copy()
        rng.shuffle(arr)
        cand = "".join(arr)
        if cand != orig:
            return cand
    return "".join(reversed(chars))


def _parse_spans_from_note(note: str) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", note)]


def _parse_v2_note(note: str) -> tuple[str, int, int]:
    m = re.match(r"donor=([^,]+),pos=(\d+),ins_len=(\d+)", note.strip())
    assert m, f"Cannot parse V2 note: {note}"
    return m.group(1), int(m.group(2)), int(m.group(3))


def build_wave2_sequences() -> tuple[list[dict], pd.DataFrame, dict]:
    dev_df, splits = load_dev_table()
    va_set = set(splits["splits"]["main"]["val_holdout"])
    tr_set = set(splits["splits"]["main"]["trainval"])
    dev_by_acc = dev_df.set_index("accession")
    val_df = dev_df[dev_df["accession"].isin(va_set)].copy()
    train_df = dev_df[dev_df["accession"].isin(tr_set)].copy()
    manifest_s55 = pd.read_csv(S55_MANIFEST, sep="\t")
    rng = np.random.default_rng(config.MAIN_SEED + 802)

    records: list[dict] = []
    meta_rows: list[dict] = []

    def add(sid: str, orig_acc: str, arm: str, seq: str, note: str = "") -> None:
        assert len(seq) <= config.MAX_SEQ_LEN, f"len > 1022: {sid} ({len(seq)})"
        assert set(seq) <= AA, f"non-standard AA: {sid}"
        records.append({"accession": sid, "sequence": seq, "length": len(seq)})
        meta_rows.append({"wave2_id": sid, "orig_accession": orig_acc, "arm": arm, "new_len": len(seq), "note": note})

    # 1. B_v1_pos_sham_neither (n=500 Neither val, replace 1..L_sp with DEKRQNST)
    b_v1r = manifest_s55[(manifest_s55["probe"] == "B") & (manifest_s55["test_type"] == "V1_excision") & (manifest_s55["arm"] == "real")].sort_values("orig_accession")
    sp_lens = []
    for note in b_v1r["note"]:
        spans = _parse_spans_from_note(note)
        sp_lens.append(sum(b - a + 1 for a, b in _merge_spans(spans)))
    sp_lens_arr = np.array(sp_lens, dtype=int)
    neither_val = val_df[val_df["group"] == "Neither"].sort_values("accession")
    assert len(neither_val) == 500
    sampled_sp_lens = []
    for rec in neither_val.to_dict(orient="records"):
        acc = rec["accession"]
        seq = str(rec["sequence"]).upper()
        L_sp = int(sp_lens_arr[rng.integers(0, len(sp_lens_arr))])
        L_sp = min(L_sp, len(seq) - 1)
        sampled_sp_lens.append(L_sp)
        edited = _hydro_fill(L_sp, offset=0) + seq[L_sp:]
        add(f"{acc}__w2_Bv1_possham_neither", acc, "B_v1_pos_sham_neither", edited, f"L_sp={L_sp}")

    # 2. B_v1_met1_only (n=496 B_only val, replace residue 1 M -> D only)
    n_met1 = 0
    for row in b_v1r.to_dict(orient="records"):
        acc = row["orig_accession"]
        seq = str(dev_by_acc.loc[acc, "sequence"]).upper()
        if seq[0] == "M":
            n_met1 += 1
        edited = "D" + seq[1:]
        add(f"{acc}__w2_Bv1_met1", acc, "B_v1_met1_only", edited, f"orig_res1={seq[0]}")

    # 3 & 4. Uncharged GSGSGS... filler for A_v1 and B_v1 (exact same spans & sham positions)
    for probe in ("A", "B"):
        sub = manifest_s55[(manifest_s55["probe"] == probe) & (manifest_s55["test_type"] == "V1_excision") & (manifest_s55["arm"] == "real")].sort_values("orig_accession")
        for row in sub.to_dict(orient="records"):
            acc = row["orig_accession"]
            seq = str(dev_by_acc.loc[acc, "sequence"]).upper()
            spans = _parse_spans_from_note(row["note"])
            gs_real, gs_sham = _apply_excision_and_sham_gs(seq, spans)
            add(f"{acc}__w2_{probe}v1_gs_real", acc, f"{probe}_v1_gs_real", gs_real, f"spans={spans}")
            add(f"{acc}__w2_{probe}v1_gs_sham", acc, f"{probe}_v1_gs_sham", gs_sham, f"spans={spans}")

    # 5. Shuffled real donor at exact same insertion site for A_v2 and B_v2
    v2_donor_stats = {}
    for probe, col, key, mode in (
        ("A", "Transmembrane", "TRANSMEM", "mid"),
        ("B", "Signal peptide", "SIGNAL", "nterm"),
    ):
        sub = manifest_s55[(manifest_s55["probe"] == probe) & (manifest_s55["test_type"] == "V2_insertion") & (manifest_s55["arm"] == "real")].sort_values("orig_accession")
        # Build lookup of donor spans matching exact donor acc and ins_len
        donor_cache: dict[tuple[str, int], str] = {}
        matched_exact = 0
        fallback_len = 0
        for row in sub.to_dict(orient="records"):
            acc = row["orig_accession"]
            seq = str(dev_by_acc.loc[acc, "sequence"]).upper()
            d_acc, pos, ins_len = _parse_v2_note(row["note"])
            # Recover exact inserted segment from Stage 5.5 donor protein in trainval
            d_key = (d_acc, ins_len)
            if d_key not in donor_cache:
                d_seq = str(dev_by_acc.loc[d_acc, "sequence"]).upper()
                spans, _ = parse_feature_spans(dev_by_acc.loc[d_acc, col], key)
                found = None
                for a, b in spans:
                    if 1 <= a <= b <= len(d_seq):
                        seg = d_seq[a - 1 : b]
                        if mode == "nterm" and seg.startswith("M") and len(seg) > 1:
                            seg = seg[1:]
                        if len(seg) == ins_len:
                            found = seg
                            break
                if found is not None:
                    donor_cache[d_key] = found
                    matched_exact += 1
                else:
                    # Fallback if multiple spans; never expected
                    seg = d_seq[spans[0][0] - 1 : spans[0][1]]
                    if mode == "nterm" and seg.startswith("M") and len(seg) > 1:
                        seg = seg[1:]
                    assert len(seg) == ins_len, f"Donor len mismatch: {d_acc} {len(seg)} vs {ins_len}"
                    donor_cache[d_key] = seg
                    fallback_len += 1
            else:
                matched_exact += 1
            orig_seg = donor_cache[d_key]
            shuf_seg = _deranged_shuffle(orig_seg, rng)
            assert len(shuf_seg) == ins_len and sorted(shuf_seg) == sorted(orig_seg)
            edited = seq[:pos] + shuf_seg + seq[pos:]
            add(f"{acc}__w2_{probe}v2_shuf_donor", acc, f"{probe}_v2_shuf_donor", edited, f"donor={d_acc},pos={pos},ins_len={ins_len}")
        v2_donor_stats[probe] = {"n_pairs": len(sub), "matched_exact": matched_exact, "fallback": fallback_len}

    prep_stats = {
        "n_total_seqs": len(records),
        "B_v1_pos_sham_neither": {
            "n": 500,
            "L_sp_mean": round(float(np.mean(sampled_sp_lens)), 2),
            "L_sp_median": round(float(np.median(sampled_sp_lens)), 2),
            "L_sp_min": int(np.min(sampled_sp_lens)),
            "L_sp_max": int(np.max(sampled_sp_lens)),
        },
        "B_v1_met1_only": {"n": len(b_v1r), "n_orig_res1_M": n_met1},
        "A_v1_gs": {"n_pairs": int((manifest_s55["probe"].eq("A") & manifest_s55["test_type"].eq("V1_excision") & manifest_s55["arm"].eq("real")).sum())},
        "B_v1_gs": {"n_pairs": len(b_v1r)},
        "v2_shuf_donor": v2_donor_stats,
    }
    meta_df = pd.DataFrame(meta_rows)
    return records, meta_df, prep_stats


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _batch_size_for_len(max_len: int, device: str) -> int:
    if device == "cuda":
        return max(1, min(32, 12288 // max(1, max_len + 2)))
    if device == "mps":
        # Strict 16 GB Apple M2 safety cap
        if max_len > 500:
            return 1
        if max_len > 300:
            return 4
        return 8
    return 4


@torch.no_grad()
def extract_truncated_l8(records: list[dict]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    spec = config.ESM2_MODELS["650M"]
    repo, revision = spec["repo"], spec["revision"]
    target_layer = 8
    hidden_size = int(spec["hidden_size"])

    done_ids: set[str] = set()
    if H5_PATH.is_file():
        with h5py.File(H5_PATH, "r") as hf:
            if "accessions" in hf:
                done_ids = {a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]}

    todo = [r for r in records if r["accession"] not in done_ids]
    print(f"[INFO] Wave 2 HDF5: {H5_PATH} | total={len(records)} cached={len(done_ids)} todo={len(todo)} device={device}")
    if not todo:
        return

    actual_sha = HfApi().model_info(repo).sha
    assert actual_sha == revision, f"SHA mismatch: {actual_sha} != {revision}"
    print(f"[INFO] Loading {repo} @ {revision} (verified) ...")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision).eval()

    # Verify truncation equivalence against full 33-layer L8 on 2 short seqs
    sample_seqs = [todo[0]["sequence"][: min(120, len(todo[0]["sequence"]))]]
    enc_s = {k: v.to(device) for k, v in tok(sample_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024).items()}
    model = model.to(device).eval()
    ref_hs = model(**enc_s, output_hidden_states=True).hidden_states[target_layer].detach().clone()
    model.encoder.layer = model.encoder.layer[:target_layer]
    model.encoder.emb_layer_norm_after = None
    if device == "mps":
        torch.mps.empty_cache()
    trunc_hs = model(**enc_s, output_hidden_states=True).hidden_states[target_layer].detach()
    trunc_diff = float((trunc_hs - ref_hs).abs().max().item())
    print(f"[TRUNC] 650M L8/33 verified on {device}: max_abs_diff={trunc_diff:.3e} (atol=1e-6)")
    assert torch.allclose(trunc_hs, ref_hs, atol=1e-6), f"Truncation mismatch: {trunc_diff}"
    del ref_hs, trunc_hs, enc_s
    if device == "mps":
        torch.mps.empty_cache()

    # Sort by length for minimal padding
    todo_sorted = sorted(todo, key=lambda r: r["length"])
    batches: list[list[dict]] = []
    i = 0
    while i < len(todo_sorted):
        # Peek batch size based on longest seq in slice
        bs = _batch_size_for_len(todo_sorted[i]["length"], device)
        end = min(len(todo_sorted), i + bs)
        # Re-check against actual max length in slice
        actual_max = todo_sorted[end - 1]["length"]
        bs_safe = _batch_size_for_len(actual_max, device)
        end = min(len(todo_sorted), i + bs_safe)
        batches.append(todo_sorted[i:end])
        i = end

    # Open HDF5 appendably with extendable datasets
    t0 = time.time()
    n_done = 0
    mode = "a" if H5_PATH.is_file() else "w"
    with h5py.File(H5_PATH, mode) as hf:
        if "accessions" not in hf:
            dt = h5py.string_dtype(encoding="utf-8")
            hf.create_dataset("accessions", shape=(0,), maxshape=(None,), dtype=dt, chunks=(256,))
            hf.create_dataset("embeddings", shape=(0, 1, hidden_size), maxshape=(None, 1, hidden_size), dtype="float32", chunks=(128, 1, hidden_size))
            hf.attrs["layers"] = [target_layer]
            hf.attrs["pooling"] = "mean"
            hf.attrs["repo"] = repo
            hf.attrs["revision"] = revision
            hf.attrs["trunc_max_abs_diff"] = trunc_diff

        ds_acc = hf["accessions"]
        ds_emb = hf["embeddings"]

        for b_idx, batch in enumerate(batches, start=1):
            seqs = [r["sequence"] for r in batch]
            accs = [r["accession"] for r in batch]
            enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]
            # Assert exact token lengths
            for r, row_mask in zip(batch, attn_mask):
                assert int(row_mask.sum().item()) == r["length"] + 2, f"Token len mismatch for {r['accession']}"
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc_dev, output_hidden_states=True)
            hs = out.hidden_states[target_layer].detach().float().cpu()
            pooled = _pool_layer(hs, attn_mask, "mean").astype(np.float32)
            assert np.isfinite(pooled).all(), f"Non-finite embeddings in batch {b_idx}"

            n_prev = ds_acc.shape[0]
            n_new = n_prev + len(accs)
            ds_acc.resize((n_new,))
            ds_emb.resize((n_new, 1, hidden_size))
            ds_acc[n_prev:n_new] = accs
            ds_emb[n_prev:n_new, 0, :] = pooled
            n_done += len(accs)

            del out, hs, enc_dev
            if b_idx % 20 == 0:
                if device == "mps":
                    torch.mps.empty_cache()
                elif device == "cuda":
                    torch.cuda.empty_cache()
                hf.flush()
            if b_idx % 40 == 0 or n_done == len(todo):
                dt_s = time.time() - t0
                rate = n_done / max(dt_s, 1e-6)
                print(f"[PROG] Wave 2: {n_done}/{len(todo)} ({100*n_done/len(todo):.1f}%) | batch={b_idx}/{len(batches)} | rate={rate:.1f} seq/s | elapsed={dt_s:.1f}s")

    print(f"[OK] Extraction complete in {time.time() - t0:.1f}s -> {H5_PATH}")


def _load_w2_aligned(ids: list[str]) -> np.ndarray:
    with h5py.File(H5_PATH, "r") as hf:
        raw_accs = [a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]]
        idx_map = {a: i for i, a in enumerate(raw_accs)}
        embs = hf["embeddings"][:, 0, :]
    order = [idx_map[x] for x in ids]
    return embs[order].astype(np.float32)


def evaluate_wave2(meta_df: pd.DataFrame, prep_stats: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, splits = load_dev_table()
    va_set = set(splits["splits"]["main"]["val_holdout"])
    val_df = dev_df[dev_df["accession"].isin(va_set)].copy()
    frozen = joblib.load(S5_PROBES)
    neg_df = val_df[val_df["group"] == "Neither"].sort_values("accession")
    neg_accs = neg_df["accession"].tolist()
    neg_clu = neg_df["cluster_id"].to_numpy()
    clu_map = dev_df.set_index("accession")["cluster_id"].to_dict()

    # Load original embeddings at L8 for val_holdout
    X_neg_orig = load_h5_aligned(H5_MAIN, neg_accs, 8)
    s_neg_orig = {p: frozen[p]["pipe"].predict_proba(X_neg_orig)[:, 1] for p in ("A", "B")}

    def boot_pair(y, g, s_ref, s_alt):
        draws = cluster_bootstrap_indices(g, y, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
        auc_r = float(roc_auc_score(y, s_ref))
        auc_a = float(roc_auc_score(y, s_alt))
        br = boot_metrics(y, s_ref, draws)
        ba = boot_metrics(y, s_alt, draws)
        d = br - ba
        return {
            "orig_auroc": round(auc_r, 6),
            "edited_auroc": round(auc_a, 6),
            "edited_ci_low": round(float(np.percentile(ba, 2.5)), 6),
            "edited_ci_high": round(float(np.percentile(ba, 97.5)), 6),
            "delta_orig_minus_edited": round(auc_r - auc_a, 6),
            "delta_ci_low": round(float(np.percentile(d, 2.5)), 6),
            "delta_ci_high": round(float(np.percentile(d, 97.5)), 6),
        }

    rows = []

    # 1. B_v1_pos_sham_neither: compare edited Neither (as pseudo-positive) vs untouched Neither? No:
    # Replace 1..L_sp of Neither val with DEKRQNST, evaluate against real B_only val positives!
    # Also compute edited Neither mean predicted prob shift (delta score) and AUROC(B_only_val vs Neither_possham) vs AUROC(B_only_val vs Neither_orig).
    b_pos_df = val_df[val_df["group"] == "B_only"].sort_values("accession")
    b_pos_accs = b_pos_df["accession"].tolist()
    b_pos_clu = b_pos_df["cluster_id"].to_numpy()
    X_bpos_orig = load_h5_aligned(H5_MAIN, b_pos_accs, 8)
    s_bpos_orig = frozen["B"]["pipe"].predict_proba(X_bpos_orig)[:, 1]

    m_ps = meta_df[meta_df["arm"] == "B_v1_pos_sham_neither"].sort_values("orig_accession")
    assert m_ps["orig_accession"].tolist() == neg_accs
    X_neg_ps = _load_w2_aligned(m_ps["wave2_id"].tolist())
    s_neg_ps = frozen["B"]["pipe"].predict_proba(X_neg_ps)[:, 1]
    y_ps = np.concatenate([np.ones(len(b_pos_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
    g_ps = np.concatenate([b_pos_clu, neg_clu])
    res_ps = boot_pair(y_ps, g_ps, np.concatenate([s_bpos_orig, s_neg_orig["B"]]), np.concatenate([s_bpos_orig, s_neg_ps]))
    # Also check direct discriminability of edited Neither vs untouched Neither (tests position+hydrophilic artifact alone)
    y_art = np.concatenate([np.ones(len(neg_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
    g_art = np.concatenate([neg_clu, neg_clu])
    draws_art = cluster_bootstrap_indices(g_art, y_art, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
    s_art = np.concatenate([s_neg_ps, s_neg_orig["B"]])
    b_art = boot_metrics(y_art, s_art, draws_art)
    rows.append({
        "probe": "B",
        "control": "B_v1_pos_sham_neither_vs_Bpos",
        "n_pos": len(b_pos_accs),
        "n_neg": len(neg_accs),
        **res_ps,
        "mean_prob_orig": round(float(s_neg_orig["B"].mean()), 6),
        "mean_prob_edited": round(float(s_neg_ps.mean()), 6),
        "artifact_auroc_vs_untouched_neither": round(float(roc_auc_score(y_art, s_art)), 6),
        "artifact_ci_low": round(float(np.percentile(b_art, 2.5)), 6),
        "artifact_ci_high": round(float(np.percentile(b_art, 97.5)), 6),
        "note": "Replace 1..L_sp of Neither_val with DEKRQNST; compares B_only_val vs Neither_orig vs Neither_edited",
    })

    # 2. B_v1_met1_only (n=496 B_only val: residue 1 M -> D only)
    m_met = meta_df[meta_df["arm"] == "B_v1_met1_only"].sort_values("orig_accession")
    accs_met = m_met["orig_accession"].tolist()
    X_met_o = load_h5_aligned(H5_MAIN, accs_met, 8)
    X_met_e = _load_w2_aligned(m_met["wave2_id"].tolist())
    s_met_o = frozen["B"]["pipe"].predict_proba(X_met_o)[:, 1]
    s_met_e = frozen["B"]["pipe"].predict_proba(X_met_e)[:, 1]
    y_met = np.concatenate([np.ones(len(accs_met), dtype=int), np.zeros(len(neg_accs), dtype=int)])
    g_met = np.concatenate([np.array([clu_map[a] for a in accs_met]), neg_clu])
    res_met = boot_pair(y_met, g_met, np.concatenate([s_met_o, s_neg_orig["B"]]), np.concatenate([s_met_e, s_neg_orig["B"]]))
    rows.append({
        "probe": "B",
        "control": "B_v1_met1_only",
        "n_pos": len(accs_met),
        "n_neg": len(neg_accs),
        **res_met,
        "mean_prob_orig": round(float(s_met_o.mean()), 6),
        "mean_prob_edited": round(float(s_met_e.mean()), 6),
        "artifact_auroc_vs_untouched_neither": None,
        "artifact_ci_low": None,
        "artifact_ci_high": None,
        "note": "Replace only residue 1 (M -> D) on B_only_val",
    })

    # 3 & 4. Uncharged GSGSGS... filler real & sham for A_v1 and B_v1
    for probe in ("A", "B"):
        for sub_arm in ("real", "sham"):
            m_gs = meta_df[meta_df["arm"] == f"{probe}_v1_gs_{sub_arm}"].sort_values("orig_accession")
            accs_gs = m_gs["orig_accession"].tolist()
            X_o = load_h5_aligned(H5_MAIN, accs_gs, 8)
            X_e = _load_w2_aligned(m_gs["wave2_id"].tolist())
            s_o = frozen[probe]["pipe"].predict_proba(X_o)[:, 1]
            s_e = frozen[probe]["pipe"].predict_proba(X_e)[:, 1]
            y_g = np.concatenate([np.ones(len(accs_gs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
            g_g = np.concatenate([np.array([clu_map[a] for a in accs_gs]), neg_clu])
            res_g = boot_pair(y_g, g_g, np.concatenate([s_o, s_neg_orig[probe]]), np.concatenate([s_e, s_neg_orig[probe]]))
            rows.append({
                "probe": probe,
                "control": f"{probe}_v1_gs_{sub_arm}",
                "n_pos": len(accs_gs),
                "n_neg": len(neg_accs),
                **res_g,
                "mean_prob_orig": round(float(s_o.mean()), 6),
                "mean_prob_edited": round(float(s_e.mean()), 6),
                "artifact_auroc_vs_untouched_neither": None,
                "artifact_ci_low": None,
                "artifact_ci_high": None,
                "note": f"Uncharged GSGSGS... filler at exact Stage 5.5 V1 {sub_arm} spans",
            })

    # 5. Shuffled real donor at exact same insertion site for A_v2 and B_v2
    # Compare vs untouched Neither (ref=0.50) AND directly compare Stage 5.5 intact real donor vs shuffled donor!
    manifest_s55 = pd.read_csv(S55_MANIFEST, sep="\t")
    for probe in ("A", "B"):
        m_sd = meta_df[meta_df["arm"] == f"{probe}_v2_shuf_donor"].sort_values("orig_accession")
        m_s55_r = manifest_s55[(manifest_s55["probe"] == probe) & (manifest_s55["test_type"] == "V2_insertion") & (manifest_s55["arm"] == "real")].sort_values("orig_accession")
        assert m_sd["orig_accession"].tolist() == m_s55_r["orig_accession"].tolist()
        accs_v2 = m_sd["orig_accession"].tolist()
        X_o = load_h5_aligned(H5_MAIN, accs_v2, 8)
        X_shuf = _load_w2_aligned(m_sd["wave2_id"].tolist())
        X_intact = load_h5_aligned(H5_SURG_S55, m_s55_r["surgery_id"].tolist(), 8)
        s_o = frozen[probe]["pipe"].predict_proba(X_o)[:, 1]
        s_shuf = frozen[probe]["pipe"].predict_proba(X_shuf)[:, 1]
        s_intact = frozen[probe]["pipe"].predict_proba(X_intact)[:, 1]
        y_2 = np.concatenate([np.ones(len(accs_v2), dtype=int), np.zeros(len(accs_v2), dtype=int)])
        clu_2 = np.array([clu_map[a] for a in accs_v2])
        g_2 = np.concatenate([clu_2, clu_2])
        draws_2 = cluster_bootstrap_indices(g_2, y_2, n_boot=config.N_BOOTSTRAP, seed=config.MAIN_SEED)
        b_intact = boot_metrics(y_2, np.concatenate([s_intact, s_o]), draws_2)
        b_shuf = boot_metrics(y_2, np.concatenate([s_shuf, s_o]), draws_2)
        b_diff = b_intact - b_shuf
        auc_intact = float(roc_auc_score(y_2, np.concatenate([s_intact, s_o])))
        auc_shuf = float(roc_auc_score(y_2, np.concatenate([s_shuf, s_o])))
        rows.append({
            "probe": probe,
            "control": f"{probe}_v2_shuf_donor",
            "n_pos": len(accs_v2),
            "n_neg": len(accs_v2),
            "orig_auroc": round(auc_intact, 6),  # intact donor V2 AUROC
            "edited_auroc": round(auc_shuf, 6),  # shuffled donor V2 AUROC
            "edited_ci_low": round(float(np.percentile(b_shuf, 2.5)), 6),
            "edited_ci_high": round(float(np.percentile(b_shuf, 97.5)), 6),
            "delta_orig_minus_edited": round(auc_intact - auc_shuf, 6),
            "delta_ci_low": round(float(np.percentile(b_diff, 2.5)), 6),
            "delta_ci_high": round(float(np.percentile(b_diff, 97.5)), 6),
            "mean_prob_orig": round(float(s_intact.mean()), 6),
            "mean_prob_edited": round(float(s_shuf.mean()), 6),
            "artifact_auroc_vs_untouched_neither": round(auc_shuf - 0.5, 6),  # delta above 0.50
            "artifact_ci_low": round(float(np.percentile(b_shuf - 0.5, 2.5)), 6),
            "artifact_ci_high": round(float(np.percentile(b_shuf - 0.5, 97.5)), 6),
            "note": "Composition-preserving shuffled real donor at exact V2 insertion site; orig_auroc=intact_donor_V2",
        })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "wave2_surgery_controls.csv"
    out_df.to_csv(out_csv, index=False)

    # Record 200-perm mean selectivity cleanly from Stage 5 outputs
    perm = pd.read_csv(S5_PERM)
    sel_df = pd.read_csv(S5_SEL).set_index("probe")
    perm_sel = {}
    for p in ("A", "B"):
        vals = perm[perm["probe"] == p]["auroc"].to_numpy(dtype=float)
        real_a = float(sel_df.loc[p, "real_auroc"])
        perm_sel[p] = {
            "real_auroc": round(real_a, 6),
            "single_draw_control_auroc": round(float(sel_df.loc[p, "control_auroc"]), 6),
            "single_draw_selectivity": round(float(sel_df.loc[p, "selectivity"]), 6),
            "perm200_mean_auroc": round(float(vals.mean()), 6),
            "perm200_std": round(float(vals.std(ddof=1)), 6),
            "perm200_ci_low": round(float(np.percentile(vals, 2.5)), 6),
            "perm200_ci_high": round(float(np.percentile(vals, 97.5)), 6),
            "perm200_mean_selectivity": round(real_a - float(vals.mean()), 6),
        }

    meta_out = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "prep_stats": prep_stats,
        "perm200_selectivity": perm_sel,
        "device_used": _select_device(),
        "h5_path": str(H5_PATH.relative_to(config.PROJECT_ROOT)),
        "oracle_span_note": "Omitted by design (logged in Deviation #4); mean/n_term_70/max/cls reported in Stage 7A.",
    }
    out_json = OUT_DIR / "wave2_surgery_controls.json"
    out_json.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print(out_df[["probe", "control", "orig_auroc", "edited_auroc", "delta_orig_minus_edited", "delta_ci_low", "delta_ci_high"]].to_string(index=False))
    print("[OK] Saved Wave 2 outputs:", out_csv, out_json)


def main() -> None:
    records, meta_df, prep_stats = build_wave2_sequences()
    print(f"[PREP] Built {prep_stats['n_total_seqs']} Wave 2 edited validation sequences.")
    extract_truncated_l8(records)
    evaluate_wave2(meta_df, prep_stats)


if __name__ == "__main__":
    main()
