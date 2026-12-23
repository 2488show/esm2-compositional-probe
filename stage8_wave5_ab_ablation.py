"""Wave 5B — Causal dual-feature excision directly on AB test proteins (truncated L8 650M on MPS).

Addresses External Audit Finding #1: Case-2 AB proteins had never undergone causal excision.
Target: all 1,645 AB proteins with both valid non-overlapping TRANSMEM and SIGNAL spans.

Four uncharged GSGSGS... edited arms per protein:
  1. excise_SP_gs:   replace exact SIGNAL span (TM intact)
  2. excise_TM_gs:   replace exact TRANSMEM spans (SP intact)
  3. excise_BOTH_gs: replace BOTH SIGNAL and TRANSMEM spans
  4. sham_ab_gs:     replace equal-length (SP span length) non-feature region furthest from both SP & TM

Evaluates frozen ESM-2 650M L8 probes (A, B) AND B8_hydro_window against:
  - Neither_final_neg (500)
  - Other single-feature validation group (B_only_val 500 for Probe A; A_only_val 500 for Probe B)

Does NOT modify any frozen Stage 6 artifact.
"""

from __future__ import annotations

import datetime
import json
import time

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

import config
from embed import _pool_layer, load_h5_aligned
import experiment as exp
from stage8_wave1_diagnostics import _load_all_splits, _main_h5_paths, make_hydro_window_features

OUT_DIR = config.RESULTS_DIR / "stage8_revision"
CACHE_DIR = config.CACHE_DIR / "stage8_wave5"
H5_PATH = CACHE_DIR / "wave5_ab_ablation_L8.h5"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def _gs_fill(length: int) -> str:
    return "".join("GS"[i % 2] for i in range(length))


def _span_indices(spans: list[tuple[int, int]], n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for a, b in exp._merge_spans(spans):
        mask[a - 1 : b] = True
    return mask


def _replace_mask_gs(seq: str, mask: np.ndarray) -> str:
    chars = list(seq)
    pos = np.where(mask)[0]
    filler = _gs_fill(len(pos))
    for k, idx in enumerate(pos):
        chars[int(idx)] = filler[k]
    return "".join(chars)


def build_ab_ablation_inputs(ab_df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame, dict]:
    records: list[dict] = []
    meta_rows: list[dict] = []
    kept_accs = []
    dropped_no_both = 0
    dropped_overlap = 0
    dropped_short_sham = 0

    for rec in ab_df.sort_values("accession").to_dict(orient="records"):
        acc = rec["accession"]
        seq = str(rec["sequence"]).upper()
        n = len(seq)
        s_tm, _ = exp.parse_feature_spans(rec["Transmembrane"], "TRANSMEM")
        s_sp, _ = exp.parse_feature_spans(rec["Signal peptide"], "SIGNAL")
        v_tm = [(a, b) for a, b in s_tm if 1 <= a <= b <= n]
        v_sp = [(a, b) for a, b in s_sp if 1 <= a <= b <= n]
        if not v_tm or not v_sp:
            dropped_no_both += 1
            continue
        m_tm = _span_indices(v_tm, n)
        m_sp = _span_indices(v_sp, n)
        if np.any(m_tm & m_sp):
            dropped_overlap += 1
            continue
        m_both = m_tm | m_sp
        nonfeat = np.where(~m_both)[0]
        L_sp = int(m_sp.sum())
        if len(nonfeat) < L_sp:
            dropped_short_sham += 1
            continue

        # Sham: L_sp non-feature residues maximizing min distance to nearest SP or TM residue
        feat_pos = np.where(m_both)[0]
        min_d = np.min(np.abs(nonfeat[:, None] - feat_pos[None, :]), axis=1)
        order = np.argsort(-min_d)
        sham_idx = np.sort(nonfeat[order[:L_sp]])
        m_sham = np.zeros(n, dtype=bool)
        m_sham[sham_idx] = True

        arms = {
            "excise_SP_gs": _replace_mask_gs(seq, m_sp),
            "excise_TM_gs": _replace_mask_gs(seq, m_tm),
            "excise_BOTH_gs": _replace_mask_gs(seq, m_both),
            "sham_ab_gs": _replace_mask_gs(seq, m_sham),
        }
        kept_accs.append(acc)
        for arm_name, ed_seq in arms.items():
            assert len(ed_seq) == n and set(ed_seq) <= AA
            sid = f"{acc}__{arm_name}"
            records.append({"accession": sid, "sequence": ed_seq, "length": n})
            meta_rows.append({"ablation_id": sid, "orig_accession": acc, "arm": arm_name, "sequence": ed_seq, "length": n})

    stats = {
        "n_total_AB": int(len(ab_df)),
        "n_kept": int(len(kept_accs)),
        "dropped_no_both": int(dropped_no_both),
        "dropped_overlap": int(dropped_overlap),
        "dropped_short_sham": int(dropped_short_sham),
        "n_total_edited_seqs": int(len(records)),
    }
    return records, pd.DataFrame(meta_rows), stats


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
        if max_len > 500:
            return 1
        if max_len > 300:
            return 4
        return 8
    return 4


@torch.no_grad()
def extract_truncated_l8(records: list[dict]) -> float:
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
    print(f"[INFO] Wave 5B HDF5: {H5_PATH} | total={len(records)} cached={len(done_ids)} todo={len(todo)} device={device}")
    if not todo:
        with h5py.File(H5_PATH, "r") as hf:
            return float(hf.attrs.get("trunc_max_abs_diff", 0.0))

    actual_sha = HfApi().model_info(repo).sha
    assert actual_sha == revision, f"SHA mismatch: {actual_sha} != {revision}"
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision).eval()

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

    todo_sorted = sorted(todo, key=lambda r: r["length"])
    batches: list[list[dict]] = []
    i = 0
    while i < len(todo_sorted):
        bs = _batch_size_for_len(todo_sorted[i]["length"], device)
        end = min(len(todo_sorted), i + bs)
        bs_safe = _batch_size_for_len(todo_sorted[end - 1]["length"], device)
        end = min(len(todo_sorted), i + bs_safe)
        batches.append(todo_sorted[i:end])
        i = end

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
            attn_mask = enc["attention_mask"]
            for r, row_mask in zip(batch, attn_mask):
                assert int(row_mask.sum().item()) == r["length"] + 2
            enc_dev = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc_dev, output_hidden_states=True)
            hs = out.hidden_states[target_layer].detach().float().cpu()
            pooled = _pool_layer(hs, attn_mask, "mean").astype(np.float32)
            assert np.isfinite(pooled).all()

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
            if b_idx % 100 == 0 or n_done == len(todo):
                dt_s = time.time() - t0
                print(f"[PROG] Wave 5B: {n_done}/{len(todo)} ({100*n_done/len(todo):.1f}%) | rate={n_done/max(dt_s,1e-6):.1f} seq/s | elapsed={dt_s:.1f}s")
    print(f"[OK] Extraction complete in {time.time() - t0:.1f}s -> {H5_PATH}")
    return trunc_diff


def _load_w5_aligned(ids: list[str]) -> np.ndarray:
    with h5py.File(H5_PATH, "r") as hf:
        raw_accs = [a.decode("utf-8") if isinstance(a, bytes) else str(a) for a in hf["accessions"][:]]
        idx_map = {a: i for i, a in enumerate(raw_accs)}
        embs = hf["embeddings"][:, 0, :]
    return embs[[idx_map[x] for x in ids]].astype(np.float32)


def evaluate_ab_ablation(meta_df: pd.DataFrame, prep_stats: dict, trunc_diff: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, test_df, splits = _load_all_splits()
    h_tr, h_te, _, _ = _main_h5_paths()
    frozen = joblib.load(S5_PROBES)

    tr_accs = splits["splits"]["main"]["trainval"]
    va_accs = splits["splits"]["main"]["val_holdout"]
    val_df = dev_df[dev_df["accession"].isin(set(va_accs))].copy()
    ab_te = test_df[test_df["y"] == 1].sort_values("accession")
    neg_te = test_df[test_df["y"] == 0].sort_values("accession")
    a_val = val_df[val_df["group"] == "A_only"].sort_values("accession")
    b_val = val_df[val_df["group"] == "B_only"].sort_values("accession")

    # Fit B8 on main.trainval
    b8_pipes, b8_thrs = {}, {}
    for p_name, pos_g in (("A", "A_only"), ("B", "B_only")):
        sub_tr, y_tr, g_tr = exp._subset_binary(dev_df, tr_accs, pos_g)
        sub_va, y_va, _ = exp._subset_binary(dev_df, va_accs, pos_g)
        r_va = exp.run_probe(
            make_hydro_window_features(sub_tr["sequence"].tolist()), y_tr, g_tr,
            make_hydro_window_features(sub_va["sequence"].tolist()), y_va, seed=config.MAIN_SEED,
        )
        b8_pipes[p_name] = r_va["pipe"]
        b8_thrs[p_name] = float(r_va["threshold"])

    kept_accs = sorted(meta_df["orig_accession"].unique().tolist())
    ab_kept = ab_te[ab_te["accession"].isin(set(kept_accs))].sort_values("accession").reset_index(drop=True)
    assert ab_kept["accession"].tolist() == kept_accs
    pos_clu = ab_kept["cluster_id"].to_numpy()

    neg_specs = {
        "A": [
            ("Neither_final_neg", neg_te, h_te),
            ("B_only_val", b_val, h_tr),
        ],
        "B": [
            ("Neither_final_neg", neg_te, h_te),
            ("A_only_val", a_val, h_tr),
        ],
    }

    rows = []
    for p_name in ("A", "B"):
        L = int(config.FROZEN_LAYER[p_name])
        thr_m = float(frozen[p_name]["threshold"])
        thr_b8 = float(b8_thrs[p_name])

        # Original AB scores
        s_orig_m = frozen[p_name]["pipe"].predict_proba(load_h5_aligned(h_te, kept_accs, L))[:, 1]
        s_orig_b8 = b8_pipes[p_name].predict_proba(make_hydro_window_features(ab_kept["sequence"].tolist()))[:, 1]

        arm_scores_m = {"orig_AB": s_orig_m}
        arm_scores_b8 = {"orig_AB": s_orig_b8}
        for arm in ("sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
            sub_m = meta_df[meta_df["arm"] == arm].sort_values("orig_accession")
            assert sub_m["orig_accession"].tolist() == kept_accs
            arm_scores_m[arm] = frozen[p_name]["pipe"].predict_proba(_load_w5_aligned(sub_m["ablation_id"].tolist()))[:, 1]
            arm_scores_b8[arm] = b8_pipes[p_name].predict_proba(make_hydro_window_features(sub_m["sequence"].tolist()))[:, 1]

        for neg_name, neg_df, neg_h5 in neg_specs[p_name]:
            neg_accs = neg_df["accession"].tolist()
            neg_clu = neg_df["cluster_id"].to_numpy()
            sn_m = frozen[p_name]["pipe"].predict_proba(load_h5_aligned(neg_h5, neg_accs, L))[:, 1]
            sn_b8 = b8_pipes[p_name].predict_proba(make_hydro_window_features(neg_df["sequence"].tolist()))[:, 1]

            y = np.concatenate([np.ones(len(kept_accs), dtype=int), np.zeros(len(neg_accs), dtype=int)])
            g = np.concatenate([pos_clu, neg_clu])
            draws = exp.cluster_bootstrap_indices(g, y, config.N_BOOTSTRAP, config.MAIN_SEED)

            for model_name, arm_dict, sn, thr in (
                ("MAIN_esm2_650M", arm_scores_m, sn_m, thr_m),
                ("B8_hydro_window", arm_scores_b8, sn_b8, thr_b8),
            ):
                s_ref = np.concatenate([arm_dict["orig_AB"], sn])
                auc_ref = float(roc_auc_score(y, s_ref))
                b_ref = exp.boot_metrics(y, s_ref, draws)
                for arm in ("orig_AB", "sham_ab_gs", "excise_SP_gs", "excise_TM_gs", "excise_BOTH_gs"):
                    sp = arm_dict[arm]
                    sa = np.concatenate([sp, sn])
                    auc_a = float(roc_auc_score(y, sa))
                    b_a = exp.boot_metrics(y, sa, draws)
                    d = b_ref - b_a
                    rows.append({
                        "probe": p_name,
                        "model": model_name,
                        "neg_group": neg_name,
                        "arm": arm,
                        "n_AB": len(kept_accs),
                        "n_neg": len(neg_accs),
                        "auroc": round(auc_a, 6),
                        "ci_low": round(float(np.percentile(b_a, 2.5)), 6),
                        "ci_high": round(float(np.percentile(b_a, 97.5)), 6),
                        "delta_orig_minus_arm": round(auc_ref - auc_a, 6),
                        "delta_ci_low": round(float(np.percentile(d, 2.5)), 6),
                        "delta_ci_high": round(float(np.percentile(d, 97.5)), 6),
                        "ab_mean_prob": round(float(sp.mean()), 6),
                        "ab_frac_gt_thr": round(float((sp >= thr).mean()), 6),
                    })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "wave5_ab_ablation.csv"
    out_df.to_csv(out_csv, index=False)
    out_json = OUT_DIR / "wave5_ab_ablation.json"
    out_json.write_text(json.dumps({
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "prep_stats": prep_stats,
        "device_used": _select_device(),
        "trunc_max_abs_diff": trunc_diff,
        "h5_path": str(H5_PATH.relative_to(config.PROJECT_ROOT)),
        "filler": "uncharged GSGSGS...",
    }, indent=2) + "\n", encoding="utf-8")

    print(out_df[out_df["model"] == "MAIN_esm2_650M"][["probe", "neg_group", "arm", "auroc", "delta_orig_minus_arm", "delta_ci_low", "delta_ci_high", "ab_mean_prob", "ab_frac_gt_thr"]].to_string(index=False))
    print("[OK] Saved:", out_csv, out_json)


def main() -> None:
    _, test_df, _ = _load_all_splits()
    ab_df = test_df[test_df["y"] == 1].copy()
    records, meta_df, prep_stats = build_ab_ablation_inputs(ab_df)
    print(f"[PREP] Wave 5B AB ablation: {prep_stats}")
    trunc_diff = extract_truncated_l8(records)
    evaluate_ab_ablation(meta_df, prep_stats, trunc_diff)


if __name__ == "__main__":
    main()
