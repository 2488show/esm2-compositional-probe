"""Extension Step 4: LEACE closed-form causal directional erasure on ESM-2 650M layer 8.

Strictly executes frozen OSF preregistration: https://osf.io/kxhsp/overview (2026-12-25T14:24:00Z).
  - Phase 4A: Mandatory pre-erasure direction validation gate (OSF Q19 / Step 4.2):
      w_mean token-level AUROC >= 0.75 AND cos(w_mean, w_res) >= 0.50; else switch to w_res and log.
  - Phase 4B: Layer-8 per-token erasure propagated through layers 9..33 + lm_head,
      measuring AA-type-matched ddlogp = mean(dlogp_in) - mean(dlogp_out) across:
      LEACE (alpha in {0, 0.5, 1, 1.5, 2}), rank-1 projection (alpha in {0, 0.5, 1, 1.5, 2}),
      opposing feature, permuted-label, pure-hydrophobicity w_hydro, residualized w_target perp w_hydro,
      20 norm-matched isotropic random directions, and 20 norm-matched orthogonal random directions.
  - Benchmarks first 5 proteins per feature; pauses cleanly with Gate 4.2 + ETA if local MPS > 2.5h.

Zero mutation of frozen main-experiment artifacts.
Outputs under results/extension/erasure/.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMaskedLM, AutoTokenizer

import config
import experiment as exp
from stage8_wave1_diagnostics import KD, _load_all_splits

OUT_DIR = config.RESULTS_DIR / "extension" / "erasure"
S5_PROBES = config.RESULTS_DIR / "stage5_probes" / "frozen_probes.joblib"
MAIN_SEED = 42
ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0]
N_RAND = 20
N_PROTEINS = 500
N_MASK_PAIRS_CAP = 8
MAX_LOCAL_SECONDS = 2.5 * 3600.0  # Pause cleanly if ETA exceeds 2.5 hours


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def fit_leace_binary(H: np.ndarray, y: np.ndarray, ridge: float = 1e-4) -> dict[str, np.ndarray]:
    """Closed-form binary LEACE operator (Belrose et al., 2023) minimizing Mahalanobis distortion.

    Returns mean mu (d,), left vector u_left (d,), right vector u_right (d,) such that:
        x_erased = x - alpha * np.outer((x - mu) @ u_right, u_left)
    achieves Cov(x_erased, y) == 0 at alpha = 1.0.
    """
    H = H.astype(np.float64)
    y = y.astype(np.float64)
    mu = H.mean(axis=0)
    yc = y - y.mean()
    Hc = H - mu
    n = max(1, len(H) - 1)
    cov_xy = (Hc.T @ yc) / n  # (d,)
    cov_xx = (Hc.T @ Hc) / n + ridge * np.eye(H.shape[1], dtype=np.float64)
    # P_leace = I - (cov_xy @ cov_xy^T @ cov_xx^{-1}) / (cov_xy^T @ cov_xx^{-1} @ cov_xy)
    z = np.linalg.solve(cov_xx, cov_xy)
    denom = float(np.dot(cov_xy, z))
    assert denom > 1e-12, f"LEACE degenerate denominator: {denom}"
    u_left = cov_xy  # (d,)
    u_right = z / denom  # (d,)
    # Sanity check Cov(H_erased, y) == 0
    proj = (Hc @ u_right)[:, None] * u_left[None, :]
    cov_after = float(np.linalg.norm(((Hc - proj).T @ yc) / n))
    return {"mu": mu.astype(np.float32), "u_left": u_left.astype(np.float32), "u_right": u_right.astype(np.float32), "cov_after_norm": cov_after}


def sample_aa_matched_pairs(seq: str, spans: list[tuple[int, int]], cap: int, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    n = len(seq)
    in_mask = np.zeros(n, dtype=bool)
    for a, b in exp._merge_spans(spans):
        in_mask[a - 1 : b] = True
    in_by_aa: dict[str, list[int]] = {}
    out_by_aa: dict[str, list[int]] = {}
    for i, ch in enumerate(seq):
        (in_by_aa if in_mask[i] else out_by_aa).setdefault(ch, []).append(i)
    pairs: list[tuple[int, int]] = []
    for ch in sorted(in_by_aa.keys()):
        if ch not in out_by_aa:
            continue
        li = in_by_aa[ch].copy()
        lo = out_by_aa[ch].copy()
        rng.shuffle(li)
        rng.shuffle(lo)
        k = min(len(li), len(lo))
        for j in range(k):
            pairs.append((li[j], lo[j]))
    if not pairs:
        return [], []
    rng.shuffle(pairs)
    chosen = pairs[:cap]
    return [p[0] for p in chosen], [p[1] for p in chosen]


def _prep_esm_masks_and_rope(model, hidden_states: torch.Tensor, attention_mask: torch.Tensor):
    ext_mask, _ = model.esm._create_attention_masks(
        attention_mask=attention_mask,
        encoder_attention_mask=None,
        embedding_output=hidden_states,
        encoder_hidden_states=None,
        cache=None,
    )
    if model.esm.position_embedding_type == "rotary":
        seq_len = hidden_states.shape[1]
        position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        position_embeddings = model.esm.rotary_embeddings(hidden_states, position_ids)
    else:
        position_embeddings = None
    return ext_mask, position_embeddings


@torch.no_grad()
def forward_to_layer8(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    emb = model.esm.embeddings(input_ids=input_ids, attention_mask=attention_mask)
    ext_mask, pos_emb = _prep_esm_masks_and_rope(model, emb, attention_mask)
    h = emb
    for layer in model.esm.encoder.layer[:8]:
        out = layer(h, attention_mask=ext_mask, position_embeddings=pos_emb)
        h = out[0] if isinstance(out, tuple) else out
    return h


@torch.no_grad()
def forward_from_layer8(model, h8: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    ext_mask, pos_emb = _prep_esm_masks_and_rope(model, h8, attention_mask)
    h = h8
    for layer in model.esm.encoder.layer[8:]:
        out = layer(h, attention_mask=ext_mask, position_embeddings=pos_emb)
        h = out[0] if isinstance(out, tuple) else out
    if model.esm.encoder.emb_layer_norm_after is not None:
        h = model.esm.encoder.emb_layer_norm_after(h)
    return model.lm_head(h)


def build_directions_and_gate42(model, tok, device: str, dev_df: pd.DataFrame, splits: dict, remote: bool = False) -> dict:
    """Phase 4A: Validate frozen w_mean at token level vs w_res; fit LEACE, w_hydro, w_perm."""
    frozen = joblib.load(S5_PROBES)
    tr_set = set(splits["splits"]["main"]["trainval"])
    va_set = set(splits["splits"]["main"]["val_holdout"])
    rng = np.random.default_rng(MAIN_SEED + 402)

    out_dir_info: dict = {}
    bundles: dict = {}

    for p_name, grp, col, kind in (("TM", "A_only", "Transmembrane", "TRANSMEM"), ("SP", "B_only", "Signal peptide", "SIGNAL")):
        p_key = "A" if p_name == "TM" else "B"
        pipe = frozen[p_key]["pipe"]
        w_mean = (pipe.named_steps["clf"].coef_[0] / pipe.named_steps["scaler"].scale_).astype(np.float64)
        w_mean_unit = (w_mean / max(1e-12, np.linalg.norm(w_mean))).astype(np.float32)

        def _extract_tokens(df_sub: pd.DataFrame, max_prot: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            sub = df_sub.sort_values("accession")
            if len(sub) > max_prot:
                sub = sub.sample(n=max_prot, random_state=MAIN_SEED).sort_values("accession")
            Xs, ys, kds = [], [], []
            for rec in sub.to_dict(orient="records"):
                seq = str(rec["sequence"])
                spans, _ = exp.parse_feature_spans(rec[col], kind)
                v_spans = [(a, b) for a, b in spans if 1 <= a <= b <= len(seq)]
                if not v_spans:
                    continue
                m_in, m_out = sample_aa_matched_pairs(seq, v_spans, cap=12, rng=rng)
                if len(m_in) < 2:
                    continue
                enc = {k: v.to(device) for k, v in tok([seq], return_tensors="pt", truncation=True, max_length=1024).items()}
                h8 = forward_to_layer8(model, enc["input_ids"], enc["attention_mask"])[0, 1 : 1 + len(seq), :].float().cpu().numpy()
                sel_idx = np.array(m_in + m_out)
                Xs.append(h8[sel_idx])
                ys.append(np.concatenate([np.ones(len(m_in), dtype=np.int8), np.zeros(len(m_out), dtype=np.int8)]))
                kds.append(np.array([KD[seq[i]] for i in sel_idx], dtype=np.float32))
            return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(kds, axis=0)

        print(f"[4A] Extracting AA-matched layer-8 tokens for {p_name} (trainval/val) ...")
        tr_df = dev_df[(dev_df["accession"].isin(tr_set)) & (dev_df["group"] == grp)]
        va_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == grp)]
        H_tr, y_tr, kd_tr = _extract_tokens(tr_df, 400)
        H_va, y_va, kd_va = _extract_tokens(va_df, 300)

        # Fit residue-level probe w_res
        sc = StandardScaler().fit(H_tr)
        clf_r = LogisticRegression(alpha=10.0, l1_ratio=0.0, max_iter=1000, class_weight="balanced")
        clf_r.fit(sc.transform(H_tr), y_tr)
        w_res = (clf_r.coef_[0] / sc.scale_).astype(np.float64)
        w_res_unit = (w_res / max(1e-12, np.linalg.norm(w_res))).astype(np.float32)

        # Evaluate Gate 4.2 on val_holdout
        auc_wmean = float(roc_auc_score(y_va, H_va @ w_mean_unit))
        auc_wres = float(roc_auc_score(y_va, H_va @ w_res_unit))
        cos_mr = _cos(w_mean_unit, w_res_unit)
        gate_pass = (auc_wmean >= 0.75) and (cos_mr >= 0.50)

        # Fit LEACE on trainval tokens (and also perm-label & hydro)
        leace_res = fit_leace_binary(H_tr, y_tr)
        y_perm = rng.permutation(y_tr)
        leace_perm = fit_leace_binary(H_tr, y_perm)
        clf_p = LogisticRegression(alpha=10.0, l1_ratio=0.0, max_iter=500, class_weight="balanced")
        clf_p.fit(sc.transform(H_tr), y_perm)
        w_perm = (clf_p.coef_[0] / sc.scale_).astype(np.float64)
        w_perm_unit = (w_perm / max(1e-12, np.linalg.norm(w_perm))).astype(np.float32)

        ridge_h = Ridge(alpha=100.0).fit(sc.transform(H_tr), kd_tr)
        w_hydro = (ridge_h.coef_ / sc.scale_).astype(np.float64)
        w_hydro_unit = (w_hydro / max(1e-12, np.linalg.norm(w_hydro))).astype(np.float32)
        hydro_r2 = float(ridge_h.score(sc.transform(H_va), kd_va))

        primary_dir = w_mean_unit if gate_pass else w_res_unit
        # Residualized target direction orthogonal to w_hydro
        resid = primary_dir - float(np.dot(primary_dir, w_hydro_unit)) * w_hydro_unit
        w_resid_unit = (resid / max(1e-12, np.linalg.norm(resid))).astype(np.float32)

        out_dir_info[p_name] = {
            "n_tokens_tr": int(len(H_tr)),
            "n_tokens_va": int(len(H_va)),
            "w_mean_token_val_auroc": round(auc_wmean, 4),
            "w_res_token_val_auroc": round(auc_wres, 4),
            "cos_w_mean_w_res": round(cos_mr, 4),
            "gate_4_2_pass": bool(gate_pass),
            "primary_direction_used": "w_mean" if gate_pass else "w_res",
            "leace_cov_after_norm": round(float(leace_res["cov_after_norm"]), 8),
            "hydro_ridge_val_r2": round(hydro_r2, 4),
            "cos_primary_w_hydro": round(_cos(primary_dir, w_hydro_unit), 4),
        }
        bundles[p_name] = {
            "w_mean": w_mean_unit,
            "w_res": w_res_unit,
            "w_primary": primary_dir,
            "w_perm": w_perm_unit,
            "w_hydro": w_hydro_unit,
            "w_resid": w_resid_unit,
            "leace": leace_res,
            "leace_perm": leace_perm,
        }
        print(f"[GATE 4.2] {p_name}: w_mean AUROC={auc_wmean:.4f} | w_res AUROC={auc_wres:.4f} | cos={cos_mr:.4f} | PASS={gate_pass} | LEACE cov_after={leace_res['cov_after_norm']:.2e} | hydro R2={hydro_r2:.4f}")
        if device == "mps":
            torch.mps.empty_cache()

    gate_file = OUT_DIR / ("direction_validation_gate42_colab.json" if remote else "direction_validation_gate42.json")
    ref_file = OUT_DIR / "direction_validation_gate42.json"
    if remote and ref_file.is_file():
        ref = json.loads(ref_file.read_text(encoding="utf-8"))
        for k in ("TM", "SP"):
            if k in ref and k in out_dir_info:
                print(f"[PARITY G4.2] {k}: Colab vs MPS | w_mean Δ={out_dir_info[k]['w_mean_token_val_auroc']-ref[k]['w_mean_token_val_auroc']:+.4f} | w_res Δ={out_dir_info[k]['w_res_token_val_auroc']-ref[k]['w_res_token_val_auroc']:+.4f} | cos Δ={out_dir_info[k]['cos_w_mean_w_res']-ref[k]['cos_w_mean_w_res']:+.4f}")
    gate_file.write_text(json.dumps(out_dir_info, indent=2) + "\n", encoding="utf-8")
    return {"info": out_dir_info, "bundles": bundles}


def _random_unit_dirs(d: int, k: int, rng: np.random.Generator, orth_to: list[np.ndarray] | None = None) -> np.ndarray:
    dirs = []
    while len(dirs) < k:
        v = rng.standard_normal(d).astype(np.float64)
        if orth_to:
            for u in orth_to:
                v -= float(np.dot(v, u)) * u
        norm_v = float(np.linalg.norm(v))
        if norm_v > 1e-8:
            dirs.append((v / norm_v).astype(np.float32))
    return np.stack(dirs, axis=0)


def run_erasure_feature(
    feat_name: str,
    opp_name: str,
    col: str,
    kind: str,
    prot_df: pd.DataFrame,
    bundles: dict,
    model,
    tok,
    device: str,
    mask_id: int,
    allow_pause: bool = True,
) -> tuple[pd.DataFrame | None, dict]:
    ckpt_path = OUT_DIR / f"checkpoint_{feat_name}.csv"
    done_accs: set[str] = set()
    rows: list[dict] = []
    if ckpt_path.is_file():
        old_df = pd.read_csv(ckpt_path)
        rows = old_df.to_dict(orient="records")
        done_accs = set(old_df["accession"].unique())
        print(f"[RESUME] {feat_name}: loaded {len(done_accs)} completed proteins from {ckpt_path.name}")

    rng = np.random.default_rng(MAIN_SEED + (501 if feat_name == "TM" else 601))
    b_tgt = bundles[feat_name]
    b_opp = bundles[opp_name]
    d = int(b_tgt["w_primary"].shape[0])

    rand_iso = _random_unit_dirs(d, N_RAND, rng, orth_to=None)
    rand_orth = _random_unit_dirs(d, N_RAND, rng, orth_to=[b_tgt["w_primary"].astype(np.float64), b_opp["w_primary"].astype(np.float64)])

    # Pre-move small tensors to device
    def _t(x):
        return torch.from_numpy(x).to(device)

    mu_t, ul_t, ur_t = _t(b_tgt["leace"]["mu"]), _t(b_tgt["leace"]["u_left"]), _t(b_tgt["leace"]["u_right"])
    mu_o, ul_o, ur_o = _t(b_opp["leace"]["mu"]), _t(b_opp["leace"]["u_left"]), _t(b_opp["leace"]["u_right"])
    mu_p, ul_p, ur_p = _t(b_tgt["leace_perm"]["mu"]), _t(b_tgt["leace_perm"]["u_left"]), _t(b_tgt["leace_perm"]["u_right"])
    w_p = _t(b_tgt["w_primary"])
    w_mean_t = _t(b_tgt["w_mean"])
    w_o = _t(b_opp["w_primary"])
    w_perm = _t(b_tgt["w_perm"])
    w_hydro = _t(b_tgt["w_hydro"])
    w_resid = _t(b_tgt["w_resid"])
    r_iso_t = _t(rand_iso)
    r_orth_t = _t(rand_orth)

    # Build deterministic protein list with AA-type-matched mask positions
    candidates = []
    for rec in prot_df.sort_values("accession").to_dict(orient="records"):
        if len(candidates) >= N_PROTEINS:
            break
        seq = str(rec["sequence"])
        spans, _ = exp.parse_feature_spans(rec[col], kind)
        v_spans = [(a, b) for a, b in spans if 1 <= a <= b <= len(seq)]
        if not v_spans:
            continue
        m_in, m_out = sample_aa_matched_pairs(seq, v_spans, cap=N_MASK_PAIRS_CAP, rng=rng)
        if len(m_in) < 1:
            continue
        candidates.append({"accession": rec["accession"], "cluster_id": rec["cluster_id"], "sequence": seq, "m_in": m_in, "m_out": m_out})

    todo = [c for c in candidates if c["accession"] not in done_accs]
    print(f"[4B] {feat_name}: selected={len(candidates)} done={len(done_accs)} todo={len(todo)}")
    if not todo:
        return pd.DataFrame(rows), {"status": "completed", "n_proteins": len(candidates)}

    # Condition list: apply to residue tokens 1..L only
    cond_names = (
        ["base"]
        + [f"leace_a{a}" for a in ALPHAS[1:]]
        + [f"rank1_a{a}" for a in ALPHAS[1:]]
        + ["opp_leace_a1", "opp_rank1_a1", "perm_leace_a1", "perm_rank1_a1", "hydro_rank1_a1", "resid_rank1_a1", "rank1_wmean_a1"]
        + [f"rand_iso_{j}" for j in range(N_RAND)]
        + [f"rand_orth_{j}" for j in range(N_RAND)]
    )

    t0 = time.time()
    chunk_sz = 1 if device == "mps" else 8
    for idx, c in enumerate(todo, start=1):
        seq = c["sequence"]
        L = len(seq)
        m_in, m_out = c["m_in"], c["m_out"]
        enc = tok([seq], return_tensors="pt", truncation=True, max_length=1024)
        ids_orig = enc["input_ids"][0].clone()
        ids_masked = ids_orig.clone()
        for p in m_in + m_out:
            ids_masked[1 + p] = mask_id
        ids_m_d = ids_masked[None, :].to(device)
        attn_d = enc["attention_mask"].to(device)

        with torch.no_grad():
            h8_base = forward_to_layer8(model, ids_m_d, attn_d)[0]  # (T, d)
            h_res = h8_base[1 : 1 + L]  # (L, d)

            # Build erased h8 tensors lazily condition-by-condition
            def _make_cond_h8(cname: str) -> torch.Tensor:
                if cname == "base":
                    return h8_base
                h = h8_base.clone()
                if cname.startswith("leace_a"):
                    a = float(cname.split("_a")[1])
                    delta = ((h_res - mu_t) @ ur_t)[:, None] * ul_t[None, :]
                    h[1 : 1 + L] = h_res - a * delta
                elif cname.startswith("rank1_a"):
                    a = float(cname.split("_a")[1])
                    h[1 : 1 + L] = h_res - a * ((h_res @ w_p)[:, None] * w_p[None, :])
                elif cname == "opp_leace_a1":
                    delta = ((h_res - mu_o) @ ur_o)[:, None] * ul_o[None, :]
                    h[1 : 1 + L] = h_res - delta
                elif cname == "opp_rank1_a1":
                    h[1 : 1 + L] = h_res - ((h_res @ w_o)[:, None] * w_o[None, :])
                elif cname == "perm_leace_a1":
                    delta = ((h_res - mu_p) @ ur_p)[:, None] * ul_p[None, :]
                    h[1 : 1 + L] = h_res - delta
                elif cname == "perm_rank1_a1":
                    h[1 : 1 + L] = h_res - ((h_res @ w_perm)[:, None] * w_perm[None, :])
                elif cname == "hydro_rank1_a1":
                    h[1 : 1 + L] = h_res - ((h_res @ w_hydro)[:, None] * w_hydro[None, :])
                elif cname == "resid_rank1_a1":
                    h[1 : 1 + L] = h_res - ((h_res @ w_resid)[:, None] * w_resid[None, :])
                elif cname == "rank1_wmean_a1":
                    h[1 : 1 + L] = h_res - ((h_res @ w_mean_t)[:, None] * w_mean_t[None, :])
                elif cname.startswith("rand_iso_"):
                    u = r_iso_t[int(cname.split("_")[-1])]
                    h[1 : 1 + L] = h_res - ((h_res @ u)[:, None] * u[None, :])
                elif cname.startswith("rand_orth_"):
                    u = r_orth_t[int(cname.split("_")[-1])]
                    h[1 : 1 + L] = h_res - ((h_res @ u)[:, None] * u[None, :])
                return h

            pos_in_t = torch.tensor([1 + p for p in m_in], device=device)
            pos_out_t = torch.tensor([1 + p for p in m_out], device=device)
            tok_in_t = torch.tensor([int(ids_orig[1 + p]) for p in m_in], device=device)
            tok_out_t = torch.tensor([int(ids_orig[1 + p]) for p in m_out], device=device)

            # Adaptive batch size for layers 9..33 based on sequence length (+ OOM fallback)
            if device == "mps":
                bs = 4 if L <= 250 else (2 if L <= 500 else 1)
            elif device == "cuda":
                bs = 16 if L <= 300 else (8 if L <= 600 else 4)
            else:
                bs = chunk_sz
            logp_in_map: dict[str, float] = {}
            logp_out_map: dict[str, float] = {}
            s0 = 0
            while s0 < len(cond_names):
                c_slice = cond_names[s0 : s0 + bs]
                try:
                    h_batch = torch.stack([_make_cond_h8(cn) for cn in c_slice], dim=0)
                    a_batch = attn_d.expand(len(c_slice), -1)
                    logits = forward_from_layer8(model, h_batch, a_batch)
                    lp_in = F.log_softmax(logits[:, pos_in_t, :], dim=-1)
                    lp_out = F.log_softmax(logits[:, pos_out_t, :], dim=-1)
                    vals_in = lp_in[torch.arange(len(c_slice), device=device)[:, None], torch.arange(len(m_in), device=device)[None, :], tok_in_t[None, :]].mean(dim=1).cpu().numpy()
                    vals_out = lp_out[torch.arange(len(c_slice), device=device)[:, None], torch.arange(len(m_out), device=device)[None, :], tok_out_t[None, :]].mean(dim=1).cpu().numpy()
                    for cn, vi, vo in zip(c_slice, vals_in, vals_out):
                        logp_in_map[cn] = float(vi)
                        logp_out_map[cn] = float(vo)
                    del h_batch, logits, lp_in, lp_out
                    s0 += len(c_slice)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs <= 1:
                        raise
                    bs = max(1, bs // 2)
                    print(f"[WARN] OOM at L={L}, halving bs -> {bs}")

            b_in, b_out = logp_in_map["base"], logp_out_map["base"]
            for cn in cond_names[1:]:
                di = logp_in_map[cn] - b_in
                do = logp_out_map[cn] - b_out
                rows.append({
                    "feature": feat_name, "accession": c["accession"], "cluster_id": c["cluster_id"],
                    "condition": cn, "n_pairs": len(m_in),
                    "dlogp_in": di, "dlogp_out": do, "ddlogp": di - do,
                })

        if device == "mps" and idx % 5 == 0:
            torch.mps.empty_cache()

        if idx == 5:
            dt5 = time.time() - t0
            eta_one = (dt5 / 5.0) * len(todo)
            eta_both = eta_one * 2.0
            print(f"[BENCH] {feat_name}: 5 proteins in {dt5:.1f}s ({dt5/5:.2f}s/prot) | ETA this feature={eta_one/60:.1f} min | ETA both={eta_both/60:.1f} min")
            if allow_pause and eta_both > MAX_LOCAL_SECONDS:
                pd.DataFrame(rows).to_csv(ckpt_path, index=False)
                return None, {
                    "status": "paused_for_gpu_decision",
                    "sec_per_protein": round(dt5 / 5.0, 2),
                    "eta_both_hours": round(eta_both / 3600.0, 2),
                }

        if idx % 25 == 0 or idx == len(todo):
            pd.DataFrame(rows).to_csv(ckpt_path, index=False)
            elapsed = time.time() - t0
            print(f"[PROG] {feat_name}: {idx}/{len(todo)} ({100*idx/len(todo):.1f}%) | {elapsed/idx:.2f}s/prot | elapsed={elapsed/60:.1f}m")

    return pd.DataFrame(rows), {"status": "completed", "n_proteins": len(candidates)}


def summarize_erasure(df_all: pd.DataFrame, gate_info: dict) -> dict:
    rng = np.random.default_rng(MAIN_SEED + 700)
    sum_rows, dose_rows, rand_rows = [], [], []
    verdicts = {}

    for feat in sorted(df_all["feature"].unique()):
        sub = df_all[df_all["feature"] == feat]
        # Random direction distribution P95(|mean ddlogp|) across 20 directions
        r_iso_means = []
        r_orth_means = []
        for j in range(N_RAND):
            v_i = float(sub[sub["condition"] == f"rand_iso_{j}"]["ddlogp"].mean())
            v_o = float(sub[sub["condition"] == f"rand_orth_{j}"]["ddlogp"].mean())
            r_iso_means.append(v_i)
            r_orth_means.append(v_o)
            rand_rows.append({"feature": feat, "kind": "rand_iso", "idx": j, "mean_ddlogp": v_i})
            rand_rows.append({"feature": feat, "kind": "rand_orth", "idx": j, "mean_ddlogp": v_o})
        p95_rand = float(np.percentile(np.abs(r_iso_means), 95))

        def _boot_mean_ci(vals: np.ndarray) -> tuple[float, float, float, float]:
            boots = np.array([vals[rng.integers(0, len(vals), size=len(vals))].mean() for _ in range(2000)])
            return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(np.percentile(boots, 5.0)), float(np.percentile(boots, 95.0))

        # Dose-response Spearman rho
        for meth in ("leace", "rank1"):
            dvals = [0.0]
            for a in ALPHAS[1:]:
                vals = sub[sub["condition"] == f"{meth}_a{a}"]["ddlogp"].to_numpy()
                mu = float(vals.mean())
                lo95, hi95, lo90, hi90 = _boot_mean_ci(vals)
                dvals.append(mu)
                dose_rows.append({
                    "feature": feat, "method": meth, "alpha": a, "n_prot": len(vals),
                    "mean_ddlogp": round(mu, 5), "ci95_lo": round(lo95, 5), "ci95_hi": round(hi95, 5),
                    "ci90_lo": round(lo90, 5), "ci90_hi": round(hi90, 5),
                })
            rho = float(spearmanr(ALPHAS, dvals).statistic)
            mu1 = dvals[ALPHAS.index(1.0)]
            vals1 = sub[sub["condition"] == f"{meth}_a1.0"]["ddlogp"].to_numpy()
            lo95, hi95, lo90, hi90 = _boot_mean_ci(vals1)
            ratio_r = abs(mu1) / max(1e-9, p95_rand)
            is_causal = (mu1 <= -0.10) and (hi95 < 0.0) and (ratio_r > 3.0) and (rho <= -0.80)
            is_bystander = (lo90 >= -0.03) and (hi90 <= 0.03)
            v_lbl = "causal_usage" if is_causal else ("bystander_trace" if is_bystander else "weak_usage")
            sum_rows.append({
                "feature": feat, "condition": f"{meth}_a1.0", "n_prot": len(vals1),
                "mean_ddlogp": round(mu1, 5), "ci95_lo": round(lo95, 5), "ci95_hi": round(hi95, 5),
                "ci90_lo": round(lo90, 5), "ci90_hi": round(hi90, 5),
                "p95_abs_rand_iso": round(p95_rand, 5), "ratio_vs_3x_p95": round(ratio_r, 3),
                "dose_spearman_rho": round(rho, 4), "verdict": v_lbl,
            })
            if meth == "leace":
                verdicts[feat] = {"leace_a1_ddlogp": round(mu1, 5), "verdict": v_lbl, "rho": round(rho, 4), "ratio_vs_p95": round(ratio_r, 3)}

        for cname in ("opp_leace_a1", "opp_rank1_a1", "perm_leace_a1", "perm_rank1_a1", "hydro_rank1_a1", "resid_rank1_a1", "rank1_wmean_a1"):
            vals = sub[sub["condition"] == cname]["ddlogp"].to_numpy()
            mu = float(vals.mean())
            lo95, hi95, lo90, hi90 = _boot_mean_ci(vals)
            sum_rows.append({
                "feature": feat, "condition": cname, "n_prot": len(vals),
                "mean_ddlogp": round(mu, 5), "ci95_lo": round(lo95, 5), "ci95_hi": round(hi95, 5),
                "ci90_lo": round(lo90, 5), "ci90_hi": round(hi90, 5),
                "p95_abs_rand_iso": round(p95_rand, 5), "ratio_vs_3x_p95": round(abs(mu) / max(1e-9, p95_rand), 3),
                "dose_spearman_rho": np.nan, "verdict": "control",
            })

    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "erasure_summary.csv", index=False)
    pd.DataFrame(dose_rows).to_csv(OUT_DIR / "erasure_dose_response.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(OUT_DIR / "erasure_random_controls.csv", index=False)
    rep = {"status": "completed", "gate_4_2": gate_info, "verdicts": verdicts, "summary": sum_rows}
    (OUT_DIR / "erasure_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main() -> None:
    import sys
    remote = "--remote" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    spec = config.ESM2_MODELS["650M"]
    repo, revision = spec["repo"], spec["revision"]
    local_only = (device != "cuda") and (not remote)
    if not local_only:
        actual_sha = HfApi().model_info(repo).sha
        assert actual_sha == revision, f"SHA mismatch: {actual_sha} != {revision}"
        print(f"[INFO] Verified HF SHA: {repo} @ {revision}")
    print(f"[INFO] Loading AutoModelForMaskedLM {repo} @ {revision} (local_files_only={local_only}) device={device} remote={remote} ...")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=local_only)
    model = AutoModelForMaskedLM.from_pretrained(repo, revision=revision, local_files_only=local_only).to(device).eval()

    # Verify split-forward helper matches full forward logits exactly
    t_seq = "MKTLLLTLVVVTIVCLDLGYTACDEFGHIKLMNPQRSTVWY"
    enc_t = {k: v.to(device) for k, v in tok([t_seq], return_tensors="pt").items()}
    with torch.no_grad():
        full_logits = model(**enc_t).logits
        h8 = forward_to_layer8(model, enc_t["input_ids"], enc_t["attention_mask"])
        split_logits = forward_from_layer8(model, h8, enc_t["attention_mask"])
        diff = float((full_logits - split_logits).abs().max().item())
    print(f"[VERIFY] Split-forward logits parity: max_abs_diff={diff:.3e} (atol=1e-5)")
    assert diff < 1e-5, f"Split-forward mismatch: {diff}"

    dev_df, _, splits = _load_all_splits()
    g42 = build_directions_and_gate42(model, tok, device, dev_df, splits, remote=remote)

    # Select 500 pure-cluster positives per feature (from val_holdout — separate from trainval fitting!)
    va_set = set(splits["splits"]["main"]["val_holdout"])
    mask_id = int(tok.mask_token_id)

    dfs_out = []
    for feat, opp, grp, col, kind in (
        ("TM", "SP", "A_only", "Transmembrane", "TRANSMEM"),
        ("SP", "TM", "B_only", "Signal peptide", "SIGNAL"),
    ):
        prot_df = dev_df[(dev_df["accession"].isin(va_set)) & (dev_df["group"] == grp)].copy()
        df_f, status = run_erasure_feature(feat, opp, col, kind, prot_df, g42["bundles"], model, tok, device, mask_id, allow_pause=(not remote))
        if status["status"] == "paused_for_gpu_decision":
            rep = {"status": "paused_for_gpu_decision", "gate_4_2": g42["info"], "benchmark": status}
            (OUT_DIR / "erasure_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            print(f"[PAUSED] ETA {status['eta_both_hours']}h > 2.5h local threshold. Gate 4.2 & benchmark saved.")
            return
        dfs_out.append(df_f)

    df_all = pd.concat(dfs_out, ignore_index=True)
    rep = summarize_erasure(df_all, g42["info"])
    print("\n=== STEP 4 ERASURE SUMMARY ===")
    print(pd.DataFrame(rep["summary"])[["feature", "condition", "mean_ddlogp", "ci95_lo", "ci95_hi", "ratio_vs_3x_p95", "dose_spearman_rho", "verdict"]].to_string(index=False))
    print(f"\n[OK] Saved Step 4 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
