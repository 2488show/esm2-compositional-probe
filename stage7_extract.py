"""阶段 7 通用多设备（MPS / CUDA / CPU）ESM-2 embedding 抽取脚本。

严格遵循 embed.py 与 预注册.md 约束，且不修改 embed.py / config.py / results/final/：
- 运行时断言 HfApi().model_info(repo).sha == revision
- 序列先 .upper()，显式 truncation=True, max_length=1024，断言 token 数与有效残基数
- model.eval() + torch.no_grad()，fp32 推理
- 支持断点续跑 HDF5（按 accession 跳过已完成记录，定期 flush）
- 支持 MPS / CUDA OOM 自动减半 tok_budget 重试
- 支持已校验的层截断加速（仅当 max(layers) < num_layers 时）：
  先用真实批次在完整模型上跑出 ref_hs，再截断 encoder.layer[:L_max] 并置 emb_layer_norm_after=None，
  断言 torch.allclose(trunc_hs[L_max], ref_hs, atol=1e-6) 后才继续！
- 首次加载模型到 MPS 时做 1 条序列 CPU vs MPS 数值一致性核验并打印 max_abs_diff
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi
from transformers import AutoModel, AutoTokenizer

import config
from embed import _pool_layer

S7_CACHE = config.CACHE_DIR / "stage7"


def _empty_cache(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def _is_oom_error(err: Exception) -> bool:
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    msg = str(err).lower()
    return ("out of memory" in msg) or ("mps" in msg and ("memory" in msg or "buffer" in msg or "invalid buffer" in msg))


@torch.no_grad()
def _verify_cpu_mps_parity(model: AutoModel, tok: AutoTokenizer, sample_seq: str, device: str, layer_idx: int, atol: float) -> float:
    if device != "mps":
        return 0.0
    enc_cpu = tok([sample_seq], return_tensors="pt", padding=True, truncation=True, max_length=1024)
    model_cpu = model.to("cpu").eval()
    h_cpu = model_cpu(**enc_cpu, output_hidden_states=True).hidden_states[layer_idx].float()
    model = model.to(device).eval()
    enc_dev = {k: v.to(device) for k, v in enc_cpu.items()}
    h_dev = model(**enc_dev, output_hidden_states=True).hidden_states[layer_idx].float().cpu()
    _sync_device(device)
    max_diff = float((h_cpu - h_dev).abs().max().item())
    print(f"[PARITY] CPU vs {device} L{layer_idx} (len={len(sample_seq)}) | max_abs_diff={max_diff:.3e} | atol={atol:.1e}")
    assert torch.allclose(h_cpu, h_dev, atol=atol), f"CPU vs {device} 数值不一致: max_diff={max_diff:.3e} > atol={atol:.1e}"
    return max_diff


@torch.no_grad()
def _truncate_and_verify(model: AutoModel, tok: AutoTokenizer, sample_seqs: list[str], device: str, truncate_after_layer: int) -> AutoModel:
    num_layers = int(model.config.num_hidden_layers)
    assert 1 <= truncate_after_layer < num_layers, f"无需/不支持截断: L={truncate_after_layer}, num_layers={num_layers}"

    enc = tok(sample_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    enc = {k: v.to(device) for k, v in enc.items()}
    model = model.to(device).eval()

    full_out = model(**enc, output_hidden_states=True)
    ref_hs = full_out.hidden_states[truncate_after_layer].detach().clone()
    _sync_device(device)
    del full_out

    # 截断 encoder.layer 并移除 emb_layer_norm_after（HF EsmEncoder 会在最后一层后应用它）
    model.encoder.layer = model.encoder.layer[:truncate_after_layer]
    model.encoder.emb_layer_norm_after = None
    _empty_cache(device)

    trunc_out = model(**enc, output_hidden_states=True)
    trunc_hs = trunc_out.hidden_states[truncate_after_layer].detach()
    _sync_device(device)
    max_diff = float((trunc_hs - ref_hs).abs().max().item())
    print(f"[TRUNC] 截断至 L{truncate_after_layer}/{num_layers} 核验 | max_abs_diff={max_diff:.3e} (atol=1.0e-6)")
    assert torch.allclose(trunc_hs, ref_hs, atol=1e-6), f"截断后隐状态不一致: max_abs_diff={max_diff:.3e} > 1e-6"
    del ref_hs, trunc_hs, trunc_out
    _empty_cache(device)
    return model


def _load_verified_model(repo: str, revision: str, device: str, truncate_after_layer: int | None, sample_seqs: list[str], parity_layer: int, parity_atol: float):
    actual_sha = HfApi().model_info(repo).sha
    assert actual_sha == revision, f"模型 sha 不一致: actual={actual_sha} != expected={revision}"
    print(f"[INFO] 加载 {repo} @ {revision} (sha 校验通过) device={device}")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision).eval()

    # 若需截断，先在目标设备完成完整 vs 截断等价性断言，再做 CPU vs MPS 核验（节省 CPU 全 33 层开销）
    if truncate_after_layer is not None:
        assert parity_layer <= truncate_after_layer
        model = _truncate_and_verify(model, tok, sample_seqs, device, truncate_after_layer)
    else:
        model = model.to(device).eval()

    _verify_cpu_mps_parity(model, tok, sample_seqs[0], device, parity_layer, parity_atol)
    return model, tok, actual_sha


def extract_h5_any_device(
    input_tsv: str | Path,
    out_h5: str | Path,
    repo: str,
    revision: str,
    layers: list[int],
    pooling: str = "mean",
    max_len: int = 1024,
    max_tokens_per_batch: int = 4096,
    flush_every: int = 512,
    device: str = "mps",
    truncate_after_layer: int | None = None,
    parity_atol: float = 1e-5,
    model_bundle: tuple[AutoModel, AutoTokenizer, str] | None = None,
    meta_out: str | Path | None = None,
) -> dict[str, object]:
    t0 = time.time()
    input_tsv = Path(input_tsv)
    out_h5 = Path(out_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_tsv, sep="\t")
    assert {"accession", "sequence"}.issubset(df.columns), f"输入缺少必需列: {df.columns}"
    assert df["accession"].is_unique, "输入 accession 不唯一！"
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df["length"] = df["sequence"].str.len()
    assert df["length"].max() <= max_len - 2, f"存在超长序列: {df['length'].max()} > {max_len - 2}"

    sample_seqs = df.sort_values("length").iloc[:2]["sequence"].tolist()
    if model_bundle is None:
        model, tok, actual_sha = _load_verified_model(
            repo, revision, device, truncate_after_layer, sample_seqs, max(layers), parity_atol
        )
    else:
        model, tok, actual_sha = model_bundle

    hidden_size = int(model.config.hidden_size)
    effective_layers = len(model.encoder.layer)
    for L in layers:
        assert 0 <= L <= effective_layers, f"层号越界: {L} (effective_max={effective_layers})"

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
            f.attrs["pooling"] = pooling
            f.attrs["truncate_after_layer"] = -1 if truncate_after_layer is None else int(truncate_after_layer)
            f.attrs["max_len"] = max_len
            f.attrs["hidden_size"] = hidden_size

    todo = df[~df["accession"].isin(done)].sort_values("length", ascending=False).reset_index(drop=True)
    print(f"[INFO] {out_h5.name}: 目标={len(df)} 已缓存={len(done)} 待算={len(todo)} layers={layers} pooling={pooling} tok_b={max_tokens_per_batch}")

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
    tok_budget = max_tokens_per_batch
    i = 0
    n_todo = len(todo)
    last_log = 0

    with torch.no_grad():
        while i < n_todo:
            max_l = int(todo.iloc[i]["length"]) + 2
            bs = max(1, tok_budget // max_l)
            if device == "mps":
                if max_l > 700:
                    bs = min(bs, 2)
                elif max_l > 450:
                    bs = min(bs, 4)
                else:
                    bs = min(bs, 16)
            chunk = todo.iloc[i : i + bs]
            seqs = chunk["sequence"].tolist()
            accs = chunk["accession"].tolist()

            enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            for s, ids in zip(seqs, enc["input_ids"]):
                n_tok = int((ids != tok.pad_token_id).sum())
                assert n_tok == min(len(s), max_len - 2) + 2, f"tokenization 异常: len={len(s)} n_tok={n_tok}"
            enc = {k: v.to(device) for k, v in enc.items()}

            try:
                out = model(**enc, output_hidden_states=True)
                hs = out.hidden_states
                assert len(hs) == effective_layers + 1
                if not checked_last_hs and truncate_after_layer is None:
                    assert torch.allclose(hs[-1], out.last_hidden_state, atol=1e-5), "hs[-1] != last_hidden_state!"
                    checked_last_hs = True

                valid_counts = enc["attention_mask"].sum(1) - 2
                for s, vc in zip(seqs, valid_counts.tolist()):
                    assert int(vc) == len(s), f"有效 token 数异常: {vc} != {len(s)}"

                batch_res: dict[int, np.ndarray] = {}
                for L in layers:
                    vec = _pool_layer(hs[L], enc["attention_mask"], pooling=pooling)
                    assert vec.shape == (len(seqs), hidden_size)
                    assert not np.isnan(vec).any(), f"layer {L} 出现 NaN!"
                    assert not (vec == 0).all(axis=1).any(), f"layer {L} 出现全零行!"
                    batch_res[L] = vec
                del out, hs
            except Exception as err:
                if _is_oom_error(err):
                    _empty_cache(device)
                    if tok_budget <= max_l:
                        raise
                    tok_budget = max(max_l, tok_budget // 2)
                    print(f"[WARN] OOM ({type(err).__name__}) -> 缩小 tok_budget={tok_budget} 重试 i={i}")
                    continue
                raise

            buf_accs.extend(accs)
            for L in layers:
                buf_vecs[L].append(batch_res[L])
            i += len(chunk)

            if len(buf_accs) >= flush_every:
                _flush(buf_accs, buf_vecs)
                if device == "mps":
                    _empty_cache(device)

            if (i - last_log) >= 500 or i == n_todo:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0.0
                print(
                    f"[PROG] {out_h5.name}: {len(done) + i}/{len(df)} ({(len(done) + i) / len(df):.1%}) "
                    f"| rate={rate:.1f} seq/s | elapsed={elapsed:.1f}s"
                )
                last_log = i

    _flush(buf_accs, buf_vecs)

    with h5py.File(out_h5, "r") as f:
        saved_accs = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
        assert len(saved_accs) == len(df), f"最终行数不匹配: {len(saved_accs)} != {len(df)}"
        assert len(set(saved_accs)) == len(df), "最终 h5 accession 不唯一！"
        assert set(saved_accs) == set(df["accession"].tolist()), "最终 h5 accession 集合与输入不一致！"
        for L in layers:
            arr = f[f"layer_{L}"][:]
            assert arr.shape == (len(df), hidden_size), f"layer_{L} 形状异常: {arr.shape}"
            assert not np.isnan(arr).any(), f"layer_{L} 含 NaN！"
            assert not (arr == 0).all(axis=1).any(), f"layer_{L} 含全零行！"

    elapsed_s = float(time.time() - t0)
    summary = {
        "input_tsv": str(input_tsv),
        "out_h5": str(out_h5),
        "repo": repo,
        "revision": revision,
        "actual_sha": actual_sha,
        "layers": layers,
        "pooling": pooling,
        "truncate_after_layer": truncate_after_layer,
        "n_sequences": int(len(df)),
        "hidden_size": hidden_size,
        "device": device,
        "dtype": "float32",
        "max_tokens_per_batch": tok_budget,
        "elapsed_sec": round(elapsed_s, 1),
    }
    if meta_out:
        Path(meta_out).parent.mkdir(parents=True, exist_ok=True)
        Path(meta_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 完成并核验: {out_h5} | {len(df)} x {hidden_size} x {len(layers)} 层 | 耗时 {elapsed_s:.1f}s")
    return summary


def extract_multi_pool_l8(
    in_tsv: Path,
    out_h5: Path,
    model_bundle: tuple[AutoModel, AutoTokenizer, str],
    device: str = "mps",
    layer: int = 8,
    max_tokens: int = 4096,
    flush_every: int = 512,
) -> None:
    t0 = time.time()
    model, tok, actual_sha = model_bundle
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(in_tsv, sep="\t")
    assert df["accession"].is_unique
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df["length"] = df["sequence"].str.len()
    hidden = int(model.config.hidden_size)

    done: set[str] = set()
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(out_h5, "a") as f:
        if "accessions" in f:
            raw_accs = f["accessions"][:]
            done = {a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in raw_accs}
        else:
            f.create_dataset("accessions", shape=(0,), maxshape=(None,), dtype=str_dt, chunks=True)
            for key in ("cls_8", "n_term_70_8", "max_8"):
                f.create_dataset(key, shape=(0, hidden), maxshape=(None, hidden), dtype="float32", chunks=(min(256, max(1, len(df))), hidden))
            f.attrs["actual_sha"] = actual_sha
            f.attrs["layer"] = layer
            f.attrs["truncate_after_layer"] = layer

    todo = df[~df["accession"].isin(done)].sort_values("length", ascending=False).reset_index(drop=True)
    print(f"[INFO] {out_h5.name}: 目标={len(df)} 已缓存={len(done)} 待算={len(todo)} tok_b={max_tokens}")

    buf_accs: list[str] = []
    buf_cls: list[np.ndarray] = []
    buf_nt: list[np.ndarray] = []
    buf_mx: list[np.ndarray] = []

    def _flush() -> None:
        if not buf_accs:
            return
        n_new = len(buf_accs)
        with h5py.File(out_h5, "a") as f:
            old_n = f["accessions"].shape[0]
            f["accessions"].resize((old_n + n_new,))
            f["accessions"][old_n : old_n + n_new] = np.array(buf_accs, dtype=object)
            for key, bufs in (("cls_8", buf_cls), ("n_term_70_8", buf_nt), ("max_8", buf_mx)):
                arr = np.concatenate(bufs, axis=0).astype(np.float32)
                f[key].resize((old_n + n_new, hidden))
                f[key][old_n : old_n + n_new, :] = arr
            f.flush()
        buf_accs.clear(); buf_cls.clear(); buf_nt.clear(); buf_mx.clear()

    i, tok_b, last_log = 0, max_tokens, 0
    n_todo = len(todo)
    with torch.no_grad():
        while i < n_todo:
            max_l = int(todo.iloc[i]["length"]) + 2
            bs = max(1, tok_b // max_l)
            if device == "mps":
                if max_l > 700:
                    bs = min(bs, 2)
                elif max_l > 450:
                    bs = min(bs, 4)
                else:
                    bs = min(bs, 16)
            chunk = todo.iloc[i : i + bs]
            seqs = chunk["sequence"].tolist()
            accs = chunk["accession"].tolist()
            enc = tok(seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            for s, ids in zip(seqs, enc["input_ids"]):
                n_tok = int((ids != tok.pad_token_id).sum())
                assert n_tok == min(len(s), 1022) + 2
            enc = {k: v.to(device) for k, v in enc.items()}
            try:
                hs = model(**enc, output_hidden_states=True).hidden_states[layer]
                v_cls = _pool_layer(hs, enc["attention_mask"], "cls")
                v_nt = _pool_layer(hs, enc["attention_mask"], "n_term_70")
                v_mx = _pool_layer(hs, enc["attention_mask"], "max")
                for arr in (v_cls, v_nt, v_mx):
                    assert not np.isnan(arr).any() and not (arr == 0).all(axis=1).any()
                del hs
            except Exception as err:
                if _is_oom_error(err):
                    _empty_cache(device)
                    if tok_b <= max_l:
                        raise
                    tok_b = max(max_l, tok_b // 2)
                    print(f"[WARN] OOM -> 缩小 tok_b={tok_b} 重试 i={i}")
                    continue
                raise
            buf_accs.extend(accs)
            buf_cls.append(v_cls); buf_nt.append(v_nt); buf_mx.append(v_mx)
            i += len(chunk)
            if len(buf_accs) >= flush_every:
                _flush()
                if device == "mps":
                    _empty_cache(device)
            if (i - last_log) >= 500 or i == n_todo:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0.0
                print(f"[MULTI_POOL] {out_h5.name}: {len(done)+i}/{len(df)} ({(len(done)+i)/len(df):.1%}) | rate={rate:.1f} seq/s | elapsed={elapsed:.1f}s")
                last_log = i
    _flush()

    with h5py.File(out_h5, "r") as f:
        saved = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
        assert len(saved) == len(df) and len(set(saved)) == len(df)
        assert set(saved) == set(df["accession"].tolist())
        for key in ("cls_8", "n_term_70_8", "max_8"):
            arr = f[key][:]
            assert arr.shape == (len(df), hidden) and not np.isnan(arr).any()
    print(f"[OK] {out_h5} 完成并核验 | 耗时 {time.time()-t0:.1f}s")


def run_small_models(device: str) -> None:
    specs = [
        ("8M", [0, 2, 3, 5, 6], 4096 if device == "mps" else 16384),
        ("35M", [0, 3, 6, 9, 12], 4096 if device == "mps" else 12288),
        ("150M", [0, 8, 15, 23, 30], 3072 if device == "mps" else 8192),
    ]
    in_tr = config.DATA_DIR / "embed_input_trainval.tsv"
    in_te = config.DATA_DIR / "embed_input_test_AB.tsv"
    sample_seqs = pd.read_csv(in_tr, sep="\t").assign(length=lambda d: d["sequence"].str.len()).sort_values("length").iloc[:2]["sequence"].str.upper().tolist()

    for mkey, layers, tok_b in specs:
        info = config.ESM2_MODELS[mkey]
        bundle = _load_verified_model(info["repo"], info["revision"], device, None, sample_seqs, max(layers), 1e-5)
        for split_name, in_tsv in (("trainval", in_tr), ("test_AB", in_te)):
            out_h5 = S7_CACHE / f"esm2_{mkey}_mean_{split_name}.h5"
            extract_h5_any_device(
                input_tsv=in_tsv,
                out_h5=out_h5,
                repo=info["repo"],
                revision=info["revision"],
                layers=layers,
                pooling="mean",
                max_tokens_per_batch=tok_b,
                flush_every=512,
                device=device,
                model_bundle=bundle,
            )
        del bundle
        _empty_cache(device)


def run_poolings_l8(device: str, max_tokens: int) -> None:
    info = config.ESM2_MODELS["650M"]
    in_tr = config.DATA_DIR / "embed_input_trainval.tsv"
    in_te = config.DATA_DIR / "embed_input_test_AB.tsv"
    sample_seqs = pd.read_csv(in_tr, sep="\t").assign(length=lambda d: d["sequence"].str.len()).sort_values("length").iloc[:2]["sequence"].str.upper().tolist()
    bundle = _load_verified_model(info["repo"], info["revision"], device, 8, sample_seqs, 8, 1e-4)
    extract_multi_pool_l8(in_tr, S7_CACHE / "poolings_L8_trainval.h5", bundle, device=device, layer=8, max_tokens=max_tokens, flush_every=512)
    extract_multi_pool_l8(in_te, S7_CACHE / "poolings_L8_test_AB.h5", bundle, device=device, layer=8, max_tokens=max_tokens, flush_every=512)
    del bundle
    _empty_cache(device)


def run_split_cmp_l8(device: str, max_tokens: int) -> None:
    info = config.ESM2_MODELS["650M"]
    in_tsv = config.PROJECT_ROOT / "tmp" / "split_cmp_new_seqs.tsv"
    out_h5 = S7_CACHE / "split_cmp_650M_L8.h5"
    sample_seqs = pd.read_csv(in_tsv, sep="\t").assign(length=lambda d: d["sequence"].str.len()).sort_values("length").iloc[:2]["sequence"].str.upper().tolist()
    bundle = _load_verified_model(info["repo"], info["revision"], device, 8, sample_seqs, 8, 1e-4)
    extract_h5_any_device(
        input_tsv=in_tsv,
        out_h5=out_h5,
        repo=info["repo"],
        revision=info["revision"],
        layers=[8],
        pooling="mean",
        max_tokens_per_batch=max_tokens,
        flush_every=512,
        device=device,
        truncate_after_layer=8,
        model_bundle=bundle,
    )
    del bundle
    _empty_cache(device)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 7 多设备 ESM-2 embedding 抽取")
    ap.add_argument("--task", choices=("small_models", "poolings_l8", "split_cmp_l8", "generic"), required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--input-tsv", default=None)
    ap.add_argument("--out-h5", default=None)
    ap.add_argument("--model-key", default="650M")
    ap.add_argument("--layers", default="0,8,16,25,33")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--max-tokens-per-batch", type=int, default=4096)
    ap.add_argument("--flush-every", type=int, default=512)
    ap.add_argument("--truncate-max-layer", action="store_true")
    ap.add_argument("--meta-out", default=None)
    args = ap.parse_args()

    if args.task == "small_models":
        run_small_models(args.device)
    elif args.task == "poolings_l8":
        run_poolings_l8(args.device, args.max_tokens_per_batch)
    elif args.task == "split_cmp_l8":
        run_split_cmp_l8(args.device, args.max_tokens_per_batch)
    elif args.task == "generic":
        assert args.input_tsv and args.out_h5
        info = config.ESM2_MODELS[args.model_key]
        layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
        trunc = max(layers) if (args.truncate_max_layer and max(layers) < info["num_layers"]) else None
        atol = 1e-4 if args.model_key in ("650M", "3B") else 1e-5
        extract_h5_any_device(
            input_tsv=args.input_tsv,
            out_h5=args.out_h5,
            repo=info["repo"],
            revision=info["revision"],
            layers=layers,
            pooling=args.pooling,
            max_tokens_per_batch=args.max_tokens_per_batch,
            flush_every=args.flush_every,
            device=args.device,
            truncate_after_layer=trunc,
            parity_atol=atol,
            meta_out=args.meta_out,
        )


if __name__ == "__main__":
    main()
