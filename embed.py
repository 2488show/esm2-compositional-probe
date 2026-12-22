"""ESM-2 embedding 计算、按 accession 缓存与物理隔离模块。

关键约束（CLAUDE.md 第 6 节 B/C、红线 1、预注册.md D 节）：
- 序列先 .upper()，显式 truncation=True, max_length=1024，编码后断言 len(ids) == len(seq) + 2。
- model.eval() + torch.no_grad()，fp32 推理；首批断言 torch.allclose(hs[-1], out.last_hidden_state, atol=1e-5)。
- 运行时断言 HfApi().model_info(repo).sha == revision。
- 按长度降序分批，按 token 预算动态分批；遇 OOM 自动减半并 empty_cache() 重试。
- 主池化 mean 严格排除 <cls>/<eos>/<pad>，断言参与平均的 token 数 == len(seq)。
- 同时支持预注册备选池化（n_term_70, max, oracle_span）与随机初始化（B5）。
- 支持断点续跑：按 accession 写入 HDF5（.h5），每 flush_every 条 flush 一次。
- 非测试集缓存放 cache/，A+B 终测集缓存放 cache/test_AB/，阶段 6 之前禁止任何脚本读取 test_AB/。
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


@torch.no_grad()
def _pool_layer(
    h: torch.Tensor,
    attn_mask: torch.Tensor,
    pooling: str,
    spans_batch: list[list[tuple[int, int]]] | None = None,
) -> np.ndarray:
    """对单层隐状态 (B, T, H) 做指定池化，返回 float32 numpy (B, H)。"""
    B, T, H = h.shape
    device = h.device
    mask = attn_mask.clone()
    mask[:, 0] = 0  # <cls>
    eos = attn_mask.sum(1) - 1
    mask[torch.arange(B, device=device), eos] = 0  # <eos>

    if pooling == "mean":
        m = mask.unsqueeze(-1).to(h.dtype)
        denom = m.sum(1).clamp(min=1)
        out = (h * m).sum(1) / denom
    elif pooling == "n_term_70":
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        # token 1..70 对应 N 端前 70 个真实残基
        n_mask = mask * (pos <= 70).to(mask.dtype)
        m = n_mask.unsqueeze(-1).to(h.dtype)
        denom = m.sum(1).clamp(min=1)
        out = (h * m).sum(1) / denom
    elif pooling == "max":
        m_bool = mask.bool().unsqueeze(-1)
        h_masked = h.masked_fill(~m_bool, float("-inf"))
        out = h_masked.max(dim=1).values
    elif pooling == "cls":
        out = h[:, 0, :]
    elif pooling == "oracle_span":
        assert spans_batch is not None, "oracle_span 需要提供 spans_batch"
        vecs = []
        for i in range(B):
            sp_mask = torch.zeros(T, device=device, dtype=h.dtype)
            seq_len = int(mask[i].sum().item())
            for a, b in spans_batch[i]:
                lo = max(1, int(a))
                hi = min(seq_len, int(b))
                if hi >= lo:
                    sp_mask[lo : hi + 1] = 1.0
            if sp_mask.sum() == 0:
                sp_mask = mask[i].to(h.dtype)
            vecs.append((h[i] * sp_mask.unsqueeze(-1)).sum(0) / sp_mask.sum().clamp(min=1))
        out = torch.stack(vecs, dim=0)
    else:
        raise ValueError(f"不支持的池化方式: {pooling}")

    return out.float().cpu().numpy()


def extract_embeddings_to_h5(
    input_tsv: str | Path,
    out_h5: str | Path,
    repo: str,
    revision: str,
    layers: list[int],
    pooling: str = "mean",
    max_len: int = 1024,
    max_tokens_per_batch: int = 4096,
    flush_every: int = 512,
    random_init: bool = False,
    random_seed: int = 42,
    device: str | None = None,
    meta_out: str | Path | None = None,
) -> dict[str, object]:
    """从输入 TSV (accession, sequence, length) 抽取多层 embedding 写入 .h5（支持断点续跑）。"""
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModel, AutoTokenizer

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

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    actual_sha = HfApi().model_info(repo).sha
    assert actual_sha == revision, f"模型 sha 不一致: actual={actual_sha} != expected={revision}"
    print(f"[INFO] 模型={repo} rev={revision} sha校验通过 device={device} random_init={random_init} pooling={pooling} layers={layers}")

    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    if random_init:
        cfg = AutoConfig.from_pretrained(repo, revision=revision)
        torch.manual_seed(random_seed)
        model = AutoModel.from_config(cfg)
        # 断言随机初始化权重确实不等于官方预训练权重（抽查第一层注意力 q weight）
        ref_model = AutoModel.from_pretrained(repo, revision=revision)
        w_rand = model.encoder.layer[0].attention.self.query.weight.detach()
        w_ref = ref_model.encoder.layer[0].attention.self.query.weight.detach()
        assert not torch.allclose(w_rand, w_ref), "随机初始化权重与预训练权重相等！"
        del ref_model
        print("[OK] 已断言 B5 随机初始化权重 != 官方预训练权重")
    else:
        model = AutoModel.from_pretrained(repo, revision=revision)

    model = model.to(device).eval()
    hidden_size = int(model.config.hidden_size)
    num_layers = int(model.config.num_hidden_layers)
    for L in layers:
        assert 0 <= L <= num_layers, f"层号越界: {L} (max={num_layers})"

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 读取已有断点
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
            f.attrs["random_init"] = random_init
            f.attrs["max_len"] = max_len
            f.attrs["hidden_size"] = hidden_size

    todo = df[~df["accession"].isin(done)].sort_values("length", ascending=False).reset_index(drop=True)
    print(f"[INFO] 目标总数={len(df)} 已缓存={len(done)} 待计算={len(todo)}")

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
            # 因为按长度降序排，批内最大长度为 todo.iloc[i]["length"] + 2
            max_l = int(todo.iloc[i]["length"]) + 2
            bs = max(1, tok_budget // max_l)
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
                assert len(hs) == num_layers + 1
                if not checked_last_hs:
                    assert torch.allclose(hs[-1], out.last_hidden_state, atol=1e-5), "hs[-1] != last_hidden_state!"
                    checked_last_hs = True

                # 断言平均池化有效 token 数 == 真实序列长度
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
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if tok_budget <= max_l:
                    raise
                tok_budget = max(max_l, tok_budget // 2)
                print(f"[WARN] OOM -> 缩小 tok_budget={tok_budget} 重试 i={i}")
                continue

            buf_accs.extend(accs)
            for L in layers:
                buf_vecs[L].append(batch_res[L])
            i += len(chunk)

            if len(buf_accs) >= flush_every:
                _flush(buf_accs, buf_vecs)

            if (i - last_log) >= 500 or i == n_todo:
                mem_gb = torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0.0
                print(
                    f"[PROG] {len(done) + i}/{len(df)} ({(len(done) + i) / len(df):.1%}) "
                    f"| rate={rate:.1f} seq/s | elapsed={elapsed:.1f}s | peak_mem={mem_gb:.2f} GB"
                )
                last_log = i

    _flush(buf_accs, buf_vecs)

    # 最终全量核验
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

    peak_mem_gb = float(torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
    elapsed_s = float(time.time() - t0)
    summary = {
        "input_tsv": str(input_tsv),
        "out_h5": str(out_h5),
        "repo": repo,
        "revision": revision,
        "actual_sha": actual_sha,
        "layers": layers,
        "pooling": pooling,
        "random_init": random_init,
        "n_sequences": int(len(df)),
        "hidden_size": hidden_size,
        "device": device,
        "dtype": "float32",
        "max_tokens_per_batch": tok_budget,
        "peak_mem_gb": round(peak_mem_gb, 3),
        "elapsed_sec": round(elapsed_s, 1),
    }
    if meta_out:
        Path(meta_out).parent.mkdir(parents=True, exist_ok=True)
        Path(meta_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] 完成并核验: {out_h5} | {len(df)} x {hidden_size} x {len(layers)} 层 | 耗时 {elapsed_s:.1f}s | 峰值显存 {peak_mem_gb:.2f} GB")
    return summary


def load_h5_aligned(h5_path: str | Path, accessions: list[str], layer: int) -> np.ndarray:
    """按 accession 严格对齐加载单个层的 embedding 矩阵，并断言无 NaN / 全零行。"""
    with h5py.File(h5_path, "r") as f:
        raw_accs = f["accessions"][:]
        acc_list = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in raw_accs]
        acc2idx = {a: idx for idx, a in enumerate(acc_list)}
        assert len(acc2idx) == len(acc_list), f"{h5_path} accession 不唯一！"
        missing = [a for a in accessions if a not in acc2idx]
        assert not missing, f"{h5_path} 缺少 {len(missing)} 条 accession（示例: {missing[:3]}）"
        mat = f[f"layer_{layer}"][:]
    idx = np.array([acc2idx[a] for a in accessions], dtype=np.int64)
    out = mat[idx].astype(np.float32)
    assert out.shape[0] == len(accessions)
    assert not np.isnan(out).any(), f"{h5_path} layer_{layer} 含 NaN！"
    assert not (out == 0).all(axis=1).any(), f"{h5_path} layer_{layer} 含全零行！"
    return out


def run_stage4_embed(smoke: bool = False) -> None:
    """本地入口占位；阶段 4 全量 650M 推理默认在 Colab GPU 上通过 CLI 调用本脚本完成。"""
    import config

    m = config.ESM2_MODELS[config.MODEL_KEY]
    layers = list(config.LAYER_SCAN_LAYERS)
    if smoke:
        dev_in = config.DATA_DIR / "embed_input_trainval.tsv"
        smoke_in = config.PROJECT_ROOT / "tmp" / "smoke_embed_input.tsv"
        smoke_in.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(dev_in, sep="\t")
        s_df = pd.concat([g.head(config.SMOKE_N) for _, g in df.groupby("group")], ignore_index=True)
        s_df.to_csv(smoke_in, sep="\t", index=False)
        smoke_out = config.PROJECT_ROOT / "tmp" / "smoke_embed.h5"
        extract_embeddings_to_h5(
            smoke_in, smoke_out, m["repo"], m["revision"], layers=layers, pooling=config.POOLING
        )
        return
    raise NotImplementedError("全量 650M embedding 请使用 CLI 在 Colab GPU 上运行 embed.py。")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="ESM-2 批量 embedding 抽取 CLI")
    ap.add_argument("--input-tsv", required=True)
    ap.add_argument("--out-h5", required=True)
    ap.add_argument("--repo", default="biohub/esm2_t33_650M_UR50D")
    ap.add_argument("--revision", default="08e4846e537177426273712802403f7ba8261b6c")
    ap.add_argument("--layers", default="0,8,16,25,33")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-tokens-per-batch", type=int, default=4096)
    ap.add_argument("--flush-every", type=int, default=512)
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--random-seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--meta-out", default=None)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]
    extract_embeddings_to_h5(
        input_tsv=args.input_tsv,
        out_h5=args.out_h5,
        repo=args.repo,
        revision=args.revision,
        layers=layers,
        pooling=args.pooling,
        max_len=args.max_len,
        max_tokens_per_batch=args.max_tokens_per_batch,
        flush_every=args.flush_every,
        random_init=args.random_init,
        random_seed=args.random_seed,
        device=args.device,
        meta_out=args.meta_out,
    )


if __name__ == "__main__":
    _cli()
