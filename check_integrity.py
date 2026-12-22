"""项目完整性与阶段前置检查脚本。

用法：
    python3 check_integrity.py

阶段 0–3：检查必需文档、骨架文件与 config.py 已冻结常量；若尚无 data/groups.tsv，跳过数据检查并返回 0。
阶段 4+ ：检查行数、accession/MD5/cluster 唯一性、无跨组/跨划分重叠、split hash、
          非测试缓存无 NaN/全零行/维度一致，以及 cache/test_AB/ 的仅 stat() 时间戳校验（不读取内容）。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import config

REQUIRED_FILES = [
    "CLAUDE.md",
    "项目大纲.md",
    "运行循环.md",
    "进度.md",
    "偏离记录.md",
    "config.py",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_stage0_skeleton(root: Path) -> list[str]:
    """检查阶段 0 必需文件与已冻结的基础配置项。"""
    errors: list[str] = []

    for rel in REQUIRED_FILES:
        path = root / rel
        if not path.is_file():
            errors.append(f"[FAIL] 缺少必需文件: {rel}")

    if config.MAIN_SEED != 42:
        errors.append(f"[FAIL] config.MAIN_SEED 应为 42，当前为 {config.MAIN_SEED!r}")
    if config.SEEDS != [0, 1, 2, 3, 4]:
        errors.append(f"[FAIL] config.SEEDS 应为 [0, 1, 2, 3, 4]，当前为 {config.SEEDS!r}")
    if config.SMOKE_N != 30:
        errors.append(f"[FAIL] config.SMOKE_N 应为 30，当前为 {config.SMOKE_N!r}")

    return errors


def check_stage4_data_and_cache(root: Path) -> list[str]:
    """阶段 4+ 数据、划分 hash、非测试缓存与 test_AB 时间戳完整性检查。"""
    import h5py
    import numpy as np
    import pandas as pd

    errors: list[str] = []
    groups_path = config.DATA_DIR / "groups.tsv"
    splits_path = config.DATA_DIR / "splits.json"

    df = pd.read_csv(groups_path, sep="\t")
    if len(df) != 9658:
        errors.append(f"[FAIL] groups.tsv 行数应为 9658，当前为 {len(df)}")
    for col in ("accession", "seq_md5", "cluster_id"):
        if not df[col].is_unique:
            errors.append(f"[FAIL] groups.tsv 列 {col} 不唯一")
    for g in ("A_only", "B_only", "AB", "Neither"):
        sub = df[df["group"] == g]
        if len(sub) < config.MIN_GROUP_PROTEINS:
            errors.append(f"[FAIL] 组 {g} 蛋白数 {len(sub)} < {config.MIN_GROUP_PROTEINS}")
        if sub["cluster_id"].nunique() < config.MIN_GROUP_CLUSTERS:
            errors.append(f"[FAIL] 组 {g} 簇数 {sub['cluster_id'].nunique()} < {config.MIN_GROUP_CLUSTERS}")

    if not splits_path.is_file():
        errors.append("[FAIL] 缺少 data/splits.json")
        return errors

    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    if payload.get("groups_tsv_sha256") != _sha256_file(groups_path):
        errors.append("[FAIL] groups.tsv SHA256 与 splits.json 不一致")

    saved_hash = payload.get("splits_sha256")
    payload_no_hash = {k: v for k, v in payload.items() if k != "splits_sha256"}
    canon = json.dumps(payload_no_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if saved_hash != hashlib.sha256(canon).hexdigest():
        errors.append("[FAIL] splits.json 内部 splits_sha256 校验失败")

    acc2clu = dict(zip(df["accession"], df["cluster_id"]))
    test_ab_set = set(payload["test_AB"]["all"])
    test_ab_clu = {acc2clu[a] for a in test_ab_set}
    for sname, sp in payload["splits"].items():
        tr = set(sp["trainval"])
        va = set(sp["val_holdout"])
        tr_c = {acc2clu[a] for a in tr}
        va_c = {acc2clu[a] for a in va}
        if tr & va or tr & test_ab_set or va & test_ab_set:
            errors.append(f"[FAIL] 划分 {sname} 存在 accession 重叠")
        if tr_c & va_c or tr_c & test_ab_clu or va_c & test_ab_clu:
            errors.append(f"[FAIL] 划分 {sname} 存在簇重叠")

    # 检查非测试集 embedding 缓存（若存在）
    model_info = config.ESM2_MODELS[config.MODEL_KEY]
    rev_short = model_info["revision"][:8]
    train_h5 = config.CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_trainval.h5"
    test_h5 = config.TEST_AB_CACHE_DIR / f"esm2_t33_650M_UR50D_{rev_short}_len{config.MIN_SEQ_LEN}-{config.MAX_SEQ_LEN}_{config.POOLING}_test_AB.h5"
    expected_dev = set(df["accession"]) - test_ab_set

    if train_h5.is_file():
        with h5py.File(train_h5, "r") as f:
            accs = [a.decode("utf-8") if isinstance(a, (bytes, bytearray)) else str(a) for a in f["accessions"][:]]
            if set(accs) != expected_dev or len(accs) != len(expected_dev):
                errors.append(f"[FAIL] trainval.h5 accession 集合不匹配 ({len(accs)} vs {len(expected_dev)})")
            for L in config.LAYER_SCAN_LAYERS:
                arr = f[f"layer_{L}"][:]
                if arr.shape != (len(expected_dev), model_info["hidden_size"]):
                    errors.append(f"[FAIL] trainval.h5 layer_{L} 形状异常: {arr.shape}")
                if np.isnan(arr).any():
                    errors.append(f"[FAIL] trainval.h5 layer_{L} 含 NaN")
                if (arr == 0).all(axis=1).any():
                    errors.append(f"[FAIL] trainval.h5 layer_{L} 含全零行")
    else:
        print(f"[INFO] 尚未生成 {train_h5.name}（embedding 尚未拉回）")

    # 仅用 stat() 检查 test_AB 文件存在与 mtime 晚于 预注册.md 首次 commit 时间，绝不读取内容！
    if test_h5.is_file():
        test_mtime = test_h5.stat().st_mtime
        prereg_ts_str = subprocess.check_output(
            ["git", "log", "--diff-filter=A", "--format=%ct", "-n", "1", "--", "预注册.md"],
            cwd=str(root),
            text=True,
        ).strip()
        if prereg_ts_str:
            prereg_ts = float(prereg_ts_str)
            if test_mtime <= prereg_ts:
                errors.append(f"[FAIL] test_AB.h5 mtime ({test_mtime}) 早于或等于 预注册.md 首次 commit ({prereg_ts})")
        else:
            errors.append("[FAIL] 未找到 预注册.md 的 git commit 时间戳")
    elif train_h5.is_file():
        errors.append(f"[FAIL] 缺少隔离缓存文件 {test_h5}")

    return errors


def run_checks() -> int:
    root = config.PROJECT_ROOT
    errors = check_stage0_skeleton(root)
    if errors:
        for err in errors:
            print(err)
        return 1

    print("[OK] 必需文档与骨架文件检查通过。")
    print(
        f"[OK] 基础冻结参数检查通过: MAIN_SEED={config.MAIN_SEED}, "
        f"SEEDS={config.SEEDS}, SMOKE_N={config.SMOKE_N}"
    )

    groups_file = config.DATA_DIR / "groups.tsv"
    if not groups_file.is_file():
        print("[SKIP] 尚未到阶段 4（未找到 data/groups.tsv），跳过数据与缓存检查")
        return 0

    stage4_errors = check_stage4_data_and_cache(root)
    if stage4_errors:
        for err in stage4_errors:
            print(err)
        return 1

    print("[OK] 阶段 4+ 数据、划分 hash 与缓存完整性检查通过（test_AB 仅做 stat 时间戳校验，未读取内容）。")
    return 0


if __name__ == "__main__":
    sys.exit(run_checks())
