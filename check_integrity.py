"""项目完整性与阶段前置检查脚本。

用法：
    python3 check_integrity.py

阶段 0–3：检查必需文档、骨架文件与 config.py 已冻结常量；若尚无 data/groups.tsv，跳过数据检查并返回 0。
阶段 4+ ：检查行数、accession 唯一性、无 NaN、无全零向量、split hash 等（待阶段 4 实现）。
"""

from pathlib import Path
import sys

import config

REQUIRED_FILES = [
    "CLAUDE.md",
    "项目大纲.md",
    "运行循环.md",
    "进度.md",
    "偏离记录.md",
    "config.py",
]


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
    """阶段 4+ 数据、缓存与 split hash 完整性检查入口（待阶段 4 实现）。"""
    raise NotImplementedError("阶段 4+ 数据与缓存完整性检查将在阶段 4 实现。")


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

    try:
        stage4_errors = check_stage4_data_and_cache(root)
    except NotImplementedError as exc:
        print(f"[SKIP] {exc}")
        return 0

    if stage4_errors:
        for err in stage4_errors:
            print(err)
        return 1

    print("[OK] 阶段 4+ 数据与缓存检查通过。")
    return 0


if __name__ == "__main__":
    sys.exit(run_checks())
