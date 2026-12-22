"""项目总入口脚本。

用法：
    python3 run.py --stage 0 [--smoke]

说明：
- 支持的阶段参数：0, 1, 2, 4, 5, 5.5, 7。
- 阶段 6（最终评估）禁止通过本入口触发，必须经过闸门检查后单独运行 `final_eval.py`。
"""

import argparse
import sys

import check_integrity
import config

ALLOWED_STAGES = ("0", "1", "2", "4", "5", "5.5", "7")


def print_config_summary() -> None:
    """打印当前 config.py 的冻结项与待定项状态摘要。"""
    frozen = {
        "MAIN_SEED": config.MAIN_SEED,
        "SEEDS": config.SEEDS,
        "SMOKE_N": config.SMOKE_N,
        "PROBE_ALPHA": config.PROBE_ALPHA,
        "PROBE_L1_RATIO": config.PROBE_L1_RATIO,
        "PROBE_MAX_ITER": config.PROBE_MAX_ITER,
        "PROBE_CLASS_WEIGHT": config.PROBE_CLASS_WEIGHT,
        "MIN_GROUP_PROTEINS": config.MIN_GROUP_PROTEINS,
    }
    pending_names = [
        "EVAL_DESIGN",
        "FEATURE_PAIR",
        "EVIDENCE_LEVEL",
        "MODEL_KEY",
        "MIN_SEQ_LEN",
        "MAX_SEQ_LEN",
        "LAYER_SCAN_FRACTIONS",
        "FROZEN_LAYER",
        "POOLING",
        "ALT_POOLINGS",
        "CLUSTER_TOOL",
        "CLUSTER_MIN_SEQ_ID",
        "CLUSTER_COV",
        "CLUSTER_COV_MODE",
        "COS_FAILURE_THRESHOLD",
        "MIN_GROUP_CLUSTERS",
        "N_BOOTSTRAP",
    ]
    pending = {name: getattr(config, name) for name in pending_names}

    print("=== config.py 摘要 ===")
    print("项目目录:", config.PROJECT_ROOT)
    print("已冻结参数:")
    for k, v in frozen.items():
        print(f"  - {k}: {v}")
    print(f"已录入参考 ESM-2 模型数: {len(config.ESM2_MODELS)} ({', '.join(config.ESM2_MODELS)})")
    print("待用户确认项（未定前不得开跑实验）:")
    for k, v in pending.items():
        status = "待定 (None)" if v is None else repr(v)
        print(f"  - {k}: {status}")


def main() -> int:
    parser = argparse.ArgumentParser(description="ESM-2 探针组合泛化项目总入口")
    parser.add_argument(
        "--stage",
        required=True,
        help="要运行的阶段：0, 1, 2, 4, 5, 5.5, 7（阶段 6 请独立运行 final_eval.py）",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="以 SMOKE_N 冒烟模式运行（不碰 cache/test_AB/）",
    )
    args = parser.parse_args()

    stage = args.stage.strip()
    if stage == "6":
        print(
            "[ERROR] 阶段 6（最终评估）禁止通过 run.py 运行；"
            "请在阶段 6 闸门全部通过且用户明确说“跑”后，单独运行 final_eval.py。",
            file=sys.stderr,
        )
        return 2

    if stage not in ALLOWED_STAGES:
        print(
            f"[ERROR] 不支持的阶段: {stage!r}。可选：{', '.join(ALLOWED_STAGES)}",
            file=sys.stderr,
        )
        return 2

    if stage == "0":
        rc = check_integrity.run_checks()
        if rc != 0:
            return rc
        print_config_summary()
        return 0

    if stage == "1":
        print("[ERROR] 阶段 1 为复现参考项目（taodor24/esm2-composition-probe），请按 项目大纲.md 单独执行。", file=sys.stderr)
        return 1

    if stage == "2":
        import data
        data.run_stage2_feature_pairs(smoke=args.smoke)
        return 0

    if stage == "4":
        import data
        import embed
        data.run_stage4_data(smoke=args.smoke)
        embed.run_stage4_embed(smoke=args.smoke)
        return 0

    if stage == "5":
        import experiment
        experiment.run_stage5(smoke=args.smoke)
        return 0

    if stage == "5.5":
        import experiment
        experiment.run_stage5_5(smoke=args.smoke)
        return 0

    if stage == "7":
        print("[ERROR] 阶段 7（稳健性实验）尚未实现。", file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
