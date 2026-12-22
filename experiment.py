"""阶段 5（探针、基线、统计检验）与阶段 5.5（规律验证序列手术）骨架。

关键约束（CLAUDE.md 第 4、6、7、10 节）：
- 严格禁止读取 cache/test_AB/（A+B 组仅由 final_eval.py 在阶段 6 读取一次）。
- 标准化、PCA、残差化等须拟合的步骤一律放进 sklearn.pipeline.Pipeline，仅在训练折 fit。
- 逻辑回归使用 sklearn 1.10.0 写法：LogisticRegression(alpha=..., l1_ratio=0.0, ...)。
- 层扫描、超参选择、阈值（最大化 MCC）选择仅在训练/验证折上进行。
- 所有基线（B0–B7）共用同一 splits.json 与同一 run_probe() 入口。
- B3（组成保持打乱）须打乱序列后重新过 ESM-2；B5（随机初始化）须断言权重 != 官方权重。
- 打乱标签基线须整簇打乱并重跑完整管线（禁止用 permutation_test_score 的 groups= 表示簇）。
- 阶段 5.5（V1 切除、V2 插入、V3 打乱、V4 未见簇）须配假手术对照，手术序列单独存 cache/surgery/。
"""


def run_stage5(smoke: bool = False) -> None:
    """阶段 5：层扫描、训练 A/B 探针、cos(w_A, w_B)、B0–B7 基线、置换检验、selectivity 与 bootstrap。"""
    raise NotImplementedError("阶段 5 尚未实现（需先完成阶段 4）。")


def run_stage5_5(smoke: bool = False) -> None:
    """阶段 5.5：规律验证关卡（V1–V4 序列手术及假手术对照）。"""
    raise NotImplementedError("阶段 5.5 尚未实现（需先完成阶段 5 并由用户确认手术细则）。")
