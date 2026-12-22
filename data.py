"""阶段 2（候选特征对统计）与阶段 4（数据下载、过滤、分组、聚类、匹配、划分）骨架。

关键约束（CLAUDE.md 第 6 节 A/B/D）：
- 使用 UniProt stream 接口下载，记录响应头 X-UniProt-Release，断言行数 == X-Total-Results。
- 只使用 CLAUDE.md 9.2 核实过的字段名。
- 每一步过滤必须记录丢弃数量到 data/filter_stats.csv。
- 序列按 MD5 去重，accession 唯一，四组间无重叠。
- 所有表连接一律使用 pd.merge(..., on="accession", how="inner", validate="one_to_one")。
- FASTA 头写为 >accession 后再交由聚类工具处理；断言每条蛋白都有簇 ID。
- Neither 组匹配后报告 SMD；按簇划分训练/验证集，A+B 组单独划入 test_AB。
"""


def run_stage2_feature_pairs(smoke: bool = False) -> None:
    """阶段 2：统计候选特征对的四组蛋白数、簇数、共现 OR 与匹配后 SMD。"""
    raise NotImplementedError("阶段 2 尚未实现（需先完成阶段 0、1 并由用户确认候选特征对）。")


def run_stage4_data(smoke: bool = False) -> None:
    """阶段 4：下载、过滤、去重、分四组、聚类、匹配、划分并写出 splits.json。"""
    raise NotImplementedError("阶段 4 尚未实现（需先完成阶段 2、3 预注册）。")
