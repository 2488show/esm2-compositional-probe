"""阶段 4（ESM-2 embedding 计算与缓存）骨架。

关键约束（CLAUDE.md 第 6 节 B/C、红线 1）：
- 序列先 .upper()，编码后断言 len(ids) == len(seq) + 2（防止小写坍缩为 <unk>）。
- 显式传入 truncation=True, max_length=1024（模型默认 model_max_length=1e30）。
- 使用 model.eval() 与 torch.no_grad()，按长度排序分批；取完目标层立刻 .cpu()。
- 平均池化必须排除 <cls>、<eos>、<pad>，断言参与平均的 token 数等于真实序列长度。
- 缓存按 accession 为键，目录名含模型名、revision、长度规则、层、池化方式。
- A+B 测试组 embedding 必须单独存放在 cache/test_AB/，阶段 6 之前任何脚本不得读取。
- 加载缓存后断言无 NaN、无全零行，维度与 config.json 一致。
"""


def run_stage4_embed(smoke: bool = False) -> None:
    """阶段 4：计算并缓存 ESM-2 embedding（A+B 组单独存放于 cache/test_AB/）。"""
    raise NotImplementedError("阶段 4 embedding 尚未实现（需先完成阶段 3 预注册并确认模型/层/池化）。")
