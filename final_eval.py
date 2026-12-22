"""阶段 6 专用最终评估脚本（原则上只运行一次）。

关键约束（CLAUDE.md 红线 1/9/10、运行循环.md 第 5 节）：
- 仅在阶段 6 闸门全部通过且用户明确说“跑”之后执行。
- 运行前必须执行 `git tag final-eval-<日期>`。
- 本脚本是全项目中唯一允许读取 `cache/test_AB/` 的脚本。
- 结果只能追加写入 `results/final/`，不得覆盖历史结果。
- 结果判读必须严格遵循已预注册的 CLAUDE.md 第 10 节流程，不得事后改设计。
"""


def main() -> None:
    """阶段 6：在 A+B 组上执行一次性最终评估并追加写入 results/final/。"""
    raise NotImplementedError(
        "阶段 6 尚未开放：必须先通过阶段 0–5.5、独立泄漏审查、预注册校验及用户明确指令“跑”。"
    )


if __name__ == "__main__":
    main()
