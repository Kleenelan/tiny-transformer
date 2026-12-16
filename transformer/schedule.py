# -*- coding: utf-8 -*-
"""论文中的 Noam 学习率调度：先线性 warmup，再按步数平方根衰减。"""

from __future__ import annotations


def rate(
    step: int,
    model_size: int,
    factor: float = 1.0,
    warmup: int = 4000,
) -> float:
    """计算第 step 步的学习率。

    ``step == 0`` 时按 1 处理，避免 0 的负指数在 LambdaLR 首次调用时报错。
    """
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5)
        * min(step ** (-0.5), step * warmup ** (-1.5))
    )
