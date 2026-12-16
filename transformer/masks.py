# -*- coding: utf-8 -*-
"""注意力使用的布尔掩码。

本项目中所有掩码都使用 ``True = 可见/保留``、``False = 屏蔽``：
- 注意力打分矩阵在应用掩码时会把 False 位置填成很大的负数；
- 这样在 softmax 之后这些位置的权重近似为 0。
"""

from __future__ import annotations

import torch


def causal_mask(
    size: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """生成下三角因果掩码，禁止每个位置看到未来的 token。

    返回形状 ``(1, size, size)``，可直接广播到
    ``(batch, heads, query_len, key_len)``。
    """
    future = torch.triu(
        torch.ones(size, size, dtype=torch.bool, device=device),
        diagonal=1,
    )
    return (~future).unsqueeze(0)


def make_padding_mask(
    tokens: torch.Tensor, pad_id: int
) -> torch.Tensor:
    """标记非 padding 的 token。

    输入 ``tokens`` 形状 ``(batch, seq_len)``，
    输出形状 ``(batch, 1, seq_len)``。
    """
    return (tokens != pad_id).unsqueeze(-2)


def make_target_mask(
    tgt: torch.Tensor, pad_id: int
) -> torch.Tensor:
    """同时屏蔽 target 中的 padding 与未来位置。

    输入形状 ``(batch, seq_len)``，输出形状 ``(batch, seq_len, seq_len)``。
    """
    padding = make_padding_mask(tgt, pad_id)
    causal = causal_mask(tgt.size(-1), device=tgt.device)
    return padding & causal
