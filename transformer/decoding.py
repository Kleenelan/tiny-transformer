# -*- coding: utf-8 -*-
"""自回归贪心解码：每次把已生成序列再输入 Decoder，取最后一个位置的
最大概率 token 追加到输出。"""

from __future__ import annotations

import torch

from .masks import causal_mask
from .model import EncoderDecoder


def greedy_decode(
    model: EncoderDecoder,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    start_symbol: int,
) -> torch.Tensor:
    """贪心解码生成 shape ``(1, max_len)`` 的 token id 序列。

    注意: 这里不做 early stop；调用方可按 ``</s>`` 截断结果。
    """
    memory = model.encode(src, src_mask)

    ys = torch.full(
        (1, 1),
        start_symbol,
        dtype=src.dtype,
        device=src.device,
    )
    for _ in range(max_len - 1):
        tgt_mask = causal_mask(ys.size(1), device=src.device)
        out = model.decode(memory, src_mask, ys, tgt_mask)
        log_probs = model.generator(out[:, -1])
        next_word = log_probs.argmax(dim=-1)
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
    return ys
