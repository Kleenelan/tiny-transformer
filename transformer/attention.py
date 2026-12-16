# -*- coding: utf-8 -*-
"""缩放点积注意力与多头注意力。

读代码时可按下面两步理解:
1. ``scaled_dot_product_attention``: 单个注意力头内部的
   ``softmax(QK^T / sqrt(d_k)) V``；
2. ``MultiHeadedAttention``: 把 d_model 切成 h 个头分别做注意力，
   再拼接并用线性层融合。
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算缩放点积注意力。

    Args:
        query: 形状 ``(batch, heads, query_len, d_k)``
        key:   形状 ``(batch, heads, key_len, d_k)``
        value: 形状 ``(batch, heads, key_len, d_v)``
        mask:  形状可广播到 ``(batch, heads, query_len, key_len)``，
               True 表示该位置可见
        dropout: 可选的注意力权重 dropout

    Returns:
        (输出, 注意力权重)，输出形状 ``(batch, heads, query_len, d_v)``。
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask.bool(), -1e9)

    attention_weights = scores.softmax(dim=-1)
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    output = torch.matmul(attention_weights, value)
    return output, attention_weights


class MultiHeadedAttention(nn.Module):
    """多头注意力。

    输入/输出形状均为 ``(batch, seq_len, d_model)``。
    """

    def __init__(self, num_heads: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model({d_model}) 必须能被 num_heads({num_heads}) 整除"
            )

        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        projection = nn.Linear(d_model, d_model)
        self.linears = nn.ModuleList(
            [copy.deepcopy(projection) for _ in range(4)]
        )
        self.dropout = nn.Dropout(p=dropout)
        self.attn: Optional[torch.Tensor] = None

    def _split_heads(
        self, x: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """(batch, seq_len, d_model) -> (batch, heads, seq_len, d_k)。"""
        return (
            x.view(batch_size, -1, self.num_heads, self.d_k)
            .transpose(1, 2)
        )

    def _merge_heads(
        self, x: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """(batch, heads, seq_len, d_k) -> (batch, seq_len, d_model)。"""
        return (
            x.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.num_heads * self.d_k)
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = query.size(0)

        if mask is not None:
            # 同一份掩码应用到所有注意力头。
            mask = mask.unsqueeze(1)

        # 1) 计算 Q/K/V 投影，并拆分为多头。
        query, key, value = [
            self._split_heads(linear(x), batch_size)
            for linear, x in zip(
                self.linears, (query, key, value)
            )
        ]

        # 2) 每个头独立计算缩放点积注意力。
        attended, self.attn = scaled_dot_product_attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) 拼接所有头，再做输出线性变换。
        merged = self._merge_heads(attended, batch_size)
        return self.linears[-1](merged)
