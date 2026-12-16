# -*- coding: utf-8 -*-
"""Transformer 的基础积木：LayerNorm、残差连接、前馈网络、词嵌入、
位置编码。

所有模块使用稳定的参数命名，便于加载已训练权重。
"""

from __future__ import annotations

import copy
import math
from typing import Callable

import torch
import torch.nn as nn


def clone_layers(module: nn.Module, num_layers: int) -> nn.ModuleList:
    """深拷贝得到 num_layers 个结构相同、参数独立的层。"""
    return nn.ModuleList(
        [copy.deepcopy(module) for _ in range(num_layers)]
    )


class LayerNorm(nn.Module):
    """论文使用的 LayerNorm：``a_2 * (x - mean) / (std + eps) + b_2``。

    输入/输出形状: ``(..., features)``。
    """

    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class SublayerConnection(nn.Module):
    """残差连接 + 归一化。

    实际计算为 ``x + dropout(sublayer(norm(x)))``（Pre-LN 形式）。
    ``sublayer`` 可以是任意同维度的可调用模块。
    """

    def __init__(self, size: int, dropout: float):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, sublayer: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    """逐位置前馈网络: ``FFN(x) = max(0, x W1 + b1) W2 + b2``。

    输入/输出形状: ``(batch, seq_len, d_model)``。
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.w_1(x).relu()))


class Embeddings(nn.Module):
    """词嵌入，并按照论文乘以 sqrt(d_model)。

    输入形状 ``(batch, seq_len)`` 的 token id，
    输出形状 ``(batch, seq_len, d_model)``。
    """

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.lut = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.lut(token_ids) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """正弦/余弦位置编码。

    位置编码只依赖位置，不参与训练，注册为 buffer ``pe``。
    """

    def __init__(
        self, d_model: int, dropout: float, max_len: int = 5000
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)
