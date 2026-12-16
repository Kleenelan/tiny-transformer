# -*- coding: utf-8 -*-
"""编码器层、解码器层以及由 N 层堆叠成的 Encoder / Decoder。

结构对应论文 Figure 1:
- EncoderLayer: 自注意力 -> 前馈网络
- DecoderLayer: 自注意力 -> 编码器-解码器注意力 -> 前馈网络
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadedAttention
from .modules import (
    LayerNorm,
    PositionwiseFeedForward,
    SublayerConnection,
    clone_layers,
)


class EncoderLayer(nn.Module):
    """编码器单层：自注意力子层 + 逐位置前馈子层。"""

    def __init__(
        self,
        size: int,
        self_attn: MultiHeadedAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clone_layers(
            SublayerConnection(size, dropout), 2
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # 子层 1: 所有位置互相可见的自注意力（受 mask 限制）。
        x = self.sublayer[0](
            x, lambda normed: self.self_attn(
                normed, normed, normed, mask
            )
        )
        # 子层 2: 逐位置前馈网络。
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    """解码器单层：自注意力 + 编码器-解码器注意力 + 前馈网络。"""

    def __init__(
        self,
        size: int,
        self_attn: MultiHeadedAttention,
        src_attn: MultiHeadedAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clone_layers(
            SublayerConnection(size, dropout), 3
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        # 子层 1: 解码器自注意力，mask 同时屏蔽 padding 和未来位置。
        x = self.sublayer[0](
            x, lambda normed: self.self_attn(
                normed, normed, normed, tgt_mask
            )
        )
        # 子层 2: Query 来自解码器，Key/Value 来自编码器输出 memory。
        x = self.sublayer[1](
            x, lambda normed: self.src_attn(
                normed, memory, memory, src_mask
            )
        )
        # 子层 3: 逐位置前馈网络。
        return self.sublayer[2](x, self.feed_forward)


class Encoder(nn.Module):
    """N 层编码器堆叠，最后加一次 LayerNorm。

    输入/输出形状均为 ``(batch, src_len, d_model)``。
    """

    def __init__(self, layer: EncoderLayer, num_layers: int):
        super().__init__()
        self.layers = clone_layers(layer, num_layers)
        self.norm = LayerNorm(layer.size)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    """N 层解码器堆叠，最后加一次 LayerNorm。

    输出形状 ``(batch, tgt_len, d_model)``。
    """

    def __init__(self, layer: DecoderLayer, num_layers: int):
        super().__init__()
        self.layers = clone_layers(layer, num_layers)
        self.norm = LayerNorm(layer.size)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)
