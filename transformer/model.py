# -*- coding: utf-8 -*-
"""完整 Transformer 模型：Embedding -> Encoder -> Decoder -> Generator。"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.nn.functional import log_softmax

from .attention import MultiHeadedAttention
from .layers import Decoder, DecoderLayer, Encoder, EncoderLayer
from .modules import (
    Embeddings,
    PositionalEncoding,
    PositionwiseFeedForward,
)


class Generator(nn.Module):
    """把解码器输出投影到词表，并做 log_softmax。

    输入形状 ``(batch, seq_len, d_model)``，
    输出形状 ``(batch, seq_len, vocab_size)`` 的对数概率。
    """

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax(self.proj(x), dim=-1)


class EncoderDecoder(nn.Module):
    """标准 Encoder-Decoder Transformer。

    属性名固定为 ``encoder/decoder/src_embed/tgt_embed/generator``。
    """

    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: nn.Module,
        tgt_embed: nn.Module,
        generator: Generator,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def encode(
        self, src: torch.Tensor, src_mask: torch.Tensor
    ) -> torch.Tensor:
        """源序列 (batch, src_len) -> memory (batch, src_len, d_model)。"""
        return self.encoder(self.src_embed(src), src_mask)

    def decode(
        self,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        """根据 encoder memory 解码出 (batch, tgt_len, d_model)。"""
        return self.decoder(
            self.tgt_embed(tgt), memory, src_mask, tgt_mask
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        memory = self.encode(src, src_mask)
        return self.decode(memory, src_mask, tgt, tgt_mask)


def make_model(
    src_vocab_size: int,
    tgt_vocab_size: int,
    num_layers: int = 6,
    d_model: int = 512,
    d_ff: int = 2048,
    num_heads: int = 8,
    dropout: float = 0.1,
) -> EncoderDecoder:
    """按超参数组装完整 Transformer，并用 Xavier 初始化。"""
    clone = copy.deepcopy

    attention = MultiHeadedAttention(num_heads, d_model, dropout)
    feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)

    # Encoder 和 Decoder 共享同一份位置编码缓存，但嵌入层彼此独立。
    model = EncoderDecoder(
        encoder=Encoder(
            EncoderLayer(
                d_model, clone(attention), clone(feed_forward), dropout
            ),
            num_layers,
        ),
        decoder=Decoder(
            DecoderLayer(
                d_model,
                clone(attention),
                clone(attention),
                clone(feed_forward),
                dropout,
            ),
            num_layers,
        ),
        src_embed=nn.Sequential(
            Embeddings(d_model, src_vocab_size), clone(position)
        ),
        tgt_embed=nn.Sequential(
            Embeddings(d_model, tgt_vocab_size), clone(position)
        ),
        generator=Generator(d_model, tgt_vocab_size),
    )

    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
    return model
