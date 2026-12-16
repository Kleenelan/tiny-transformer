# -*- coding: utf-8 -*-
"""训练用 Batch 对象：持有一个批次的数据及其掩码。

对一个 padded 的 (src, tgt) 批次:
- src_mask: 屏蔽源序列 padding，形状 (batch, 1, src_len)
- tgt = tgt[:, :-1]，作为解码器输入（右移一位）
- tgt_y = tgt[:, 1:]，作为要预测的标签
- tgt_mask: 同时屏蔽 padding 与未来位置
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from .masks import causal_mask, make_padding_mask


@dataclass
class Batch:
    src: torch.Tensor
    tgt: Optional[torch.Tensor] = None
    pad: int = 2

    src_mask: torch.Tensor = field(init=False)
    tgt_y: Optional[torch.Tensor] = field(init=False, default=None)
    tgt_mask: Optional[torch.Tensor] = field(init=False, default=None)
    ntokens: Optional[torch.Tensor] = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.src_mask = make_padding_mask(self.src, self.pad)
        if self.tgt is not None:
            self.tgt, self.tgt_y = self.tgt[:, :-1], self.tgt[:, 1:]
            self.tgt_mask = (
                make_padding_mask(self.tgt, self.pad)
                & causal_mask(self.tgt.size(-1), device=self.tgt.device)
            )
            self.ntokens = (self.tgt_y != self.pad).sum()
