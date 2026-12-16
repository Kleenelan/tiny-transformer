# -*- coding: utf-8 -*-
"""标签平滑损失与简单损失计算封装。"""

from __future__ import annotations

import torch
import torch.nn as nn

from .model import Generator


class LabelSmoothing(nn.Module):
    """标签平滑（KL 散度）。

    对每个目标 token:
    - 正确类别概率为 ``1 - smoothing``；
    - 其余 ``smoothing`` 质量平均分给除 padding 外的所有类别；
    - 目标为 padding 的样本整行设为 0，不参与损失。
    """

    def __init__(
        self, size: int, padding_idx: int, smoothing: float = 0.0
    ):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist: torch.Tensor | None = None

    def forward(
        self, log_probs: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        if log_probs.size(1) != self.size:
            raise ValueError(
                f"词表维度不匹配: {log_probs.size(1)} != {self.size}"
            )

        true_dist = log_probs.detach().clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(
            1,
            target.detach().unsqueeze(1),
            self.confidence,
        )
        true_dist[:, self.padding_idx] = 0

        pad_rows = torch.nonzero(target.detach() == self.padding_idx)
        if pad_rows.dim() > 0:
            true_dist.index_fill_(0, pad_rows.squeeze(), 0.0)

        self.true_dist = true_dist
        return self.criterion(log_probs, true_dist.detach())


class SimpleLossCompute:
    """把 Generator 输出与标签先算损失，再除以非 padding token 数归一化。

    ``__call__`` 返回 ``(用于日志的未归一化损失, 用于反向传播的归一化损失)``。
    """

    def __init__(
        self, generator: Generator, criterion: LabelSmoothing
    ):
        self.generator = generator
        self.criterion = criterion

    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs = self.generator(x)
        loss = (
            self.criterion(
                log_probs.contiguous().view(-1, log_probs.size(-1)),
                y.contiguous().view(-1),
            )
            / norm
        )
        return loss.detach() * norm, loss
