# -*- coding: utf-8 -*-
"""词表实现。

提供 ``vocab[token]``、``vocab(list_of_tokens)``、``get_stoi/get_itos``、
``set_default_index`` 等接口。
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Iterator, Sequence

import torch

SPECIALS = ["<s>", "</s>", "<blank>", "<unk>"]


class Vocab:
    """支持特殊符号与默认索引的简单词表。"""

    def __init__(
        self,
        tokens: Iterable[str],
        min_freq: int = 1,
        specials: Sequence[str] | None = None,
        default_index: int | None = None,
    ):
        specials = list(specials or [])
        counter = Counter(tokens)

        # 特殊符号固定排在最前，其余按频次降序、token 字典序排列。
        self.itos = list(specials)
        for token, freq in sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        ):
            if freq >= min_freq and token not in specials:
                self.itos.append(token)

        self.stoi = {
            token: index for index, token in enumerate(self.itos)
        }
        self._default_index = default_index

    def __getitem__(self, token: str) -> int:
        if token in self.stoi:
            return self.stoi[token]
        if self._default_index is not None:
            return self._default_index
        raise KeyError(
            f"Token '{token}' not found and no default index set."
        )

    def __call__(self, tokens: Iterable[str]) -> list[int]:
        return [self[token] for token in tokens]

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def get_stoi(self) -> dict[str, int]:
        return dict(self.stoi)

    def get_itos(self) -> list[str]:
        return list(self.itos)

    def set_default_index(self, index: int) -> None:
        self._default_index = index

    def lookup_indices(self, tokens: Iterable[str]) -> list[int]:
        return self(tokens)

    def lookup_tokens(self, indices: Iterable[int]) -> list[str]:
        return [self.itos[index] for index in indices]


def build_vocab_from_iterator(
    token_iterator: Iterator[Iterable[str]],
    min_freq: int = 1,
    specials: Sequence[str] | None = None,
) -> Vocab:
    """把多个句子的 token 流合并后构建 Vocab。"""
    tokens: list[str] = []
    for sentence_tokens in token_iterator:
        tokens.extend(sentence_tokens)
    return Vocab(tokens, min_freq=min_freq, specials=specials)


def load_vocab_file(path: str):
    """加载词表文件。"""
    return torch.load(path, weights_only=False)
