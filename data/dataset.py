# -*- coding: utf-8 -*-
"""Multi30k 德->英数据: 下载/读取、spaCy 分词、词表构建、批处理与 DataLoader。"""

from __future__ import annotations

import gzip
import os
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, DistributedSampler

from .vocab import (
    SPECIALS,
    Vocab,
    build_vocab_from_iterator,
    load_vocab_file,
)

DATA_DIR = Path(__file__).resolve().parent / "Multi30k"

_MULTI30K_URL = (
    "https://raw.githubusercontent.com/multi30k/dataset/master/"
    "data/task1/raw/{file}"
)
_SPLIT_FILES = {
    "train": ("train.de.gz", "train.en.gz"),
    "valid": ("val.de.gz", "val.en.gz"),
    "test": ("test_2016_flickr.de.gz", "test_2016_flickr.en.gz"),
}


def _download_if_missing(url: str, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {destination}")
    urllib.request.urlretrieve(url, destination)


def _read_gzip_lines(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [line.rstrip("\n") for line in file]


def load_multi30k_splits():
    """返回 ``(train, valid, test)``，每个元素是 ``[(de, en), ...]`` 列表。"""
    splits = {}
    for split, (de_file, en_file) in _SPLIT_FILES.items():
        src_lines = []
        tgt_lines = []
        for filename, target in (
            (de_file, src_lines),
            (en_file, tgt_lines),
        ):
            path = DATA_DIR / filename
            _download_if_missing(
                _MULTI30K_URL.format(file=filename), path
            )
            target.extend(_read_gzip_lines(path))
        if len(src_lines) != len(tgt_lines):
            raise RuntimeError(f"{split} 德/英行数不一致")
        splits[split] = list(zip(src_lines, tgt_lines))
    return splits["train"], splits["valid"], splits["test"]


def load_tokenizers():
    """加载 spaCy 德/英分词器；缺失时自动下载模型。"""
    import spacy

    def _load(model_name: str):
        try:
            return spacy.load(model_name)
        except OSError:
            spacy.cli.download(model_name)
            return spacy.load(model_name)

    return _load("de_core_news_sm"), _load("en_core_web_sm")


def tokenize(text: str, tokenizer) -> list[str]:
    return [token.text for token in tokenizer.tokenizer(text)]


def yield_tokens(data_iter, tokenizer, index: int):
    for sentence_pair in data_iter:
        yield tokenize(sentence_pair[index], tokenizer)


def build_vocabulary(spacy_de, spacy_en):
    """用 train+valid+test 全部句子构建源/目标词表（min_freq=2）。"""
    all_splits = sum(load_multi30k_splits(), [])

    print("Building German Vocabulary ...")
    vocab_src = build_vocab_from_iterator(
        yield_tokens(all_splits, spacy_de, index=0),
        min_freq=2,
        specials=SPECIALS,
    )

    print("Building English Vocabulary ...")
    vocab_tgt = build_vocab_from_iterator(
        yield_tokens(all_splits, spacy_en, index=1),
        min_freq=2,
        specials=SPECIALS,
    )

    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])
    return vocab_src, vocab_tgt


def load_vocab(
    spacy_de,
    spacy_en,
    vocab_path: str = "vocab.pt",
) -> tuple[Vocab, Vocab]:
    """从 ``vocab.pt`` 加载词表；不存在时构建并保存。"""
    if not os.path.exists(vocab_path):
        vocab_src, vocab_tgt = build_vocabulary(spacy_de, spacy_en)
        torch.save((vocab_src, vocab_tgt), vocab_path)
    else:
        vocab_src, vocab_tgt = load_vocab_file(vocab_path)

    print("Finished.\nVocabulary sizes:")
    print(len(vocab_src))
    print(len(vocab_tgt))
    return vocab_src, vocab_tgt


def _encode_sentence(
    tokens: list[int],
    max_length: int,
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """截断/补齐一条 token id 序列到固定长度 max_length。"""
    if len(tokens) > max_length:
        tokens = tokens[:max_length]
    padded = tokens + [pad_id] * (max_length - len(tokens))
    return torch.tensor(padded, dtype=torch.long, device=device)


def collate_batch(
    batch,
    src_tokenizer,
    tgt_tokenizer,
    src_vocab: Vocab,
    tgt_vocab: Vocab,
    device: torch.device,
    max_padding: int = 128,
    pad_id: int = 2,
):
    """把一个 batch 的句子对变成等长的 ``(src_tokens, tgt_tokens)`` 张量。

    每条序列格式为 ``<s> tokens... </s>``，不足 ``max_padding`` 补 pad_id。
    """
    src_bos_id = src_vocab["<s>"]
    src_eos_id = src_vocab["</s>"]
    tgt_bos_id = tgt_vocab["<s>"]
    tgt_eos_id = tgt_vocab["</s>"]
    src_pad_id = src_vocab["<blank>"]

    src_list = []
    tgt_list = []
    for src_text, tgt_text in batch:
        src_tokens = (
            [src_bos_id]
            + src_vocab(tokenize(src_text, src_tokenizer))
            + [src_eos_id]
        )
        tgt_tokens = (
            [tgt_bos_id]
            + tgt_vocab(tokenize(tgt_text, tgt_tokenizer))
            + [tgt_eos_id]
        )
        src_list.append(
            _encode_sentence(
                src_tokens, max_padding, src_pad_id, device
            )
        )
        tgt_list.append(
            _encode_sentence(
                tgt_tokens, max_padding, pad_id, device
            )
        )

    return torch.stack(src_list), torch.stack(tgt_list)


def create_dataloaders(
    device: torch.device,
    vocab_src: Vocab,
    vocab_tgt: Vocab,
    tokenizers: tuple,
    batch_size: int = 12000,
    max_padding: int = 128,
    is_distributed: bool = True,
):
    """构建训练与验证 DataLoader。"""
    spacy_de, spacy_en = tokenizers
    train_data, valid_data, _ = load_multi30k_splits()

    pad_id = vocab_src["<blank>"]

    def collate_fn(batch):
        return collate_batch(
            batch,
            spacy_de,
            spacy_en,
            vocab_src,
            vocab_tgt,
            device,
            max_padding=max_padding,
            pad_id=pad_id,
        )

    train_sampler = (
        DistributedSampler(train_data) if is_distributed else None
    )
    valid_sampler = (
        DistributedSampler(valid_data) if is_distributed else None
    )

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        collate_fn=collate_fn,
    )
    valid_dataloader = DataLoader(
        valid_data,
        batch_size=batch_size,
        shuffle=False,
        sampler=valid_sampler,
        collate_fn=collate_fn,
    )
    return train_dataloader, valid_dataloader
