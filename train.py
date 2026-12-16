# -*- coding: utf-8 -*-
"""单独执行 Multi30k 德->英翻译模型的训练。

用法:
    python train.py                     # 单卡训练 8 epoch（默认配置）
    python train.py --epochs 2          # 自定义训练轮数
    python train.py --device cpu        # CPU 训练（很慢，仅建议验证用）
    python train.py --device cuda:1     # 在指定的单张 GPU 上训练
    python train.py --distributed       # 使用全部 GPU 做 DDP 分布式训练
    python train.py --prefix exp1_      # 自定义 checkpoint 文件名前缀

训练产物: 每 epoch 保存 <prefix><epoch>.pt，最后保存 <prefix>final.pt
"""

from __future__ import annotations

import argparse

import torch

from config import TrainConfig
from data import load_tokenizers, load_vocab
from training import train_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs", type=int, default=8, help="训练轮数（默认 8）"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="批大小（默认 32）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="单进程训练设备: cpu / cuda / cuda:0 / cuda:1 ..."
        "（默认 cuda:0 若可用；CPU 训练很慢，仅建议验证用）",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="使用全部可用 GPU 进行 DDP 分布式训练（优先于 --device）",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="multi30k_model_",
        help="checkpoint 文件名前缀（默认 multi30k_model_）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading tokenizers ...")
    tokenizers = load_tokenizers()
    print("Loading / building vocabulary ...")
    vocab_src, vocab_tgt = load_vocab(*tokenizers)

    config = TrainConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        checkpoint_prefix=args.prefix,
        distributed=args.distributed,
    )

    train_model(
        vocab_src,
        vocab_tgt,
        tokenizers,
        config,
        device=torch.device(args.device),
    )


if __name__ == "__main__":
    main()
