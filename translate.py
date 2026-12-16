# -*- coding: utf-8 -*-
"""单独执行推理翻译：加载已训练的 multi30k_model_final.pt。

用法:
    python translate.py
        # 默认行为: 对验证集前 3 个句子做贪心解码，并与人工译文对照

    python translate.py "Zwei junge Männer spielen Fußball."
        # 翻译指定的德语句子（可传多个）

    python translate.py -n 10
        # 对照验证集前 10 个句子

    python translate.py --device cpu "...句子..."
    python translate.py --device cuda:0 "...句子..."
    python translate.py --device cuda:1 "...句子..."
        # 指定推理设备（默认: 有 CUDA 则 cuda:0，否则 cpu）

    python translate.py --device cuda:all "句子1" "句子2" ... "句子N"
        # 批量并行: 每张 GPU 各起一个子进程、各加载一份模型副本，
        # 句子集均分到各卡并行翻译。
        # （仅适用于一次翻译多句的场景；单句自回归解码无法用多卡加速）

前提: 已先运行 train.py，当前目录下存在 multi30k_model_final.pt 和 vocab.pt。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch

from data import create_dataloaders, load_tokenizers, load_vocab
from inference import check_outputs, load_model, translate_sentence


def run_dual_gpu(sentences):
    """把句子集均分到所有可用 GPU，每卡一个子进程并行翻译。"""
    num_gpus = torch.cuda.device_count()
    count = len(sentences)
    chunk_size = (count + num_gpus - 1) // num_gpus
    chunks = [
        sentences[i : i + chunk_size]
        for i in range(0, count, chunk_size)
    ]

    processes = []
    for gpu_index, chunk in enumerate(chunks):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu_index),
        )
        command = [
            sys.executable,
            os.path.abspath(__file__),
            "--device",
            "cuda",
        ] + chunk
        processes.append(
            subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )

    for process in processes:
        output, _ = process.communicate()
        for line in output.splitlines():
            if line.startswith(("DE:", "EN:")):
                print(line)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sentences",
        nargs="*",
        help="要翻译的德语句子",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=3,
        help="无句子参数时，对照验证集前 n 句（默认 3）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="推理设备: cpu / cuda / cuda:0 / cuda:1 ... / cuda:all"
        "（cuda:all = 多卡并行批量翻译，默认 cuda:0 若可用）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "cuda:all":
        if not args.sentences:
            raise SystemExit(
                "cuda:all 仅用于多句并行翻译，请传入要翻译的句子"
            )
        if torch.cuda.device_count() < 2:
            print("可用 GPU 不足 2 张，回退到单卡 cuda:0")
            args.device = "cuda:0"
        else:
            run_dual_gpu(args.sentences)
            return

    device = torch.device(args.device)

    tokenizers = load_tokenizers()
    vocab_src, vocab_tgt = load_vocab(*tokenizers)
    model = load_model(device, vocab_src, vocab_tgt)

    print(f"Inference device: {device}\n")

    if args.sentences:
        source_tokenizer = tokenizers[0]
        for sentence in args.sentences:
            print(f"DE: {sentence}")
            translation = translate_sentence(
                model,
                sentence,
                vocab_src,
                vocab_tgt,
                source_tokenizer,
                device,
            )
            print(f"EN: {translation}\n")
        return

    print("Preparing Data ...")
    _, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        tokenizers,
        batch_size=1,
        is_distributed=False,
    )
    print("Checking Model Outputs:")
    check_outputs(
        valid_dataloader,
        model,
        vocab_src,
        vocab_tgt,
        n_examples=args.n,
    )


if __name__ == "__main__":
    main()
