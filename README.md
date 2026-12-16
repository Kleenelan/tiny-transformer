# understand_transformer

一份以「易读、易理解 Transformer 运算过程」为目标编写的
Transformer 德译英训练与推理程序。

功能：

- Multi30k 德译英训练与推理
- 单进程训练：支持 CPU、单张 GPU（`cuda:0` / `cuda:1`）
- 多卡 DDP 训练：`--distributed`
- 多句多卡并行推理：`--device cuda:all`
- 词表与 checkpoint 使用标准 PyTorch 序列化格式

## 代码结构

```
understand_transformer/
├── train.py               # 训练入口
├── translate.py           # 翻译/验证入口
├── config.py              # 模型与训练超参数
├── inference.py           # 加载模型、单句翻译、验证集对照
├── transformer/
│   ├── masks.py           # padding 掩码、因果掩码
│   ├── attention.py       # 缩放点积注意力、多头注意力
│   ├── modules.py         # LayerNorm、残差连接、FFN、Embedding、位置编码
│   ├── layers.py          # EncoderLayer / DecoderLayer / Encoder / Decoder
│   ├── model.py           # EncoderDecoder / Generator / make_model
│   ├── decoding.py        # 贪心解码 greedy_decode
│   ├── batch.py           # 训练批次与掩码
│   ├── loss.py            # LabelSmoothing、SimpleLossCompute
│   └── schedule.py        # Noam 学习率调度
├── data/
│   ├── vocab.py           # 词表实现
│   └── dataset.py         # Multi30k、spaCy 分词、collate、DataLoader
├── training/
│   └── loop.py            # 训练/验证循环、单进程与 DDP 训练
└── data/Multi30k/         # 随项目提供的 Multi30k 数据文件
```

阅读建议：先看 `transformer/model.py` 了解整体结构，再按
`masks.py -> attention.py -> modules.py -> layers.py` 的顺序阅读每一层运算。

## 环境准备

### 创建 venv

```bash
cd understand_transformer

python3 -m venv .venv --system-site-packages --without-pip
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py --quiet

# 本项目的分词依赖
.venv/bin/pip install "spacy>=3.7,<3.9"

# 下载 spaCy 德语/英语分词模型
.venv/bin/python -m spacy download de_core_news_sm
.venv/bin/python -m spacy download en_core_web_sm
```

说明：

- `--system-site-packages` 让 venv 直接使用系统已安装的 PyTorch，
  避免在 venv 内重复安装 GPU 版 PyTorch。
- 如果系统支持 `ensurepip`，也可以直接执行
  `python3 -m venv .venv --system-site-packages`，然后正常使用
  `.venv/bin/pip install ...`。
- 如果系统没有安装 PyTorch，请在 venv 中按设备需求安装：
  - GPU 版：选择匹配 CUDA 版本的 PyTorch wheel 安装；
  - CPU 版：`pip install torch --index-url https://download.pytorch.org/whl/cpu`。

验证 PyTorch 和 GPU 是否可用：

```bash
.venv/bin/python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
PY
```

### 关于 PyTorch：GPU 版与 CPU 版

本项目代码本身不限制设备，具体取决于环境中安装的 torch：

- **GPU 版 torch**：可以跑 CPU、单 GPU、多 GPU。
- **CPU 版 torch**：只能跑 CPU 模式（`--device cpu`），
  `torch.cuda.is_available()` 会返回 `False`。
- CPU 训练功能可用但速度很慢，仅建议用于验证流程。

## 训练

默认使用 `cuda:0`（若 CUDA 可用），否则回退到 `cpu`。默认配置：
8 epoch、batch size 32、6 层、512 维。

训练产物：每个 epoch 保存 `<prefix><epoch>.pt`，最后保存 `<prefix>final.pt`。
首次运行会在当前目录生成 `vocab.pt`；数据已在 `data/Multi30k/` 下，无需下载。

### 1. 单卡 GPU 训练

```bash
# 使用 cuda:0
.venv/bin/python train.py

# 指定 cuda:1
.venv/bin/python train.py --device cuda:1
```

### 2. 多卡 GPU 训练（DDP）

```bash
# 使用所有可见 GPU 做 DDP；优先于 --device
.venv/bin/python train.py --distributed
```

### 3. CPU 训练

```bash
# 仅建议做流程验证；速度比 GPU 慢很多
.venv/bin/python train.py --device cpu --epochs 1
```

### 4. 常用训练参数

```bash
.venv/bin/python train.py \
  --epochs 2 \
  --batch-size 32 \
  --device cuda:0 \
  --prefix exp1_
```

- `--epochs`：训练轮数，默认 8
- `--batch-size`：批大小，默认 32
- `--device`：`cpu` / `cuda` / `cuda:0` / `cuda:1` ...
- `--distributed`：使用全部可用 GPU 做 DDP
- `--prefix`：checkpoint 文件名前缀，默认 `multi30k_model_`

## 推理翻译

前提：当前目录存在已训练好的 `multi30k_model_final.pt` 和 `vocab.pt`。

### 1. 翻译指定德语句子

```bash
.venv/bin/python translate.py "Zwei junge Männer spielen Fußball im Park."

# 一次翻译多句
.venv/bin/python translate.py "Ein Mädchen liest ein Buch." "Ein Mann geht."
```

### 2. 验证集对照

```bash
# 默认对照前 3 句
.venv/bin/python translate.py

# 对照前 10 句
.venv/bin/python translate.py -n 10
```

### 3. 指定设备

```bash
.venv/bin/python translate.py --device cpu  "Ein Mädchen liest ein Buch."
.venv/bin/python translate.py --device cuda:0 "Ein Mädchen liest ein Buch."
.venv/bin/python translate.py --device cuda:1 "Ein Mädchen liest ein Buch."
```

### 4. 多卡并行翻译多句

```bash
.venv/bin/python translate.py --device cuda:all "句子1" "句子2" "句子3"
```

`cuda:all` 会为每张可见 GPU 启动一个子进程，按句子粒度均分并行翻译；
仅适合一次翻译多句，单句自回归解码无法用多卡加速。
若可用 GPU 少于 2 张，会自动回退到 `cuda:0`。

## GPU / CPU 速查表

| 运行方式 | 训练命令 | 推理命令 |
|---|---|---|
| CPU | `python train.py --device cpu` | `python translate.py --device cpu "..."` |
| 单卡 GPU | `python train.py --device cuda:0` | `python translate.py --device cuda:0 "..."` |
| 多卡训练 | `python train.py --distributed` | - |
| 多卡并行翻译 | - | `python translate.py --device cuda:all "..." "..."` |
