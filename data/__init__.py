"""CIFAR-10。只在校验通过后读取原始 Python 批次。"""
from pathlib import Path
import hashlib
import pickle

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
FILES = {Path(name).name: digest for digest, name in
         (line.split() for line in (ROOT / 'data/SHA256SUMS').read_text().splitlines())}
CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
ZH = ('飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车')
MEAN = (.4914, .4822, .4465)
STD = (.2470, .2435, .2616)


def read_batch(name):
    raw = (ROOT / 'data/raw' / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise ValueError(f'数据校验失败 {name}')
    d = pickle.loads(raw, encoding='bytes')
    x = torch.from_numpy(d[b'data'].reshape(-1, 3, 32, 32))
    y = torch.tensor(d[b'labels'], dtype=torch.long)
    return x, y


def normalize(x):
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x.float() / 255 - mean) / std


def split_indices(y):
    gen = torch.Generator().manual_seed(2026)
    ids = torch.stack([(y == i).nonzero().flatten()[torch.randperm(5000, generator=gen)]
                       for i in range(10)])
    return ids[:, 500:].flatten(), ids[:, :500].flatten()


def training_data():
    batches = [read_batch(f'data_batch_{i}') for i in range(1, 6)]
    x, y = [torch.cat(parts) for parts in zip(*batches)]
    tr, val = split_indices(y)
    x = normalize(x).contiguous(memory_format=torch.channels_last)
    padded = F.pad(x[tr], (4, 4, 4, 4), mode='reflect').permute(0, 2, 3, 1)
    return (padded, y[tr]), (x[val], y[val])


def augment(padded):
    """每张图独立裁剪与水平翻转。输入 NHWC，输出 NCHW。"""
    n = len(padded)
    windows = padded.unfold(1, 32, 1).unfold(2, 32, 1)
    top, left = torch.randint(9, (2, n))
    batch = windows[torch.arange(n), top, left]
    flip = torch.rand(n) < .5
    batch[flip] = batch[flip].flip(3)
    return batch.contiguous(memory_format=torch.channels_last)
