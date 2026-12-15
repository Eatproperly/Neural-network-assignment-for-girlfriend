"""分类单张本地图或指定测试图，打印概率最高的三个类别。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from data import CLASSES, ROOT, ZH, normalize, read_batch
from models import CifarResNet


def load_net(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = CifarResNet()
    model.load_state_dict(state['model'])
    return model.to(memory_format=torch.channels_last).eval(), state


def from_file(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        resized = image.resize((32, 32), Image.Resampling.BILINEAR)
        return torch.tensor(np.array(resized)).permute(2, 0, 1).unsqueeze(0)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/best.pt')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--image', type=Path)
    group.add_argument('--index', type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.image:
        image = from_file(args.image)
    else:
        if not 0 <= args.index < 10000:
            p.error('测试图编号必须在 0 到 9999 之间')
        x, y = read_batch('test_batch')
        image = x[args.index:args.index+1]
        print(f'测试样本 #{args.index}，真实类别 {ZH[y[args.index]]}')
    net, state = load_net(args.checkpoint)
    print(f"使用第 {state['epoch']} 轮权重")
    probs, ids = net(normalize(image)).softmax(dim=1)[0].topk(3)
    for i, prob in zip(ids, probs):
        print(f'{ZH[i]} ({CLASSES[i]}) {float(prob):.2%}')


if __name__ == '__main__':
    main()
