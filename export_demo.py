"""合并卷积与批归一化，并导出浏览器可独立执行的推理页面。"""
import argparse
from base64 import b64encode
import csv
import json
from pathlib import Path

import torch
from torch.nn.utils import fuse_conv_bn_eval

from data import MEAN, STD, ZH, ROOT, read_batch
from predict import load_net


def encode(a):
    return b64encode(a.tobytes()).decode('ascii')


@torch.inference_mode()
def weights(model):
    flat = []
    for step in range(1, 7, 2):
        down = model.features[step]
        res = model.features[step+1].branch
        for conv, bn in [(down[0], down[1]), (res[0][0], res[0][1]), (res[1], res[2])]:
            layer = fuse_conv_bn_eval(conv, bn)
            flat.extend([layer.weight.permute(0,2,3,1).flatten(), layer.bias])
    flat.extend([model.head.weight.flatten(), model.head.bias])
    return encode(torch.cat(flat).numpy().astype('<f4'))


def export(checkpoint, predictions, target):
    model, state = load_net(checkpoint)
    images, labels = read_batch('test_batch')
    with predictions.open() as f:
        rows = list(csv.DictReader(f))
    samples = []
    for i in range(10):
        ids = (labels == i).nonzero().flatten().tolist()
        wrong = [j for j in ids if int(rows[j]['pred']) != i]
        chosen = list(dict.fromkeys(ids[:6] + wrong[:2]))
        samples.append([[j, encode(images[j].permute(1,2,0).contiguous().numpy())] for j in chosen])
    data = dict(classes=ZH, mean=MEAN, std=STD, samples=samples,
                epoch=state['epoch'], weights=weights(model))
    source = (ROOT/'demo/template.html').read_text(encoding='utf-8')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.replace('__MODEL__', json.dumps(data, ensure_ascii=False)), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/best.pt')
    p.add_argument('--predictions', type=Path, default=ROOT/'results/predictions.csv')
    p.add_argument('--out', type=Path, default=Path('runs/classify.html'))
    args = p.parse_args()
    export(args.checkpoint, args.predictions, args.out)
