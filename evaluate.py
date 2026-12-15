"""对最佳验证权重进行独立测试，并保存逐图分类概率。"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from data import ROOT, ZH, CLASSES, normalize, read_batch
from predict import load_net


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def class_metrics(cm):
    # 行是真实类别，列是预测类别。
    tp = np.diag(cm)
    precision = tp / cm.sum(axis=0).clip(min=1)
    recall = tp / cm.sum(axis=1).clip(min=1)
    f1 = 2 * tp / (cm.sum(axis=0) + cm.sum(axis=1)).clip(min=1)
    return np.stack((precision, recall, f1), axis=1)


def benchmark(net, image):
    for _ in range(30):
        net(image)
    samples = []
    for _ in range(300):
        start = time.perf_counter_ns()
        net(image)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


@torch.inference_mode()
def evaluate(checkpoint, out):
    out.mkdir(parents=True, exist_ok=True)
    net, state = load_net(checkpoint)
    raw, y = read_batch('test_batch')
    x = normalize(raw).contiguous(memory_format=torch.channels_last)
    logits = torch.cat([net(b) for b in x.split(256)])
    if not torch.isfinite(logits).all():
        raise ValueError('非有限模型输出')
    pred = logits.argmax(1)
    probabilities = logits.softmax(dim=1).numpy()
    cm = torch.bincount(y*10 + pred, minlength=100).reshape(10, 10).numpy()
    scores = class_metrics(cm)
    correct = int(np.trace(cm))
    summary = dict(epoch=state['epoch'], parameters=sum(p.numel() for p in net.parameters()),
                   val_accuracy=state['history'][-1]['val_acc'],
                   n=len(y), correct=correct, accuracy=correct/len(y),
                   cross_entropy=F.cross_entropy(logits, y).item(),
                   macro_precision=scores[:, 0].mean(), macro_recall=scores[:, 1].mean(),
                   macro_f1=scores[:, 2].mean())
    write_csv(out/'confusion.csv', ['true/pred', *CLASSES],
              ([name, *row] for name, row in zip(CLASSES, cm)))
    write_csv(out/'classes.csv', ['class', 'name', 'n', 'correct', 'precision', 'recall', 'f1'],
              ([CLASSES[i], ZH[i], cm[i].sum(), cm[i, i], *scores[i]] for i in range(10)))
    write_csv(out/'predictions.csv', ['index', 'true', 'pred', *CLASSES],
              ([i, int(y[i]), int(pred[i]), *probabilities[i]] for i in range(len(y))))
    timing = dict(threads=torch.get_num_threads(), warmup=30, repeats=300,
                  median_ms=benchmark(net, x[:1]))
    for name, obj in [('metrics', summary), ('timing', timing)]:
        (out/f'{name}.json').write_text(json.dumps(obj, indent=2) + '\n')
        print(obj)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/best.pt')
    p.add_argument('--out', type=Path, default=Path('runs/evaluation'))
    args = p.parse_args()
    torch.set_num_threads(4)
    evaluate(args.checkpoint, args.out)
