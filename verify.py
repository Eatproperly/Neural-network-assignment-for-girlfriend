"""校验随附的权重、训练日志、测试记录和图表。无需下载原始数据。"""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from data import ROOT
from evaluate import class_metrics
from predict import load_net


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def verify(base):
    torch.set_num_threads(2)
    log = rows(base / 'logs/train.csv')
    metrics = json.loads((base / 'results/metrics.json').read_text())
    best = max(log, key=lambda row: float(row['val_acc']))
    for name, row in [('last', log[-1]), ('best', best)]:
        model, state = load_net(base / f'checkpoints/{name}.pt')
        epoch = state['epoch']
        check(state['config']['epochs'] == len(log), '训练日志轮次不完整')
        check(epoch == int(row['epoch']) == state['scheduler']['last_epoch'], '保存轮次错误')
        check(state['optimizer']['state'] and state['rng'].numel(), '续训信息丢失')
        check(state['best_acc'] == float(best['val_acc']), '最佳验证准确率与日志不符')
        check(len(state['history']) == epoch, '检查点记录长度不符')
        for r, saved in zip(log, state['history']):
            check(all(float(r[k]) == v for k, v in saved.items()), '检查点与日志不符')
        check(sum(p.numel() for p in model.parameters()) == metrics['parameters'], '参数量不符')
        output = model(torch.zeros(2,3,32,32))
        check(output.shape == (2, 10) and torch.isfinite(output).all(), '输出异常')
        print(name, 'epoch', epoch, 'validation accuracy', row['val_acc'])
    check(metrics['epoch'] == int(best['epoch']), '评估未使用验证集最佳模型')
    res = base / 'results'
    raw = np.loadtxt(res/'predictions.csv', delimiter=',', skiprows=1)
    check(raw.shape == (10000, 13), '测试行数或列数错误')
    np.testing.assert_array_equal(raw[:, 0], np.arange(10000))
    np.testing.assert_allclose(raw[:, 3:].sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(raw[:, 3:].argmax(1), raw[:, 2])
    cm = np.bincount((10*raw[:, 1]+raw[:, 2]).astype(int), minlength=100).reshape(10,10)
    np.testing.assert_array_equal(cm.sum(1), [1000]*10)
    np.testing.assert_array_equal(cm, np.loadtxt(res/'confusion.csv', delimiter=',',
                                              skiprows=1, usecols=range(1,11)))
    scores = class_metrics(cm)
    np.testing.assert_allclose(scores, np.loadtxt(res/'classes.csv', delimiter=',',
                                                 skiprows=1, usecols=(4,5,6)))
    for key, value in zip(['macro_precision','macro_recall','macro_f1'], scores.mean(axis=0)):
        np.testing.assert_allclose(metrics[key], value)
    check(metrics['accuracy'] == cm.trace()/10000 and metrics['correct'] == cm.trace(), '准确率不符')
    for name in ['training', 'confusion', 'architecture', 'errors']:
        with Image.open(base/f'figures/{name}.png') as img:
            img.verify()
    print('复核完成。测试集准确率', metrics['accuracy'])


if __name__ == '__main__':
    verify(ROOT)
