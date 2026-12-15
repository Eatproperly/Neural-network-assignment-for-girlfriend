"""读取日志和独立测试记录，生成可直接用于黑白报告的插图。"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from data import ROOT, CLASSES, ZH, read_batch
from models import CifarResNet

FONT = os.getenv('CJK_FONT', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
CHINESE = Path(FONT).is_file()
FONT_PROP = FontProperties(fname=FONT) if CHINESE else FontProperties()
LABELS = ZH if CHINESE else CLASSES


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def training(log, out):
    rows = np.genfromtxt(log, names=True, delimiter=',', ndmin=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, field, title in zip(axes, ['loss', 'acc'], ['交叉熵损失', '分类准确率']):
        for prefix, style, label in [('train', 'o-', '训练集'), ('val', 's--', '验证集')]:
            ax.plot(rows['epoch'], rows[prefix+'_'+field], style, color='black',
                    ms=4, lw=1.4, mfc='white' if prefix == 'val' else 'black',
                    label=label if CHINESE else prefix)
        ax.set_xticks(sorted(set([1, *range(2, len(rows)+1, 2)])))
        ax.set_xlabel('轮次' if CHINESE else 'Epoch', fontproperties=FONT_PROP)
        ax.set_ylabel(title if CHINESE else field, fontproperties=FONT_PROP)
        ax.grid(axis='y', linewidth=.4, color='.78')
        ax.legend(prop=FONT_PROP, frameon=False)
    save(fig, out/'training.png')


def confusion(folder, out):
    cm = np.loadtxt(folder/'confusion.csv', delimiter=',', skiprows=1, usecols=range(1, 11))
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    ax.imshow(cm, cmap='Greys', vmin=0, vmax=1000)
    for (i, j), count in np.ndenumerate(cm):
        ax.text(j, i, str(int(count)), ha='center', va='center',
                color='white' if count > 550 else 'black', fontsize=10)
    ax.set_xticks(range(10), LABELS, fontproperties=FONT_PROP, rotation=0 if CHINESE else 45)
    ax.set_yticks(range(10), LABELS, fontproperties=FONT_PROP)
    ax.set_xlabel('预测类别' if CHINESE else 'Prediction', fontproperties=FONT_PROP)
    ax.set_ylabel('真实类别' if CHINESE else 'Ground truth', fontproperties=FONT_PROP)
    save(fig, out/'confusion.png')


def samples(folder, out):
    x, _ = read_batch('test_batch')
    with (folder/'predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 5, figsize=(11, 5.8))
    for i, ax in enumerate(axes.flat):
        # 每类取编号最小的误判样本，不挑选最有利的图片。
        r = next((r for r in rows if int(r['true']) == i and int(r['pred']) != i), None)
        ax.axis('off')
        if r is None:
            continue
        idx, pred = int(r['index']), int(r['pred'])
        prob = float(r[CLASSES[pred]])
        ax.imshow(x[idx].permute(1,2,0).numpy() @ np.array([.299,.587,.114]),
                  cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        ax.set_title(f'#{idx}   {prob:.1%}\n{LABELS[i]} → {LABELS[pred]}', fontproperties=FONT_PROP)
    save(fig, out/'errors.png')


def architecture(out):
    import torch
    net = CifarResNet().eval()
    labels = ['Input', 'PixelUnshuffle', 'Conv + BN + GELU', 'Residual', 'Stride 2 conv',
              'Residual', 'Stride 2 conv', 'Residual', 'Global avg. pool', 'Linear']
    x = torch.zeros(1, 3, 32, 32)
    shapes = [x.shape[1:]]
    with torch.inference_mode():
        for layer in net.features:
            x = layer(x)
            if not isinstance(layer, torch.nn.Flatten):
                shapes.append(x.shape[1:])
        shapes.append(net.head(x).shape[1:])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.axis('off')
    ax.set(xlim=(-.55,4.55), ylim=(-.46,1.45))
    for i, (name, shape) in enumerate(zip(labels, shapes)):
        j, row = (i, 1) if i < 5 else (9-i, 0)
        ax.add_patch(plt.Rectangle((j-.435,row-.28), .87, .56, ec='black',
                                   fc='.90' if name == 'Residual' else 'white'))
        ax.text(j, row+.085, name, ha='center', va='center', size=10)
        ax.text(j, row-.095, ' × '.join(map(str,shape)), ha='center', va='center', size=11)
        if i == 4:
            start, end = (4,.72), (4,.28)
        elif i < 9:
            sign = 1 if row else -1
            start, end = (j+sign*.435,row), (j+sign*.565,row)
        else:
            continue
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', shrinkA=0, shrinkB=0))
    save(fig, out/'architecture.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=Path, default=ROOT/'logs/train.csv')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=Path('runs/figures'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    training(args.log, args.out)
    architecture(args.out)
    confusion(args.results, args.out)
    samples(args.results, args.out)
