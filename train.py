"""训练单个 CIFAR-10 残差网络。支持从最近一个完整轮次续训。"""
import argparse
import csv
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from data import augment, training_data
from models import CifarResNet


@torch.inference_mode()
def validate(model, dataset):
    model.eval()
    x, y = dataset
    logits = torch.cat([model(b) for b in x.split(256)])
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).sum().item() / len(y)


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def log_rows(path, history):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(path)


def fit(out, epochs, seed, batch_size, resume, stop_after=None, datasets=None):
    ckpt = out / 'checkpoints'
    logs = out / 'logs'
    latest = ckpt / 'last.pt'
    for folder in [ckpt, logs]:
        folder.mkdir(exist_ok=True, parents=True)
    if not resume and (latest.exists() or (ckpt / 'best.pt').exists()):
        raise FileExistsError('已有记录，请使用 --resume 或选择新的 --out')
    state = torch.load(latest, weights_only=True, map_location='cpu') if resume else None
    config = dict(epochs=epochs, seed=seed, batch_size=batch_size)
    if state:
        config = state['config']
        epochs, seed, batch_size = (config[k] for k in ('epochs', 'seed', 'batch_size'))
    torch.manual_seed(seed)
    (x, y), val = datasets if datasets is not None else training_data()
    model = CifarResNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=.00005)
    history = []
    best = -1
    if state:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler'])
        history = state['history']
        best = state['best_acc']
        torch.set_rng_state(state['rng'])
        log_rows(logs / 'train.csv', history)
    print('train', len(y), 'val', len(val[1]), 'parameters', sum(p.numel() for p in model.parameters()))
    for epoch in range(len(history) + 1, min(epochs, stop_after or epochs) + 1):
        start = time.perf_counter()
        model.train()
        total_loss, correct = 0., 0
        lr = opt.param_groups[0]['lr']
        for ids in torch.randperm(len(y)).split(batch_size):
            target = y[ids]
            opt.zero_grad(set_to_none=True)
            logits = model(augment(x[ids]))
            loss = F.cross_entropy(logits, target)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(ids)
            correct += (logits.detach().argmax(1) == target).sum().item()
        val_loss, val_acc = validate(model, val)
        schedule.step()
        row = dict(epoch=epoch, lr=lr, train_loss=total_loss/len(y), train_acc=correct/len(y),
                   val_loss=val_loss, val_acc=val_acc, seconds=round(time.perf_counter()-start, 3))
        history.append(row)
        improved = val_acc > best
        best = max(best, val_acc)
        snapshot = dict(epoch=epoch, best_acc=best, model=model.state_dict(), config=config,
                        optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                        history=history, rng=torch.get_rng_state())
        if improved:
            save(snapshot, ckpt / 'best.pt')
        save(snapshot, latest)
        log_rows(logs / 'train.csv', history)
        print(row, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/baseline'))
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after', type=int, help='在指定轮次暂停，不改变学习率计划')
    args = p.parse_args()
    torch.set_num_threads(4)
    fit(args.out, args.epochs, args.seed, args.batch_size, args.resume, args.stop_after)
