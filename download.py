"""校验并下载缺少的 CIFAR-10 原始批次。"""
import hashlib
from pathlib import Path
from urllib.request import urlopen

from data import FILES, ROOT

BASE = 'https://raw.githubusercontent.com/0Colin/cifar-10-batches-py/48ece5ce490482885f7a9a492fa031c1de79519c/'


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'本地数据损坏，请移走后重新下载 {path}')
        else:
            with urlopen(BASE + name, timeout=120) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f'下载文件校验失败 {name}')
            tmp = path.with_suffix('.tmp')
            tmp.write_bytes(raw)
            tmp.replace(path)
        print('SHA-256 OK', name)


if __name__ == '__main__':
    fetch(ROOT / 'data/raw')
