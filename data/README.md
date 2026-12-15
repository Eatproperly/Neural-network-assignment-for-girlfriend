# CIFAR-10

数据集由 Alex Krizhevsky、Vinod Nair 和 Geoffrey Hinton 整理。来源见[多伦多大学数据集页](https://www.cs.toronto.edu/~kriz/cifar.html)。参考文献：Alex Krizhevsky. Learning Multiple Layers of Features from Tiny Images. 2009.

使用原始 Python 版本的六个批次。训练用副本从 [GitHub 镜像的固定提交](https://github.com/0Colin/cifar-10-batches-py/tree/48ece5ce490482885f7a9a492fa031c1de79519c) 获取，各批次已与 [torchvision 的 CIFAR-10 校验值](https://github.com/pytorch/vision/blob/main/torchvision/datasets/cifar.py) 比对。下载和读取前均依据本目录的 SHA256SUMS 校验。不要对来历不明的 pickle 文件跳过校验。

在项目根目录运行 `python download.py` 会补齐 data/raw/ 下缺少的文件。也可将官方 cifar-10-python.tar.gz 解压后，把 data_batch_1 至 data_batch_5 和 test_batch 放在 data/raw/。不需要 batches.meta。

训练批次按 1 到 5 拼接。每类用固定种子 2026 的随机序列打乱，前 500 张用于验证，剩余 4,500 张用于训练。测试批次独立，编号从 0 开始。工程中的样图均来自 CIFAR-10，仅用于分类实验与结果说明。
