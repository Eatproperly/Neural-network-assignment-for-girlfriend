# 基于残差卷积网络的 CIFAR-10 图像分类

本次训练一个面向 32 × 32 彩色图像的轻量残差网络，作为后续对照实验的基线。模型对飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船和卡车进行十分类。

[下载实验工程 ZIP](https://github.com/Eatproperly/Neural-network-assignment-for-girlfriend/raw/refs/heads/main/CIFAR10-ResNet.zip) · [离线演示文件](demo/classify.html) · [训练日志](logs/train.csv) · [逐类评价](results/classes.csv)

## 1. 查看结果

解压后在浏览器打开 `demo/classify.html`。页面内嵌训练好的模型与样图，无须启动服务器。选中任意类别，再点缩略图可以查看前三项预测和概率。也可以选择自己的图片，推理在本机运行。网页与 Python 对外部图像使用的缩放实现可能略有不同。演示刻意包含误判样本，不能以演示页的正确比例推算整体准确率。

本次训练 16 轮，训练和验证共用时 464.6 秒，不计数据加载及写盘。模型有 485,322 个参数。验证集最佳权重来自第 16 轮，当轮验证准确率为 84.92%。在 10,000 张独立测试图上认对 8,454 张。

最佳轮次只按验证集准确率选择，若分数相同则保留较早的模型。下表所有测试结果均来自同一份最佳权重，宏平均为十个类别对应指标的算术平均值。单次训练没有测量随机种子引起的波动。

|测试准确率|宏平均精确率|宏平均召回率|宏平均 F1|交叉熵|
|---:|---:|---:|---:|---:|
|84.54%|84.49%|84.54%|84.50%|0.4531|

![训练集和验证集的损失与准确率](figures/training.png)

训练曲线使用当前批次更新前的预测，包含随机裁剪与翻转。验证时使用当轮结束后的权重和未经增强的图像，两条曲线对应的输入条件不同。

![混淆矩阵](figures/confusion.png)

矩阵的行是真实类别，列是预测类别。每行 1,000 张。单向误判最多的是把狗认成猫，共有 122 张。反向把猫认成狗的有 121 张。

![逐类错误样本](figures/errors.png)

每类选取测试集编号最小的误判图。图中标注为编号、最高预测概率和“真实类别 → 预测类别”。插图转为灰度以便打印，网络实际输入始终为 RGB。

## 2. 网络与训练

![网络结构](figures/architecture.png)

模型是为小图设计的三阶段残差网络，包含 9 个卷积层和 1 个全连接层。图中尺寸依次为通道数、高、宽。

|阶段|主要操作|输出|
|---|---|---|
|输入重排|2 × 2 PixelUnshuffle|12 × 16 × 16|
|阶段一|3 × 3 卷积、残差块|32 × 16 × 16|
|阶段二|步长为 2 的卷积、残差块|64 × 8 × 8|
|阶段三|步长为 2 的卷积、残差块|128 × 4 × 4|
|分类|全局平均池化、展平、全连接|10 个 logits|

每个阶段的首层卷积均接批归一化与 GELU。残差块包含两层 3 × 3 卷积，第一层后接批归一化与 GELU，第二层批归一化后与输入相加，再用 GELU 激活。输入和输出同形，不需要投影捷径。训练时直接对 logits 使用交叉熵，展示概率时才使用 Softmax。

|设置|取值|
|---|---|
|运行环境|Python 3.12.14、PyTorch 2.8.0+cpu、4 个计算线程|
|划分|分层抽取 45,000 张训练、5,000 张验证，独立测试 10,000 张|
|种子|划分 2026，初始化和训练 42|
|预处理|除以 255，按 RGB 三通道分别减去 (0.4914, 0.4822, 0.4465)，再除以 (0.2470, 0.2435, 0.2616)|
|训练增强|反射填充 4 像素，随机裁剪回 32 × 32，以 0.5 概率水平翻转|
|批量与轮次|256，保留最后的小批次，16 轮|
|优化器|AdamW，初始学习率 0.003，权重衰减 0.01|
|调度|余弦退火，T_max 为 16，eta_min 为 0.00005，每轮结束后更新|

## 3. 安装与测试

在解压后的项目根目录运行。代码、模型、预测文件和图表均在压缩包内，原始数据通过 [下载与校验脚本](download.py) 获取。下面以 CPU 版 PyTorch 为例。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify.py
```

Windows PowerShell 中可用 `.venv\Scripts\Activate.ps1` 激活环境。上述验证会核对训练日志、两个检查点、测试记录与插图，无需原始数据。单张本地图片也可直接预测，例如 `python predict.py --image photo.jpg`。建议使用物体居中、背景简洁的图片，任意图片都会被缩放到 32 × 32 后按十个固定类别分类。

以下命令会下载并校验约 178 MiB 的原始数据。首次下载后可离线重测。数据来源和手工放置方法见 [data/README.md](data/README.md)。

```bash
python download.py
python predict.py --index 0
python evaluate.py --out runs/evaluation
python visualize.py --results runs/evaluation --out runs/figures
python export_demo.py --predictions runs/evaluation/predictions.csv --out runs/classify.html
```

## 4. 从头训练与断点续训

```bash
python train.py --out runs/baseline
python evaluate.py --checkpoint runs/baseline/checkpoints/best.pt --out runs/new-results
python visualize.py --log runs/baseline/logs/train.csv --results runs/new-results --out runs/new-figures
python export_demo.py --checkpoint runs/baseline/checkpoints/best.pt --predictions runs/new-results/predictions.csv --out runs/new-demo.html
```

可在新目录中分两段训练。第一条命令完成第 5 轮后暂停，第二条接着训练至第 16 轮。

```bash
python train.py --out runs/paused --epochs 16 --stop-after 5
python train.py --out runs/paused --resume
```

`last.pt` 记录最近一个完整轮次，`best.pt` 保存验证准确率最高时的状态。两者都包含模型、AdamW 状态、学习率调度器、CPU 随机数状态、超参数和已有日志。续训沿用原计划，从 last.pt 读取配置；若在一轮中途停止，这一轮需要重跑。重训请使用新目录，避免修改随附记录。跨硬件或软件版本可能有浮点差异。

## 5. 文件与复核

|文件|内容|
|---|---|
|models/resnet.py、data/__init__.py|模型、数据划分、预处理与增强|
|checkpoints/、logs/train.csv|权重与训练状态，每轮的学习率、损失、准确率、用时|
|results/metrics.json、timing.json|全测试集指标及 CPU 单张前向耗时，预热 30 次后记录 300 次的中位数，不计图像读取、预处理和 Softmax|
|results/predictions.csv|每张图的真实与预测编号、十类概率；编号与表头类别顺序一致，从 0 开始|
|results/confusion.csv、classes.csv|混淆矩阵及各类精确率、召回率与 F1|
|figures/|结构、训练曲线、混淆矩阵、错误样例|
|demo/|浏览器推理模板与含权重的 classify.html|

绘图默认使用 Noto Sans CJK。可设置环境变量 CJK_FONT 指向本机中文字体文件，找不到字体时使用英文标签。浏览器验证为可选步骤，安装 Playwright 和 Chromium 后运行 `python tests/check_demo.py`，该检查使用原始测试集，将十个类别的网页预测与 PyTorch 输出逐项比较。
