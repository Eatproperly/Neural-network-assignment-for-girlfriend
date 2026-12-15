"""三阶段残差分类器，9 个卷积层和 1 个全连接层。"""
from torch import nn


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(b), nn.GELU())


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(conv(width, width),
                                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(width))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.branch(x))


class CifarResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.PixelUnshuffle(2),  # 3×32×32 -> 12×16×16，保留每个像素
            conv(12, 32), Residual(32),
            conv(32, 64, 2), Residual(64),
            conv(64, 128, 2), Residual(128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.features(x))
