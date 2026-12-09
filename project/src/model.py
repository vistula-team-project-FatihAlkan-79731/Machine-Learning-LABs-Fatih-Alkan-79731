"""Baseline / teacher of the project: a small ResNet for 32 x 32 RGB traffic signs.

stem: Conv3x3(3 -> 32) + BN + ReLU                       32 x 32
stage 1: 1 basic block,  32 channels                     32 x 32
stage 2: 1 basic block,  64 channels, stride 2           16 x 16
stage 3: 2 basic blocks, 128 channels, stride 2          8 x 8
stage 4: 2 basic blocks, 256 channels, stride 2          4 x 4
global average pooling -> dropout 0.2 -> Linear(256, 43)
A basic block is Conv3x3-BN-ReLU-Conv3x3-BN plus a shortcut (1x1 conv + BN when the shape
changes), followed by ReLU.
"""
import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ResNetTeacher(nn.Module):
    def __init__(self, num_classes=43, widths=(32, 64, 128, 256), blocks=(1, 1, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]),
                                  nn.ReLU(inplace=True))
        layers, c_in = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(BasicBlock(c_in, w, 2 if (i > 0 and j == 0) else 1))
                c_in = w
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


def count_flops(model, size=32):
    """Multiply-add FLOPs (x2) of all Conv2d / Linear layers for one image."""
    total = 0

    def hook(m, i, o):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += 2 * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1] * o.numel()
        else:
            total += 2 * m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hs:
        h.remove()
    return int(total)
