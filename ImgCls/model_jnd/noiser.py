import math
import hashlib
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# Small building blocks
# ---------------------------
class Conv(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, groups=1):
        super().__init__()
        p = (k-1)//2
        self.layer = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.layer(x)
    
class Conv_out(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, groups=1):
        super().__init__()
        p = (k-1)//2
        self.layer = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, k, s, p, groups=groups, bias=False),
        )
    def forward(self, x):
        return self.layer(x)


class ResBlock(nn.Module):
    def __init__(self, dim, k=1):
        super().__init__()
        self.conv1 = Conv(dim, dim, k=k, s=1)
        self.conv2 = Conv(dim, dim, k=k, s=1)
    
    def forward(self, x):
        res = self.conv1(x)
        x = x + res
        res = self.conv2(x)
        x = x + res
        return x


class NoiseEncoder(nn.Module):
    def __init__(self, in_ch, out_ch, k1=1, layer=2, dim=[512, 512]):
        super().__init__()
        self.conv_in = Conv(in_ch, dim[0], k=k1)

        conv_list = []
        for ll in range(layer):
            conv_list.append(ResBlock(dim[ll], 1))
        self.convs = nn.Sequential(*conv_list)

        self.conv_out = Conv_out(dim[-1], out_ch, 1)
    
    def forward(self, x):
        x = self.conv_in(x)
        for conv in self.convs:
            x = conv(x)
        x = self.conv_out(x)

        return x

in_ch_dict = {
    # ResNet
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    # Swin
    "swin_t": 768,         # Swin-T: dims=[96, 192, 384, 512]
    "swin_s": 768,         # Swin-S: dims=[96,192,384,768]
    "swin_b": 1024,        # Swin-B: dims=[128,256,512,1024]
}


# ---------------------------
# Nonstructral Noise
# ---------------------------
class NonstructralNoise(nn.Module):
    def __init__(self, model='resnet18', dataset='cifar100'):
        super().__init__()
        self.model = model
        self.in_ch = in_ch_dict[model]

        first_ks = 3

        self.noise_encoder = NoiseEncoder(self.in_ch, self.in_ch, k1=first_ks, layer=3, dim=[512, 512, 512])

    def forward(self, z):
        sigma = self.noise_encoder(z)
        return sigma
