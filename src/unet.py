"""Kompakt U-Net — tomir segmentatsiyasi uchun.

DIQQAT: arxitektura Kaggle kerneli (kaggle_train/train_kernel.py) bilan
AYNAN bir xil bo'lishi shart — aks holda o'qitilgan model yuklanmaydi.
Qatlam nomlari: e1..e4, bott, u1..u4, d1..d4, out.
"""
from __future__ import annotations
import torch
import torch.nn as nn


def cblock(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3, self.e4 = cblock(1, b), cblock(b, b*2), cblock(b*2, b*4), cblock(b*4, b*8)
        self.pool = nn.MaxPool2d(2)
        self.bott = cblock(b*8, b*16)
        self.u4, self.d4 = nn.ConvTranspose2d(b*16, b*8, 2, 2), cblock(b*16, b*8)
        self.u3, self.d3 = nn.ConvTranspose2d(b*8, b*4, 2, 2), cblock(b*8, b*4)
        self.u2, self.d2 = nn.ConvTranspose2d(b*4, b*2, 2, 2), cblock(b*4, b*2)
        self.u1, self.d1 = nn.ConvTranspose2d(b*2, b, 2, 2), cblock(b*2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        bo = self.bott(self.pool(e4))
        d = self.d4(torch.cat([self.u4(bo), e4], 1))
        d = self.d3(torch.cat([self.u3(d), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.out(d)
