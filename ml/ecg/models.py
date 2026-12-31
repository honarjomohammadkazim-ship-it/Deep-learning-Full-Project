"""ECG network architectures compared in this project.

All models take a batch shaped (batch, 12 leads, time) and return logits
shaped (batch, n_classes). They are kept small enough to train on a CPU.

- CNN1D        plain convolutional baseline
- ResNet1D     residual 1D network (He et al. 2016, adapted to ECG)
- BiLSTM       convolutional stem + bidirectional LSTM (sequence model)
- CNNTransformer  convolutional stem + Transformer encoder (Vaswani et al. 2017)
- SEResNet1D   our improved model: multi-scale residual blocks with
               squeeze-and-excitation channel attention (Hu et al. 2018)
               and attention pooling over time.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------- baseline CNN
class CNN1D(nn.Module):
    def __init__(self, n_leads: int = 12, n_classes: int = 5, width: int = 64):
        super().__init__()
        layers, c_in = [], n_leads
        for c_out in (width, width, width * 2, width * 2):
            layers += [nn.Conv1d(c_in, c_out, 7, padding=3, bias=False), nn.BatchNorm1d(c_out),
                       nn.ReLU(inplace=True), nn.MaxPool1d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_in * 2, n_classes))

    def forward(self, x):
        h = self.features(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)
        return self.head(h)


# ---------------------------------------------------------------- ResNet1D
class BasicBlock1D(nn.Module):
    def __init__(self, c_in, c_out, stride=1, k=7):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride, k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, 1, k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.short = None
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.short is None else self.short(x)))


class ResNet1D(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, widths=(64, 128, 192, 256), blocks=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_leads, widths[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True))
        layers, c_in = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            for j in range(n):
                layers.append(BasicBlock1D(c_in, w, stride=2 if (j == 0 and i > 0) else 1))
                c_in = w
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_in * 2, n_classes))

    def forward(self, x):
        h = self.layers(self.stem(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


# ---------------------------------------------------------------- BiLSTM
class BiLSTM(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, hidden=128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 64, 7, 2, 3, bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 7, 2, 3, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        self.lstm = nn.LSTM(128, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 4, n_classes))

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)          # (B, T, C)
        h, _ = self.lstm(h)
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))


# ---------------------------------------------------------------- Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class CNNTransformer(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, d=128, heads=4, layers=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 64, 7, 2, 3, bias=False), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, d, 7, 2, 3, bias=False), nn.BatchNorm1d(d), nn.GELU(),
            nn.Conv1d(d, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.GELU())
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = PositionalEncoding(d)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, n_classes))

    def forward(self, x):
        h = self.stem(x).transpose(1, 2)
        h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], 1)
        h = self.encoder(self.pos(h))
        return self.head(self.norm(h[:, 0]))


# ---------------------------------------------------------------- our model
class SE1D(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(inplace=True), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x.mean(-1)).unsqueeze(-1)


class MultiScaleSEBlock(nn.Module):
    """Three parallel kernel sizes (short QRS detail, medium, long ST/T shape)."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        b = c_out // 4
        self.reduce = nn.Sequential(nn.Conv1d(c_in, b * 4, 1, bias=False), nn.BatchNorm1d(b * 4), nn.ReLU(inplace=True))
        self.branches = nn.ModuleList([
            nn.Conv1d(b * 4, b, k, stride, k // 2, bias=False) for k in (3, 9, 19)])
        self.pool_branch = nn.Sequential(nn.MaxPool1d(3, stride, 1), nn.Conv1d(b * 4, b, 1, bias=False))
        self.bn = nn.BatchNorm1d(b * 4)
        self.se = SE1D(b * 4)
        self.short = None
        if stride != 1 or c_in != b * 4:
            self.short = nn.Sequential(nn.Conv1d(c_in, b * 4, 1, stride, bias=False), nn.BatchNorm1d(b * 4))

    def forward(self, x):
        h = self.reduce(x)
        h = torch.cat([br(h) for br in self.branches] + [self.pool_branch(h)], 1)
        h = self.se(self.bn(h))
        return F.relu(h + (x if self.short is None else self.short(x)))


class AttentionPool(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.score = nn.Conv1d(c, 1, 1)

    def forward(self, h):
        w = torch.softmax(self.score(h), dim=-1)      # (B, 1, T)
        return (h * w).sum(-1), w.squeeze(1)


class SEResNet1D(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, widths=(64, 128, 192, 256), use_se=True, use_attn=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_leads, widths[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True))
        blocks, c_in = [], widths[0]
        for i, w in enumerate(widths):
            blocks.append(MultiScaleSEBlock(c_in, w, stride=1 if i == 0 else 2))
            blocks.append(MultiScaleSEBlock(w, w))
            c_in = w
        if not use_se:
            for b in blocks:
                b.se = nn.Identity()
        self.blocks = nn.Sequential(*blocks)
        self.use_attn = use_attn
        self.attn = AttentionPool(c_in)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(c_in * 2, n_classes))
        self.last_attention = None

    def forward(self, x):
        h = self.blocks(self.stem(x))
        if self.use_attn:
            pooled, w = self.attn(h)
            self.last_attention = w.detach()
        else:
            pooled = h.mean(-1)
        return self.head(torch.cat([pooled, h.amax(-1)], 1))


MODELS = {
    "cnn1d": CNN1D,
    "resnet1d": ResNet1D,
    "bilstm": BiLSTM,
    "transformer": CNNTransformer,
    "seresnet1d": SEResNet1D,
}


def build_model(name: str, n_leads: int = 12, n_classes: int = 5, **kw) -> nn.Module:
    return MODELS[name](n_leads=n_leads, n_classes=n_classes, **kw)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
