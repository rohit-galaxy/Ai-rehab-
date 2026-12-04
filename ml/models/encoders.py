"""Pose-sequence encoders: (B, T, J, C) -> per-frame embeddings (B, T, H).

All four stay ONNX-exportable (opset 17) and small enough for int8 browser inference.
"""

from __future__ import annotations

import torch
from torch import nn

from ml.schema import BODY_EDGES, N_BODY, N_CHANNELS


class TCN(nn.Module):
    """Dilated residual 1D convolutions over time; joints are flattened into channels."""

    def __init__(self, hidden: int = 96, dropout: float = 0.1, dilations=(1, 2, 4, 8), kernel: int = 5):
        super().__init__()
        self.inp = nn.Conv1d(N_BODY * N_CHANNELS, hidden, 1)
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel, padding=d * (kernel - 1) // 2, dilation=d),
                nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(hidden, hidden, 1), nn.BatchNorm1d(hidden),
            ))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, c = x.shape
        h = self.inp(x.reshape(b, t, j * c).transpose(1, 2))
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return h.transpose(1, 2)


class BiGRU(nn.Module):
    def __init__(self, hidden: int = 96, dropout: float = 0.1, layers: int = 2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_BODY * N_CHANNELS, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, c = x.shape
        out, _ = self.gru(self.inp(x.reshape(b, t, j * c)))
        return out


def normalized_adjacency() -> torch.Tensor:
    a = torch.eye(N_BODY)
    for i, j in BODY_EDGES:
        a[i, j] = a[j, i] = 1.0
    d = a.sum(1).rsqrt()
    return d[:, None] * a * d[None, :]


class STGCNBlock(nn.Module):
    def __init__(self, cin: int, cout: int, adj: torch.Tensor, dropout: float, t_kernel: int = 9):
        super().__init__()
        self.register_buffer("adj", adj)
        # Learnable residual on the skeleton graph (adaptive edges), initialised at zero.
        self.adj_delta = nn.Parameter(torch.zeros_like(adj))
        self.spatial = nn.Conv2d(cin, cout, 1)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(cout), nn.GELU(),
            nn.Conv2d(cout, cout, (t_kernel, 1), padding=(t_kernel // 2, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(dropout),
        )
        self.res = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T, J)
        h = torch.einsum("bctj,jk->bctk", self.spatial(x), self.adj + self.adj_delta)
        return self.act(self.temporal(h) + self.res(x))


class STGCN(nn.Module):
    """Spatial-temporal graph convolution over the 17-joint skeleton (Yan et al., 2018), slimmed down."""

    def __init__(self, hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        adj = normalized_adjacency()
        self.bn = nn.BatchNorm1d(N_BODY * N_CHANNELS)
        widths = [N_CHANNELS, 32, 64, hidden]
        self.blocks = nn.Sequential(*[STGCNBlock(a, b, adj, dropout) for a, b in zip(widths, widths[1:])])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, c = x.shape
        x = self.bn(x.reshape(b, t, j * c).transpose(1, 2)).reshape(b, j, c, t).permute(0, 2, 3, 1)
        h = self.blocks(x)  # (B, H, T, J)
        return h.mean(-1).transpose(1, 2)


class PoseTransformer(nn.Module):
    def __init__(self, hidden: int = 96, dropout: float = 0.1, layers: int = 3, heads: int = 4, max_len: int = 128):
        super().__init__()
        self.inp = nn.Linear(N_BODY * N_CHANNELS, hidden)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, j, c = x.shape
        h = self.inp(x.reshape(b, t, j * c)) + self.pos[:, :t]
        return self.norm(self.enc(h))


ENCODERS = {"tcn": TCN, "gru": BiGRU, "stgcn": STGCN, "transformer": PoseTransformer}
