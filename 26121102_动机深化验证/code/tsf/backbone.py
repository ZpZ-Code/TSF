"""DLinear (channel-independent parameters, `individual=True`) wrapped with the per-window
instance normalization used by TAFAS / COSA (`models/forecast.py`, NST branch):
  means/stdev computed on the input window and detached, prediction de-normalized with them.
The same frozen checkpoint is shared by every method of the same (dataset, seed).
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.k = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):  # (B, L, C)
        front = x[:, :1, :].repeat(1, (self.k - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.k - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class DLinear(nn.Module):
    def __init__(self, L: int, H: int, C: int, kernel_size: int = 25):
        super().__init__()
        self.L, self.H, self.C = L, H, C
        self.decomp = MovingAvg(kernel_size)
        self.seasonal = nn.ModuleList([nn.Linear(L, H) for _ in range(C)])
        self.trend = nn.ModuleList([nn.Linear(L, H) for _ in range(C)])

    def forward(self, x):  # (B, L, C) -> (B, H, C)
        trend = self.decomp(x)
        seas = x - trend
        outs = [self.seasonal[c](seas[:, :, c]) + self.trend[c](trend[:, :, c]) for c in range(self.C)]
        return torch.stack(outs, dim=-1)


class Backbone(nn.Module):
    """x (B, L, C) on the train-standardized scale -> y (B, H, C) on the same scale.
    `mark` (calendar features of the input rows) is accepted for a uniform interface and
    ignored by DLinear."""
    uses_marks = False

    def __init__(self, L: int, H: int, C: int):
        super().__init__()
        self.net = DLinear(L, H, C)

    def forward(self, x, mark=None):
        means = x.mean(1, keepdim=True).detach()
        xc = x - means
        stdev = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        y = self.net(xc / stdev)
        return y * stdev + means


def freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def state_hash(model: nn.Module) -> str:
    """Hash of every parameter AND buffer (used by the frozen-backbone test)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def n_params(model: nn.Module, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


# --------------------------------------------------------------------------------------
# iTransformer (official source, thuml/iTransformer commit c2426e68ca13f74aaec08045c5c724d8ad328124)
# --------------------------------------------------------------------------------------
ITRANS_COMMIT = "c2426e68ca13f74aaec08045c5c724d8ad328124"
ITRANS_CFG = {  # scripts/multivariate_forecasting/{ETT/iTransformer_ETTh1.sh, Weather/iTransformer.sh}
    "ETTh1": dict(e_layers=2, d_model=256, d_ff=256),
    "Weather": dict(e_layers=3, d_model=512, d_ff=512),
}


def _import_itransformer():
    import os
    import sys
    root = os.environ.get("ITRANS_SRC", "/data/datasets/zpz/warehouse/TSF/workspace/external/iTransformer")
    shim = os.environ.get("TSF_SHIMS", "/data/datasets/zpz/warehouse/TSF/workspace/shims")  # reformer_pytorch import-only shim
    for p in (shim, root):
        if p not in sys.path:
            sys.path.insert(0, p)
    from model.iTransformer import Model  # noqa: E402
    return Model


class ITransformerBackbone(nn.Module):
    """Official iTransformer M-to-M (features=M, embed=timeF, freq=h, use_norm=True).
    Its own instance normalization is used as is; no extra normalization is stacked on top."""
    uses_marks = True

    def __init__(self, L: int, H: int, C: int, dataset: str):
        super().__init__()
        from types import SimpleNamespace
        cfg = dict(seq_len=L, pred_len=H, output_attention=False, use_norm=True, d_model=512, embed="timeF",
                   freq="h", dropout=0.1, class_strategy="projection", factor=1, n_heads=8, d_ff=2048,
                   activation="gelu", e_layers=2, enc_in=C, dec_in=C, c_out=C)
        cfg.update(ITRANS_CFG[dataset])
        self.cfg = cfg
        self.net = _import_itransformer()(SimpleNamespace(**cfg))

    def forward(self, x, mark=None):
        """Official `Model.forecast`, line for line, except `x_enc /= stdev` is written out of
        place (`x_enc = x_enc / stdev`): same arithmetic, but autograd can then differentiate
        w.r.t. the input (needed by TAFAS's input calibration)."""
        assert mark is not None, "iTransformer needs the calendar features of the input rows"
        net = self.net
        means = x.mean(1, keepdim=True).detach()
        x_enc = x - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        _, _, N = x_enc.shape
        enc_out = net.enc_embedding(x_enc, mark)
        enc_out, _ = net.encoder(enc_out, attn_mask=None)
        dec_out = net.projector(enc_out).permute(0, 2, 1)[:, :, :N]
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, net.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, net.pred_len, 1))
        return dec_out[:, -net.pred_len:, :]


def build_backbone(kind: str, L: int, H: int, C: int, dataset: str):
    if kind == "DLinear":
        return Backbone(L, H, C)
    if kind == "iTransformer":
        return ITransformerBackbone(L, H, C, dataset)
    raise KeyError(kind)
