"""Online adaptation methods. All share one frozen Backbone checkpoint per (dataset, seed).

Interface used by the engine (engine.py):
    predict(t, x_win)      -> (H, C) numpy prediction for origin t, using the current state
    update(s, x_win, y_win) : called once when the full target of origin s has matured
    get_state()/set_state(): snapshot of everything prediction depends on (offline diagnosis)
Methods never see the reference stream z, the fault mask, future rows or source data:
the engine hands them only the windows they are entitled to at the current time.

TAFAS-Full and COSA-Full port the adaptation modules / losses / optimizer logic of the
official code but change the feedback protocol (documented in the summary):
  * one prediction is issued per origin (stride 1) at its own time and never rewritten;
  * only *fully matured* targets are used (no partial ground truth, no prediction
    adjustment / splicing of already-observed steps);
  * the original "batch" structure is kept for updates: matured windows are accumulated
    into a block whose size comes from PAAS (period + 1) and one block update is made
    when the block is full (original: the full-GT update of one prediction batch).
Sources: TAFAS commit 139bf980671da4daad728a0fc21d8df508b9203d (tta/tafas.py, Modified MIT
License, non-commercial), COSA commit 527c0feb9e997dd85af485ee027616b446e4ae77
(tta/cosa.py, MIT; commercial use requires permission).
"""
from __future__ import annotations

import copy
import math
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float32).unsqueeze(0)


class Method:
    name = "base"

    def __init__(self, backbone, L, H, C, seed=0):
        self.backbone, self.L, self.H, self.C = backbone, L, H, C
        self.seed = seed
        self.update_time = 0.0
        self.n_updates = 0          # number of optimizer steps
        self.n_feedback = 0         # number of matured windows received

    # ---- to implement
    def _predict(self, t, x):
        raise NotImplementedError

    def _update(self, s, x, y):
        pass

    def modules(self):
        return []

    def extra_state(self):
        return None

    def load_extra_state(self, st):
        pass

    # ---- common
    @torch.no_grad()
    def predict(self, t, x_win: np.ndarray) -> np.ndarray:
        return self._predict(t, _t(x_win))[0].numpy()

    def update(self, s, x_win, y_win):
        self.n_feedback += 1
        t0 = time.perf_counter()
        self._update(s, _t(x_win), _t(y_win))
        self.update_time += time.perf_counter() - t0

    def n_trainable(self):
        return sum(p.numel() for m in self.modules() for p in m.parameters())

    def get_state(self):
        return ([copy.deepcopy(m.state_dict()) for m in self.modules()], copy.deepcopy(self.extra_state()))

    def set_state(self, st):
        mods, extra = st
        for m, sd in zip(self.modules(), mods):
            m.load_state_dict(sd)
        self.load_extra_state(copy.deepcopy(extra))


class Frozen(Method):
    name = "Frozen"

    def _predict(self, t, x):
        return self.backbone(x)


# --------------------------------------------------------------------------------------
# Naive OnlineGD / Huber: zero-initialized residual linear output adapter
#   y = y0 + W y0 + b   (along the horizon axis), shared across channels or per channel
# --------------------------------------------------------------------------------------
class OutputLinear(nn.Module):
    def __init__(self, H, C, shared=True):
        super().__init__()
        self.shared = shared
        if shared:
            self.W = nn.Parameter(torch.zeros(H, H))
            self.b = nn.Parameter(torch.zeros(H))
        else:
            self.W = nn.Parameter(torch.zeros(C, H, H))
            self.b = nn.Parameter(torch.zeros(C, H))

    def forward(self, y0):  # (B,H,C)
        if self.shared:
            r = torch.einsum("bhc,kh->bkc", y0, self.W) + self.b[None, :, None]
        else:
            r = torch.einsum("bhc,ckh->bkc", y0, self.W) + self.b.t()[None]
        return y0 + r


class NaiveOGD(Method):
    """Naive OnlineGD (loss='mse') and Huber control (loss='huber'); identical otherwise.
    One Adam step per matured window (stride 1)."""

    def __init__(self, backbone, L, H, C, seed=0, lr=1e-3, loss="mse", delta=1.0, shared=True):
        super().__init__(backbone, L, H, C, seed)
        self.adapter = OutputLinear(H, C, shared)
        self.opt = torch.optim.Adam(self.adapter.parameters(), lr=lr)
        self.loss, self.delta = loss, delta
        self.name = ("Huber" if loss == "huber" else "Naive") + ("" if shared else "-indep")

    def modules(self):
        return [self.adapter]

    def _predict(self, t, x):
        return self.adapter(self.backbone(x))

    def _update(self, s, x, y):
        with torch.enable_grad():
            with torch.no_grad():
                y0 = self.backbone(x)
            pred = self.adapter(y0)
            if self.loss == "mse":
                loss = F.mse_loss(pred, y)
            else:
                loss = F.huber_loss(pred, y, delta=self.delta)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.n_updates += 1


# --------------------------------------------------------------------------------------
# PAAS block size (ported verbatim from TAFAS / COSA `_calculate_period_and_batch_size`)
# --------------------------------------------------------------------------------------
def paas_block(x_win: torch.Tensor, period_n: int = 1):
    enc = x_win[0]
    fft_result = torch.fft.rfft(enc - enc.mean(dim=0), dim=0)
    amplitude = torch.abs(fft_result)
    power = torch.mean(amplitude ** 2, dim=0)
    try:
        period = enc.shape[0] // torch.argmax(amplitude[:, power.argmax()]).item()
    except ZeroDivisionError:
        period = 24
    period *= period_n
    return period, period + 1


# --------------------------------------------------------------------------------------
# TAFAS-Full
# --------------------------------------------------------------------------------------
class GCM(nn.Module):
    """Gated calibration module (TAFAS tta/tafas.py, var_wise=True)."""

    def __init__(self, window_len, n_var, gating_init=0.01):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(window_len, window_len, n_var))
        self.gating = nn.Parameter(gating_init * torch.ones(n_var))
        self.bias = nn.Parameter(torch.zeros(window_len, n_var))

    def forward(self, x):
        return x + torch.tanh(self.gating) * (torch.einsum("biv,iov->bov", x, self.weight) + self.bias)


class TAFASFull(Method):
    name = "TAFAS-Full"

    def __init__(self, backbone, L, H, C, seed=0, lr=1e-3, weight_decay=0.0, gating_init=0.01,
                 steps=1, period_n=1):
        super().__init__(backbone, L, H, C, seed)
        self.in_cali = GCM(L, C, gating_init)
        self.out_cali = GCM(H, C, gating_init)
        params = list(self.in_cali.parameters()) + list(self.out_cali.parameters())
        self.opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        self.steps, self.period_n = steps, period_n
        self.block, self.block_size = [], None
        self.block_sizes = []

    def modules(self):
        return [self.in_cali, self.out_cali]

    def _fwd(self, x):
        return self.out_cali(self.backbone(self.in_cali(x)))

    def _predict(self, t, x):
        return self._fwd(x)

    def _update(self, s, x, y):
        if not self.block:
            _, self.block_size = paas_block(x, self.period_n)
            self.block_sizes.append(self.block_size)
        self.block.append((x, y))
        if len(self.block) < self.block_size:
            return
        X = torch.cat([b[0] for b in self.block]); Y = torch.cat([b[1] for b in self.block])
        self.block = []
        with torch.enable_grad():
            for _ in range(self.steps):
                loss = F.mse_loss(self._fwd(X), Y)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                self.n_updates += 1


# --------------------------------------------------------------------------------------
# COSA-Full
# --------------------------------------------------------------------------------------
class SimpleOutputAdapter(nn.Module):
    """COSA output adapter, ADAPTER_TYPE='Linear', VAR_WISE_GATING=True (official defaults)."""

    def __init__(self, H, K, C):
        super().__init__()
        self.fc_layers = nn.ModuleList([nn.Linear(H + K, H) for _ in range(C)])
        self.gate = nn.Parameter(torch.zeros(C))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                nn.init.zeros_(m.bias)

    def forward(self, y, ctx):  # y (B,H,C), ctx (B,K)
        corr = torch.stack([self.fc_layers[v](torch.cat([y[:, :, v], ctx], -1)) for v in range(y.shape[-1])], -1)
        return y + torch.tanh(self.gate)[None, None] * corr


class COSAFull(Method):
    name = "COSA-Full"

    def __init__(self, backbone, L, H, C, seed=0, lr=1e-3, weight_decay=1e-4, K=10, steps=3,
                 max_lr=5e-3, min_lr=1e-4, l2_reg=1e-4, period_n=1):
        super().__init__(backbone, L, H, C, seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.adapter = SimpleOutputAdapter(H, K, C)
        self.opt = torch.optim.Adam(self.adapter.parameters(), lr=lr, weight_decay=weight_decay)
        self.base_lr, self.max_lr, self.min_lr = lr, max_lr, min_lr
        self.K, self.steps, self.l2_reg, self.period_n = K, steps, l2_reg, period_n
        self.history = deque(maxlen=200)      # target means of matured blocks
        self.loss_history = deque(maxlen=5)
        self.current_lr = lr
        self.ctx_at_origin = {}               # context used when each prediction was issued
        self.block, self.block_size = [], None
        self.block_sizes = []

    def modules(self):
        return [self.adapter]

    def extra_state(self):
        return {"history": list(self.history)}

    def load_extra_state(self, st):
        self.history = deque(st["history"], maxlen=200)

    def _context(self):
        if len(self.history) == 0:
            return torch.zeros(self.K)
        n = min(self.K, len(self.history))
        vals = [self.history[-(i + 1)] for i in range(n)]
        if len(vals) < self.K:
            vals.extend([vals[-1]] * (self.K - len(vals)))
        return torch.tensor(vals, dtype=torch.float32)

    def _predict(self, t, x):
        ctx = self._context()
        self.ctx_at_origin[t] = ctx
        return self.adapter(self.backbone(x), ctx[None])

    def _adaptive_lr(self, cur_loss, step):           # ported from COSA `_adaptive_learning_rate`
        if step == 0:                                 # PER_BATCH_LR_RESET=True
            self.current_lr = self.base_lr
            self.loss_history.append(cur_loss)
            return self.current_lr
        self.loss_history.append(cur_loss)
        recent = list(self.loss_history)[-3:]
        if len(recent) < 2:
            return self.current_lr
        trend = recent[-1] - recent[0]
        var = torch.tensor(recent).var().item()
        if trend > 0 and var < 1e-6:
            self.current_lr = min(self.current_lr * 1.2, self.max_lr)
        elif trend < -0.01:
            self.current_lr = min(self.current_lr * 1.05, self.max_lr)
        elif abs(trend) < 1e-6:
            self.current_lr = max(self.current_lr * 0.8, self.min_lr)
        if step >= 1:
            cos = 0.5 * (1 + math.cos(step * 3.14159 / self.steps))
            self.current_lr = self.min_lr + (self.current_lr - self.min_lr) * cos
        return self.current_lr

    def _update(self, s, x, y):
        if not self.block:
            _, self.block_size = paas_block(x, self.period_n)
            self.block_sizes.append(self.block_size)
        ctx = self.ctx_at_origin.pop(s)
        with torch.no_grad():
            y0 = self.backbone(x)
        self.block.append((y0, y, ctx))
        if len(self.block) < self.block_size:
            return
        Y0 = torch.cat([b[0] for b in self.block]); Y = torch.cat([b[1] for b in self.block])
        CTX = torch.stack([b[2] for b in self.block])
        self.block = []
        self.history.append(Y.mean().item())           # `_push_history(cached_gt.mean())`
        with torch.enable_grad():
            for step in range(min(self.steps, 5)):      # FAST_ADAPTATION -> min(steps, 5)
                pred = self.adapter(Y0, CTX)
                loss = F.mse_loss(pred, Y)
                loss = loss + self.l2_reg * sum(p.pow(2).sum() for p in self.adapter.parameters())
                lr = self._adaptive_lr(loss.item(), step)
                for pg in self.opt.param_groups:
                    pg["lr"] = lr
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), max_norm=max(0.05, min(0.5, loss.item())))
                self.opt.step()
                self.n_updates += 1
                if step > 2 and len(self.loss_history) >= 2 and abs(self.loss_history[-1] - self.loss_history[-2]) < 1e-4:
                    break


def build_method(name, backbone, L, H, C, seed, hp):
    hp = dict(hp or {})
    if name == "Frozen":
        return Frozen(backbone, L, H, C, seed)
    if name == "Naive":
        return NaiveOGD(backbone, L, H, C, seed, lr=hp["lr"], loss="mse", shared=True)
    if name == "Naive-indep":
        return NaiveOGD(backbone, L, H, C, seed, lr=hp["lr"], loss="mse", shared=False)
    if name == "Huber":
        return NaiveOGD(backbone, L, H, C, seed, lr=hp["lr"], loss="huber", delta=hp["delta"], shared=True)
    if name == "TAFAS-Full":
        return TAFASFull(backbone, L, H, C, seed, lr=hp["lr"])
    if name == "COSA-Full":
        return COSAFull(backbone, L, H, C, seed, lr=hp["lr"])
    raise KeyError(name)
