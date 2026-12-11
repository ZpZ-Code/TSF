"""Online adaptation methods (Round 02; Round 03 adds validity-masked losses, optimizer reset and
state-distance helpers for the single-component diagnostics; numerics unchanged without missing values). All methods of one (dataset, backbone, seed) share one
frozen checkpoint.

Interface used by the engine (engine.py):
    on_time(t, feeds) : called right after row t is observed, before the prediction of t;
                        all reads go through `feeds` (guarded, rows <= t only)
    predict(t, feeds) -> (H, C) numpy prediction for origin t
Methods never see the reference stream z, the fault mask or the event list.

Audit (Task A1): every method logs, in plain integer arrays, WHEN it used WHICH windows:
  audit["train"] rows (t_use, s_lo, s_hi, cut, kind, n_steps):
      at time t_use one update call used the windows of origins s_lo..s_hi: input rows
      s-L+1..s and target rows s+1..min(s+H, cut); kind 0 = full, 1 = partial
  audit["paas"]  rows (t_dec, s_win, B): block of origins s_win..s_win+B-1 decided at t_dec
                  from the input window of s_win (TAFAS / COSA only)
  audit["hist"]  rows (entry_id, t_push, s_lo, s_hi): COSA target-mean memory entry made of the
                  full targets of origins s_lo..s_hi
  audit["ctx"]   rows (t, last_entry_id): COSA context used by the prediction of origin t is the
                  last K entries up to last_entry_id (-1: empty, zeros)
The offline audit (audit.py) maps these to the contaminated rows of an event.

State partition used by the state probes: PARAMS (adapter modules), OPT (optimizer moments and
adaptive-lr state), MEM (buffers / memory / pending blocks / block schedule).

TAFAS / COSA: adaptation modules, losses and optimizer logic ported from the official code
(TAFAS commit 139bf980671da4daad728a0fc21d8df508b9203d tta/tafas.py, Modified MIT License,
non-commercial; COSA commit 527c0feb9e997dd85af485ee027616b446e4ae77 tta/cosa.py, MIT). Strictly
causal protocol changes (documented in the summary):
  * one prediction per origin (stride 1) issued at its own time, never rewritten, no
    prediction adjustment / splicing;
  * blocks of consecutive origins [t0, t0+B-1] with B from PAAS on the input window of t0,
    decided when t0 is predicted (as in the originals, where PAAS runs on the first window of
    each batch);
  * Full: one block update as soon as every target of the block has arrived (t = t0+B-1+H);
  * Partial (separate control, not the original): additionally, at t_b = t0+B-1 (after row t_b
    arrives, before predicting t_b) one update on the already observed target prefix:
    TAFAS: first window only, rows t0+1..t_b (the original `pred[0][:period]`, period = B-1);
    COSA : every window s in [t0, t_b-1] with mask over its first t_b - s steps (the original
    `_build_partial_mask`). The full update still follows later and re-uses those elements
    (repeated supervision, weight 1, as in the originals).
  * Full-2x: the full block update routine is run twice (budget control for Partial).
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


def masked_loss(pred, y, m=None, kind="mse", delta=1.0):
    """Mean loss over valid target elements; m=None -> exactly the Round-02 F.mse_loss / F.huber_loss."""
    if m is None:
        return F.mse_loss(pred, y) if kind == "mse" else F.huber_loss(pred, y, delta=delta)
    e = F.mse_loss(pred, y, reduction="none") if kind == "mse" else F.huber_loss(pred, y, delta=delta, reduction="none")
    mf = m.to(e.dtype)
    return (e * mf).sum() / mf.sum().clamp_min(1.0)


def _stack_masks(feeds, origins):
    """(B,H,C) validity of the full targets of `origins`, or None if all valid."""
    ms = [feeds.yvalid(s) for s in origins]
    if all(m is None for m in ms):
        return None
    return torch.cat([m if m is not None else torch.ones(1, feeds.H, feeds._y._a.shape[1], dtype=torch.bool)
                      for m in ms])


class Method:
    name = "base"
    PARAM_MODULES = ()      # attribute names of adapter modules
    OPT_ATTRS = ()          # optimizer(s) (state_dict-grafted) + scalar optimizer-like state
    MEM_ATTRS = ()          # buffers / memory / schedule

    def __init__(self, backbone, L, H, C, seed=0):
        self.backbone, self.L, self.H, self.C = backbone, L, H, C
        self.seed = seed
        self.first = None
        self.update_time = 0.0
        self.n_updates = 0          # optimizer steps
        self.n_update_calls = 0     # update routine invocations
        self.n_feedback = 0         # matured full windows received
        self.n_sup = 0              # supervised target elements, summed over optimizer steps
        self.audit_enabled = True
        self.audit = {"train": [], "paas": [], "hist": [], "ctx": []}
        self._p0 = None

    # ---- to implement
    def _predict(self, t, feeds):
        raise NotImplementedError

    def _full_update(self, s, feeds):
        pass

    def modules(self):
        return [getattr(self, a) for a in self.PARAM_MODULES]

    # ---- engine hooks
    def on_time(self, t, feeds):
        s = t - self.H
        if self.first is not None and s >= self.first:
            self.n_feedback += 1
            t0 = time.perf_counter()
            self._full_update(s, feeds)
            self.update_time += time.perf_counter() - t0

    @torch.no_grad()
    def predict(self, t, feeds) -> np.ndarray:
        return self._predict(t, feeds)[0].numpy()

    # ---- bookkeeping
    def log(self, key, row):
        if self.audit_enabled:
            self.audit[key].append(tuple(int(v) for v in row))

    def audit_arrays(self):
        width = {"train": 6, "paas": 3, "hist": 4, "ctx": 2}
        return {k: np.asarray(v, dtype=np.int64).reshape(-1, width[k]) for k, v in self.audit.items()}

    def n_trainable(self):
        return sum(p.numel() for m in self.modules() for p in m.parameters())

    def param_vector(self):
        ps = [p.detach().reshape(-1) for m in self.modules() for p in m.parameters()]
        return torch.cat(ps).clone() if ps else torch.zeros(0)

    def mark_initial(self):
        self._p0 = self.param_vector()

    def param_change(self):
        """(L2 norm of theta_T - theta_0, L2 norm of theta_0)."""
        if self._p0 is None or self._p0.numel() == 0:
            return 0.0, 0.0
        return float((self.param_vector() - self._p0).norm()), float(self._p0.norm())


def graft(base: Method, donor: Method, parts):
    """Independent copy of `base` whose `parts` (subset of {'params','opt','mem'}) are taken
    from `donor`. Neither input is modified."""
    m = copy.deepcopy(base)
    d = copy.deepcopy(donor)
    if "params" in parts:
        for a in m.PARAM_MODULES:
            getattr(m, a).load_state_dict(getattr(d, a).state_dict())
    if "opt" in parts:
        for a in m.OPT_ATTRS:
            v = getattr(d, a)
            if isinstance(v, torch.optim.Optimizer):
                getattr(m, a).load_state_dict(v.state_dict())
            else:
                setattr(m, a, v)
    if "mem" in parts:
        for a in m.MEM_ATTRS:
            setattr(m, a, getattr(d, a))
    return m


class Frozen(Method):
    name = "Frozen"

    def on_time(self, t, feeds):
        pass

    def _predict(self, t, feeds):
        return feeds.y0(t)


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
    PARAM_MODULES = ("adapter",)
    OPT_ATTRS = ("opt",)

    def __init__(self, backbone, L, H, C, seed=0, lr=1e-3, loss="mse", delta=1.0, shared=True, name=None):
        super().__init__(backbone, L, H, C, seed)
        self.adapter = OutputLinear(H, C, shared)
        self.opt = torch.optim.Adam(self.adapter.parameters(), lr=lr)
        self.loss, self.delta = loss, delta
        self.name = name or (("Huber" if loss == "huber" else "Naive") + ("" if shared else "-indep"))
        self.mark_initial()

    def _predict(self, t, feeds):
        return self.adapter(feeds.y0(t))

    def _full_update(self, s, feeds):
        y = feeds.y(s)
        vm = feeds.yvalid(s)
        with torch.enable_grad():
            pred = self.adapter(feeds.y0(s))
            loss = masked_loss(pred, y, vm, self.loss, self.delta)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.n_updates += 1
        self.n_update_calls += 1
        self.n_sup += y.numel() if vm is None else int(vm.sum())
        self.log("train", (feeds.t, s, s, s + self.H, 0, 1))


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


class BlockMethod(Method):
    """Shared block schedule for TAFAS / COSA (Full, Partial, Full-2x)."""
    MEM_ATTRS = ("blocks", "open_block")

    def __init__(self, backbone, L, H, C, seed=0, protocol="full", period_n=1):
        super().__init__(backbone, L, H, C, seed)
        assert protocol in ("full", "partial", "full2x")
        self.protocol, self.period_n = protocol, period_n
        self.full_repeats = 2 if protocol == "full2x" else 1
        self.blocks = deque()        # (t0, B) blocks not yet fully trained, oldest first
        self.open_block = None       # (t0, B) block containing the current origin
        self.block_sizes = []

    def on_time(self, t, feeds):
        t0_ = time.perf_counter()
        # 1. full updates for every block whose last target has arrived
        while self.blocks and self.blocks[0][0] + self.blocks[0][1] - 1 + self.H <= t:
            b0, B = self.blocks.popleft()
            if b0 + B - 1 + self.H == t:          # always true with stride 1; kept as a guard
                for r in range(self.full_repeats):
                    self._block_full(b0, B, feeds, r)
            else:
                raise RuntimeError("block update skipped")
        if t - self.H >= (self.first if self.first is not None else 10 ** 12):
            self.n_feedback += 1
        # 2. partial update at the arrival of the last origin of the open block
        if self.protocol == "partial" and self.open_block is not None:
            b0, B = self.open_block
            if t == b0 + B - 1 and B >= 2:
                self._block_partial(b0, B, feeds)
        self.update_time += time.perf_counter() - t0_

    def _ensure_block(self, t, feeds):
        if self.open_block is None or t > self.open_block[0] + self.open_block[1] - 1:
            _, B = paas_block(feeds.x(t), self.period_n)
            self.open_block = (t, B)
            self.blocks.append((t, B))
            self.block_sizes.append(B)
            self.log("paas", (feeds.t, t, B))

    def _predict(self, t, feeds):
        self._ensure_block(t, feeds)
        return self._forward_pred(t, feeds)


# --------------------------------------------------------------------------------------
# TAFAS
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


class TAFAS(BlockMethod):
    PARAM_MODULES = ("in_cali", "out_cali")
    OPT_ATTRS = ("opt",)

    def __init__(self, backbone, L, H, C, seed=0, lr=1e-3, weight_decay=0.0, gating_init=0.01,
                 steps=1, period_n=1, protocol="full"):
        super().__init__(backbone, L, H, C, seed, protocol, period_n)
        self.name = {"full": "TAFAS-Full", "partial": "TAFAS-Partial", "full2x": "TAFAS-Full2x"}[protocol]
        self.in_cali = GCM(L, C, gating_init)
        self.out_cali = GCM(H, C, gating_init)
        params = list(self.in_cali.parameters()) + list(self.out_cali.parameters())
        self.opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        self.steps = steps
        self.mark_initial()

    def _fwd(self, x, m):
        return self.out_cali(self.backbone(self.in_cali(x), m))

    def _forward_pred(self, t, feeds):
        return self._fwd(feeds.x(t), feeds.mark(t))

    def _stack(self, feeds, origins):
        X = torch.cat([feeds.x(s) for s in origins])
        M = feeds.mark(origins[0])
        if M is not None:
            M = torch.cat([feeds.mark(s) for s in origins])
        return X, M

    def _block_full(self, b0, B, feeds, rep=0):
        org = list(range(b0, b0 + B))
        X, M = self._stack(feeds, org)
        Y = torch.cat([feeds.y(s) for s in org])
        VM = _stack_masks(feeds, org)
        with torch.enable_grad():
            for _ in range(self.steps):
                loss = masked_loss(self._fwd(X, M), Y, VM)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                self.n_updates += 1
                self.n_sup += Y.numel() if VM is None else int(VM.sum())
        self.n_update_calls += 1
        self.log("train", (feeds.t, b0, b0 + B - 1, b0 + B - 1 + self.H, 0, self.steps))

    def _block_partial(self, b0, B, feeds):
        t_b = b0 + B - 1
        X, M = self._stack(feeds, [b0])
        Yp = feeds.y(b0, upto=t_b)                       # rows b0+1 .. min(b0+H, t_b)
        k = Yp.shape[1]
        with torch.enable_grad():
            for _ in range(self.steps):
                loss = F.mse_loss(self._fwd(X, M)[:, :k], Yp)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                self.n_updates += 1
                self.n_sup += Yp.numel()
        self.n_update_calls += 1
        self.log("train", (feeds.t, b0, b0, t_b, 1, self.steps))


# --------------------------------------------------------------------------------------
# COSA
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


class COSA(BlockMethod):
    PARAM_MODULES = ("adapter",)
    OPT_ATTRS = ("opt", "current_lr", "loss_history")
    MEM_ATTRS = ("blocks", "open_block", "history", "hist_ids", "ctx_at_origin", "ctx_id_at_origin")

    def __init__(self, backbone, L, H, C, seed=0, lr=1e-3, weight_decay=1e-4, K=10, steps=3,
                 max_lr=5e-3, min_lr=1e-4, l2_reg=1e-4, period_n=1, protocol="full"):
        super().__init__(backbone, L, H, C, seed, protocol, period_n)
        self.name = {"full": "COSA-Full", "partial": "COSA-Partial", "full2x": "COSA-Full2x"}[protocol]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.adapter = SimpleOutputAdapter(H, K, C)
        self.opt = torch.optim.Adam(self.adapter.parameters(), lr=lr, weight_decay=weight_decay)
        self.base_lr, self.max_lr, self.min_lr = lr, max_lr, min_lr
        self.K, self.steps, self.l2_reg = K, steps, l2_reg
        self.history = deque(maxlen=200)      # target means of fully matured blocks
        self.hist_ids = deque(maxlen=200)     # audit ids of the entries
        self.n_hist = 0
        self.loss_history = deque(maxlen=5)
        self.current_lr = lr
        self.ctx_at_origin = {}               # context used when each prediction was issued
        self.ctx_id_at_origin = {}
        self.mark_initial()

    def _context(self):
        if len(self.history) == 0:
            return torch.zeros(self.K)
        n = min(self.K, len(self.history))
        vals = [self.history[-(i + 1)] for i in range(n)]
        if len(vals) < self.K:
            vals.extend([vals[-1]] * (self.K - len(vals)))
        return torch.tensor(vals, dtype=torch.float32)

    def _forward_pred(self, t, feeds):
        ctx = self._context()
        last_id = self.hist_ids[-1] if self.hist_ids else -1
        self.ctx_at_origin[t] = ctx
        self.ctx_id_at_origin[t] = last_id
        self.log("ctx", (t, last_id))
        return self.adapter(feeds.y0(t), ctx[None])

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

    def _run_steps(self, Y0, Y, CTX, mask=None):       # ported from COSA `_run_adapt_steps`
        if mask is not None:
            m = mask.float() if mask.dim() == 3 else mask.unsqueeze(-1).float()
            denom = m.sum() if mask.dim() == 3 else mask.sum() * Y.shape[-1]
        with torch.enable_grad():
            for step in range(min(self.steps, 5)):      # FAST_ADAPTATION -> min(steps, 5)
                pred = self.adapter(Y0, CTX)
                if mask is None:
                    loss = F.mse_loss(pred, Y)
                    self.n_sup += Y.numel()
                else:
                    loss = ((pred - Y).pow(2) * m).sum() / denom
                    self.n_sup += int(denom)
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
        self.n_update_calls += 1

    def _block_full(self, b0, B, feeds, rep=0):
        org = list(range(b0, b0 + B))
        Y0 = torch.cat([feeds.y0(s) for s in org])
        Y = torch.cat([feeds.y(s) for s in org])
        VM = _stack_masks(feeds, org)
        CTX = torch.stack([self.ctx_at_origin[s] for s in org])
        if rep == 0:                                   # `_push_history(cached_gt.mean())`, once per block
            self.history.append(Y.mean().item() if VM is None else (Y * VM).sum().item() / max(1, int(VM.sum())))
            self.hist_ids.append(self.n_hist)
            self.log("hist", (self.n_hist, feeds.t, b0, b0 + B - 1))
            self.n_hist += 1
        self._run_steps(Y0, Y, CTX, VM)
        self.log("train", (feeds.t, b0, b0 + B - 1, b0 + B - 1 + self.H, 0, min(self.steps, 5)))
        if rep == self.full_repeats - 1:
            for s in org:
                self.ctx_at_origin.pop(s, None)
                self.ctx_id_at_origin.pop(s, None)

    def _block_partial(self, b0, B, feeds):
        t_b = b0 + B - 1
        org = list(range(b0, t_b))                     # windows with >= 1 observed target step
        Y0 = torch.cat([feeds.y0(s) for s in org])
        Y = torch.zeros(len(org), self.H, self.C)
        mask = torch.zeros(len(org), self.H, dtype=torch.bool)
        for j, s in enumerate(org):
            yp = feeds.y(s, upto=t_b)[0]
            Y[j, :yp.shape[0]] = yp
            mask[j, :yp.shape[0]] = True
        CTX = torch.stack([self.ctx_at_origin[s] for s in org])
        self._run_steps(Y0, Y, CTX, mask)
        self.log("train", (feeds.t, b0, t_b - 1, t_b, 1, min(self.steps, 5)))


def build_method(name, backbone, L, H, C, seed, hp):
    hp = dict(hp or {})
    if name in ("Frozen", "Frozen-filter"):
        m = Frozen(backbone, L, H, C, seed)
        m.name = name
        return m
    if name in ("Naive", "Naive-filter"):
        return NaiveOGD(backbone, L, H, C, seed, lr=hp["lr"], loss="mse", shared=True, name=name)
    if name == "Naive-indep":
        return NaiveOGD(backbone, L, H, C, seed, lr=hp["lr"], loss="mse", shared=False)
    if name in ("Huber", "Huber-sameLR", "Huber-indepLR"):   # Round 03 "Huber" = joint (lr, delta) selection
        return NaiveOGD(backbone, L, H, C, seed, lr=hp["lr"], loss="huber", delta=hp["delta"], shared=True, name=name)
    proto = {"Full": "full", "Partial": "partial", "Full2x": "full2x"}
    if name.startswith("TAFAS-"):
        return TAFAS(backbone, L, H, C, seed, lr=hp["lr"], protocol=proto[name.split("-")[1]])
    if name.startswith("COSA-"):
        return COSA(backbone, L, H, C, seed, lr=hp["lr"], protocol=proto[name.split("-")[1]])
    raise KeyError(name)


# --------------------------------------------------------------------------------------
# Round 03: single-component diagnostics
# --------------------------------------------------------------------------------------
STATE_INVENTORY = {
    "Frozen": {"params": "none (frozen backbone, hash-checked)", "opt": "none", "mem": "none"},
    "Naive": {"params": "adapter.W (H x H), adapter.b (H)", "opt": "Adam exp_avg / exp_avg_sq / step",
              "mem": "none (the window of origin t-H is read from the stream at t and not kept)"},
    "Huber": {"params": "adapter.W (H x H), adapter.b (H)", "opt": "Adam exp_avg / exp_avg_sq / step",
              "mem": "none"},
    "TAFAS-Full": {"params": "in_cali (GCM L x L x C + gate + bias), out_cali (GCM H x H x C + gate + bias)",
                   "opt": "Adam exp_avg / exp_avg_sq / step",
                   "mem": "PAAS block queue: pending blocks (t0, B) whose windows are re-read from the stream when the "
                          "block matures (no data copy kept); open block"},
    "COSA-Full": {"params": "adapter: C x Linear(H+K -> H) + gate (C)",
                  "opt": "Adam exp_avg / exp_avg_sq / step; adaptive-lr state current_lr and loss_history (5 losses)",
                  "mem": "history deque (<=200 target means of matured blocks; last K=10 form the context), hist_ids, "
                         "ctx_at_origin / ctx_id_at_origin (context stored at prediction time for pending origins, "
                         "re-used by the block update), PAAS block queue, open block"},
}


def reset_opt(m: Method) -> Method:
    """Independent copy of m whose optimizer-like state is re-initialised (fresh Adam moments and step
    counter; COSA: current_lr = base lr, empty loss history). Parameters and memory unchanged."""
    c = copy.deepcopy(m)
    for a in c.OPT_ATTRS:
        v = getattr(c, a)
        if isinstance(v, torch.optim.Optimizer):
            v.state.clear()
    if isinstance(c, COSA):
        c.current_lr = c.base_lr
        c.loss_history = deque(maxlen=5)
    return c


def _opt_vectors(m: Method):
    out = {}
    for a in m.OPT_ATTRS:
        v = getattr(m, a)
        if isinstance(v, torch.optim.Optimizer):
            for k in ("exp_avg", "exp_avg_sq"):
                ts = [v.state[p][k].reshape(-1) for g in v.param_groups for p in g["params"] if p in v.state]
                out[k] = torch.cat(ts) if ts else torch.zeros(0)
            st = [float(v.state[p]["step"]) for g in v.param_groups for p in g["params"] if p in v.state]
            out["step"] = torch.tensor(st[:1] or [0.0])
    return out


def state_distance(a: Method, b: Method) -> dict:
    """Distances between two method states (scenario vs matched Clean) by component."""
    d = {}
    pa, pb = a.param_vector(), b.param_vector()
    d["param_l2"] = float((pa - pb).norm()) if pa.numel() else 0.0
    p0 = a._p0 if a._p0 is not None else torch.zeros_like(pb)
    d["param_clean_change_l2"] = float((pb - p0).norm()) if pb.numel() else 0.0
    oa, ob = _opt_vectors(a), _opt_vectors(b)
    for k in ("exp_avg", "exp_avg_sq"):
        if k in oa and oa[k].numel() and oa[k].numel() == ob[k].numel():
            d[f"opt_{k}_l2"] = float((oa[k] - ob[k]).norm())
            d[f"opt_{k}_clean_l2"] = float(ob[k].norm())
    if "step" in oa:
        d["opt_step_diff"] = float(oa["step"][0] - ob["step"][0])
    if isinstance(a, COSA):
        d["cosa_lr_diff"] = float(a.current_lr - b.current_lr)
        la, lb = list(a.loss_history), list(b.loss_history)
        d["cosa_loss_hist_l2"] = float(np.linalg.norm(np.array(la) - np.array(lb))) if len(la) == len(lb) else float("nan")
        ha, hb = np.array(a.history), np.array(b.history)
        n = min(len(ha), len(hb))
        d["mem_hist_len_diff"] = int(len(ha) - len(hb))
        d["mem_hist_n_diff_entries"] = int((np.abs(ha[-n:] - hb[-n:]) > 0).sum()) if n else 0
        d["mem_ctx_now_l2"] = float((a._context() - b._context()).norm())
        common = sorted(set(a.ctx_at_origin) & set(b.ctx_at_origin))
        d["mem_pending_ctx_l2"] = float(sum(float((a.ctx_at_origin[t] - b.ctx_at_origin[t]).norm() ** 2) for t in common) ** 0.5)
    if isinstance(a, BlockMethod):
        d["mem_blocks_equal"] = bool(list(a.blocks) == list(b.blocks) and a.open_block == b.open_block)
    return d
