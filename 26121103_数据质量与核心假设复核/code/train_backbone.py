"""Offline training of the frozen backbones (one checkpoint per dataset x backbone x seed).
Round 03: DLinear only; the training loss and the validation / test MSE are computed only on VALID
labels (missing observations are never targets); inputs are the causal forward-filled stream.
Train split for fitting, validation split for early stopping; the test split is only scored
once at the end (batched, all test windows) for the record.
  DLinear      : Round-01 recipe (Adam 1e-3, batch 64, <=30 epochs, patience 5).
  iTransformer : official run.py defaults / scripts (Adam 1e-4, batch 32, 10 epochs, patience 3,
                 lradj type1, dropout 0.1, MSE), seed = model seed.
usage: python train_backbone.py DLinear DATASET SEED [GPU]"""
import json
import os
import random
import sys
import time

import numpy as np
import torch

from common import CFG, CKPT_DIR, H, L, LOG_DIR, ckpt_path, origins, stream
from tsf.backbone import build_backbone, n_params


def windows(st, ts):
    X = np.stack([st.z[t - L + 1:t + 1] for t in ts])
    Y = np.stack([st.z[t + 1:t + H + 1] for t in ts])
    V = np.stack([st.valid[t + 1:t + H + 1] for t in ts])
    return torch.tensor(X), torch.tensor(Y), torch.tensor(V)


def mloss(p, y, v):
    if bool(v.all()):
        return torch.nn.functional.mse_loss(p, y)          # identical to Round 02 without missing labels
    vf = v.to(p.dtype)
    return ((p - y) ** 2 * vf).sum() / vf.sum().clamp_min(1.0)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(m, X, Y, V, dev, bs=256):
    m.eval()
    se = ae = 0.0
    for i in range(0, len(X), bs):
        p = m(X[i:i + bs].to(dev))
        y = Y[i:i + bs].to(dev)
        v = V[i:i + bs].to(dev).to(p.dtype)
        se += (((p - y) ** 2) * v).sum().item()
        ae += ((p - y).abs() * v).sum().item()
    n = V.sum().item()
    return se / n, ae / n


def main(bb, ds, seed, gpu):
    os.makedirs(CKPT_DIR, exist_ok=True)
    tc = CFG["backbone_train"][bb]
    dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    st = stream(ds)
    Xtr, Ytr, Vtr = windows(st, origins(ds, "train"))
    Xtr, Ytr, Vtr = Xtr.to(dev), Ytr.to(dev), Vtr.to(dev)       # whole train set resident on the GPU
    Xva, Yva, Vva = windows(st, origins(ds, "val"))
    Xte, Yte, Vte = windows(st, origins(ds, "test"))
    set_seed(seed)
    m = build_backbone(bb, L, H, st.z.shape[1], ds).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=tc["lr"])
    best, best_sd, bad, t0 = 1e9, None, 0, time.time()
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(tc["max_epochs"]):
        if tc.get("lradj") == "type1":              # official adjust_learning_rate(epoch+1): lr * 0.5**epoch
            for pg in opt.param_groups:
                pg["lr"] = tc["lr"] * (0.5 ** ep)
        m.train()
        perm = torch.randperm(len(Xtr), generator=g).to(dev)
        nb = len(perm) // tc["batch_size"] if bb == "iTransformer" else -(-len(perm) // tc["batch_size"])  # official drop_last
        tl = []
        for b in range(nb):
            idx = perm[b * tc["batch_size"]:(b + 1) * tc["batch_size"]]
            loss = mloss(m(Xtr[idx]), Ytr[idx], Vtr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tl.append(loss.item())
        v, _ = evaluate(m, Xva, Yva, Vva, dev)
        hist.append(dict(epoch=ep + 1, train=float(np.mean(tl)), val=v))
        print(bb, ds, seed, hist[-1], flush=True)
        if v < best - 1e-6 if bb == "DLinear" else v < best:   # official EarlyStopping: improve iff val < best
            best, bad = v, 0
            best_sd = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    m.load_state_dict(best_sd)
    te, te_mae = evaluate(m, Xte, Yte, Vte, dev)
    torch.save(best_sd, ckpt_path(ds, bb, seed))
    rec = dict(dataset=ds, backbone=bb, seed=seed, epochs=len(hist), best_val_mse=best, test_mse_batch=te,
               test_mae_batch=te_mae, n_params=n_params(m), seconds=round(time.time() - t0, 1),
               n_valid_labels={sp: [int(x) for x in windows(st, origins(ds, sp))[2].sum((0, 1))] for sp in ("train", "val", "test")},
               n_label_elems={sp: int(len(origins(ds, sp)) * H) for sp in ("train", "val", "test")},
               history=hist, stream_info=st.info, device=dev)
    os.makedirs(os.path.join(LOG_DIR, "backbone_training"), exist_ok=True)
    with open(os.path.join(LOG_DIR, "backbone_training", f"{ds}_{bb}_seed{seed}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
