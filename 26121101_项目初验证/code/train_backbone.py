"""Offline training of the frozen DLinear backbone (one checkpoint per stream x seed).
Uses only the train split for fitting and the validation split for early stopping."""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CFG, CKPT_DIR, DATA_DIR, H, L, LOG_DIR, ckpt_path, origins
from tsf.backbone import Backbone, n_params
from tsf.data import load_stream


def windows(z, ts):
    X = np.stack([z[t - L + 1:t + 1] for t in ts])
    Y = np.stack([z[t + 1:t + H + 1] for t in ts])
    return torch.tensor(X), torch.tensor(Y)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    tc = CFG["backbone_train"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log = []
    for name in CFG["streams"]:
        st = load_stream(name, DATA_DIR)
        Xtr, Ytr = windows(st.z, origins("train"))
        Xva, Yva = windows(st.z, origins("val"))
        Xte, Yte = windows(st.z, origins("test"))
        for seed in CFG["model_seeds"]:
            set_seed(seed)
            m = Backbone(L, H, st.z.shape[1]).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=tc["lr"])
            best, best_sd, bad, t0 = 1e9, None, 0, time.time()
            g = torch.Generator().manual_seed(seed)
            for ep in range(tc["max_epochs"]):
                m.train()
                perm = torch.randperm(len(Xtr), generator=g)
                for i in range(0, len(perm), tc["batch_size"]):
                    idx = perm[i:i + tc["batch_size"]]
                    loss = F.mse_loss(m(Xtr[idx].to(dev)), Ytr[idx].to(dev))
                    opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    v = F.mse_loss(m(Xva.to(dev)), Yva.to(dev)).item()
                if v < best - 1e-6:
                    best, bad = v, 0
                    best_sd = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= tc["patience"]:
                        break
            m.load_state_dict(best_sd)
            with torch.no_grad():
                te = F.mse_loss(m(Xte.to(dev)), Yte.to(dev)).item()
                te_mae = (m(Xte.to(dev)) - Yte.to(dev)).abs().mean().item()
            torch.save(best_sd, ckpt_path(name, seed))
            rec = dict(stream=name, seed=seed, epochs=ep + 1, best_val_mse=best, test_mse_batch=te,
                       test_mae_batch=te_mae, n_params=n_params(m), seconds=round(time.time() - t0, 1),
                       stream_info=st.info)
            print(json.dumps(rec))
            log.append(rec)
    with open(os.path.join(LOG_DIR, "backbone_training.json"), "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
