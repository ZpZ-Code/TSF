# Task E (round 3) thin wrapper around the OFFICIAL COSA main.py.
# It does not change any algorithmic code: it only appends one JSON line after the official
# result print, adding test MAE (the official code computes mae_all but never prints it),
# the number of windows / batches, and the seed / lr actually used.
# Usage: python cosa_r3_wrapper.py <repo_dir> <official main.py opts ...>
import json
import os
import sys

repo = os.path.abspath(sys.argv[1])
os.chdir(repo)
sys.path.insert(0, repo)
sys.argv = [os.path.join(repo, 'main.py')] + sys.argv[2:]

import numpy as np  # noqa: E402
import tta.cosa as cosa  # noqa: E402

_orig_print = cosa.SimpleAdapter._print_combined_results


def _patched(self):
    _orig_print(self)
    n_batches = int(self.time_counts.get('base_prediction', 0))
    extra = {
        "r3_extra": {
            "repo": repo,
            "seed": int(self.cfg.SEED),
            "base_lr": float(self.cfg.TTA.SOLVER.BASE_LR),
            "max_lr": float(self.cfg.TTA.COSA.MAX_LR),
            "min_lr": float(self.cfg.TTA.COSA.MIN_LR),
            "paas": bool(self.cfg.TTA.COSA.PAAS),
            "pogt": bool(getattr(self.cfg.TTA.COSA, 'POGT', False)),
            "partial_adapt": bool(getattr(self.cfg.TTA.COSA, 'PARTIAL_ADAPT', False)),
            "adjust_pred": bool(getattr(self.cfg.TTA.COSA, 'ADJUST_PRED', False)),
            "test_mse": float(np.mean(self.mse_all)),
            "test_mae": float(np.mean(self.mae_all)),
            "n_windows": int(len(self.mse_all)),
            "n_batches": n_batches,
            "avg_batch_size": float(len(self.mse_all)) / max(n_batches, 1),
            "n_adapt_steps": int(self.n_adapt),
        }
    }
    print(json.dumps(extra))


cosa.SimpleAdapter._print_combined_results = _patched

import main  # noqa: E402

main.main()
