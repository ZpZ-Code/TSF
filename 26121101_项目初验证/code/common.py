import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROUND_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# Large artifacts (checkpoints, raw predictions) live outside the uploaded folder.
WORK = os.environ.get("TSF_WORK", "/data/datasets/zpz/warehouse/TSF/workspace")
DATA_DIR = os.path.join(WORK, "data")
CKPT_DIR = os.path.join(WORK, "checkpoints")
RAW_DIR = os.path.join(WORK, "raw_runs")
RES_DIR = os.path.join(ROUND_DIR, "results")
FIG_DIR = os.path.join(ROUND_DIR, "figures")
LOG_DIR = os.path.join(ROUND_DIR, "logs")

with open(os.path.join(ROUND_DIR, "configs", "round01.json")) as f:
    CFG = json.load(f)
L, H = CFG["L"], CFG["H"]

from tsf.data import TRAIN_END, VAL_END, TEST_END  # noqa: E402


def origins(split):
    """Prediction origins t (last observed row) whose targets lie inside the split."""
    if split == "train":
        return list(range(L - 1, TRAIN_END - H))
    if split == "val":
        return list(range(TRAIN_END - 1, VAL_END - H))
    if split == "test":
        return list(range(VAL_END - 1, TEST_END - H))
    raise KeyError(split)


def ckpt_path(stream, seed):
    return os.path.join(CKPT_DIR, f"{stream}_DLinear_L{L}_H{H}_seed{seed}.pt")
