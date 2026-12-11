import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROUND_DIR = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# Large artifacts (checkpoints, raw predictions) live outside the uploaded folder.
WORK = os.environ.get("TSF_WORK", "/data/datasets/zpz/warehouse/TSF/workspace")
DATA_DIR = os.path.join(WORK, "data")
CKPT_DIR = os.path.join(WORK, "checkpoints_r3")
RAW_DIR = os.path.join(WORK, "raw_runs_r3")
RES_DIR = os.path.join(ROUND_DIR, "results")
FIG_DIR = os.path.join(ROUND_DIR, "figures")
LOG_DIR = os.path.join(ROUND_DIR, "logs")

with open(os.path.join(ROUND_DIR, "configs", "round03.json")) as f:
    CFG = json.load(f)
L, H = CFG["L"], CFG["H"]

_STREAMS = {}


def stream(name):
    from tsf.data import load_stream
    if name not in _STREAMS:
        _STREAMS[name] = load_stream(name, DATA_DIR)
    return _STREAMS[name]


def origins(ds, split):
    """Prediction origins t (last observed row) whose targets lie inside the split
    (= the official loaders' windows: first test input ends at row val_end-1)."""
    st = stream(ds)
    if split == "train":
        return list(range(L - 1, st.train_end - H))
    if split == "val":
        return list(range(st.train_end - 1, st.val_end - H))
    if split == "test":
        return list(range(st.val_end - 1, st.test_end - H))
    raise KeyError(split)


def ckpt_path(ds, bb, seed):
    return os.path.join(CKPT_DIR, f"{ds}_{bb}_L{L}_H{H}_seed{seed}.pt")
