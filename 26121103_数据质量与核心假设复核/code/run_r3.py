"""Round-03 experiments (DLinear only).

  python run_r3.py y0cache GPU...     # frozen-backbone outputs on the clean input stream (val+test origins)
  python run_r3.py tune  [workers]    # validation-only selection per dataset / series -> results/hp_selected_r3.json
  python run_r3.py main  [workers]    # Task C grid -> results/run_manifest_main_r3.csv
  python run_r3.py probe [workers]    # Task D replays + single-component diagnostics -> results/run_manifest_probe_r3.csv

Configurations ("cfg") are datasets: ETTh1, WeatherClean, SynVAR-drift-g301 ... g310 (one backbone
checkpoint per cfg and model seed). Every job runs one method on one (cfg, seed, scenario, event) from
the same initial state. The reference z and the validity mask only enter AFTER the online run (`score`).
Raw per-origin errors / use-logs go to $TSF_WORK/raw_runs_r3 (not uploaded); manifests go to results/.
"""
import copy
import hashlib
import itertools
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import CFG, H, L, RAW_DIR, RES_DIR, WORK, ckpt_path, origins, stream  # noqa: E402
from tsf.audit import drain_audit  # noqa: E402
from tsf.backbone import build_backbone, freeze, state_hash  # noqa: E402
from tsf.engine import errors, precompute_y0, probe_predict, run_online  # noqa: E402
from tsf.faults import Event, inject  # noqa: E402
from tsf.methods import build_method, graft, reset_opt, state_distance  # noqa: E402

BB = CFG["backbone"]
Y0_DIR = os.path.join(WORK, "y0_cache_r3")
SCEN = CFG["scenarios"]
TAG = CFG["fault"]["tag"]
METHODS = CFG["methods"]
ADAPTIVE = [m for m in METHODS if m != "Frozen"]
_BB, _EV = {}, None


def cfgs():
    return ["ETTh1", "WeatherClean"] + [f"SynVAR-drift-g{g}" for g in CFG["datasets"]["SynVAR"]["data_seeds"]]


def family(cfg):
    return "SynVAR" if cfg.startswith("SynVAR") else cfg


def backbone(cfg, seed):
    if (cfg, seed) not in _BB:
        m = build_backbone(BB, L, H, stream(cfg).z.shape[1], cfg)
        m.load_state_dict(torch.load(ckpt_path(cfg, BB, seed), map_location="cpu"))
        _BB[(cfg, seed)] = freeze(m)
    return _BB[(cfg, seed)]


def all_origins(ds):
    return list(range(origins(ds, "val")[0], origins(ds, "test")[-1] + 1))


def y0_path(cfg, seed):
    return os.path.join(Y0_DIR, f"{cfg}_{BB}_s{seed}.npy")


def get_y0(cfg, seed, I, O):
    """Frozen-backbone outputs for origins O on input stream I: rows of the cached batch output on the
    clean input stream, recomputed for every origin whose input window differs (causal function of
    rows <= origin, read through the guard by the engine)."""
    st = stream(cfg)
    first = all_origins(cfg)[0]
    Y = np.load(y0_path(cfg, seed), mmap_mode="r")
    out = np.array(Y[O[0] - first:O[-1] - first + 1])
    diff = np.where((I != st.z).any(1))[0]
    if len(diff):
        lo, hi = max(O[0], int(diff.min())), min(O[-1], int(diff.max()) + L - 1)
        if hi >= lo:
            out[lo - O[0]:hi - O[0] + 1] = precompute_y0(backbone(cfg, seed), I, None, list(range(lo, hi + 1)), L, batch=256)
    return out


def events():
    global _EV
    if _EV is None:
        _EV = pd.read_csv(os.path.join(RES_DIR, "events_r3.csv"))
    return _EV


def event_ids(cfg):
    return sorted(events()[events().dataset == cfg].event_id.tolist())


def event(cfg, k):
    r = events()
    r = r[(r.dataset == cfg) & (r.event_id == k)].iloc[0]
    return Event(int(r.event_id), int(r.event_seed), int(r.channel), int(r.start), int(r.duration), int(r.sign),
                 float(r.magnitude), r.operator)


def streams(spec):
    """Online streams of a job: (input, feedback). Faults are injected ONCE on the observed (standardized,
    NaN = missing) stream; the model input is its causal forward fill. z is NOT returned."""
    st = stream(spec["cfg"])
    if spec["scenario"] == "Clean":
        x = st.z
    else:
        x_obs, _ = inject(st.obs, event(spec["cfg"], spec["event"]))
        x = st.to_input(x_obs)
    oi = x if spec["scenario"] in ("Input-only", "Both") else st.z
    of = x if spec["scenario"] in ("Feedback-only", "Both") else st.z
    return oi, of


def score(preds, cfg, O, with_count=False):
    st = stream(cfg)
    return errors(preds, st.z, O, H, valid=st.valid, with_count=with_count)


def tag_of(spec):
    ev = spec["event"] if spec["scenario"] != "Clean" else "NA"
    return f"r3__{spec['cfg']}__{BB}__s{spec['seed']}__{spec['method']}__{spec['scenario']}__{TAG}__e{ev}__{spec['split']}"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def make_method(spec):
    torch.manual_seed(spec["seed"])
    return build_method(spec["method"], backbone(spec["cfg"], spec["seed"]), L, H, stream(spec["cfg"]).z.shape[1],
                        spec["seed"], spec["hp"])


def job(spec):
    torch.set_num_threads(1)
    cfg = spec["cfg"]
    st = stream(cfg)
    O = origins(cfg, spec["split"])
    I, F = streams(spec)
    y0 = get_y0(cfg, spec["seed"], I, O)
    bb = backbone(cfg, spec["seed"])
    h0 = state_hash(bb)
    m = make_method(spec)
    t0 = time.perf_counter()
    r = run_online(m, I, F, O, L, H, y0=y0, fb_valid=st.valid)
    wall = time.perf_counter() - t0
    h1 = state_hash(bb)
    assert h0 == h1, "backbone changed"
    mse, mae, cnt = score(r["preds"], cfg, O, with_count=True)
    fmse, _ = score(y0, cfg, O)
    d = r["preds"] - y0
    dp, p0 = m.param_change()
    w = cnt.astype(np.float64)
    meta = dict(tag=tag_of(spec), cfg=cfg, family=family(cfg), backbone=BB, seed=spec["seed"], method=spec["method"],
                scenario=spec["scenario"], fault=TAG, event=spec["event"] if spec["scenario"] != "Clean" else -1,
                split=spec["split"], hp=json.dumps(spec["hp"]),
                mse=float(np.nansum(mse * w) / w.sum()), mae=float(np.nansum(mae * w) / w.sum()),
                frozen_mse=float(np.nansum(fmse * w) / w.sum()), n_valid_label_elems=int(w.sum()),
                n_trainable=m.n_trainable(), n_feedback=m.n_feedback, n_updates=m.n_updates,
                n_update_calls=m.n_update_calls, n_sup=m.n_sup, update_time_s=m.update_time, wall_s=wall,
                rms_vs_frozen=float(np.sqrt((d ** 2).mean())), param_change_l2=dp, param_init_l2=p0,
                bb_hash_before=h0, bb_hash_after=h1, pred_seq_hash=r["seq_hash"], max_row_read=r["max_row_read"],
                last_origin=O[-1], block_sizes=json.dumps(sorted(set(getattr(m, "block_sizes", [])))))
    if spec["split"] == "val":
        return meta
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, meta["tag"] + ".npz")
    extra = {}
    if (cnt != H).any():
        extra["cnt"] = cnt
    aud = m.audit_arrays()
    np.savez_compressed(path, mse=mse.astype(np.float32), mae=mae.astype(np.float32), origins=np.asarray(O),
                        **{f"audit_{k}": v for k, v in aud.items()}, **extra)
    meta["raw_file"] = os.path.basename(path)
    meta["raw_sha256"] = sha(path)
    return meta


# --------------------------------------------------------------------------------------
def y0cache(gpus):
    import multiprocessing as mp
    os.makedirs(Y0_DIR, exist_ok=True)
    tasks = [(c, s) for c in cfgs() for s in CFG["model_seeds"]]
    ctx = mp.get_context("spawn")
    procs = []
    for i, g in enumerate(gpus):
        p = ctx.Process(target=_y0cache_worker, args=(tasks[i::len(gpus)], g))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        assert p.exitcode == 0


def _y0cache_worker(tasks, gpu):
    torch.set_num_threads(4)
    for cfg, seed in tasks:
        st = stream(cfg)
        Y = precompute_y0(backbone(cfg, seed), st.z, None, all_origins(cfg), L, batch=512, device=f"cuda:{gpu}")   # 512 = Round-02 batch (bit-identical cache)
        np.save(y0_path(cfg, seed), Y)
        print(cfg, seed, Y.shape, flush=True)


# --------------------------------------------------------------------------------------
def _extend(values, best):
    v = sorted(values)
    if best == v[-1]:
        return [best * 3 ** k for k in (1, 2)]
    if best == v[0]:
        return [best / 3 ** k for k in (1, 2)]
    return []


def _pool_run(fn, specs, workers, label):
    import multiprocessing as mp
    t0 = time.time()
    out = []
    with mp.get_context("fork").Pool(workers, maxtasksperchild=50) as pool:
        for i, meta in enumerate(pool.imap_unordered(fn, specs)):
            out.append(meta)
            if i % 50 == 0 or i == len(specs) - 1:
                print(f"  [{label}] {i + 1}/{len(specs)} {time.time() - t0:.0f}s {meta['tag']}", flush=True)
    return out


def _safe(fn, spec):
    try:
        return fn(spec)
    except Exception as ex:  # noqa: BLE001  (reported in the manifest, never dropped)
        import traceback
        return dict(tag=tag_of(dict(spec, split=spec.get("split", "test"))), cfg=spec["cfg"], method=spec["method"],
                    scenario=spec["scenario"], event=spec.get("event"), seed=spec["seed"],
                    error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-1500:])


def safe_job(spec):
    return _safe(job, spec)


def tune(workers, only=None):
    cl = [c for c in cfgs() if only is None or c in only]
    base = dict(seed=0, scenario="Clean", event=-1, split="val")
    specs = []
    for cfg in cl:
        specs.append(dict(base, cfg=cfg, method="Frozen", hp={}))
        for meth in ADAPTIVE:
            g = CFG["hp_grid"][meth]
            if "delta" in g:
                specs += [dict(base, cfg=cfg, method=meth, hp={"lr": lr, "delta": dl}) for lr, dl in itertools.product(g["lr"], g["delta"])]
            else:
                specs += [dict(base, cfg=cfg, method=meth, hp={"lr": lr}) for lr in g["lr"]]
    df = pd.DataFrame(_pool_run(safe_job, specs, workers, "tune"))
    df["stage"] = "grid"
    assert "error" not in df or df["error"].isna().all(), df[df.get("error").notna()]
    ext = []
    for cfg in cl:
        for meth in ADAPTIVE:
            d = df[(df.cfg == cfg) & (df.method == meth)]
            best = json.loads(d.sort_values("mse").iloc[0].hp)
            for lr in _extend(sorted({json.loads(h)["lr"] for h in d.hp}), best["lr"]):
                ext.append(dict(base, cfg=cfg, method=meth, hp=dict(best, lr=lr)))
    if ext:
        e = pd.DataFrame(_pool_run(safe_job, ext, workers, "tune-ext"))
        e["stage"] = "boundary_extension"
        df = pd.concat([df, e], ignore_index=True)
    p = os.path.join(RES_DIR, "hp_selected_r3.json")
    sel = json.load(open(p)) if os.path.exists(p) else {}
    for cfg in cl:
        d = df[df.cfg == cfg]
        sel[cfg] = {"Frozen": {}}
        for meth in ADAPTIVE:
            dm = d[d.method == meth].sort_values("mse")
            sel[cfg][meth] = json.loads(dm.iloc[0].hp)
    out = os.path.join(RES_DIR, "hp_tuning_validation_r3.csv")
    if os.path.exists(out) and only is not None:
        old = pd.read_csv(out)
        df = pd.concat([old[~old.cfg.isin(cl)], df], ignore_index=True)
    df.to_csv(out, index=False)
    with open(p, "w") as f:
        json.dump(sel, f, indent=1)
    print(json.dumps({c: sel[c] for c in cl}, indent=1))


# --------------------------------------------------------------------------------------
def main_specs():
    HP = json.load(open(os.path.join(RES_DIR, "hp_selected_r3.json")))
    specs = []
    for cfg in cfgs():
        for seed, meth in itertools.product(CFG["model_seeds"], METHODS):
            base = dict(cfg=cfg, seed=seed, method=meth, hp=HP[cfg][meth], split="test")
            specs.append(dict(base, scenario="Clean", event=-1))
            for scen, k in itertools.product(SCEN[1:], event_ids(cfg)):
                specs.append(dict(base, scenario=scen, event=k))
    return specs


def _order(s):
    return (s["cfg"] != "WeatherClean", s["method"] != "TAFAS-Full", s["method"] == "Frozen")


def run_main(workers, only=None):
    specs = [s for s in main_specs() if only is None or s["cfg"] in only]
    specs.sort(key=_order)
    print(f"main: {len(specs)} jobs", flush=True)
    df = pd.DataFrame(_pool_run(safe_job, specs, workers, "main")).sort_values("tag")
    p = os.path.join(RES_DIR, "run_manifest_main_r3.csv")
    if os.path.exists(p) and only is not None:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.tag.isin(df.tag)], df]).sort_values("tag")
    df.to_csv(p, index=False)
    if "error" in df:
        print("ERRORS:", int(df.error.notna().sum()))


# --------------------------------------------------------------------------------------
def probe_job(spec):
    """Task D for one (cfg, seed, method, contaminated scenario, event).
    Deterministic replays of the matched Clean run and of the scenario run (asserted equal to the main
    runs) with independent deep-copy snapshots at T in {nominal = e+L+H, actual = audited drain}.
    At each T, on the CLEAN stream (identical input for every state), origins T..T+4H-1:
      state distances (scenario vs Clean) by component;
      prediction-only probes  P_C, P_S, P_S[params<-C], P_S[mem<-C]  (the optimizer cannot act here);
    at T = actual also online continuation on clean streams for 4H:
      K_C, K_S, K_S[params<-C], K_S[opt<-C], K_S[mem<-C], K_S[opt<-reset], K_C[opt<-reset].
    One component is changed at a time on an independent copy; the online runs are never touched."""
    torch.set_num_threads(1)
    cfg = spec["cfg"]
    st = stream(cfg)
    O = origins(cfg, "test")
    last = O[-1]
    ev = event(cfg, spec["event"])
    main_tag = tag_of(dict(spec, split="test"))
    clean_tag = tag_of(dict(spec, split="test", scenario="Clean"))
    R = np.load(os.path.join(RAW_DIR, main_tag + ".npz"))
    Rc = np.load(os.path.join(RAW_DIR, clean_tag + ".npz"))
    aud = {k[6:]: R[k] for k in R.files if k.startswith("audit_")}
    da = drain_audit(aud, ev.start, ev.end, spec["scenario"], L, H, first_origin=O[0], last_origin=last,
                     clean_paas=Rc["audit_paas"])
    times = {"nominal": ev.end + L + H}
    if da["actual_drain"] is not None:
        times["actual"] = da["actual_drain"]
    times = {k: v for k, v in times.items() if v <= last}
    T_stop = max(times.values())
    snaps = {}
    for which, sp in (("C", dict(spec, scenario="Clean", event=-1)), ("S", spec)):
        I, F = streams(sp)
        y0 = get_y0(cfg, spec["seed"], I, O)
        m = make_method(sp)
        r = run_online(m, I, F, O, L, H, y0=y0, fb_valid=st.valid, snapshot_times=list(times.values()), stop_at=T_stop)
        mse, _ = score(r["preds"], cfg, O)
        ref = (Rc if which == "C" else R)["mse"][:len(mse)]
        assert np.array_equal(mse, ref, equal_nan=True), f"replay differs from the main run ({which})"
        snaps[which] = r["snapshots"]
    y0z = get_y0(cfg, spec["seed"], st.z, O)
    out, rows = {}, {}
    for name, T in times.items():
        Op = list(range(T, min(T + 4 * H - 1, last) + 1))
        sc, sx = snaps["C"][T], snaps["S"][T]
        for k, v in state_distance(sx, sc).items():
            rows[f"{name}__{k}"] = v
        variants = {"P_C": sc, "P_S": sx, "P_S_params<-C": graft(sx, sc, {"params"}), "P_S_mem<-C": graft(sx, sc, {"mem"})}
        for vn, mm in variants.items():
            p = probe_predict(mm, st.z, None, Op, L, y0=y0z, y0_first=O[0], fb_valid=st.valid)
            e, _ = score(p, cfg, Op)
            out[f"{name}__{vn}"] = e.astype(np.float32)
        if name == "actual":
            conts = {"K_C": sc, "K_S": sx, "K_S_params<-C": graft(sx, sc, {"params"}), "K_S_opt<-C": graft(sx, sc, {"opt"}),
                     "K_S_mem<-C": graft(sx, sc, {"mem"}), "K_S_opt<-reset": reset_opt(sx), "K_C_opt<-reset": reset_opt(sc)}
            for vn, mm in conts.items():
                mc = copy.deepcopy(mm)
                mc.audit_enabled = False
                r = run_online(mc, st.z, st.z, Op, L, H, y0=y0z, y0_first=O[0], resume=True, fb_valid=st.valid)
                e, _ = score(r["preds"], cfg, Op)
                out[f"{name}__{vn}"] = e.astype(np.float32)
            sl = slice(Op[0] - O[0], Op[-1] - O[0] + 1)
            rows["K_S_equals_main_run"] = bool(np.allclose(out["actual__K_S"], R["mse"][sl], rtol=0, atol=1e-6, equal_nan=True))
            rows["K_C_equals_clean_run"] = bool(np.allclose(out["actual__K_C"], Rc["mse"][sl], rtol=0, atol=1e-6, equal_nan=True))
        out[f"{name}__origins"] = np.asarray(Op)
        out[f"{name}__frozen"] = score(y0z[Op[0] - O[0]:Op[-1] - O[0] + 1], cfg, Op)[0].astype(np.float32)
    path = os.path.join(RAW_DIR, main_tag + "__probe.npz")
    np.savez_compressed(path, **out)
    meta = dict(tag=main_tag + "__probe", cfg=cfg, family=family(cfg), seed=spec["seed"], method=spec["method"],
                scenario=spec["scenario"], event=spec["event"], channel=ev.channel, probe_times=json.dumps(times),
                raw_file=os.path.basename(path), raw_sha256=sha(path))
    meta.update({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in da.items()})
    meta.update(rows)
    return meta


def safe_probe(spec):
    return _safe(probe_job, spec)


def probe_specs():
    HP = json.load(open(os.path.join(RES_DIR, "hp_selected_r3.json")))
    return [dict(cfg=cfg, seed=seed, method=meth, hp=HP[cfg][meth], scenario=scen, event=k, split="test")
            for cfg in cfgs() for seed, meth, scen, k in itertools.product(CFG["model_seeds"], ADAPTIVE, SCEN[1:], event_ids(cfg))]


def run_probe(workers, only=None):
    specs = [s for s in probe_specs() if only is None or s["cfg"] in only]
    specs.sort(key=_order)
    print(f"probe: {len(specs)} jobs", flush=True)
    df = pd.DataFrame(_pool_run(safe_probe, specs, workers, "probe")).sort_values("tag")
    p = os.path.join(RES_DIR, "run_manifest_probe_r3.csv")
    if os.path.exists(p) and only is not None:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.tag.isin(df.tag)], df]).sort_values("tag")
    df.to_csv(p, index=False)
    if "error" in df:
        print("ERRORS:", int(df.error.notna().sum()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    only = os.environ.get("ONLY_CFG")
    only = only.split(",") if only else None
    w = int(sys.argv[2]) if len(sys.argv) > 2 and cmd != "y0cache" else 24
    if cmd == "y0cache":
        y0cache([int(g) for g in sys.argv[2:]] or [0])
    elif cmd == "tune":
        tune(w, only)
    elif cmd == "main":
        run_main(w, only)
    elif cmd == "probe":
        run_probe(w, only)
