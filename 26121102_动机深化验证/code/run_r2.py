"""Round-02 experiments.

  python run_r2.py y0cache GPU...       # frozen-backbone outputs on z and median3(z), val+test origins (GPU)
  python run_r2.py tune  [workers]      # validation-only selection -> results/hp_selected.json (locked)
  python run_r2.py main  [workers]      # Task B/C test grid -> results/run_manifest_main.csv
  python run_r2.py probe [workers]      # state probes (replays) -> results/run_manifest_probe.csv

Every job runs one method on one (config, seed, scenario, event) from the same initial state.
The reference z only enters AFTER the online run, in `score` (Task A2 reference replacement).
Per-origin per-channel errors, the use-logs (audit) and selected raw predictions go to
$TSF_WORK/raw_runs_r2 (not uploaded); the manifest (with sha256) goes to results/.
"""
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
from tsf.filters import median3  # noqa: E402
from tsf.methods import build_method, graft  # noqa: E402

Y0_DIR = os.path.join(WORK, "y0_cache_r2")
SCEN = ["Clean", "Input-only", "Feedback-only", "Both"]
ADAPTIVE = {"Naive", "Huber-sameLR", "Huber-indepLR", "Naive-indep", "TAFAS-Full", "TAFAS-Partial",
            "TAFAS-Full2x", "COSA-Full", "COSA-Partial", "COSA-Full2x", "Naive-filter"}
_BB, _EV = {}, None


def conf(name):
    c = CFG["configs"][name]
    return c["dataset"], c["backbone"]


def backbone(cfg, seed):
    if (cfg, seed) not in _BB:
        ds, bk = conf(cfg)
        m = build_backbone(bk, L, H, stream(ds).z.shape[1], ds)
        m.load_state_dict(torch.load(ckpt_path(ds, bk, seed), map_location="cpu"))
        _BB[(cfg, seed)] = freeze(m)
    return _BB[(cfg, seed)]


def all_origins(ds):
    return list(range(origins(ds, "val")[0], origins(ds, "test")[-1] + 1))


def y0_path(cfg, seed, filt):
    return os.path.join(Y0_DIR, f"{cfg}_s{seed}_{'median3' if filt else 'z'}.npy")


def get_y0(cfg, seed, I, base, filt, O):
    """Frozen-backbone outputs for origins O on input stream I: rows of the cached batch output
    on `base` (z or median3 z), recomputed for every origin whose input window differs."""
    ds, bk = conf(cfg)
    first = all_origins(ds)[0]
    Y = np.load(y0_path(cfg, seed, filt), mmap_mode="r")
    out = np.array(Y[O[0] - first:O[-1] - first + 1])
    diff = np.where((I != base).any(1))[0]
    if len(diff):
        lo, hi = max(O[0], int(diff.min())), min(O[-1], int(diff.max()) + L - 1)
        if hi >= lo:
            st = stream(ds)
            out[lo - O[0]:hi - O[0] + 1] = precompute_y0(backbone(cfg, seed), I, st.marks if bk == "iTransformer" else None,
                                                         list(range(lo, hi + 1)), L, batch=256)
    return out


def events():
    global _EV
    if _EV is None:
        _EV = pd.read_csv(os.path.join(RES_DIR, "events.csv"))
    return _EV


def event(ds, tag, k):
    r = events()
    r = r[(r.dataset == ds) & (r.fault_tag == tag) & (r.event_id == k)].iloc[0]
    return Event(int(r.event_id), int(r.event_seed), int(r.channel), int(r.start), int(r.duration), int(r.sign),
                 float(r.magnitude), r.operator)


def streams(spec):
    """Online streams for a job: (input, feedback, y0-base, filtered?). z is NOT returned."""
    ds, _ = conf(spec["cfg"])
    z = stream(ds).z
    if spec["scenario"] == "Clean":
        x = z
    else:
        x, _ = inject(z, event(ds, spec["fault"], spec["event"]))
    oi = x if spec["scenario"] in ("Input-only", "Both") else z
    of = x if spec["scenario"] in ("Feedback-only", "Both") else z
    filt = spec["method"].endswith("-filter")
    if filt:
        return median3(oi), median3(of), median3(z), True
    return oi, of, z, False


def score(preds, ref, O):
    """Offline evaluation against the reference (never passed to the online run)."""
    return errors(preds, ref, O, H)


def tag_of(spec):
    ev = spec["event"] if spec["scenario"] != "Clean" else "NA"
    return f"{spec['cfg']}__s{spec['seed']}__{spec['method']}__{spec['scenario']}__{spec['fault']}__e{ev}__{spec['split']}{spec.get('suffix', '')}"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def make_method(spec):
    ds, _ = conf(spec["cfg"])
    torch.manual_seed(spec["seed"])
    return build_method(spec["method"], backbone(spec["cfg"], spec["seed"]), L, H, stream(ds).z.shape[1],
                        spec["seed"], spec["hp"])


def job(spec):
    torch.set_num_threads(1)
    ds, bk = conf(spec["cfg"])
    st = stream(ds)
    O = origins(ds, spec["split"])
    I, F, base, filt = streams(spec)
    y0 = get_y0(spec["cfg"], spec["seed"], I, base, filt, O)
    bb = backbone(spec["cfg"], spec["seed"])
    h0 = state_hash(bb)
    m = make_method(spec)
    t0 = time.perf_counter()
    r = run_online(m, I, F, O, L, H, marks=st.marks if bk == "iTransformer" else None, y0=y0)
    wall = time.perf_counter() - t0
    h1 = state_hash(bb)
    assert h0 == h1, "backbone changed"
    mse, mae = score(r["preds"], st.z, O)
    fmse, _ = score(y0, st.z, O)
    d = r["preds"] - y0
    dp, p0 = m.param_change()
    meta = dict(tag=tag_of(spec), cfg=spec["cfg"], dataset=ds, backbone=bk, seed=spec["seed"], method=spec["method"],
                scenario=spec["scenario"], fault=spec["fault"], event=spec["event"] if spec["scenario"] != "Clean" else -1,
                split=spec["split"], hp=json.dumps(spec["hp"]), mse=float(mse.mean()), mae=float(mae.mean()),
                n_trainable=m.n_trainable(), n_feedback=m.n_feedback, n_updates=m.n_updates,
                n_update_calls=m.n_update_calls, n_sup=m.n_sup, update_time_s=m.update_time, wall_s=wall,
                update_ms_per_origin=1000 * m.update_time / len(O),
                rms_vs_frozen=float(np.sqrt((d ** 2).mean())), frozen_rmse=float(np.sqrt(fmse.mean())),
                param_change_l2=dp, param_init_l2=p0, bb_hash_before=h0, bb_hash_after=h1, pred_seq_hash=r["seq_hash"],
                max_row_read=r["max_row_read"], last_origin=O[-1],
                block_sizes=json.dumps(sorted(set(getattr(m, "block_sizes", [])))))
    if spec["split"] == "val":
        return meta
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, meta["tag"] + ".npz")
    extra = {}
    if spec.get("save_preds"):
        a, b = spec["save_preds"]
        extra = dict(preds=r["preds"][a - O[0]:b - O[0] + 1], preds_frozen=y0[a - O[0]:b - O[0] + 1],
                     preds_first_origin=np.array(a))
    aud = m.audit_arrays()
    np.savez_compressed(path, mse=mse.astype(np.float32), mae=mae.astype(np.float32), origins=np.asarray(O),
                        **{f"audit_{k}": v for k, v in aud.items()}, **extra)
    meta["raw_file"] = os.path.basename(path)
    meta["raw_sha256"] = sha(path)
    return meta


# --------------------------------------------------------------------------------------
def y0cache(gpus):
    """GPU batch outputs of every frozen backbone on z and median3(z) (val+test origins)."""
    import multiprocessing as mp
    os.makedirs(Y0_DIR, exist_ok=True)
    tasks = [(c, s) for c in CFG["configs"] for s in CFG["model_seeds"]]
    ctx = mp.get_context("spawn")
    procs = []
    for i, g in enumerate(gpus):
        p = ctx.Process(target=_y0cache_worker, args=(tasks[i::len(gpus)], g))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()


def _y0cache_worker(tasks, gpu):
    torch.set_num_threads(4)
    for cfg, seed in tasks:
        ds, bk = conf(cfg)
        st = stream(ds)
        for filt in (False, True):
            inp = median3(st.z) if filt else st.z
            Y = precompute_y0(backbone(cfg, seed), inp, st.marks if bk == "iTransformer" else None, all_origins(ds), L,
                              batch=512, device=f"cuda:{gpu}")
            np.save(y0_path(cfg, seed, filt), Y)
            print(cfg, seed, filt, Y.shape, flush=True)


# --------------------------------------------------------------------------------------
def methods_for(cfg):
    c = CFG["configs"][cfg]
    ms = list(CFG["methods_clean"])
    if c["priority"] == "P0":
        ms += CFG["methods_partial_P0"]
    return ms


def lr_grid(meth):
    g = CFG["hp_grid"][meth]
    return g["lr"] if isinstance(g.get("lr"), list) else None


def _extend(values, best):
    v = sorted(values)
    if best == v[-1]:
        return [best * 3 ** k for k in (1, 2)]
    if best == v[0]:
        return [best / 3 ** k for k in (1, 2)]
    return []


def _pool_run(specs, workers, label):
    import multiprocessing as mp
    t0 = time.time()
    out = []
    with mp.get_context("fork").Pool(workers) as pool:
        for i, meta in enumerate(pool.imap_unordered(job, specs)):
            out.append(meta)
            if i % 25 == 0 or i == len(specs) - 1:
                print(f"  [{label}] {i + 1}/{len(specs)} {time.time() - t0:.0f}s {meta['tag']}", flush=True)
    return out


def tune(workers, only=None):
    cfgs = [c for c in CFG["configs"] if only is None or c in only]
    base = dict(seed=0, scenario="Clean", fault="none", event=-1, split="val")
    specs = []
    for cfg in cfgs:
        specs.append(dict(base, cfg=cfg, method="Frozen", hp={}))
        for meth in methods_for(cfg):
            if meth in ("Frozen", "Huber-sameLR"):
                continue
            if meth == "Huber-indepLR":
                for lr, dl in itertools.product(CFG["hp_grid"][meth]["lr"], CFG["hp_grid"][meth]["delta"]):
                    specs.append(dict(base, cfg=cfg, method=meth, hp={"lr": lr, "delta": dl}))
            else:
                specs += [dict(base, cfg=cfg, method=meth, hp={"lr": lr}) for lr in lr_grid(meth)]
    rows = _pool_run(specs, workers, "tune")
    df = pd.DataFrame(rows)
    df["stage"] = "grid"
    # one pre-declared boundary extension (lr only), validation split only
    ext = []
    for cfg in cfgs:
        for meth in df[df.cfg == cfg].method.unique():
            if meth == "Frozen":
                continue
            d = df[(df.cfg == cfg) & (df.method == meth)]
            best = json.loads(d.sort_values("mse").iloc[0].hp)
            grid_lr = sorted({json.loads(h)["lr"] for h in d.hp})
            for lr in _extend(grid_lr, best["lr"]):
                hp = dict(best, lr=lr)
                ext.append(dict(base, cfg=cfg, method=meth, hp=hp))
    if ext:
        e = pd.DataFrame(_pool_run(ext, workers, "tune-ext"))
        e["stage"] = "boundary_extension"
        df = pd.concat([df, e], ignore_index=True)
    sel = {}
    old = {}
    p = os.path.join(RES_DIR, "hp_selected.json")
    if os.path.exists(p):
        old = json.load(open(p))
    for cfg in cfgs:
        d = df[df.cfg == cfg]
        res = {"Frozen": {}, "Frozen-filter": {}}
        for meth in d.method.unique():
            if meth == "Frozen":
                continue
            res[meth] = json.loads(d[d.method == meth].sort_values("mse").iloc[0].hp)
        hub = d[d.method == "Huber-indepLR"].copy()
        hub["lr"] = [json.loads(h)["lr"] for h in hub.hp]
        same = hub[np.isclose(hub.lr, res["Naive"]["lr"])]
        if len(same) == 0:   # Naive's lr only exists after an extension: run the delta grid there
            same = pd.DataFrame(_pool_run([dict(base, cfg=cfg, method="Huber-indepLR", hp={"lr": res["Naive"]["lr"], "delta": dl})
                                           for dl in CFG["hp_grid"]["Huber-indepLR"]["delta"]], workers, "tune-huber-same"))
            same["stage"] = "huber_sameLR_at_extended_naive_lr"
            df = pd.concat([df, same], ignore_index=True)
        res["Huber-sameLR"] = json.loads(same.sort_values("mse").iloc[0].hp)
        res["Naive-filter"] = {"lr": res["Naive"]["lr"]}
        old[cfg] = res
    df.to_csv(os.path.join(RES_DIR, f"hp_tuning_validation{'_' + '_'.join(only) if only else ''}.csv"), index=False)
    with open(p, "w") as f:
        json.dump(old, f, indent=1)
    print(json.dumps(old, indent=1))


# --------------------------------------------------------------------------------------
MAIN_TAG = "main_bias0.5_D4H"


def main_specs():
    HP = json.load(open(os.path.join(RES_DIR, "hp_selected.json")))
    specs = []
    for cfg, c in CFG["configs"].items():
        ds = c["dataset"]
        for seed in CFG["model_seeds"]:
            ev0 = event(ds, MAIN_TAG, 0)
            win = (ev0.start - 2 * H, min(origins(ds, "test")[-1], ev0.end + L + H + CFG["main_fault"]["drain_margin_mult_H"][ds] * H + 4 * H))
            base = dict(cfg=cfg, seed=seed, fault=MAIN_TAG, split="test")
            for meth in methods_for(cfg) + CFG["filter_control"]:
                hp = HP[cfg][meth]
                sv = win if seed == 0 else None
                specs.append(dict(base, method=meth, hp=hp, scenario="Clean", event=-1, save_preds=sv))
                if not c["task_C"]:
                    continue
                scs = ["Both"] if meth.endswith("-filter") else SCEN[1:]
                for scen, k in itertools.product(scs, range(CFG["main_fault"]["n_events"])):
                    specs.append(dict(base, method=meth, hp=hp, scenario=scen, event=k,
                                      save_preds=sv if (k == 0 and scen == "Both") else None))
            if ds == CFG["sensitivity_fault"]["dataset"] and c["priority"] == "P0":
                for meth in CFG["methods_clean"]:
                    for scen, k in itertools.product(["Input-only", "Both"], range(CFG["main_fault"]["n_events"])):
                        specs.append(dict(base, fault=CFG["sensitivity_fault"]["tag"], method=meth, hp=HP[cfg][meth],
                                          scenario=scen, event=k))
    return specs


def run_main(workers, only=None):
    specs = [s for s in main_specs() if only is None or s["cfg"] in only]
    # long jobs first (Weather, TAFAS / COSA, iTransformer) for better packing
    specs.sort(key=lambda s: (conf(s["cfg"])[0] != "Weather", conf(s["cfg"])[1] != "iTransformer",
                              not s["method"].startswith(("TAFAS", "COSA"))))
    print(f"main: {len(specs)} jobs", flush=True)
    rows = _pool_run(specs, workers, "main")
    df = pd.DataFrame(rows).sort_values("tag")
    p = os.path.join(RES_DIR, "run_manifest_main.csv")
    if os.path.exists(p) and only is not None:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.tag.isin(df.tag)], df]).sort_values("tag")
    df.to_csv(p, index=False)


# --------------------------------------------------------------------------------------
def probe_job(spec):
    """State probes for one (cfg, seed, method, scenario, event): deterministic replays of the
    Clean run and of the scenario run, snapshots (independent deep copies) at
      fault_end = e+1, nominal = e+L+H, actual = audited actual drain of the scenario run;
    then on the clean stream z (same input for every state):
      P_clean / P_scen               : prediction-only from each state, origins T..T+4H-1
      P_scenParams_cleanMem          : scenario parameters + Clean memory/context (COSA)
      P_cleanParams_scenMem          : Clean parameters + scenario memory/context (COSA)
      K_clean / K_scen / K_scenParams: at `actual`, online continuation on (z, z) for 4H origins
                                       from Clean state, scenario state, and scenario params with
                                       Clean optimizer state + memory."""
    torch.set_num_threads(1)
    ds, bk = conf(spec["cfg"])
    st = stream(ds)
    z = st.z
    marks = st.marks if bk == "iTransformer" else None
    O = origins(ds, "test")
    last = O[-1]
    ev = event(ds, spec["fault"], spec["event"])
    main_tag = tag_of(dict(spec, split="test"))
    clean_tag = tag_of(dict(spec, split="test", scenario="Clean"))
    R = np.load(os.path.join(RAW_DIR, main_tag + ".npz"))
    Rc = np.load(os.path.join(RAW_DIR, clean_tag + ".npz"))
    aud = {k[6:]: R[k] for k in R.files if k.startswith("audit_")}
    e_eff = ev.end + (2 if spec["method"].endswith("-filter") else 0)   # median3 spreads contamination to e+2
    da = drain_audit(aud, ev.start, e_eff, spec["scenario"], L, H, first_origin=O[0], last_origin=last,
                     clean_paas=Rc["audit_paas"])
    times = {"fault_end": ev.end + 1, "nominal": ev.end + L + H}
    if da["actual_drain"] is not None and da["actual_drain"] <= last:
        times["actual"] = da["actual_drain"]
    times = {k: v for k, v in times.items() if v <= last}
    T_stop = max(times.values())
    tag = main_tag + "__probe"
    path = os.path.join(RAW_DIR, tag + ".npz")
    if os.path.exists(path) and not os.environ.get("PROBE_FORCE"):
        # finished in an earlier (interrupted) pass: rebuild the metadata and the consistency check from the file
        out = np.load(path)
        rows = []
        if "actual__K_scen" in out.files:
            Op = out["actual__origins"]
            rows.append(("K_scen_equals_main_run", bool(np.allclose(out["actual__K_scen"], R["mse"][Op[0] - O[0]:Op[-1] - O[0] + 1],
                                                                   rtol=0, atol=1e-6))))
        return _probe_meta(spec, ds, bk, ev, times, path, da, rows)
    snaps = {}
    for which, sp in (("clean", dict(spec, scenario="Clean", event=-1)), ("scen", spec)):
        I, F, base, filt = streams(sp)
        y0 = get_y0(spec["cfg"], spec["seed"], I, base, filt, O)
        m = make_method(sp)
        r = run_online(m, I, F, O, L, H, marks=marks, y0=y0, snapshot_times=list(times.values()), stop_at=T_stop)
        mse, _ = score(r["preds"], z, O)
        ref = (Rc if which == "clean" else R)["mse"][:len(mse)]
        assert np.array_equal(mse, ref), f"replay differs from the main run ({which})"
        snaps[which] = r["snapshots"]
    filt = spec["method"].endswith("-filter")
    zin = median3(z) if filt else z                    # common clean input of every probed state
    y0z = get_y0(spec["cfg"], spec["seed"], zin, zin, filt, O)
    out, rows = {}, []
    is_cosa = spec["method"].startswith("COSA")
    for name, T in times.items():
        Op = list(range(T, min(T + 4 * H - 1, last) + 1))
        sc, sx = snaps["clean"][T], snaps["scen"][T]
        variants = {"P_clean": sc, "P_scen": sx}
        if is_cosa:
            variants["P_scenParams_cleanMem"] = graft(sc, sx, {"params"})
            variants["P_cleanParams_scenMem"] = graft(sc, sx, {"mem"})
        for vn, mm in variants.items():
            p = probe_predict(mm, zin, marks, Op, L, y0=y0z, y0_first=O[0])
            e, _ = score(p, z, Op)
            out[f"{name}__{vn}"] = e.astype(np.float32)
        if name == "actual":
            for vn, mm in (("K_clean", sc), ("K_scen", sx), ("K_scenParams", graft(sc, sx, {"params"}))):
                import copy
                mc = copy.deepcopy(mm)
                mc.audit_enabled = False
                r = run_online(mc, zin, zin, Op, L, H, marks=marks, y0=y0z, y0_first=O[0], resume=True)
                e, _ = score(r["preds"], z, Op)
                out[f"{name}__{vn}"] = e.astype(np.float32)
            # consistency: the scenario state continued on clean streams == the main scenario run
            ok = np.allclose(out["actual__K_scen"], R["mse"][Op[0] - O[0]:Op[-1] - O[0] + 1], rtol=0, atol=1e-6)
            rows.append(("K_scen_equals_main_run", bool(ok)))
        out[f"{name}__origins"] = np.asarray(Op)
    np.savez_compressed(path, **out)
    return _probe_meta(spec, ds, bk, ev, times, path, da, rows)


def _probe_meta(spec, ds, bk, ev, times, path, da, rows):
    tag = os.path.basename(path)[:-4]
    meta = dict(tag=tag, cfg=spec["cfg"], dataset=ds, backbone=bk, seed=spec["seed"], method=spec["method"],
                scenario=spec["scenario"], fault=spec["fault"], event=spec["event"], channel=ev.channel,
                probe_times=json.dumps(times), raw_file=os.path.basename(path), raw_sha256=sha(path))
    meta.update({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in da.items()})
    meta.update(dict(rows))
    return meta


def probe_specs():
    HP = json.load(open(os.path.join(RES_DIR, "hp_selected.json")))
    specs = []
    for cfg, c in CFG["configs"].items():
        if not c["task_C"]:
            continue
        for seed, meth in itertools.product(CFG["model_seeds"], methods_for(cfg) + ["Naive-filter"]):
            if meth not in ADAPTIVE:
                continue
            scs = ["Both", "Input-only"] if (c["backbone"] == "iTransformer" and not meth.endswith("-filter")) else ["Both"]
            for scen, k in itertools.product(scs, range(CFG["main_fault"]["n_events"])):
                specs.append(dict(cfg=cfg, seed=seed, method=meth, hp=HP[cfg][meth], scenario=scen, event=k,
                                  fault=MAIN_TAG, split="test"))
    return specs


def _safe_probe(spec):
    try:
        return probe_job(spec)
    except Exception as ex:  # noqa: BLE001  (reported in the manifest, never silently dropped)
        import traceback
        return dict(tag=tag_of(dict(spec, split="test")) + "__probe", cfg=spec["cfg"], method=spec["method"],
                    scenario=spec["scenario"], event=spec["event"], seed=spec["seed"],
                    error=f"{type(ex).__name__}: {ex}", traceback=traceback.format_exc()[-800:])


def run_probe(workers, only=None):
    import multiprocessing as mp
    specs = [s for s in probe_specs() if only is None or s["cfg"] in only]
    specs.sort(key=lambda s: (conf(s["cfg"])[0] != "Weather", not s["method"].startswith(("TAFAS", "COSA"))))
    print(f"probe: {len(specs)} jobs", flush=True)
    t0, rows = time.time(), []
    with mp.get_context("fork").Pool(workers) as pool:
        for i, meta in enumerate(pool.imap_unordered(_safe_probe, specs)):
            rows.append(meta)
            if i % 25 == 0 or i == len(specs) - 1:
                print(f"  [probe] {i + 1}/{len(specs)} {time.time() - t0:.0f}s {meta['tag']}", flush=True)
    df = pd.DataFrame(rows).sort_values("tag")
    p = os.path.join(RES_DIR, "run_manifest_probe.csv")
    if os.path.exists(p) and only is not None:
        old = pd.read_csv(p)
        df = pd.concat([old[~old.tag.isin(df.tag)], df]).sort_values("tag")
    df.to_csv(p, index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    only = os.environ.get("ONLY_CFG")
    only = only.split(",") if only else None
    if cmd == "y0cache":
        y0cache([int(g) for g in sys.argv[2:]] or [0])
    elif cmd == "tune":
        tune(int(sys.argv[2]) if len(sys.argv) > 2 else 24, only)
    elif cmd == "main":
        run_main(int(sys.argv[2]) if len(sys.argv) > 2 else 24, only)
    elif cmd == "probe":
        run_probe(int(sys.argv[2]) if len(sys.argv) > 2 else 24, only)
