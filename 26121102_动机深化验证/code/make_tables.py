"""results/tables_r2.md from the result CSVs (no new computation besides aggregation)."""
import json
import os

import numpy as np
import pandas as pd

from common import RES_DIR

MAIN, SENS = "main_bias0.5_D4H", "bias0.75"
ORDER = ["Frozen", "Naive", "Huber-sameLR", "Huber-indepLR", "Naive-indep", "TAFAS-Full", "TAFAS-Partial",
         "TAFAS-Full2x", "COSA-Full", "COSA-Partial", "COSA-Full2x", "Frozen-filter", "Naive-filter"]
CFGS = ["P0-ETTh1-DLinear", "P0-Weather-DLinear", "P1-ETTh1-iTransformer", "P2-Weather-iTransformer"]
out = []


def hpfmt(h):
    d = json.loads(h) if isinstance(h, str) else h
    return ", ".join(f"{k}={float(f'{v:.3g}'):g}" for k, v in d.items()) or "—"


def md(df):
    cols = list(df.columns)
    s = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        s.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |")
    return "\n".join(s)


def H(t, note=None):
    out.append(f"\n## {t}\n")
    if note:
        out.append(note + "\n")


def cell(m, sd=None, npos=None, n=None, d=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "—"
    s = f"{m:+.{d}f}"
    if sd is not None and not np.isnan(sd):
        s += f" ±{sd:.{d}f}"
    if npos is not None and not np.isnan(npos):
        s += f" ({int(npos)}/{int(n)})"
    return s


def order(df, col="method"):
    df = df.copy()
    df["_o"] = df[col].map({m: i for i, m in enumerate(ORDER)})
    return df.sort_values(["_o"]).drop(columns="_o")


# T0
T0 = pd.read_csv(os.path.join(RES_DIR, "T0_cosa_official_acceptance.csv"))
H("T0 COSA 官方代码验收（DLinear/ETTh1，论文 Table 2）",
  "官方代码 @527c0fe + TAFAS 训练的 DLinear checkpoint（Frozen 与论文 Baseline 完全一致）。COSA-F=固定批 48，COSA-P=PAAS。"
  "第一轮原版命令 PAAS=True，即 COSA-P。与本项目严格因果改编分开报告。")
out.append(md(T0[["horizon", "variant", "base_lr", "frozen_mse", "official_mse", "paper_mse", "rel_gain_pct",
                  "paper_rel_gain_pct", "abs_gap_to_paper"]]))

# T1
CT = pd.read_csv(os.path.join(RES_DIR, "T1_clean_test_and_val.csv"))
H("T1 正常流（Clean）：验证/测试 MSE、相对 Frozen 收益、更新预算与适配幅度",
  "val = 验证集、模型种子 0、锁定超参；test = 测试集 3 个种子均值 ± 标准差（收益为逐种子相对 Frozen 的 %）。"
  "rel_rms = 适配输出与 Frozen 输出差的 RMS ÷ Frozen 预测误差 RMS；Δθ = 终止参数与初始参数差的 L2。"
  "filter 行的 test 收益相对原始 Frozen（即含过滤本身的正常流损失）。")
for cfg in CFGS:
    d = order(CT[CT.cfg == cfg])
    if not len(d):
        continue
    t = pd.DataFrame(dict(method=d.method, hp=d.hp.map(hpfmt), val_mse=d.val_mse_s0.round(4), val_gain_pct=d.val_gain_pct_s0.round(2),
                          test_mse=d.test_mse.round(4), test_mae=d.test_mae.round(4),
                          test_gain_pct=[cell(a, b, d=2) for a, b in zip(d.test_gain_pct, d.test_gain_pct_sd)],
                          seeds_gain=d.gain_pos_seeds.astype(int).astype(str) + "/3", updates=d.n_updates.round(0).astype(int),
                          calls=d.n_update_calls.round(0).astype(int), sup_elems=d.n_sup.round(0).astype(int),
                          rel_rms=d.rel_rms_vs_frozen_err.round(3), dtheta=d.param_change_l2.round(3),
                          ms_per_origin=d.update_ms_per_origin.round(2)))
    out.append(f"\n**{cfg}**\n")
    out.append(md(t))

# T2 contamination
S = pd.read_csv(os.path.join(RES_DIR, "T2_event_level_summary.csv"))


def sblock(fault, window, group, value, cfg):
    d = S[(S.fault == fault) & (S.window == window) & (S.group == group) & (S.value == value) & (S.cfg == cfg)]
    return {r.method: cell(r.mean, r.sd, r.n_pos, r.n, d=3 if value.endswith("pct") else 5) for r in d.itertuples()}


H("T2 配对污染（主设置 Bias ±0.5σ、D=4H，6 个事件×3 种子）",
  "单位：每个事件先对 3 个种子取均值，再报告 6 个事件的均值 ±标准差（正值事件数/6）。% 列为相对同窗口同通道组 Frozen Clean MSE 的百分比；"
  "abs 列为 MSE 绝对差。窗口 event=[s−H, e+L+H+4H−1]。DiD=(m_Both−m_Clean)−(F_Both−F_Clean)；Both−Input=监督污染效应；"
  "inter=四因子交互项；clean_risk<0 表示正常流收益。")
for cfg in CFGS[:3]:
    rows = []
    blocks = [("clean_risk_pct", "all"), ("DiD_pct", "all"), ("DiD", "all"), ("DiD", "fault_ch"), ("DiD", "healthy"),
              ("both_m_input_pct", "all"), ("both_m_input", "fault_ch"), ("inter", "all")]
    cols = {f"{v}|{g}": sblock(MAIN, "event", g, v, cfg) for v, g in blocks}
    ms = [m for m in ORDER if m in cols["DiD|all"]]
    for m in ms:
        rows.append(dict(method=m, **{k: cols[k].get(m, "—") for k in cols}))
    if rows:
        out.append(f"\n**{cfg}**（event 窗口）\n")
        out.append(md(pd.DataFrame(rows)))
# T2b per window, key methods
H("T2b 分阶段 Both−Clean 与 DiD（全部通道，% of Frozen Clean）",
  "fault=[s−H,e]；drain_nom=[e+1,e+L+H−1]；post_nom=名义排空后 4H；post_act=审计实际排空后 4H（所有方法 18/18 单元完整，无删失）。")
for cfg in CFGS[:3]:
    rows = []
    for m in ORDER:
        r = dict(method=m)
        ok = False
        for w in ["fault", "drain_nom", "post_nom", "post_act"]:
            for v in ["both_m_clean_pct", "DiD_pct"]:
                x = sblock(MAIN, w, "all", v, cfg).get(m)
                r[f"{w}|{v.replace('_pct', '')}"] = x or "—"
                ok = ok or x is not None
        if ok and m not in ("Frozen", "Frozen-filter"):
            rows.append(r)
    out.append(f"\n**{cfg}**\n")
    out.append(md(pd.DataFrame(rows)))

# T3 Full/Partial
H("T3 Full / Partial / Full2x（同 H=96、同切分、同 checkpoint、同原点，两个 P0）",
  "Partial = 严格因果部分反馈（块末 t_b 对已到达前缀更新一次，完整反馈到期后仍按 Full 再更新，重复监督权重 1）；"
  "Full2x = 每块完整更新执行两次（更新步数与 Partial 相同的预算对照）。各自在验证集独立选 lr。")
for cfg in CFGS[:2]:
    rows = []
    for m in ["TAFAS-Full", "TAFAS-Partial", "TAFAS-Full2x", "COSA-Full", "COSA-Partial", "COSA-Full2x"]:
        c = CT[(CT.cfg == cfg) & (CT.method == m)].iloc[0]
        rows.append(dict(method=m, lr=f'{json.loads(c.hp)["lr"]:.3g}', test_gain_pct=cell(c.test_gain_pct, c.test_gain_pct_sd, d=2),
                         updates=int(round(c.n_updates)), sup_elems=int(round(c.n_sup)), rel_rms=round(c.rel_rms_vs_frozen_err, 3),
                         DiD_pct_all=sblock(MAIN, "event", "all", "DiD_pct", cfg).get(m),
                         DiD_fault_ch=sblock(MAIN, "event", "fault_ch", "DiD", cfg).get(m),
                         Both_m_Input_pct=sblock(MAIN, "event", "all", "both_m_input_pct", cfg).get(m),
                         post_act_Both_m_Clean_pct=sblock(MAIN, "post_act", "all", "both_m_clean_pct", cfg).get(m)))
    out.append(f"\n**{cfg}**\n")
    out.append(md(pd.DataFrame(rows)))

# T4 drain
D = pd.read_csv(os.path.join(RES_DIR, "T4_drain_nominal_vs_actual.csv"))
H("T4 名义排空 e+L+H 与审计实际排空", "delay = 实际排空 − 名义排空（步），18 个（种子×事件）单元的均值 [最小, 最大]；binding = 决定最后一次污染使用的来源"
  "（train_input/train_target=缓冲窗口参与训练，ctx_train=COSA 预测时存下的污染上下文在后续块训练中被使用，pred_input=预测输入）。"
  "所有方法实际排空后 4H 完整（无删失）；PAAS 块划分在全部运行中未因污染改变（schedule_diverged=0）。")
d = D[(D.fault == MAIN) & (~D.method.isin(["Frozen", "Frozen-filter"]))].copy()
d["delay"] = [f"{a:+.1f} [{b:+.0f}, {c:+.0f}]" for a, b, c in zip(d.nominal_delay_mean, d.delay_min, d.delay_max)]
p = d.pivot_table(index=["method"], columns=["cfg", "scenario"], values="delay", aggfunc="first")
p = p.reindex([m for m in ORDER if m in p.index])
p.columns = [f"{a.split('-')[1]}-{a.split('-')[2]}|{b}" for a, b in p.columns]
out.append(md(p.reset_index()))
b = d.groupby(["cfg", "method", "scenario"]).binding_uses.first().reset_index()
b = b[b.method.str.startswith(("TAFAS", "COSA"))]
out.append("\nbinding（TAFAS/COSA）：\n")
out.append(md(b))

# T5 probes
p5 = os.path.join(RES_DIR, "T5_state_probes_summary.csv")
if os.path.exists(p5):
    P = pd.read_csv(p5)
    H("T5 同输入状态探针（独立副本，干净 z 上仅预测 4H；continuation 为在线继续 4H）",
      "数值 = 探针状态 MSE − Clean 状态 MSE（全部通道均值，6 个事件均值，正值事件数/6），另列故障通道与健康通道。"
      "P_scen=污染运行完整状态；P_scenParams_cleanMem=污染参数+Clean 记忆/上下文；P_cleanParams_scenMem=Clean 参数+污染记忆（仅 COSA）；"
      "K_*=从实际排空时刻在线继续（K_scenParams=污染参数+Clean 优化器状态+Clean 缓冲）。")
    for cfg in CFGS[:3]:
        for scen in ["Both", "Input-only"]:
            d = P[(P.cfg == cfg) & (P.scenario == scen)]
            if not len(d):
                continue
            rows = []
            for m in [x for x in ORDER if x in set(d.method)]:
                for tn in ["fault_end", "nominal", "actual"]:
                    for v in ["P_scen", "P_scenParams_cleanMem", "P_cleanParams_scenMem", "K_scen", "K_scenParams"]:
                        x = d[(d.method == m) & (d.time == tn) & (d.variant == v)]
                        if not len(x):
                            continue
                        x = x.iloc[0]
                        rows.append(dict(method=m, time=tn, variant=v, all=cell(x["all"], x.sd_all, x.n_pos_all, x.n_events, d=5),
                                         fault_ch=f"{x.fault_ch:+.5f}", healthy=f"{x.healthy:+.6f}"))
            out.append(f"\n**{cfg} · {scen}**\n")
            out.append(md(pd.DataFrame(rows)))

# T6 Huber / filter
H("T6 Huber 与因果过滤对照（Clean / Both，时间开销）",
  "Naive-filter 与 Naive 同 lr、同 Backbone/Adapter，观测流（预测输入与监督）先经每通道过去 3 点中位数；评价仍用原始 z。"
  "Clean 收益相对原始 Frozen；DiD 对 filter 行以 Frozen-filter 为基线。event 窗口、全部通道。")
for cfg in CFGS[:3]:
    rows = []
    for m in ["Frozen", "Naive", "Huber-sameLR", "Huber-indepLR", "Frozen-filter", "Naive-filter"]:
        c = CT[(CT.cfg == cfg) & (CT.method == m)]
        if not len(c):
            continue
        c = c.iloc[0]
        ev = S[(S.fault == MAIN) & (S.window == "event") & (S.group == "all") & (S.cfg == cfg) & (S.method == m)]
        g = lambda v: ev[ev.value == v]["mean"].iloc[0] if len(ev[ev.value == v]) else np.nan  # noqa: E731
        rows.append(dict(method=m, hp=hpfmt(c.hp), clean_test_gain_pct=cell(c.test_gain_pct, c.test_gain_pct_sd, d=2),
                         clean_risk_event_pct=cell(g("clean_risk_pct")), both_risk_event_pct=cell(g("both_risk_pct")),
                         DiD_pct=sblock(MAIN, "event", "all", "DiD_pct", cfg).get(m),
                         Both_m_Clean_pct=sblock(MAIN, "event", "all", "both_m_clean_pct", cfg).get(m),
                         update_ms_per_origin=round(c.update_ms_per_origin, 2), wall_s=round(c.wall_s, 1)))
    out.append(f"\n**{cfg}**\n")
    out.append(md(pd.DataFrame(rows)))

# T7 cross-channel
U = pd.read_csv(os.path.join(RES_DIR, "unit_contrasts.csv.gz"))
H("T7 跨通道：Frozen 健康通道损伤、共享/独立 Naive 健康通道差中差",
  "Frozen 健康通道损伤 = F_Input−F_Clean（健康通道，绝对 MSE 与相对 %）；DLinear 为独立通道，理论上为 0（实测 ≤1e-8，来自批量/逐窗前向的浮点差）。")
rows = []
for cfg in CFGS[:3]:
    for w in ["fault", "event"]:
        f = U[(U.cfg == cfg) & (U.method == "Frozen") & (U.fault == MAIN) & (U.window == w) & (U.group == "healthy")].copy()
        f["dmg"] = f["F_Input-only"] - f.F_Clean
        f["pct"] = 100 * f.dmg / f.F_Clean
        e = f.groupby("event")[["dmg", "pct"]].mean()
        rows.append(dict(cfg=cfg, window=w, frozen_healthy_dmg=cell(e.dmg.mean(), e.dmg.std(), (e.dmg > 0).sum(), len(e), d=6),
                         pct=cell(e.pct.mean(), e.pct.std(), d=4), max_event_pct=round(e.pct.max(), 4),
                         naive_shared_DiD_healthy=sblock(MAIN, w, "healthy", "DiD", cfg).get("Naive"),
                         naive_indep_DiD_healthy=sblock(MAIN, w, "healthy", "DiD", cfg).get("Naive-indep"),
                         naive_shared_BmI_healthy=sblock(MAIN, w, "healthy", "both_m_input", cfg).get("Naive"),
                         TAFAS_DiD_healthy=sblock(MAIN, w, "healthy", "DiD", cfg).get("TAFAS-Full")))
out.append(md(pd.DataFrame(rows)))

# T8 sensitivity
H("T8 预定敏感性：Weather/DLinear Bias ±0.75σ（同 6 个事件位置；Input-only 与 Both；Clean 复用）",
  "实际故障幅度见 events.csv 的 raw_offset（0.75×训练标准差，原始单位）。")
rows = []
for m in ORDER:
    r = dict(method=m)
    ok = False
    for fault, lab in [(MAIN, "0.5σ"), (SENS, "0.75σ")]:
        for v, g in [("DiD_pct", "all"), ("both_m_input_pct", "all"), ("DiD", "fault_ch")]:
            x = sblock(fault, "event", g, v, "P0-Weather-DLinear").get(m)
            r[f"{lab}|{v}|{g}"] = x or "—"
            ok = ok or (x is not None and fault == SENS)
    if ok and m != "Frozen":
        rows.append(r)
out.append(md(pd.DataFrame(rows)))

# T9 round-1 recompute
R1 = pd.read_csv(os.path.join(RES_DIR, "r1_drain_recomputed.csv"))
H("T9 第一轮（H=24）排空结果用审计代码重算（第一轮原结果保留不动）",
  "新代码逐位复现第一轮预测（logs/regression_round01.csv，18/18 一致）。nominal/actual_post = 名义/实际排空后 4H 的 Both−Clean（全部通道，MSE），"
  "3 种子×3 事件均值；probe = 实际排空时刻独立副本同输入探针（Both 状态 − Clean 状态）。")
g = R1.groupby(["stream", "method", "scenario"])
t = g.agg(delay_mean=("drain_delay_vs_nominal", "mean"), delay_min=("drain_delay_vs_nominal", "min"),
          delay_max=("drain_delay_vs_nominal", "max"), nominal_post=("nominal_post_all", "mean"),
          actual_post=("actual_post_all", "mean"), actual_post_fault_ch=("actual_post_fault_ch", "mean"),
          n_complete=("post_actual_complete", "sum"), n=("event", "count")).reset_index()
if "probe_actual_scen_minus_clean_all" in R1:
    t["probe_actual"] = g.probe_actual_scen_minus_clean_all.mean().values
if "probe_actual_paramsOnly_all" in R1:
    t["probe_paramsOnly"] = g.probe_actual_paramsOnly_all.mean().values
    t["probe_memOnly"] = g.probe_actual_memOnly_all.mean().values
for c in ["nominal_post", "actual_post", "actual_post_fault_ch", "probe_actual", "probe_paramsOnly", "probe_memOnly"]:
    if c in t:
        t[c] = t[c].map(lambda v: "—" if np.isnan(v) else f"{v:+.2e}")
t["delay"] = [f"{a:+.1f} [{b:+.0f},{c:+.0f}]" for a, b, c in zip(t.delay_mean, t.delay_min, t.delay_max)]
t = t.drop(columns=["delay_mean", "delay_min", "delay_max"])
out.append(md(t))

with open(os.path.join(RES_DIR, "tables_r2.md"), "w") as f:
    f.write("# 第二轮结果表（自动生成：code/make_tables.py）\n" + "\n".join(out) + "\n")
print("written", len(out))
