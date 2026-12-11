"""Markdown tables for the Round-03 summary -> results/tables_r3.md"""
import json
import os

import numpy as np
import pandas as pd

from common import H, RES_DIR

R2RES = os.path.join(RES_DIR, "..", "..", "26121102_动机深化验证", "results")
FAM = ["ETTh1", "WeatherClean", "SynVAR"]
METH = ["Naive", "Huber", "TAFAS-Full", "COSA-Full"]
S = pd.read_csv(os.path.join(RES_DIR, "C_summary_independent_units.csv"))
PRIM = "primary: one event per independent unit"
out = []


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


def f(r, d=2):
    if r is None or (isinstance(r, float) and np.isnan(r)):
        return "—"
    m = r["mean"]
    s = f"{m:+.{d}f}"
    if r["n_units"] > 1 and not np.isnan(r["ci_lo"]):
        s += f" [{r['ci_lo']:+.{d}f}, {r['ci_hi']:+.{d}f}]"
    s += f" ({int(r['n_pos'])}/{int(r['n_units'])})"
    if r["n_units"] > 1 and r["n_units"] < 5:
        s += "†"
    return s


def pick(value, fam, meth, scen, window, group, metric="mse", sset=PRIM):
    d = S[(S.value == value) & (S.family == fam) & (S.method == meth) & (S.scenario == scen) & (S.window == window)
          & (S.group == group) & (S.metric == metric) & (S.set == sset)]
    return None if len(d) == 0 else d.iloc[0]


def h(t):
    out.append(f"\n### {t}\n")


NOTE = ("单元格：独立单位均值 [95% t 置信区间]（正值单位数/单位数）。单位 = 不重叠时间块（真实数据）或独立序列（SynVAR）；"
        "模型种子和事件先在单位内平均。ETTh1 只有 1 个独立块，无区间；† = 单位数 < 5，区间不稳定。")

# ---- T1 Weather data quality
A = pd.read_csv(os.path.join(RES_DIR, "A_weather_missing_audit.csv"))
St = pd.read_csv(os.path.join(RES_DIR, "A_weather_stats_before_after.csv"))
a = A[A.n_missing > 0].merge(St, on=["channel", "name"])
h("T1 Weather −9999 审计（weather.csv sha256 34ee981d…）")
out.append(md(pd.DataFrame({
    "通道": a.name, "−9999 个数": a.n_missing, "train/val/test": a.n_missing_train.astype(str) + "/" + a.n_missing_val.astype(str) + "/" + a.n_missing_test.astype(str),
    "连续段数(最长)": a.n_runs.astype(str) + " (" + a.longest_run.astype(str) + ")", "时间范围": a.first_missing.str[:16] + " ~ " + a.last_missing.str[:16],
    "第二轮训练 均值/σ": a.r2_train_mean.round(2).astype(str) + " / " + a.r2_train_std.round(2).astype(str),
    "清洗后 均值/σ": a.r3_train_mean.round(2).astype(str) + " / " + a.r3_train_std.round(2).astype(str),
    "0.5σ 偏置(原单位) 二轮→三轮": a.r2_bias_0p5sigma_raw.round(2).astype(str) + " → " + a.r3_bias_0p5sigma_raw.round(2).astype(str)})))
out.append("\n其余 18 个通道没有 −9999，也没有其它 ≤−900 的值；验证段、测试段无缺测。")

# ---- T2 checkpoints / clean gain
CG = pd.read_csv(os.path.join(RES_DIR, "C_clean_gain_whole_test.csv"))
CK = pd.read_csv(os.path.join(RES_DIR, "A_checkpoints_r3.csv"))
h("T2 骨干与正常流（Clean）整段测试收益（% of Frozen，正 = 优于 Frozen）")
rows = []
for fam in FAM:
    ck = CK[CK.dataset.str.startswith(fam)] if fam != "SynVAR" else CK[CK.dataset.str.startswith("SynVAR")]
    r = {"数据": fam, "checkpoint 数": len(ck), "批量测试 MSE（均值）": f"{ck.test_mse_batch.mean():.4f}"}
    for m in METH:
        g = CG[(CG.family == fam) & (CG.method == m)]
        if len(g):
            g = g.iloc[0]
            r[m] = f(g) if fam == "SynVAR" else f"{g['mean']:+.2f}"
    rows.append(r)
out.append(md(pd.DataFrame(rows)))

# ---- T3 independence
cap = pd.read_csv(os.path.join(RES_DIR, "B_block_capacity.csv"))
ov = pd.read_csv(os.path.join(RES_DIR, "B_r2_event_overlap_summary.csv"))
h("T3 事件独立性：第二轮事件重叠 与 第三轮不重叠块")
out.append(md(ov.rename(columns={"dataset": "第二轮数据", "pairs": "事件对", "pairs_eval_window_overlap": "评价窗口重叠对数",
                                  "pairs_data_rows_overlap": "数据行重叠对数", "pairs_fault_rows_overlap": "故障区间重叠对数",
                                  "pairs_actual_drain_overlap": "实际排空区间重叠对数", "mean_eval_window_frac": "平均重叠比例"})))
c2 = cap.copy()
c2["dataset"] = np.where(c2.dataset.str.startswith("SynVAR"), "SynVAR（每条序列）", c2.dataset)
c2 = c2.drop_duplicates("dataset")
out.append("\n" + md(c2.rename(columns={"dataset": "第三轮数据", "n_test_origins": "测试原点数", "block_span": "块长(原点)",
                                         "gap": "块间隔", "n_blocks": "可放独立块数", "M": "排空余量 M"})))

# ---- T4 main DiD
for metric, tname in (("mse", "MSE"), ("mae", "MAE")):
    h(f"T4{'a' if metric == 'mse' else 'b'} Both 场景差中差 DiD（事件窗口，{tname}，% of Frozen Clean）与同窗口 Clean 收益")
    out.append(NOTE)
    rows = []
    for fam in FAM:
        for m in METH:
            rows.append({"数据": fam, "方法": m,
                         "Clean 收益(全部通道)": f(pick("gain_clean_pct", fam, m, "Both", "event", "all", metric)),
                         "DiD 故障通道": f(pick("DiD_pct", fam, m, "Both", "event", "fault", metric)),
                         "DiD 健康通道": f(pick("DiD_pct", fam, m, "Both", "event", "healthy", metric), 3),
                         "DiD 全部通道": f(pick("DiD_pct", fam, m, "Both", "event", "all", metric), 3)})
    out.append(md(pd.DataFrame(rows)))

h("T5 输入/监督的独立效应与交互（事件窗口，MSE，% of Frozen Clean）")
out.append(NOTE)
rows = []
for fam in FAM:
    for m in METH:
        r = {"数据": fam, "方法": m}
        for sc, lab in (("Input-only", "仅输入"), ("Feedback-only", "仅监督"), ("Both", "两者")):
            r[f"{lab} 故障通道"] = f(pick("DiD_pct", fam, m, sc, "event", "fault"))
        r["交互 故障通道"] = f(pick("interaction_pct", fam, m, "Both-In-Fb", "event", "fault"))
        r["仅输入 全部"] = f(pick("DiD_pct", fam, m, "Input-only", "event", "all"), 3)
        r["仅监督 全部"] = f(pick("DiD_pct", fam, m, "Feedback-only", "event", "all"), 3)
        rows.append(r)
out.append(md(pd.DataFrame(rows)))

h("T6 绝对值（事件窗口 MSE，独立单位均值）：方法 Both / Clean 与 Frozen Both / Clean；以及 Both 下相对 Frozen 的差（正 = 仍优于 Frozen）")
rows = []
for fam in FAM:
    for m in METH:
        r = {"数据": fam, "方法": m}
        for grp, lab in (("fault", "故障通道"), ("all", "全部")):
            x = pick("abs_mS", fam, m, "Both", "event", grp)
            y = pick("abs_mC", fam, m, "Both", "event", grp)
            fs = pick("abs_mS", fam, "Frozen", "Both", "event", grp)
            fc = pick("abs_mC", fam, "Frozen", "Both", "event", grp)
            r[f"{lab} m_Both/m_Clean"] = f"{x['mean']:.4f} / {y['mean']:.4f}" if x is not None else "—"
            r[f"{lab} F_Both/F_Clean"] = f"{fs['mean']:.4f} / {fc['mean']:.4f}" if fs is not None else "—"
            r[f"{lab} 相对Frozen(Both)"] = f(pick("vsFrozen_S_pct", fam, m, "Both", "event", grp))
        rows.append(r)
out.append(md(pd.DataFrame(rows)))

h("T7 相关事件组（只作描述，不当独立样本）：ETTh1 第二轮 6 事件（1 个簇）与 SynVAR 每条序列 1+3 个事件")
rows = []
for m in METH:
    a1 = pick("DiD_pct", "ETTh1", m, "Both", "event", "fault", sset="ETTh1: six Round-02 events, ONE correlated cluster (descriptive)")
    b1 = pick("DiD_pct", "SynVAR", m, "Both", "event", "fault", sset="SynVAR: block + 3 nested events averaged per series")
    b2 = pick("DiD_pct", "SynVAR", m, "Both", "event", "all", sset="SynVAR: block + 3 nested events averaged per series")
    rows.append({"方法": m, "ETTh1 6 事件均值 故障通道": f"{a1['mean']:+.2f}" if a1 is not None else "—",
                 "SynVAR 4 事件/序列 故障通道": f(b1), "SynVAR 4 事件/序列 全部": f(b2, 3)})
out.append(md(pd.DataFrame(rows)))
U = pd.read_csv(os.path.join(RES_DIR, "C_event_level.csv.gz"))
e = U[(U.cfg == "ETTh1") & (U.design == "nested_r2") & (U.scenario == "Both") & (U.window == "event") & (U.group == "fault")]
out.append("\nETTh1 第二轮 6 个事件逐事件（3 种子平均）故障通道 DiD%：" + "；".join(
    f"{m}: " + ", ".join(f"{v:+.1f}" for v in e[e.method == m].sort_values("event").DiD_pct) for m in METH))
# Round-02 Weather (uncleaned) for reference only
try:
    r2 = pd.read_csv(os.path.join(R2RES, "T2_event_level_summary.csv"))
    r2 = r2[(r2.cfg == "P0-Weather-DLinear") & (r2.window == "event") & (r2.value == "DiD_pct") & (r2.fault == "main_bias0.5_D4H")]
    rows = []
    for m in METH:
        mm = "Huber-indepLR" if m == "Huber" else m
        q = {"方法": m}
        for grp, lab in (("fault_ch", "故障通道"), ("all", "全部")):
            x = r2[(r2.method == mm) & (r2.group == grp)]
            q[f"第二轮未清洗 Weather {lab}"] = f"{x['mean'].iloc[0]:+.2f} ({int(x.n_pos.iloc[0])}/6)" if len(x) else "—"
        for grp, lab in (("fault", "故障通道"), ("all", "全部")):
            q[f"第三轮清洗后 {lab}"] = f(pick("DiD_pct", "WeatherClean", m, "Both", "event", grp))
        rows.append(q)
    h("T8 Weather 清洗前后对照（第二轮结果只作数据质量对照，不合并；第二轮 6 个事件含 1 对重叠）")
    out.append(md(pd.DataFrame(rows)))
except FileNotFoundError:
    pass

# ---- drain audit
DR = pd.read_csv(os.path.join(RES_DIR, "D_drain_audit_runs_r3.csv.gz"))
DR = DR[DR.method != "Frozen"]
DR["family"] = np.where(DR.cfg.str.startswith("SynVAR"), "SynVAR", DR.cfg)
h("T9 污染数据真实最后使用时刻（实际排空 − 名义排空 e+L+H，单位：步；所有种子与事件的中位数 [最小, 最大]）与约束来源")
rows = []
for (fam, m, sc), g in DR.groupby(["family", "method", "scenario"]):
    dl = g.drain_delay_vs_nominal.dropna()
    bu = g.binding_use.value_counts().to_dict()
    r = {"数据": fam, "方法": m, "场景": sc, "延迟 中位 [min,max]": f"{dl.median():+.0f} [{dl.min():+.0f}, {dl.max():+.0f}]",
         "约束来源": ", ".join(f"{k}×{v}" for k, v in bu.items()),
         "4H 后窗超出预留跨度": int((g.actual_drain + 4 * H - 1 > g.span_last_origin).sum())}
    if m == "COSA-Full" and "mem_bad_left_context_at" in g:
        lc = (g.mem_bad_left_context_at - g.nominal_drain).dropna()
        lc = lc[g.mem_bad_left_context_at.dropna() >= 0]
        r["COSA 污染条目离开上下文(相对名义)"] = f"{lc.median():+.0f}" if len(lc) else "—"
        ev = g.mem_bad_evicted_at.dropna()
        r["污染条目被逐出记忆"] = f"{int((ev >= 0).sum())}/{len(ev)} 次在测试段内"
    rows.append(r)
out.append(md(pd.DataFrame(rows)))

# ---- probes
if os.path.exists(os.path.join(RES_DIR, "D_probe_summary.csv")):
    P = pd.read_csv(os.path.join(RES_DIR, "D_probe_summary.csv"))

    def pp(v, fam, m, sc, t, g="all", d=3):
        x = P[(P.value == v) & (P.family == fam) & (P.method == m) & (P.scenario == sc) & (P.window == t) & (P.group == g) & (P.set == "primary")]
        return f(x.iloc[0], d) if len(x) else "—"
    for t, tl in (("nominal", "名义排空 e+L+H"), ("actual", "实际排空 T_act")):
        h(f"T10{'a' if t == 'nominal' else 'b'} 同输入状态探针（{tl}，干净输入，4H 个原点，只预测；% of Frozen Clean，全部通道）")
        out.append("P_total = 污染状态 − Clean 状态；参数部分 = 污染状态 − (污染状态但参数换回 Clean)；记忆部分 = 污染状态 − (污染状态但记忆/上下文换回 Clean)。优化器状态不影响只预测的探针。" + NOTE)
        rows = []
        for fam in FAM:
            for m in METH:
                for sc in ("Both", "Input-only", "Feedback-only"):
                    rows.append({"数据": fam, "方法": m, "场景": sc, "P_total": pp("P_total", fam, m, sc, t),
                                 "参数部分": pp("P_param_part", fam, m, sc, t), "记忆部分": pp("P_mem_part", fam, m, sc, t),
                                 "故障通道 P_total": pp("P_total", fam, m, sc, t, "fault")})
        out.append(md(pd.DataFrame(rows)))
    h("T11 实际排空后在线继续 4H（干净流）：单组件替换（% of Frozen Clean，全部通道）")
    out.append("K_total = 污染状态继续 − Clean 状态继续；各“部分” = 污染状态继续 − (只把该组件换回 Clean 后继续)；重置优化器 = 两条轨迹都重置优化器后再比较。" + NOTE)
    rows = []
    for fam in FAM:
        for m in METH:
            for sc in ("Both", "Input-only", "Feedback-only"):
                rows.append({"数据": fam, "方法": m, "场景": sc, "K_total": pp("K_total", fam, m, sc, "actual"),
                             "参数部分": pp("K_param_part", fam, m, sc, "actual"), "优化器部分": pp("K_opt_part", fam, m, sc, "actual"),
                             "记忆部分": pp("K_mem_part", fam, m, sc, "actual"),
                             "两侧都重置优化器后": pp("K_total_after_opt_reset", fam, m, sc, "actual")})
    out.append(md(pd.DataFrame(rows)))
    SD = pd.read_csv(os.path.join(RES_DIR, "D_state_distances.csv.gz"))
    SD["family"] = np.where(SD.cfg.str.startswith("SynVAR"), "SynVAR", SD.cfg)
    h("T12 实际排空时的状态差（污染轨迹 vs 匹配 Clean 轨迹，Both；中位数）")
    rows = []
    for (fam, m), g in SD[SD.scenario == "Both"].groupby(["family", "method"]):
        r = {"数据": fam, "方法": m,
             "参数差 L2 / Clean 参数总变化": f"{(g['actual__param_l2'] / g['actual__param_clean_change_l2']).median():.3f}"}
        if "actual__opt_exp_avg_l2" in g:
            r["Adam 一阶矩差 / Clean"] = f"{(g['actual__opt_exp_avg_l2'] / g['actual__opt_exp_avg_clean_l2']).median():.3f}"
            r["Adam 二阶矩差 / Clean"] = f"{(g['actual__opt_exp_avg_sq_l2'] / g['actual__opt_exp_avg_sq_clean_l2']).median():.3f}"
        if m == "COSA-Full":
            r["COSA 记忆不同条目数"] = f"{g['actual__mem_hist_n_diff_entries'].median():.0f}"
            r["当前上下文差 L2"] = f"{g['actual__mem_ctx_now_l2'].median():.2e}"
            r["学习率状态差"] = f"{g['actual__cosa_lr_diff'].abs().median():.2e}"
        if "actual__mem_blocks_equal" in g:
            r["块计划相同"] = f"{int(g['actual__mem_blocks_equal'].astype(bool).sum())}/{len(g)}"
        rows.append(r)
    out.append(md(pd.DataFrame(rows)))

with open(os.path.join(RES_DIR, "tables_r3.md"), "w") as fo:
    fo.write("# Round-03 tables\n" + "\n".join(out) + "\n")
print("\n".join(out)[:20000])
