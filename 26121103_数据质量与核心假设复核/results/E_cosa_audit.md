# 任务 E：COSA 官方代码复现差异审计（ETTh1 / DLinear）

## 0. 材料与来源

- **论文**：ICLR 2026 正式版 PDF（30 页，pdfinfo CreationDate 2026-02-22）。本轮按规则先试 OpenReview：`pdf?id=L7Z5wBMPrW` 返回 403，`forum?id=L7Z5wBMPrW` 只返回 Cloudflare Turnstile 人机验证页；arXiv API 按标题/作者检索都没有这篇论文。所以本轮**没有从网上拿到新 PDF**，用的是本会话上一轮已下载到 scratchpad 的正式版 PDF（第二轮指令给出的 proceedings 链接），复制到 `workspace/external/papers/COSA_ICLR2026_proceedings.pdf`（md5 50a357f7e0bc765b87d1ca7fd5f8ad48），用 `pdftotext -layout` 转成 `cosa_layout.txt` 后阅读。下文页码是 PDF 页脚上的页码。
- **官方仓库**：`workspace/external/COSA_ICLR2026`，HEAD = 527c0fe（2026-08-13，"Add POGT adaptation and MLP adapter"）。2026-12-11 执行了 `git fetch`：origin/master 仍是 527c0fe，**上游没有更新的提交**。历史上只有两个提交：43a8c8d（2026-03-04，"first commit"，是离论文定稿最近的公开版本）和 527c0fe。已检出的 clone 没有改动；43a8c8d 用 `git archive` 导出到 `workspace/external/COSA_ICLR2026_first_43a8c8d/`，单独运行。
- **上一轮命令**：`审阅/26121102_动机深化验证/configs/cosa_official_acceptance_commands.sh`（下表"上一轮命令"一栏指它）。
- **Backbone**：TAFAS @139bf98 训练的 DLinear ETTh1_96 checkpoint（sha256 a02af11b…）。

## 1. 逐项核查表



| # | 项目 | 论文（原文 + 页码/章节） | 官方仓库（file:line，默认值） | 上一轮命令 | 有差异？ | 采取的行动 |
|---|---|---|---|---|---|---|
| 1 | 数据切分 | p.6 §4.1："The train:valdiation:test ratio is 7:1:2 for all datasets." | `datasets/build.py:547-548`：ETTh1 `TRAIN_RATIO=0.6, TEST_RATIO=0.2`（即 6:2:2）；`build.py:78-93` 按比例切分，val/test 起点各回退 seq_len。README 表格又写 ETTh1 为 8545/2881/2881（Informer 式 12/4/4 个月），三者互相矛盾 | 用代码默认 6:2:2 | 论文文字 ≠ 代码；但**论文 Baseline 数值与代码 6:2:2 完全一致**（见第 5 项） | 不改。论文数字是按代码 6:2:2 跑出来的，7:1:2 是论文笔误/泛称 |
| 2 | 归一化 | p.6 §4.1："standard normalization is applied" | `build.py:114-126`：StandardScaler 只在训练段 fit；`models/forecast.py` 默认 `NORM_MODULE.ENABLE=False`（`config.py:195`）→ 逐窗口减均值除标准差（NST），预测后反归一化 | 同代码默认 | 无 | 不改 |
| 3 | 预测长度 / 回看窗口 | p.6："W = 96 … L ∈ {96,192,336,720}" | `config.py:39` `SEQ_LEN=96`；命令传 `DATA.PRED_LEN 96 MODEL.pred_len 96` | 96 / 96 | 无 | 本轮只跑 H=96 |
| 4 | DLinear 配置 | 未给结构超参，只说按 TSLib（p.6 §4.1） | `config.py:178` `moving_avg=25`，`config.py:191` `individual=False`；`models/DLinear.py` 与 TAFAS 逐字相同（diff 只差版权头） | 同默认 | 无 | 不改 |
| 5 | Backbone 训练与 checkpoint | 论文未写训练轮数/批大小/选模规则 | COSA `scripts/train.sh` + `config.py:55` `TRAIN.BATCH_SIZE=128`；TAFAS `config.py:41` `TRAIN.BATCH_SIZE=256`；二者都是 `SOLVER.MAX_EPOCH=30`（COSA `config.py:227`），每 5 epoch 验证一次（`config.py:62`，`trainer.py:339-340`），按验证 MSE 最低存 `checkpoint_best.pth`（`trainer.py:103-114`）。用 COSA 自己的 train.sh 训出的 checkpoint Frozen=0.4595（第一轮），用 TAFAS 默认配置训出的 checkpoint Frozen=**0.4695**，与论文 Table 2 Baseline **.4695 完全一致**；而且第一轮 TAFAS 原版 0.4618 也与 COSA 论文 Table 2 的 TAFAS 列 **.4618** 完全一致 | TAFAS checkpoint | 无（已对齐论文 Baseline） | 沿用 TAFAS checkpoint；本轮 Frozen 复测 0.4695 / MAE 0.4662（`R0z_frozen_H96.log`） |
| 6 | 反馈协议：POGT / PARTIAL_ADAPT / ADJUST_PRED | p.5 §3.2 流程第 3-4 步：预测后"after delay ∆ ≥ 0"真值陆续到达，收集最近 B 个(预测,真值)对再更新；**p.10 §5 局限："The current adaptation relies on full ground truth, though extending to partial observations would enable real-time deployment"**，并把"masked updates … with partial targets"列为未来工作 | HEAD `config.py:136-139` 默认三者全 True，`scripts/cosa.sh:28-30` 也全 True。代码含义：POGT（`tta/cosa.py:486-502`）= 某块的全部真值到齐（`cur_step ≥ 块末原点+H`，`cosa.py:607`）后，用完整真值再训一次；PARTIAL_ADAPT（`cosa.py:504-521, 612-618`）= 块刚到时用已观测到的前缀真值（掩码 `obs_j=B-1-j`）先训 S 步，并把训练中最后一次前向输出直接当作该块的打分预测；ADJUST_PRED（`cosa.py:523-530, 619-622`）= 再用训练后的 adapter 重新生成未观测后缀并覆盖。**这三个开关是 2026-08-13 的提交 527c0fe 才加的**，比论文定稿（2026-02-22）晚半年；首个公开版本 43a8c8d 没有它们，而是"打分后立即用该块**完整 H 步真值**更新"（`43a8c8d:tta/cosa.py:499-569`），这比实时流多用了最多 H−B 步尚未到达的真值（B=48 时 48 步，PAAS 平均 B≈25 时约 71 步），上下文向量（该块真值均值，`43a8c8d:tta/cosa.py:259-271`）同样含这些未来值 | 三者全 True | **有**：论文说只用完整真值，代码脚本默认加了部分真值适配 + 预测拼接；论文时期代码又是"立即完整真值" | 两种有依据的读法各跑一组：R1/R2 = HEAD 关掉 PARTIAL_ADAPT、ADJUST_PRED，只保留到期后的完整真值（POGT True）；R3/R4 = 首版 43a8c8d 原样 |
| 7 | COSA-F / COSA-P 定义 | p.6 §4.1："COSA-F, which uses a fixed B=48 (half of the look-back), and COSA-P, which sets B online following the PAAS in TAFAS"；p.14 Table 4：ETTh1 PAAS 平均 B=24.55 | `cosa.py:550-559`：`PAAS True` 时 B=FFT 周期+1（`cosa.py:264-281`），否则 B=`TTA.COSA.BATCH_SIZE`。官方 `scripts/cosa.sh:18` 只有 `PAAS=True`，即**官方脚本只产出 COSA-P**；`BATCH_SIZE=48`（`cosa.sh:12`）在 PAAS 打开时被忽略；仓库没有 COSA-F 脚本 | F = PAAS False + B 48；P = PAAS True | 标注正确 | 复核确认上一轮标注无误。本轮 COSA-P 实测平均 B = 3389/134 = 25.29，与论文 24.55 接近 |
| 8 | 学习率（η_max / η_min / 每块重置） | p.6："For every new batch, the learning rate is reinitialized to η_max"；Algorithm 1（p.13）第 2 行 `η ← η_max`；η_max、η_min 数值正文未给；p.24 §G.4："All schedulers were configured with the same base learning rate of 0.005" | `cosa.py:302-306`：`PER_BATCH_LR_RESET` 把 lr 重置为 `TTA.SOLVER.BASE_LR`，**不是** MAX_LR；`config.py:84` BASE_LR 默认 0.005，但 `scripts/cosa.sh:50` 传 **0.001**；`config.py:124-125` MAX_LR 0.005 / MIN_LR 0.0001；`cosa.sh:25-26` 定义了 MAX_LR/MIN_LR 变量**但从未传给 main.py**（等于用默认值） | BASE_LR 0.001 与 0.005 各跑一次 | **有**：脚本是"每块重置为 0.001"，论文是"重置为 η_max"（代码里 η_max=0.005） | 两种读法：BASE_LR 0.001（官方脚本，R1/R3）与 0.005（=η_max，R2/R4） |
| 9 | CALR 调整规则 | Algorithm 1（p.13）：Δ>0 → η←max(0.5η, η_min)；\|Δ\|<1e-6 → η←min(1.1η, η_max)；每块清空损失历史 H；余弦 η←η_min+½(η−η_min)(1+cos(sπ/S)) | `cosa.py:308-326`：最近 3 个损失的趋势 >0 且方差 <1e-6 → ×1.2（**升**）；趋势 < −0.01 → ×1.05（升）；\|趋势\|<1e-6 → ×0.8（**降**）；`loss_history` 是跨块共享的 `deque(maxlen=5)`（`cosa.py:144`），每块不清空；余弦在 step≥1 时乘 ½(1+cos(step·π/S))。与论文方向基本相反 | 官方代码 | **有**（代码与 Algorithm 1 不一致） | 未改：改它等于重写官方优化器，且 c、η_min 等仍需猜；列为未解释差异 |
| 10 | 步数 S / 提前停止 | p.6："K=10 and S=3" | `cosa.sh:11` STEPS=3；`cosa.py:416-417` FAST_ADAPTATION 时 `min(S,5)`；提前停止条件 `step>2`（`cosa.py:472-474`），S=3 时永远不触发；论文 Algorithm 1 第 21 行 `s>2` 同样不触发 | 3 | 无 | 不改 |
| 11 | 上下文长度 K 与聚合 | p.5 §3.4 μ = 最近批真值的 agg；p.6 "We utilize the average as agg"，K=10 | `cosa.sh:10` BUFFER_CONTEXT_SIZE=10；`cosa.py:495` 推入的是该块**全部窗口×全部 H 步×全部 7 个变量**真值的总均值（一个标量），7 个变量共享同一上下文（`cosa.py:283-296`）；不足 K 个时用最早值补齐 | 10 | 论文"逐变量单变量任务"（p.4 §3.1）与代码"跨变量共享一个标量均值"表述不完全一致 | 未改（代码即官方实现） |
| 12 | Adapter 类型 / 结构 | p.4-5 §3.3：单层线性 `Ŷ=Y⁽⁰⁾+tanh(g)·(W[Y⁽⁰⁾‖C]+b)`；p.13 参数量 L(L+K)+L+1（单变量） | `cosa.sh:15` ADAPTER_TYPE=Linear；`config.py:127` VAR_WISE_GATING=True → 每个变量一个 Linear(106→96) + 一个门控标量；总参数 71,911 = 7×(96·106+96+1)，与论文公式×7 一致 | Linear | 无 | 不改 |
| 13 | 权重衰减 / 正则 | 式(1)（p.5）：损失里加 λ(‖W‖²+‖b‖²+‖g‖²)；p.6 用 Adam；Algorithm 1 第 19 行写成 φ←φ−ηg | `cosa.py:443-446` 损失里加 `L2_REG=1e-4`（`config.py:140`）×参数平方和；同时 `models/optimizer.py:26-31` Adam 的 `weight_decay=TTA.SOLVER.WEIGHT_DECAY=1e-4`（`cosa.sh:51`）→ **双重 L2** | 同官方 | 与论文略有出入（λ 只应出现一次） | 未改（官方代码行为） |
| 14 | 梯度裁剪 | Algorithm 1 第 18 行：‖g‖←min(‖g‖, max(c, L)) | `cosa.py:460-462`：max_norm = max(0.05, min(0.5, loss))，多了 0.5 上限 | 同官方 | 小差异 | 未改 |
| 15 | 初始化 / 门控初值 | p.6："Xavier uniform … gain = 0.1 for W … b and g initialized to 0" | `cosa.py:60-64` xavier_uniform(gain=0.1)、bias 0；`cosa.py:42` gate=zeros。（`TTA.TAFAS.GATING_INIT=0.01` 只给 TAFAS 用） | 同 | 无 | 不改 |
| 16 | 随机种子 | p.7 脚注 2："All reported results are averaged over 10 runs with different random seeds"；Table 2 标题 "Standard deviations less than 0.001 are omitted"；p.29 Table 20 给 95% CI | `config.py:24` `SEED=0`；`utils/misc.py:22-32` 固定 random/numpy/torch 并设 cudnn deterministic；脚本不传 SEED → 官方脚本永远是种子 0 | 只跑了种子 0 | **有**（论文 10 个种子平均） | 本轮 R1–R4 每组跑种子 0–9（论文没给种子值，用 0–9），报告均值 |
| 17 | 评价实现 | 论文只说用 MSE（p.6） | `cosa.py:171-172` 测试 loader 一次装下全部 3389 个窗口；`cosa.py:628-634` 每个窗口对 (H, 变量) 取均值，最后对窗口取均值（`cosa.py:725`），窗口等长故等于全局均值；`config.py:77` `TEST.DROP_LAST=False`，`cosa.py:642,646` 断言窗口数与 cur_step 完整覆盖测试集；测试起点 = 训练+验证段末尾回退 96 行（`build.py:88`）。打分的是**每个块最终输出的预测**：PARTIAL_ADAPT/ADJUST_PRED 打开时就是被已观测前缀训练过、并被拼接覆盖后的预测；关掉时是"用块到达时的 adapter 直接修正"的预测。官方只打印 MSE，MAE 虽算了（`cosa.py:629`）但不输出 | 同官方 | 无实现错误；Frozen 用 `predictor.py` 同样方式打分，0.4695 与论文一致 | 本轮用外部 wrapper（`configs/cosa_r3_wrapper.py`）只多打印 MAE，不改算法 |
| 18 | 上游是否有新提交 | — | `git fetch`（2026-12-11）：origin/master = 527c0fe，无新提交。首版 43a8c8d 的 `scripts/cosa.sh:42-49` 用 `TTA.SIMPLE.*` 键，而当时 `config.py` 只定义 `TTA.COSA.*`，**照抄脚本会直接报错**（`R3x_literal_SIMPLE_keys_F.log`："Non-existent key: TTA.SIMPLE.BATCH_SIZE"），即首版脚本本身无法运行 | — | — | R3/R4 把 `TTA.SIMPLE.*` 换成同名 `TTA.COSA.*` 后运行，其它值照抄首版脚本 |
| 19 | 论文内部一致性（目标数字本身） | p.7 Table 2 DLinear/ETTh1：COSA-F .4574 / .5066 / .5528 / .6107，COSA-P **.4482 / .5050 / .5456 / .5896**；p.29 Table 20 同一列的 95% CI：COSA-F .4571∼.4577、.5029∼.5103、.5508∼.5548、.6003∼.6211；COSA-P **.4571∼.4577、.5032∼.5100、.5511∼.5545、.6000∼.6214** | — | — | **有**：Table 20 中 DLinear-ETTh1 的 COSA-P 区间与 COSA-F 几乎相同，中心约 .4574/.5066/.5528/.6107；Table 2 的 COSA-P 在 H=96、336、720 都落在自己的 95% CI 之外。其它模型（如 iTransformer H96 COSA-P .4363 ∈ .4361∼.4365）没有这个问题 | 记录为论文自身矛盾：0.4482 这个目标值本身不可靠 |

## 2. 目标数字的出处，以及它们是 COSA-F 还是 COSA-P

- 出处：论文 **p.7 Table 2**（"Prediction accuracy comparison"），中间 "Linear-based / DLinear" 组，列顺序为 Baseline、TAFAS、PETSA、COSA-F、COSA-P；ETTh1 H=96 一行为 `.4695 .4618 .4594 .4574 .4482`。所以 **0.4574 = COSA-F（固定 B=48）**，**0.4482 = COSA-P（PAAS 定 B）**；H=720 一行 `.7117 .6820 .6743 .6107 .5896`。上一轮的 F/P 标注正确；第一轮（26121101）的官方命令 `PAAS True` 是 COSA-P。
- Table 2 是 10 个种子的平均（p.7 脚注 2），标准差 <0.001 不显示。
- 同一组数字在 **p.29 Table 20**（95% CI）里：DLinear-ETTh1 H=96 TAFAS .4616∼.4620、PETSA .4592∼.4596、COSA-F .4571∼.4577、**COSA-P .4571∼.4577**。即附录里 COSA-P 的区间中心约 0.4574，与 COSA-F 相同，而 Table 2 写 0.4482，不在这个区间内（H=336、720 同样如此，见第 1 节第 19 项）。论文对 DLinear-ETTh1 的 COSA-P 给了两个互相矛盾的值；按 Table 20，COSA-P 的目标应约为 0.4574。下文仍按任务要求以 Table 2 的 0.4482 为"论文值"，同时列出 Table 20 的区间。

## 3. 重跑结果（ETTh1 / DLinear / H=96）

全部 84 个运行（含 1 个预期失败）的逐行结果见 `results/E_cosa_rerun.csv`，命令见 `configs/cosa_official_r3_commands.sh`，日志见 `logs/cosa_official_r3/`（`_driver.stdout.txt` 为批处理驱动输出，为空表示无驱动报错）。官方结果目录：HEAD 下 `results/COSA_r3_*`，首版树下 `results/SIMPLE_r3_*`，未覆盖任何旧目录。所有运行在提交前已全部写进命令脚本，没有根据测试结果追加或删改配置。

Frozen（同一 checkpoint，`R0z`）：**MSE 0.4695 / MAE 0.4662**，论文 Baseline 0.4695，差 0.0000。

| 组 | 设置 | 变体 | 种子数 | MSE 均值（种子间 SD） | MAE 均值 | 论文值（Table 2） | 差距 | 相对 Frozen 收益（论文） |
|---|---|---|---|---|---|---|---|---|
| R0 | HEAD，上一轮命令原样（三开关全 True，lr 0.001），用于确认可复现 | COSA-F | 1 | 0.4636 | 0.4623 | 0.4574 | +0.0062 | 1.26%（2.58%） |
| R0 | 同上 | COSA-P | 1 | 0.4653 | 0.4636 | 0.4482 | +0.0171 | 0.90%（4.54%） |
| R1 | HEAD，只用到期后的完整真值（PARTIAL_ADAPT/ADJUST_PRED False），lr 0.001 | COSA-F | 10 | 0.4629（<0.0001） | 0.4620 | 0.4574 | +0.0055 | 1.40% |
| R1 | 同上 | COSA-P | 10 | 0.4617（<0.0001） | 0.4614 | 0.4482 | +0.0135 | 1.66% |
| R2 | HEAD，只用完整真值，lr 0.005（=η_max） | COSA-F | 10 | **0.4614**（0.0001） | 0.4623 | 0.4574 | +0.0040 | 1.73% |
| R2 | 同上 | COSA-P | 10 | 0.4721（0.0001） | 0.4690 | 0.4482 | +0.0239 | −0.55% |
| R3 | 首版 43a8c8d（打分后立即用完整 H 步真值更新），lr 0.001 | COSA-F | 10 | 0.4632（<0.0001） | 0.4622 | 0.4574 | +0.0058 | 1.34% |
| R3 | 同上 | COSA-P | 10 | 0.4632（<0.0001） | 0.4619 | 0.4482 | +0.0150 | 1.35% |
| R4 | 首版 43a8c8d，lr 0.005 | COSA-F | 10 | 0.4636（0.0001） | 0.4633 | 0.4574 | +0.0062 | 1.25% |
| R4 | 同上 | COSA-P | 10 | 0.4741（0.0002） | 0.4685 | 0.4482 | +0.0259 | −0.99% |
| R3x | 首版脚本键名照抄（`TTA.SIMPLE.*`） | COSA-F | — | 失败：`AssertionError: Non-existent key: TTA.SIMPLE.BATCH_SIZE` | — | — | — | — |

要点：
- R0 与上一轮完全一致（0.463568 / 0.46528），环境和 checkpoint 可复现。
- 种子几乎不影响结果（10 个种子 SD ≤ 0.0002），所以"论文是 10 个种子平均、我们只跑种子 0"**不能**解释差距。
- 每种有依据的读法，COSA-F 都在 0.4614–0.4636，离论文 0.4574 差 0.004–0.006，且都在论文 Table 20 的 95% CI（.4571∼.4577）之外；COSA-P 在 0.4617–0.4741，离 Table 2 的 0.4482 差 0.013–0.026，也在 Table 20 给的 COSA-P 区间（.4571∼.4577）之外。
- 关掉部分真值适配（R1 对 R0）只让结果好 0.0007–0.0036；换成论文时期的首版代码（R3/R4）没有更接近论文，说明"首版立即使用完整未来真值"这一处协议差异也解释不了差距。
- lr 0.005 对 COSA-F 略好、对 COSA-P 明显变差（COSA-P 的块数约为 F 的两倍，134 对 71；更大的 lr 可能因此更易过冲，这只是推测，未验证），两种 lr 都达不到论文值。
- 最好的一格（R2 COSA-F 0.4614）相对 Frozen 收益 1.73%，论文 2.58%；COSA-P 最好 1.66%，论文 4.54%。

## 4. 结论：**未通过**（官方复现）

Backbone、数据切分、归一化、评价方式都已对齐（Frozen 0.4695 与论文一致，TAFAS 0.4618 也与论文一致）。在所有有论文或官方仓库依据的修正（反馈协议两种读法 × 学习率两种读法 × 10 个种子）下，COSA-F 最好 0.4614（论文 0.4574），COSA-P 最好 0.4617（论文 0.4482）。**官方 COSA 在 ETTh1/DLinear/H=96 上的复现判定为未通过。** 这是官方代码与论文数字之间的差距；本项目内的受控移植版（COSA-Full 等）结果另行报告，不与这里混用。

## 5. 仍无法解释的差异

1. **CALR 实现与论文 Algorithm 1 不一致**（第 1 节第 8、9 项）：代码每块重置到 BASE_LR 而非 η_max；损失上升时代码"升 lr（×1.2）"、论文"降 lr（×0.5）"；收敛时代码"降 lr（×0.8）"、论文"升 lr（×1.1）"；损失历史跨块共享。论文所用的到底是哪一版，仓库里找不到；按 Algorithm 1 重写需要改官方代码并猜测 c、η_min 等常数，本轮没有做。
2. **论文自身矛盾**：DLinear-ETTh1 的 COSA-P 在 Table 2 为 0.4482，而 Table 20 的 95% CI 中心约 0.4574（与 COSA-F 相同）；H=336、720 同样矛盾。0.4482 这个目标本身可疑。
3. **论文时期的代码无法直接运行**：首版 `scripts/cosa.sh` 用不存在的 `TTA.SIMPLE.*` 键；而带部分真值开关的 HEAD 晚于论文半年。论文结果由哪一版代码、什么命令产生，仓库没有留下证据（无日志、无结果文件、无 checkpoint）。
4. **双重 L2**（Adam weight_decay 1e-4 + 损失内 L2_REG 1e-4）、梯度裁剪多了 0.5 上限、上下文是跨变量共享的单个均值——这些都与论文描述有出入，但属于官方代码行为，没有修改。
5. **论文写 7:1:2 切分**，代码 ETTh1 用 6:2:2；因 Baseline 数值与 6:2:2 完全一致，判断论文数字确实来自 6:2:2，这一项不构成差距来源。
6. 网络限制：OpenReview 需要人机验证、arXiv 上无此文，本轮使用的是此前下载的 ICLR 正式版 PDF；如 OpenReview 版本与正式版有出入，本审计未覆盖。
