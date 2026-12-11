# 第一轮 GPT 独立审阅｜2026-12-11

## 结论：有条件通过；继续验证动机，不进入算法设计

依据：本轮指令、总结、核心源码、配置、日志、结果表、CSV 与 ICLR 2026 正式论文。未重新运行实验；NPZ/GZIP、未上传完整预测/权重及其哈希未独立验证。没有证据表明数据伪造，也不能把已有日志视为完整复现验收。

## 已核实的事实

- manifest_main/sens/lrsweep 的实际唯一运行数分别为 540/630/378，共 1548；主实验 Clean 每个模型/种子只跑一次，按事件复用。11/11 通过为已上传测试日志的记录；engine.py:43–77 的完整反馈、逐步出预测、复制保存逻辑与主协议一致。faults.py 的原始流注入与 SensorFault-Bench 定义一致。测试覆盖仍需强化。
- 从 T1_clean_whole_stream_per_seed.csv 独立重算 ETTh1 的平均 Clean MSE 收益：Naive -0.0289%、Huber -0.1756%、TAFAS-Full +0.4707%、COSA-Full +0.0091%、Naive-indep +0.4533%。合成流 TTA 有 2.33–4.57% 收益，stable 不弱于 drift，不能将收益全归因于真实漂移。
- tables_main.md T2/T3/T4：ETTh1 Frozen 输入损伤约 0.0089；Naive-indep 监督额外 MSE 0.0034（9/9），污染差中差 +0.0008（8/9）；TAFAS-Full/COSA-Full 的效应很弱，其 Both 相对 Frozen 未恶化。Huber 未在该参数配置下稳定降低监督损伤，不等于所有鲁棒损失无效。
- fig2_lrsweep_data.csv：Naive/Naive-indep 的监督风险随学习率增加，但 Clean 性能明显恶化；TAFAS/COSA 的高学习率效应并非单调。不能泛称所有方法存在单调剂量效应。测试扫描仅作诊断，不用于下一轮选择有利测试配置。
- 健康通道差中差在 ETTh1 共享 Huber 为 +0.0002，独立 Naive 和 TAFAS-Full 为零；量级小且共享/独立容量与选参不等，不足以独立确立跨通道传播贡献。
- 从 fig1_both_minus_clean_curves_data.csv 独立复算名义排空后的 COSA-Full 故障通道均值：stable +0.005681、drift +0.002977、ETTh1 约 +7.1e-8。曲线与表一致，但排空定义需修复（见下）。
- 统计上同一数据流只有三个事件，跨三个 checkpoint 重复，合成生成种子仅一个；9 个配对单元不能视作 9 次独立事件；先导效应尚不足以断言显著性。

## 关键问题（按严重性）

1. **高：排空时刻未考虑分块和记忆。** engine.py:64–70 只证明反馈进入方法的时刻；methods.py:206–221 和 308–333 将到期窗口积攒至完整 PAAS 块才更新，含污染的块可能在 e+L-1+H 之后才使用。COSA 的 history（256、272–284、312–321 行）保存到期块的目标均值，最近 K=10 个块供推理，ctx_at_origin 缓存还会进入后续训练。faults.py:phase_ranges 与 test_engine.py:t8 仅按 Recorder 的即时反馈检查，不能证明这两种方法的实际排空。应记录直接污染特征/目标/上下文的最后真实使用时刻，区分历史记忆、排队数据和参数/优化器残留。名义排空后 4H 可能不够，不能把小幅残留直接称为纯参数损伤。
2. **高：协议影响和适配强度未被分离。** 原版复现使用 0.7/0.1/0.2 切分、通道共享 DLinear、H=96/720；统一实验用 Informer split、独立 DLinear、H=24。不能由原版收益更高推断差异由部分反馈造成。需要在同数据/同模型/同 H 下比较严格 Full 与严格 Partial（每步仅已观测标签且不回写），保留原版为非可直接比较的参考。
3. **中：冻结和因果单测虽有但缺少真实运行审计。** tests/test_engine.py 的 t5 只检查签名并重复同输入运行；未真正对评价侧参考进行反事实替换并比较在线轨迹。run_experiments.py:job 未在每次真实运行保存冻结前后哈希/预测哈希和实际更新原点范围。应补充。COSA 的 get_state 仅含模块与 history，足以作当前预测探针但不等于完整可续训状态；predict_with_state 会写 ctx_at_origin，应使用独立 clone 或纯推理路径。
4. **中：COSA 复现验收可补齐。** 官方 ICLR 2026 PDF（https://proceedings.iclr.cc/paper_files/paper/2026/file/2a8ce71baac4c89bf9ff479d8240c7d9-Paper-Conference.pdf）第7页 Table 2 中 DLinear/ETTh1 H96: Baseline 0.4695, COSA-F 0.4574, COSA-P 0.4482；H720: 0.7117, 0.6107, 0.5896。本轮原版脚本启用 POGT/PARTIAL_ADAPT/ADJUST_PRED，需核实对应 COSA-P；本地 H96 0.4595→0.4548，H720 0.7051→0.6772，尤其 H720 未达到论文 P/F 结果，不能认定复现成功。Table 2 的 TAFAS 0.4695→0.4618、0.7117→0.6820 与本轮数值一致（与 TAFAS 原论文对照仍须注明差异）。COSA §3.1 默认逐变量预测，Table 18 有跨变量配置；本轮移植的 M-to-M 版本需注明。官方论文可绕过 OpenReview 人机验证。
5. **中：模型和数据覆盖不足。** 逐通道 DLinear 的结构限制直接跨变量交互；逐窗口归一化后又反归一化，不能直接断言恒定偏置被吸收。需要显式跨变量 iTransformer 和另一真实数据集 Weather；先确认 Clean 适配有益再看污染。原始预测和参考未上传，不能独立从预测重算全部风险。Raw 文件 hash 只能验证取得的文件，不能代替实际证据。

## 研究决策

保留固定研究定位，暂不将跨通道、恢复写成贡献。RQ1 证据有但量级和实际意义未达到进入新算法阶段的门槛；RQ2 弱；RQ3 尚未严格证实。下一轮优先修复排空和反馈协议、拓展代表性 Clean 验证并在预定配置上做配对污染实验。新的执行指令单独位于 ../26121102_动机深化验证/指令.md。
