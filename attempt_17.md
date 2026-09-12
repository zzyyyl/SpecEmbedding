# A17：固定 query batch，增加自然候选负例预算

## 最佳结果与决定

状态：**已完成，未晋升，保留A12**。训练共16轮，按原patience5早停；
按既定Top-1优先、MRR破同分选中epoch11，完整训练与独立完成审计通过。

以下为MassSpecGym v1.5、Mass自然候选、二维身份、seed42、19,423条有效验证query结果。
各指标来自同一选中checkpoint；比较值取本次运行重新编码的A04，不混用其他run或epoch。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮A04对照 | 17.1446 | 39.7982 | 53.1226 | 66.7611 | 0.286703 |
| A17选中模型（epoch11） | 15.1882 | 36.5443 | 52.4378 | 64.3207 | 0.266084 |

五项均退步超容差，全部Pareto候选未通过，未晋升，保留A12。增加到32个自然负例没有带来整体改善，本配置停止扩大预算；不能推断更多负例普遍无效。决定目录的incumbent_context.json仅为A12跨run背景，不代替fresh A04比较。

晋升沿用各Top-k 0.2个百分点、MRR 0.002的原容差与整体改善规则，未因局部收益放宽。
这是单seed验证结果，未使用test；反复验证集选模存在选择偏差，不作显著性、泛化或SOTA结论。
累计逐轮同步墙钟4.947小时，含数据加载、训练、验证及保存，
不含准备、排队、parent编码及独立审计；峰值PyTorch allocated约5.630 GiB，详见原始资源文件。

## Parent 与唯一主要假设

固定共同对照为已完成审计的[A04](attempt_4.md) epoch20；从随机初始化训练，
不继承A12/A13/A16的中途权重或未晋升设置。A12仅提供资源释放条件，不提供模型参数。

唯一科学改动是 `train.align.candidate_supervision.negative_count: 16 → 32`：
每条谱图在同一步比较更多不同二维自然负例，可能缩小训练候选目标与完整候选检索的差距。
保留独立谱图塔、GINE分子塔、512维共享嵌入与相似度排名；SpecEmbedding预训练共享结构不修改。

## 依据与不确定性

A04增加自然候选CE后，相对其本轮重新编码的A02对照，完整验证Top-1增加约9.57个百分点，
并通过既定整体晋升规则；这是继续优化候选监督的本地依据，不能证明扩大负例预算必然有效。
[A10](attempt_10.md)改变负例分布虽提高Top-1，却损害Top-10/20，因此本轮保持原均匀二维采样。
A12研究CE权重；本轮继续按预登记固定权重1，独立判断扩大负例预算的效果。

[完整预算诊断D27](analysis/massspecgym_optimization.md#d27固定a04验证分数下的候选预算差距与全量32负例输入)
使用固定A04全部19,423条验证分数，按训练身份采样规则计算反事实子集判别概率：
16/32/64个负例下，正例严格高于所选负例的query平均概率约55.63%/44.04%/33.31%，
完整候选Top-1为17.14%。它说明小子集较容易；这些概率不是训练准确率、新模型成绩、
性能上界或增大预算的收益预测。诊断保留全部query、身份重复与同分边界，并已独立复核。

外部依据为[MSAlign预印本v1，§5.3/Figure 3](https://arxiv.org/html/2605.19752v1#S5.SS3)：
固定query batch128时增加候选负例，其候选对比方法随规模提高。
该消融采用作者另设Formula split及冻结DreaMS/ChemBERTa，只训练投影；本项目使用官方
structure-disjoint划分、训练两塔，不能继承其成绩、增幅或训练成本。原PDF位于
`/data1/zyl/papers/2605.19752v1_MSAlign.pdf`。

## 关键参数与评价口径

- MassSpecGym v1.5，Mass自然候选、二维身份、seed42；完整train 194,119条，
  有效val 19,423条，保留既定六条验证排除。测试集不参与调参。
- query batch128、mass block32、lr1e-4、AdamW/调度/裁剪、原增强、
  100轮上限与patience5均继承A04；原双向in-batch目标与候选CE权重均为1。
- 负例按不同二维身份均匀、无放回采样，再在身份内均匀选源条目；使用
  `min(32, available)`，排除所有正例身份别名，不删query、不forcing、不补造负例。
  扩大负例预算会改变采样和后续增强的随机数消费，不声称逐步轨迹与A04相同。
- 不叠加条件层、谱预测辅助头、结构相似采样或其它未晋升组件。
  训练候选结构暴露的边界继承A04/D06；不能等同于严格未见过所有held-out分子结构。

## 缓存与资源影响

全量候选每query有11–255个不同二维负例；预算16/32对应每轮3,105,854/6,211,188次
负例出现，预算32仅79条query覆盖整个负例池。选择32控制代价，不减少训练query。
准备阶段的完整实际Dataset绑定及首轮采样已与独立诊断核对；正式训练的逐轮计数与
采样重放以本次运行原始工件及完成审计为准。

参数量仍为9,046,985；每batch负图上限由2,048增至4,096，当前反向保留全部负图计算图。
负例出现数接近翻倍，不表示整轮耗时或显存恰好翻倍。A04全部25轮的最大allocated约
3.67 GiB、reserved约8,432 MiB；A17初次空闲显存门槛取18,000 MiB，依据为后者的两倍
加约1,136 MiB。这是初始估计，不是严格上界或OOM保证；本轮已产生GPU资源记录，
完整耗时与显存轨迹见 `resources/`，本次运行使用18,000 MiB门槛。
利用率只记录、30秒轮询、连续120秒及最终复查保持；后续按完整轮实测校准，不因等待而
缩减query/batch或转CPU。每卡最多一个本项目GPU阶段。

固定候选元数据和验证图缓存在构造指纹不变时只读复用；32负例输入回执与运行配置已重新生成。
学习embedding每轮重新编码；不扩大未经测量的LRU，不复用旧16负例运行回执。
构造参数变化时缓存必须失效并重建。固定独立源码为 `e09534a`，
位于 `/data1/zyl/repos/SpecEmbedding-opt-a17-20260911`；
可写缓存/临时文件使用外部项目根的 `runtime/a17_20260911/`。

## 验收标准与决定

按既定完整验证Top-1优先、MRR次序选出同一checkpoint，再完成全量轨迹、输入、排名及权重审计。
最终比较必须采用本次运行 `baseline_validation/metrics.json` 中重新编码的A04指标，
不直接拿其它run的对照数字代替。保留既定各Top-k 0.2个百分点、MRR 0.002容差：至少一项
Top-k超过改善容差、且任何指标均无超过容差的退步，才进入incumbent复核；这不是显著性检验。
不因诊断概率或训练CE下降而晋升。若其它分支已晋升，还须报告相对当前incumbent的同协议比较。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a17_20260911_topk256/`。
以下路径以该根为基准；外部审计路径另注明。

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整轨迹及checkpoint指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的parent指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数及自然负例证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 配置、输入、命令及终态 | `runtime_params.yaml`、`inputs_and_commands.json`、`status.json`、`runner.log` |

固定训练源码：`/data1/zyl/repos/SpecEmbedding-opt-a17-20260911/`，commit `e09534a`。
独立完成审计：[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a17_20260911/receipt.json)，
独立复核见同目录`verification.json`；最终决定：[decision.json](/data1/zyl/SpecEmbedding/audits/optimization_a17_decision_20260912/decision.json)。

以下准备、诊断与衔接路径相对外部项目根`/data1/zyl/SpecEmbedding/`：
全量预检与资源估计：`audits/optimization_a17_a04_20260911/`；预算诊断：`audits/negative_budget_gap_20260911/receipt.json`、同目录`verification.json`。
检查夹具曾错误共用baseline selection，修正后通过；原始`audits/optimization_a17_training_checks_20260911/initial/`与`corrected/receipt.json`保留，生产协议未放宽。
单次部署和完成审计原始回执分别在`audits/optimization_a17_slot_queue_20260911/`、`audits/optimization_a17_completion_queue_20260911/`。
历史检查、修复与完整指纹清单见[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
完整轨迹和原始工件保留，本卡只展示选中结果。
