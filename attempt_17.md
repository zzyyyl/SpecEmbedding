# A17：固定 query batch，增加自然候选负例预算

## 当前状态与结果

状态：**训练中，暂无最终结果**。正式入口已完成数据、验证索引导入和本轮parent重编码，
当前为 `alignment42: running`。独立CPU完成审计等待器已绑定原入口与trainer并核验，
尚未完成最终选优、完成审计或晋升判断。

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
`/data1/${USER}/papers/2605.19752v1_MSAlign.pdf`。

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
完整耗时与显存轨迹见 `resources/`，当前仍保持18,000 MiB门槛。
利用率只记录、30秒轮询、连续120秒及最终复查保持；后续按完整轮实测校准，不因等待而
缩减query/batch或转CPU。每卡最多一个本项目GPU阶段。

固定候选元数据和验证图缓存在构造指纹不变时只读复用；32负例输入回执与运行配置已重新生成。
学习embedding每轮重新编码；不扩大未经测量的LRU，不复用旧16负例运行回执。
构造参数变化时缓存必须失效并重建。固定独立源码为 `e09534a`，
位于 `/data1/${USER}/repos/SpecEmbedding-opt-a17-20260911`；
可写缓存/临时文件使用外部项目根的 `runtime/a17_20260911/`。

## 验收标准与决定

按既定完整验证Top-1优先、MRR次序选出同一checkpoint，再完成全量轨迹、输入、排名及权重审计。
最终比较必须采用本次运行 `baseline_validation/metrics.json` 中重新编码的A04指标，
不直接拿其它run的对照数字代替。保留既定各Top-k 0.2个百分点、MRR 0.002容差：至少一项
Top-k超过改善容差、且任何指标均无超过容差的退步，才进入incumbent复核；这不是显著性检验。
不因诊断概率或训练CE下降而晋升。若其它分支已晋升，还须报告相对当前incumbent的同协议比较。

本轮优先于缺少本地性能证据的A11/A14/A15；独立占用GPU0，A16的GPU1流程保持。
若资源或实际计算成本不合适，记录依据并延后，不自动缩减训练。
当前决定：**继续既定训练，尚未完成最终选优、审计或晋升判断**。

## 统计文件与日志

实际运行根：`/data1/${USER}/SpecEmbedding/experiments/massspecgym_v15_opt_a17_20260911_topk256/`。
以下相对路径均以该根为基准；标注“待生成”的路径不代表已有工件。

| 内容 | 路径 |
| --- | --- |
| 配置、输入、阶段命令及实时状态 | `runtime_params.yaml`、`inputs_and_commands.json`、`status.json`、`runner.log` |
| 最佳epoch、完整轨迹与checkpoint指纹 | `alignment42_topk256/alignment_selection.json`（待生成） |
| 本轮重新编码的parent指标 | `baseline_validation/metrics.json` |
| 训练日志 | `alignment42_topk256/align_train.log` |
| 耗时、显存与样本计数 | `alignment42_topk256/resources/` |
| 验证分数与自然负例轨迹 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 当前最佳权重，尚非最终选优 | `alignment42_topk256/best_model_stage2.pth` |
| 独立完成审计及最终决定 | 审计目标为外部项目根下 `audits/optimization_a17_20260911/receipt.json`（待生成）；决定文件尚未生成，完成后回填 |

外部项目根 `/data1/${USER}/SpecEmbedding/` 下的准备与诊断证据集中于：

- `audits/optimization_a17_a04_20260911/`：全量预检、输入绑定、初始资源估计及配置命令。
- `audits/optimization_a17_slot_queue_20260911/`：单次派发、真实进程/环境核验与阶段衔接回执；
  socket为 `/tmp/specembedding-a17-slot-20260911-1010/tmux.sock`，session `slot`、pane `%0`。
- `audits/optimization_a17_completion_queue_20260911/`：`manifest.json`、`launch.json` 与
  `runtime_verification.json` 记录独立CPU完成审计等待器；仅在原入口/trainer成功结束且
  全部阶段完成后审计一次，不自动重试或晋升。
- `audits/optimization_a17_training_checks_20260911/corrected/receipt.json`：实际32负例合成训练及审计检查。
  初次夹具错误共用baseline selection，被审计拒绝；修正夹具后通过，生产训练及审计未放宽，
  原始 `initial/` 工件保留。
- `audits/negative_budget_gap_20260911/receipt.json` 与 `verification.json`：全量预算诊断及独立复核。

完整运行轨迹保留在原始工件中，本卡不追加逐epoch记录。
