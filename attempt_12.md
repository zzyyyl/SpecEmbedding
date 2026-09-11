# A12：提高自然候选对比损失的相对权重

- 状态：**已完成独立审计，已晋升为当前 incumbent**。最终结果与决定见下文。
- 唯一主要假设：将候选CE相对双向in-batch对比损失的权重由1提高至2，可能使训练更
  重视同一自然候选池中的结构区分，改善完整验证Top-k/MRR。

## 依据与固定改动

本地A04增加候选CE后已通过完整审计并晋升；这支持研究候选监督，但不证明进一步提高
权重必然有效。[MSAlign预印本v1，§5.3](https://arxiv.org/html/2605.19752v1#S5.SS3)
比较候选与in-batch对比目标，为目标选择提供依据；其冻结外部编码器、数据划分和配置
不同，不能作为本轮权重或预期收益的实验证据。

优先级理由：A04完整审计相对其基线的Top-1提高9.5711个百分点、MRR提高0.10505，
各项Top-k均改善（原始来源：`audits/optimization_a04_20260910_r2/receipt.json`）；
这是现有待试方向中最直接的本地收益证据，但尚不能证明权重2优于1。MSAlign v1
§5.3 Table 4在另设Formula-based split上报告in-batch与candidate目标R@1分别
29.5%/53.83%，只支持方向，不能套用增幅或改成本地划分。模型参数和编码预算不增加，
因此先于无本地瓶颈证据的结构改造。反证包括更强梯度可能加剧裁剪、过拟合或牺牲Top-k；
完整审计不晋升则记录失败，不自动继续加权扫描。

[MS-MOLE预印本v1](https://arxiv.org/html/2602.16507v1)讨论指纹预测与正确分子检索之间
的取舍，提醒不能用指纹准确度替代检索验收。指纹辅助预测继续保留为待研究方向；本轮
只调整已存在的检索监督比重。完整研究边界见[研究索引R10](analysis/massspecgym_optimization.md#r10候选监督权重与辅助指纹目标的取舍)。

固定目标为 `L = L_inbatch + 2.0 * L_candidate`，只把
`train.align.candidate_supervision.loss_weight`从`1.0`改为`2.0`。
`L_inbatch`保留原双向、多正例定义，`L_candidate`保留原每query候选CE及归约方式。
余弦嵌入、温度/可学习缩放、二维正负身份、无可用负例query的处理均继承parent。
本轮不同时改变损失形式、负例数、采样分布、学习率或梯度裁剪，也不扫描多个权重值。

## Parent与训练范围

Parent固定为已完成独立审计的A04 epoch20，不依赖A10/A11中途或未来成绩。生成配置
时核验A04候选CE权重为1.0、均匀CE16采样和原始两塔构造；只改变权重，不叠加A10
困难负例等未晋升设置。与并行尝试独立比较，未来组合须另行登记。

从随机初始化完整训练，parent checkpoint只用于fresh完整验证比较。继承A04的GINE、
原谱图均值汇聚、原Q/K配置、均匀采样及模型的其余构造参数。
保留seed42、batch128、质量block32、学习率1e-4、CE16、100轮上限/patience5、原增强、
优化器、调度及裁剪。SpecEmbedding质谱预训练共享结构保持原样。

MassSpecGym v1.5全部194,119条train、既定六条排除后的19,423条val、自然候选及二维
身份协议不变；不提供真值分子式、不引入外部样本、不用test选择参数或提前扩seed矩阵。
每轮完整重编码验证候选，沿用Top-1/MRR选优和Top-k Pareto保留规则。

## 缓存与资源

损失权重不改变tokenizer、规范图、Morgan或候选组的构造；校验来源后复用有效的固定
输入缓存，不删除活跃任务引用的文件。新run须重新生成包含权重2.0的候选监督输入回执、
运行manifest和checkpoint配置；旧权重的配置回执不能当作本轮已验证输入。
学习embedding随新权重重新编码。数据、临时文件和工件均在外部项目存储根。

本改动不新增模型参数、输入张量或候选编码次数；实际显存和整轮时间仍按每轮资源记录
核验。权重改变会影响梯度及裁剪，不能按总训练loss的绝对数值与parent直接判断优劣。
实际运行使用独立固定源码、配置和可写缓存，物理GPU0映射为进程内cuda:0；
GPU准入为10,000 MiB、连续120秒及派发前复查。隔离不保证算力独占。

## 准备与验收

先核验现有图塔及图+指纹训练路径都使用显式权重，再检查权重2.0下的独立损失/梯度、
实际优化器更新、完整query计数、配置传递与保存重载。关闭改动时保持原权重1.0行为。
独立完成审计须确认实际训练和选中checkpoint的权重均为2.0，并保留parent模型的原配置
用于baseline重编码。最终绑定后执行真实全量输入预检，使用新的固定源码和输出目录。

完整训练与独立审计后按既定整体晋升规则判断Top-1/5/10/20与MRR，逐轮核验全量query、
负例来源、选优及资源成本。未晋升则在attempts.md加删除线并保留原因；单次结果不
推广为候选权重的一般最优值，也不代替同协议SOTA与稳定性验收。

## 最终结果与决定

完整训练及独立审计完成，按预设“验证Top-1优先、MRR破同分”选中 **epoch 22**。
下表五项结果均来自该同一 checkpoint；比较列来自本次运行重新编码的 A04 epoch20，
不复用历史表格或其他运行的 parent 数字。口径为 **MassSpecGym v1.5、Mass自然候选、
二维InChIKey、完整有效验证集19,423条、seed42**，使用已固定的无效图排除与候选顺序，
排名沿用torchmetrics 1.8.2的CPU降序argsort口径；不是测试集结果。

| 指标 | 本轮重新编码 A04 | A12 epoch 22 | 相对 parent |
| --- | ---: | ---: | ---: |
| Top-1 | 17.1446% | 17.3351% | +0.1905 个百分点 |
| Top-5 | 39.7930% | 40.7301% | +0.9370 个百分点 |
| Top-10 | 53.0762% | 55.6557% | +2.5794 个百分点 |
| Top-20 | 66.7611% | 67.5900% | +0.8289 个百分点 |
| MRR | 0.286678 | 0.292534 | +0.005856 |

**决定：晋升A12。** 依既定规则，Top-5/10/20的改善超过各0.2个百分点容差，五项均无
超容差退步，全部已审计Pareto候选的复核也支持此决定。Top-1仅提高0.1905个百分点，
未达到单项0.2个百分点改善阈值；不能将本轮描述为Top-1的大幅突破。保留这一已验证
配置供后续比较；A16/A17仍按已冻结的A04对照独立执行，组合改动需另行登记。

既定验收容差为各Top-k 0.2个百分点、MRR 0.002；它们是工程比较标准，不是统计显著性。
审计核验全部训练query计数、候选采样、选优绑定和保存分数；独立复核严格重载checkpoint
并检查工件指纹，最终决定未使用test。本轮不足以证明跨seed稳定性或同协议SOTA达标。

固定训练源码为 `/data1/${USER}/repos/SpecEmbedding-opt-a12-parallel-20260911/`，commit
`e4b6ca5672d5741285cd62bde4d8693cea42101f`；可写运行缓存为外部根下的
`runtime/a12_parallel_20260911/`。模型参数量为9,046,985。

## 工件与完整轨迹

外部项目根为 `/data1/${USER}/SpecEmbedding`；以下 `RUN` 指实际运行根
`experiments/massspecgym_v15_opt_a12_20260911_topk256/`，其余路径相对该外部根。

- 配置与输入：`RUN/inputs_and_commands.json`、`RUN/runtime_params.yaml`。
- 选优与模型：`RUN/alignment42_topk256/alignment_selection.json`、`best_model_stage2.pth`（同目录）。
- 本轮重新编码的 parent：`RUN/baseline_validation/metrics.json`。
- 完整训练日志：`RUN/alignment42_topk256/align_train.log`。
- 逐轮完整统计、分数与采样：`RUN/alignment42_topk256/validation_retrieval/`、`candidate_training/`（同目录）。
- 实际资源：`RUN/alignment42_topk256/resources/`。
- 运行阶段：`RUN/status.json`、`RUN/runner.log`。
- 完成审计：`audits/optimization_a12_20260911/receipt.json`、`verification.json`（同目录）。
- 最终决定：`audits/optimization_a12_a13_decisions_20260911/decision.json`，键 `decisions.a12`。
- 全量预检与运行隔离：`audits/optimization_a12_parallel_a04_20260911/`、`audits/optimization_a12_parallel_launch_20260911/`。
- 完成审计等待与原始回执：`audits/optimization_a12_completion_queue_20260911/`。

选中checkpoint SHA-256：`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
审计和选择文件的指纹由上述决定文件集中绑定；原始统计和日志全部保留。
历史组件、基础设施修正与回执索引见[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)，
不在本卡复述运行经过。
