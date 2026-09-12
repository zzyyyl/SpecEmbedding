# A12：提高自然候选对比损失的相对权重

## 最佳结果与决定

状态：**已完成并晋升为当前incumbent**。训练共27轮，按原patience5早停；
按既定Top-1优先、MRR破同分选中epoch22，完整训练与独立完成审计通过。

以下为MassSpecGym v1.5、Mass自然候选、二维身份、seed42、19,423条有效验证query结果。
各指标来自同一选中checkpoint；比较值取本次运行重新编码的A04，不混用其他run或epoch。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮A04对照 | 17.1446 | 39.7930 | 53.0762 | 66.7611 | 0.286678 |
| A12选中模型（epoch22） | 17.3351 | 40.7301 | 55.6557 | 67.5900 | 0.292534 |

Top-5/10/20改善超过原容差，五项均无超容差退步，已晋升为当前incumbent。Top-1仅提高0.1905个百分点，未达到单项0.2个百分点改善阈值，不能称为Top-1的大幅突破。结果支持本配置下增加候选监督权重，不证明权重2普遍最优；后续组合须另行登记。

晋升沿用各Top-k 0.2个百分点、MRR 0.002的原容差与整体改善规则，未因局部收益放宽。
这是单seed验证结果，未使用test；反复验证集选模存在选择偏差，不作显著性、泛化或SOTA结论。
累计逐轮同步墙钟5.284小时，含数据加载、训练、验证及保存，
不含准备、排队、parent编码及独立审计；峰值PyTorch allocated约3.665 GiB，详见原始资源文件。

## 假设与唯一主要改动

将候选CE相对双向in-batch对比损失的权重由1提高至2，可能使训练更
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
结构相似负例等未晋升设置。与并行尝试独立比较，未来组合须另行登记。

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

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/`。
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

固定训练源码：`/data1/zyl/repos/SpecEmbedding-opt-a12-parallel-20260911/`，commit `e4b6ca5`。
独立完成审计：[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a12_20260911/receipt.json)，
独立复核见同目录`verification.json`；最终决定：[decision.json](/data1/zyl/SpecEmbedding/audits/optimization_a12_a13_decisions_20260911/decision.json)（`decisions.a12`）。

以下准备、诊断与衔接路径相对外部项目根`/data1/zyl/SpecEmbedding/`：
全量预检与隔离回执：`audits/optimization_a12_parallel_a04_20260911/`、`audits/optimization_a12_parallel_launch_20260911/`。
单次部署和完成审计原始回执分别在`audits/optimization_a12_parallel_launch_20260911/`、`audits/optimization_a12_completion_queue_20260911/`。
历史检查、修复与完整指纹清单见[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
完整轨迹和原始工件保留，本卡只展示选中结果。
