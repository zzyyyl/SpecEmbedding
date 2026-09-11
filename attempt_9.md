# A09：GINE分子表示加入固定指纹残差

## 最佳结果与决定

状态：**已完成，未晋升**。训练共 16 轮，按原 patience5 早停；既定 Top-1 优先、MRR 次序选优选中 epoch11。完整训练及独立完成审计均通过。

以下为 MassSpecGym v1.5、Mass 自然候选、seed42、19,423 条有效验证 query 的二维身份结果。
各指标来自同一选中 checkpoint；比较值取本次运行重新编码的 A04，不混用其他运行的对照值。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮 A04 对照 | 17.1446 | 39.8033 | 53.1432 | 66.7611 | 0.286727 |
| A09 选中模型（epoch11） | 15.1676 | 28.1573 | 36.4877 | 48.5661 | 0.225563 |

各项指标均低于 A04，全部保留候选未达晋升标准，保留 A04；该结果不能单独证明分支支配或嵌入塌缩。
独立审计覆盖全轮样本、自然负例重放、保存排名、选优及权重关联；晋升沿用各 Top-k 0.2 个百分点、MRR 0.002 的原容差与整体改善规则。这是单 seed 验证结果，未运行 test，不作普遍有效性或 SOTA 结论。

## 假设与依据

保留GINE，在分子表示上加入固定Morgan指纹的可学习残差，检验图与指纹的互补信息；
不同时改变谱图塔、损失、batch或负例预算。

## 依据与边界

[完整验证排名诊断D21](analysis/massspecgym_optimization.md#d21a04与a06完整验证排名的交集诊断)
显示已完成A04与A06的命中集合有差异，但A06整体较弱；交集不能直接证明融合有效。
[FP-GNN原文](https://academic.oup.com/bib/article/23/6/bbac408/6702671)结合图与混合指纹，
[Chemprop原文](https://pubs.acs.org/doi/10.1021/acs.jcim.9b00237)分析加入固定分子特征的收益
和退步。这些研究针对分子性质预测，不是本地MassSpecGym检索的统一复现。

本轮只用已有Morgan radius2、2048位、无手性输入和原GINE，不复制外部完整模型、混合
指纹、性质预测头或预训练权重。核心仍是独立谱图塔与分子塔映射到共享空间，对比学习并
按归一化嵌入相似度检索；分子塔不依赖当前谱图或候选列表上下文。

## 模型与Parent

在GINE池化与规模特征融合后的128维表示上加
`Linear(2048,256) → LayerNorm → GELU → Linear(256,128)`，再进入原投影头。
末层权重和bias为0，构造隔离RNG，不增加dropout或门控；分支增加557,952参数，
零残差起点不保证优化收益。实际parent为已审计A04，A08未晋升，因此没有继承Q/K归一化；
从随机初始化训练，parent权重只作重新编码的比较。

固定seed42、194,119条train、既定6项排除后的19,423条val、v1.5 Mass自然候选与二维标签、
无forcing；继承batch128、质量block32、学习率1e-4、原温度/调度与增强、CE16/权重1、
100轮上限及patience5。完整验证Top-1/MRR选优与Pareto规则不变，不用test选择结构。

## 输入、缓存与存储

指纹对应原始候选分子，已有图增强仍只作用于图视图，参数不变；不因图扰动而生成新
指纹，也不因指纹相同而合并二维身份或候选。训练目标与自然负例均必须附带各自指纹，
验证候选按原完整顺序绑定，不能从正例标签、当前谱图或另一个分子的行号代取特征。

已有固定图和Morgan缓存构造参数不变，核验来源与全量行映射后复用；不复用已学习的
embedding。新增组合输入须分别绑定图/指纹来源、完整query及候选行号，真实构造变化
才使对应缓存失效，保留活跃任务引用。全部新工件、缓存与临时数据仍在外部项目存储根。

实现需保留训练负例分块，新增指纹只按当前batch取出，不把全部候选float32指纹搬上GPU。
batch128与最多16负例时，原始FP输入张量最多约17 MiB；这是张量预算，不包括激活、
优化器、图和其它模型开销，不作为实测显存或提速结论。完整模型成本以本轮资源文件为准；启动遵守显式cuda:N、GPU0/1等待、不回退CPU及不缩减训练数据的规则。

## 验收与来源说明

组件检查覆盖继承权重/RNG、零残差输出、分支与两塔梯度、图/指纹行绑定、排列和分块、
严格重载及缺失输入拒绝；正式输入与审计还核对全样本、自然负例和完整排名。
A08完成审计后才绑定A04，最终预检与固定配置通过。

运行配置由源params经CLI展开，二者SHA分别记录；一次辅助核验误拿源params的SHA检查runtime，
修正辅助脚本后通过，未修改实际runtime或重启训练。诊断保留在
[核验修复记录](/data1/zyl/SpecEmbedding/audits/optimization_a09_completion_queue_20260911/verification_probe_v1_diagnosis.json)。
同分敏感性分析见[诊断D25](analysis/massspecgym_optimization.md#d25a09前九轮完整验证分数与同分敏感性)，完整成绩与最终决定以上述选中结果和完成审计为准。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a09_20260910_topk256/`。以下相对路径均以该根为基准：

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整指标轨迹及 checkpoint 指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的 parent 指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数与自然负例重放证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 输入、阶段命令与终态 | `inputs_and_commands.json`、`status.json` |

固定训练源码：`ef2526d`。独立完成审计：
[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a09_20260911/receipt.json)，另行复核见同目录 `verification.json`。

完整逐轮信息保留在上述工件中；本卡只展示选中结果。历史准备、修复与指纹清单见
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
