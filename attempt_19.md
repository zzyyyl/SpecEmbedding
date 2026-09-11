# A19：在自然候选监督下保留完整分子图

## 当前状态

**训练中，暂无最终结果。** 原单次队列已接续固定源码的正式入口，数据与验证索引导入、
parent重编码和GPU0准入已完成，实际alignment训练身份、设备与完整样本计数已核验。
继续使用已预检的`--no-alignment-mol-augmentation`；唯一CPU完成审计队列已部署并核验，
等待原训练正常结束。尚未完成最终选优、完成审计或晋升决定。

## Parent、假设与优先级

Parent固定为已完成审计并晋升的[A12](attempt_12.md) epoch22。本轮随机初始化，parent
权重只用于本轮fresh完整验证比较；不继承A17的32负例或A18的30轮日程。
唯一科学改动是将`augmentation.node_drop_rate`与`edge_mask_rate`由0.1同时置零。
假设是：在自然候选CE直接区分质量邻近结构时，保留正例及负例的完整拓扑可能减少
训练视图的信息损失，改善Top-k/MRR。两项归零共同表示关闭既有图扰动，不扫描强度。

本地依据与反证：

- [D04](analysis/massspecgym_optimization.md#d04图扰动与多正例损失下界的完整训练输入诊断)
  已检查全部194,119条train与25,046个唯一SMILES：约一半query的图会改变，固定seed
  输入诊断还发现单向边；这是已有输入证据，不是新发现或收益证明。
- 当前`CandidateAlignDataset`把与正例相同的图扰动应用于自然负例；A04的候选CE带来
  已审计改善，A12进一步提高该监督权重。因此需要检验的训练目标与A03时不同。
  A12审计为外部项目根下`audits/optimization_a12_20260911/receipt.json`，其结果与
  最终决定见parent卡；代码依据为`SpecEmbedding/data/datasets_candidates.py`和
  `datasets_align.py`的实际增强路径。
- [A03](analysis/massspecgym_optimization.md#a03关闭训练分子图扰动保留谱图增强)
  在尚无候选CE的A02上关闭增强，Top-5退步0.7259个百分点，未晋升。这是直接反证，
  不能宣称完整图普遍更好；本轮只检验候选监督条件下的交互，失败后不自动扫增强率。

外部依据只用于限定假设：[JESTR v2 §2.2–2.3、Table 2B](https://arxiv.org/html/2411.14464v2)
把谱图与分子视为配对视图，候选正则化具有检索消融依据，但它没有给出本轮删点/删边
开关的直接消融；其Formula候选、数据集及损失也不同，不能套用成绩。
[MolCLR预印本v2，Figure 2(a–b)](https://arxiv.org/pdf/2102.10056v2)
报告增强组合具有任务差异，而其监督分子属性任务整体受益于增强；这同时支持谨慎选择
扰动与保留反证，不能推出MassSpecGym应关闭增强。这里引用该预印本具体版本的结果。

上述准确版本PDF已保存至`/data1/${USER}/papers/2411.14464v2_JESTR.pdf`与
`2102.10056v2_MolCLR.pdf`（同目录），相邻`.source.json`保存来源及SHA-256。
MolCLR的位置按实际PDF核对为Figure 2(a–b)，不沿用HTML转换页中的不同表编号。
本地输入诊断与A03反证的原始来源分别为外部项目根下
`audits/graph_augmentation_20260909/receipt.json`和`audits/optimization_a03_20260909/receipt.json`。

优先于A11/A14/A15的原因是干预直接作用于已有效的候选监督输入，复用已实现的开关，
不增加模型参数或候选数；证据仍弱于A04本身的已确认收益，不预设提升幅度。
A19在A17正常结束后接续GPU0资源等待，A17仅为资源依赖，不提供模型参数。

## 固定参数与评价

保持A12两塔及共享对比嵌入、模型参数9,046,985、seed42、batch128、mass block32、
均匀自然负例16、候选CE权重2、lr1e-4、AdamW/weight_decay1e-4、100轮上限、余弦
T_max100、patience5及原梯度裁剪。谱图增强及概率0.5保持，网络dropout保持。
初始权重和初始化RNG须一致；删图分支不再消耗同样的Torch随机数，因此不宣称逐步
dropout、worker增强或整条随机轨迹相同。原SpecEmbedding预训练结构不修改。

MassSpecGym v1.5全部194,119条train、保留六条排除后的19,423条val；Mass自然候选、
二维身份、无效图排除与排名口径不变。每轮完整训练及完整候选重编码，以Top-1优先、
MRR破同分选checkpoint，保留Top-k/MRR Pareto候选。test不参与调参，seed矩阵后置。

## 缓存、资源与启动条件

固定图缓存存的是未增强规范图，tokenizer和构图参数均不变；校验来源和只读打开后
可复用。训练图的修改始终作用于副本，不缓存扰动后视图；学习embedding每轮重算。
新运行必须保存归零的增强配置和全量输入指纹。构造参数或来源变化时停用相应旧缓存
并重建，不删除仍被A17/A18引用的工件；可写缓存及临时文件使用独立外部runtime根。

完整图保留更多节点/边，不预设提速。忽略极小图的保底分支时，原增强平均保留节点
比例约0.95、有向边比例约0.8645；归零后图张量量级可能增加约5%/16%，这不是显存
线性模型或实测峰值。以A12完整资源记录的最大保留显存为参考，初始空闲门槛设为
12,000 MiB，来自未激活预设`full_graph_candidate_gpu`；利用率仅记录、30秒轮询、
连续120秒和最终复查不变。实际GPU峰值、完整计数和耗时由本轮资源记录核验。

正式部署须冻结独立worktree/commit、配置与私有环境，确认A17原runner/trainer成功
退出且全部阶段完成，GPU0没有本项目其它阶段，再通过显存准入单次启动。每个GPU
阶段重新等待，物理GPU0的UUID映射为显式cuda:0。预检失败先保留工件排查，不重复
派发、删锁、缩减数据或回退CPU；若A17失败则暂停接续处理，不能按资源释放当成功。

## 验收与决定

全量预检核对实际入口仅两项科学配置变化、parent权重来源、初始模型一致、所有query
绑定与负例采样；并用真实训练图验证归零后正负图张量保持完整，谱图增强配置未变。
完成后审计全轨迹、实际样本数、选优绑定和本次fresh A12比较。

至少一项Top-k改善超过0.2个百分点，任一Top-k不退步超过0.2个百分点且MRR不退步
超过0.002，才进入晋升复核；容差不是显著性标准。如其它分支已晋升，补当前incumbent
同协议比较；不拼接不同epoch最高值，不将单seed验证结果作为同协议SOTA结论。
当前决定为**继续既定训练，完成后审计与比较，暂无最终结果**；未晋升则按规则保留删除线及失败原因。

## 工件入口

外部项目根为`/data1/${USER}/SpecEmbedding`。预检、队列及RUN入口文件已生成；
parent评价和训练日志已生成，最终选优与完成审计仍待：

| 工件 | 路径 |
| --- | --- |
| 预检 | `audits/optimization_a19_a12_20260911/` |
| 实际单次接续队列 | `audits/optimization_a19_slot_queue_20260911/` |
| 实际运行根RUN | `experiments/massspecgym_v15_opt_a19_20260911_topk256/`；`status.json`、`inputs_and_commands.json`、`runtime_params.yaml`已生成 |
| 最终选优（待生成） | `RUN/alignment42_topk256/alignment_selection.json` |
| 本轮重新编码parent | `RUN/baseline_validation/metrics.json` |
| 实际训练日志 | `RUN/alignment42_topk256/align_train.log` |
| 完整分数、采样与资源 | `RUN/alignment42_topk256/validation_retrieval/`、`candidate_training/`、`resources/`（同目录） |
| 实际CPU完成审计队列 | `audits/optimization_a19_completion_queue_20260911/` |
| 完成审计与决定 | 计划审计`audits/optimization_a19_20260911/receipt.json`、`verification.json`；均尚未生成，决定待完成审计后记录 |

私有缓存为`runtime/a19_20260911/`，固定源码为
`/data1/${USER}/repos/SpecEmbedding-opt-a19-20260911/`、commit `eed9426`。
预检目录的`receipt.json`、`preflight.json`、`dataset_binding.json`和
`augmentation_check.json`记录完整输入、实际配置、全query采样及图张量检查。
图检查覆盖每个唯一训练目标的增强函数及分散实际Dataset正负图，不能称为训练worker
全部随机轨迹重放；准确覆盖范围由回执注明。`resource_assessment.json`区分预估与实测。

队列的`manifest.json`、`launch.json`、`claim.json`、`status.json`及`verification.json`
记录单次部署与独立复核；原队列已移交给正式入口。独立socket为
`/tmp/specembedding-a19-slot-20260911-1010/tmux.sock`，session `slot`、pane `%0`。
派发后的实际阶段以RUN的状态与进程为准，不根据旧等待器状态字段推断模型是否运行。
完整预检与队列指纹集中于[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)第11节。
CPU完成审计队列的`manifest.json`、`launch.json`和`runtime_verification.json`记录原
runner/trainer身份、私有外部环境与固定输入；独立socket为
`/tmp/specembedding-a19-completion-20260911-1010/tmux.sock`，session `audit`、pane `%0`。
准备模板中一处历史SHA常量替换错误已按原始工件修正，未修改训练；原脚本与修复回执
保存在`audits/optimization_a19_completion_prepare_fix_20260912/`。
完整原始轨迹保留在上述工件中，本卡不记录逐epoch流水账。
