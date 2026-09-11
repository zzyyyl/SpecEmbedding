# A13：用加合物类型条件化谱图峰表示

- 状态：**已完成独立审计，未晋升**。本配置停止继续推进，最终结果与决定见下文。
- 唯一主要假设：显式提供观测加合物类型，并在谱图峰表示上做小型条件仿射变换，可能
  帮助同一个谱图塔处理不同离子形式，改善完整验证Top-k/MRR。

## 依据与固定改动

A04的Tokenizer已把母离子m/z作为首token，但输出和谱图塔入口均没有独立adduct字段。
完整train/val输入审计D14记录两种已知类型且字段完整，支持先研究这个可用输入；
组间成绩差异本身不能证明加入元数据有效。

[MSAlign v1附录B](https://arxiv.org/html/2605.19752v1#A2)研究加合物与碰撞能量编码，
Table 8采用另设formula split，不把其增益转移到本地官方structure-disjoint划分。
[FiLM（AAAI 2018）](https://ojs.aaai.org/index.php/AAAI/article/view/11671)研究条件仿射
变换；本轮借鉴其结构，不是视觉推理模型复现，也没有已知的本地质谱收益。

优先级理由：D14完整输入审计确认194,119条train和19,423条有效val的adduct均可用，
无未知类型；A04谱图塔未显式接收该字段。MSAlign v1 Table 8的仅adduct与无元数据
R@1为52.38%/51.67%，增幅仅0.71个百分点，不把两种元数据的联合增益归给adduct。
这提供有限外部消融支持，低于A12的直接本地证据，但高于未定位瓶颈的通用结构改造。
输入审计来源为`audits/query_metadata_a04_e020_20260910/receipt.json`；分组成绩受组成
混杂，不能证明FiLM收益。仅新增2,048参数和字段查表，仍需实测整轮时间与显存；若
完整结果不晋升则停止这一配置，不擅自增加碰撞能量或更复杂专家网络。

只在现有峰embedding之后、第一层Transformer之前，对每个有效token使用
`h' = h * (1 + gamma[a]) + beta[a]`，包括母离子token；之后沿用parent的Transformer、
原均值汇聚、decoder与共享空间投影。两张参数表均零初始化，初始为恒等
变换且不消耗额外随机数；在继承宽度512时新增2×2×512＝2,048个参数。

固定词表顺序为`[M+H]+`、`[M+Na]+`，未知/缺失使用显式ID 2并固定为恒等变换，不增加
第三组可学习参数；所有未知来源和数量单独记录，不丢query，不从SMILES/候选/真值
推断加合物。若实际train出现与已审计输入不符的字段或顺序，先排查来源。
未提供adduct张量或出现非法ID应拒绝，不能默认为某个已知类型。

不同时加入碰撞能量、仪器编码、额外token、母离子质量换算、专家模型或辅助损失。
分子塔仍独立编码候选，最终只比较两塔归一化嵌入；SpecEmbedding预训练共享结构不改。

## Parent、训练与验收

Parent固定为已审计A04 epoch20，继承原两塔、均匀CE16采样和权重1；只新增此条件层
与观测输入。未继承A12的候选权重调整。
从随机初始化完整训练，parent checkpoint仅用于fresh完整验证比较。

固定seed42、batch128、质量block32、CE16、学习率1e-4、100轮上限/patience5，保留
原增强、优化器、调度和裁剪。MassSpecGym v1.5全部194,119条train、既定六条排除后的
19,423条val、Mass自然候选与二维身份不变；不提供真值分子式，不用test选参数。

实现验收包括恒等初始化下原权重/RNG及输出、已知类型的调制与梯度、未知恒等/零梯度、
padding、排列、分块、严格重载及缺失输入拒绝；正式训练/验证与完成审计须逐query绑定
加合物并核验全量计数。最终按既定整体Top-k/MRR晋升规则判断；加合物分组只作描述，
不替代整体验收。未晋升的索引条目加删除线并保留结果。

## 缓存、来源与资源

新建带源数据/映射/构造代码指纹的谱图元数据输入，按原始query索引绑定adduct ID，
准备目录在`/data1/${USER}/SpecEmbedding/spectrum_metadata_cache/`。保留原峰token数值
和顺序，不能把没有adduct来源的旧完整输入回执当作本轮已验证输入。固定图、Morgan、
候选索引及数值未变的峰token载荷可核验后复用；涉及新字段的组合输入需新版本及回执。
权重改变后全部学习embedding重新编码，不复用前轮学习表示。

元数据构造或映射变化时停用失效版本，确认无活跃引用后按既有授权清理载荷并保留审计
记录。当前活跃源码和缓存不修改。新层不增加候选图编码数量；GPU峰值、耗时和门槛在
实际准备中评估，不能以参数少宣称实测零成本。实际使用物理GPU1映射进程内cuda:0，准入为10,000 MiB、连续120秒及派发前复查。
固定源码、配置和可写目录独立，隔离不保证算力独占。

## 最终结果与决定

完整训练及独立审计完成，按预设“验证Top-1优先、MRR破同分”选中 **epoch 16**。
下表五项结果均来自该同一 checkpoint；比较列来自本次运行重新编码的 A04 epoch20，
不复用历史表格或其他运行的 parent 数字。口径为 **MassSpecGym v1.5、Mass自然候选、
二维InChIKey、完整有效验证集19,423条、seed42**，使用已固定的无效图排除与候选顺序，
排名沿用torchmetrics 1.8.2的CPU降序argsort口径；不是测试集结果。

| 指标 | 本轮重新编码 A04 | A13 epoch 16 | 相对 parent |
| --- | ---: | ---: | ---: |
| Top-1 | 17.1446% | 16.2333% | -0.9113 个百分点 |
| Top-5 | 39.7982% | 38.6706% | -1.1275 个百分点 |
| Top-10 | 53.0968% | 51.5883% | -1.5085 个百分点 |
| Top-20 | 66.7611% | 63.8212% | -2.9398 个百分点 |
| MRR | 0.286681 | 0.277676 | -0.009005 |

**决定：不晋升A13。** 选中模型的五项指标均比本轮A04对照下降超过既定容差；其余
已审计Pareto候选也没有通过整体改善规则。本配置停止继续推进，索引保留删除线。
结论限于此条件层位置、初始化、配置与seed，不能推断所有加合物条件化方式都无效；
A16辅助头的观测条件输入是另一项已独立登记的假设。

既定验收容差为各Top-k 0.2个百分点、MRR 0.002；它们是工程比较标准，不是统计显著性。
审计核验全部训练query计数、候选采样、选优绑定和保存分数；独立复核严格重载checkpoint
并检查工件指纹，最终决定未使用test。本轮不足以证明跨seed稳定性或同协议SOTA达标。

固定训练源码为 `/data1/${USER}/repos/SpecEmbedding-opt-a13-parallel-20260911/`，commit
`e4b6ca5672d5741285cd62bde4d8693cea42101f`；可写运行缓存为外部根下的
`runtime/a13_parallel_20260911/`。模型参数量为9,049,033。
实际元数据缓存为 `spectrum_metadata_cache/massspecgym_v15_adduct_20260911_topk256/`，
覆盖全部train/有效val，固定输入载荷与来源共60,301,625 bytes。

## 工件与完整轨迹

外部项目根为 `/data1/${USER}/SpecEmbedding`；以下 `RUN` 指实际运行根
`experiments/massspecgym_v15_opt_a13_20260911_topk256/`，其余路径相对该外部根。

- 配置与输入：`RUN/inputs_and_commands.json`、`RUN/runtime_params.yaml`。
- 选优与模型：`RUN/alignment42_topk256/alignment_selection.json`、`best_model_stage2.pth`（同目录）。
- 本轮重新编码的 parent：`RUN/baseline_validation/metrics.json`。
- 完整训练日志：`RUN/alignment42_topk256/align_train.log`。
- 逐轮完整统计、分数与采样：`RUN/alignment42_topk256/validation_retrieval/`、`candidate_training/`（同目录）。
- 实际资源：`RUN/alignment42_topk256/resources/`。
- 运行阶段：`RUN/status.json`、`RUN/runner.log`。
- 完成审计：`audits/optimization_a13_20260911/receipt.json`、`verification.json`（同目录）。
- 最终决定：`audits/optimization_a12_a13_decisions_20260911/decision.json`，键 `decisions.a13`。
- 全量预检与运行隔离：`audits/optimization_a13_parallel_a04_20260911/`、`audits/optimization_a13_parallel_launch_20260911/`。
- 完成审计等待与原始回执：`audits/optimization_a13_completion_queue_20260911/`。

选中checkpoint SHA-256：`53ea316095c8874b9214d1b4756c7643e2bf4262a9dd7e0dc2cb2ba385b3d1ec`。
审计和选择文件的指纹由上述决定文件集中绑定；原始统计和日志全部保留。
历史组件、基础设施修正与回执索引见[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)，
不在本卡复述运行经过。
