# 持续模型方法筛选入口

状态：**研究与诊断中；本页不是自动训练队列**。
2026-09-16 用户授权持续联网检索各种方法，值得尝试的可登记并执行正式训练。
按原文机制、本地证据、可证伪性和成本排序，不按新旧、模块流行程度或论文数量排序。
每个有限批次完成后更新判断，不因扩展授权而同时派发大量未受控设置。

当前已审计 incumbent 仍为 A12。A29/A30 的验证决定已完成且均未晋升，完整分组
补测及独立复核也已完成，本批结束。模型设计仅使用 train/val，测试分组不参与筛选。完整样本、
双塔检索、未知分子式的 Mass 输入和原晋升规则不变，不引入外部训练数据/权重。

## 本轮实际检索后的候选排序

| 候选机制 | 本地依据与主要反证 | 原文直接依据和协议差异 | 下一项有区分力的动作 | 当前决定 |
| --- | --- | --- | --- | --- |
| 固定互补教师蒸馏到单个双塔 | C1通过事前门槛；A32优于A31普通续训，但未保住fresh A12的深层排名 | Hinton蒸馏支持ensemble到single，跨任务收益不直接移植；本地自然候选和结构互斥另验 | 已完成固定教师与普通续训的全量验证配对；保留原512维学生 | **A31/A32均未晋升**；停止本固定变体，不扫描温度或权重 |
| 谱图投影头条件专家，复制 A12 后续训 | M1两个加权视图的跨split残差相关性为−0.8/−0.2，未达0.8门槛 | Sparse Upcycling有dense续训对照；LIMoE检索非一致占优；本地头部路由是新适配 | 复用已完成[MoE诊断及独立复核](moe_feasibility_20260916.md#m1结果与决定)，不扫描分区参数 | **延后本版MoE**，不据此否定所有MoE |
| 分阶段学习新特征并保留原表示 | C1支持两个已完成表示的互补，但A22是随机初始化，不能推断它遗忘了A12 | MCL同簇负例与跨阶段拼接是配套；图文预训练不同，官方采样丢尾部不符合本地全量约束 | 保留机制线索，先研究成本更明确的固定教师蒸馏 | **延后MCL移植**；不把普通分数平均或A22重跑称为MCL |
| 峰—原子局部对应 | 具有化学动机，但当前单向量成本与输入条件不同 | FLARE 已核验已知母分子式、子式峰编码及逐候选局部匹配；现有配置不是完全受控的局部/全局消融 | 复用[既有原文/官方代码核验](massspecgym_optimization.md)，不重复报告 | **延后**；不悄悄引入真值分子式或删减关键机制后解释原方法失败 |
| 双分支谱编码和结构相似性辅助目标 | A06/A09 指纹分支、A07 相对质量和 A16 辅助目标均未整体改善；新组合需要独立理由 | MSAN 当前仅摘要及出版社片段可核验；1.6M训练对与CASMI条件不同，未读到完整消融 | 先取得可核验全文及作者代码来源，不凭摘要实施组合 | **线索，暂不登记训练** |
| 学习每个query的负例难度调度器 | A22有排名取舍，但没有证据表明正确二维负身份是错误标签 | FALCON的奖励依赖独立生成目标；替换为对比目标的消融退步 | 先找到不受负例难度直接操纵、且符合双塔边界的训练奖励 | **延后**；当前候选CE下降不能直接充当其奖励 |

## 新增原文入口与核验范围

**Learning the Unlearned: Mitigating Feature Suppression in Contrastive Learning**：本次读取
[arXiv 2402.11816v2，2024-03-11](https://arxiv.org/html/2402.11816v2)，§4.1–4.2、
§5.5 Table3 和 §5.6 Figure5。机制包含基于此前表示分区选择负例和跨阶段表示拼接；
Figure5 展示保留旧特征的作用，但主实验是合成图像属性，图文分支使用外部 CLIP、
CC12M、冻结文本塔及多阶段微调。表中部分属性仍下降，不能把拼接等同所有检索指标
不退步。[作者代码](https://github.com/MajorDavidZhang/MCL)已核对 README 与原文
方法入口，尚未审计固定版本训练算子。当前没有本地 MCL 结果或充分执行证据。
进一步读取官方master的`my_training/data.py`/`train.py`：历史簇标签组合用于同簇batch，
每簇不足完整distributed batch的尾部丢弃。此行为与本地完整样本约束冲突；当前没有
固定commit回执，不把它写成可复现版本。不能直接移植sampler或把普通A22采样叫MCL。

## C1：固定A12/A22表示互补性检查

状态：**固定诊断及独立复核已完成，通过事前研究门槛；不是新模型晋升**。唯一固定设置为
`s_mix = 0.5*s_A12 + 0.5*s_A22`，不扫描权重、温度或模型组合。
两侧原始score均为normalized float32 cosine、未乘学习scale，理论上对应两个归一化
子空间各乘`1/sqrt(2)`再拼接的点积；实现用float64计算该固定均值，并明确其数值口径。
不使用RRF/rank-percentile，它们不是此拼接表示的点积机制。

只复用完整有效val19,423条、Mass最多256自然候选的已保存分数、二维身份和source order，
保留原候选条目、二维身份positive mask和`retrieval_metrics`的torchmetrics兼容并列规则，
缺失目标计未命中，不读test、不做模型forward或拟合。实施审核确认原验证并不合并同身份
候选条目，主排名采用去除padding后的CPU `torch.argsort`；stable排序仅为敏感性视图。
因此在首次融合执行前纠正实现草稿中的“身份去重后stable排名”，不改变原验证或筛选门槛。
比较同一输入上的A12、A22与固定均值的Top-1/5/10/20、MRR，保存逐query排名及相对
A12的获得/丢失命中；不是重新选两个模型的epoch，也不是正式模型晋升。

分数分别位于各自运行根的`alignment42_topk256/validation_retrieval/`：
A12 `stage2_epoch022.pt`（SHA `61243df0b8d1b708ce342f257619495231fa4beb32639cbfb496cf5a6be1c277`），
A22 `stage2_epoch028.pt`（SHA `6cc1caf9c41e5d48b65d776f7312706a3825eaf40ee72b6197fddbb4323d2dec`）。
两次`validation/mass_val_topk256.pt`均为
`674de7fd04dc4ef384a9780ccbe1a538d7548a771bee7ad249ad4f4df51cf404`。
A12完成审计`optimization_a12_20260911/receipt.json`和A22恢复完成审计
`optimization_a22_recovery_20260913/{receipt,verification}.json`的artifact hash、selected
epoch及selection/checkpoint链绑定这些分数；payload本身没有checkpoint hash，不能
事后伪称已有。实施前需完整验证这条证据链及两模型候选索引/图缓存/协议一致。

**事前决策**：只有固定均值相对A12的Top-1增加超过0.2个百分点、其余Top-k退步不超过
0.2个百分点且MRR退步不超过0.002，同时Top-20相对A22增加超过0.2个百分点，才提高
“保留原表示并学习补充特征”的研究优先级；否则不据此追加该方向的训练或扫描融合权重。
即使通过也只是现有表示有可利用互补的证据，不证明新训练机制、MCL或低成本单模型会
改善，不能把固定分数计算当作新正式模型。若推进，需另登记完整训练机制、等成本对照、
两套编码器/缓存成本和全样本处理方式，不能省略原方法关键机制后解释其有效性。

### C1结果与下一步

以下是同一19,423-query完整验证清单的已保存分数重放，seed42、Mass自然池、二维身份，
不是新模型训练、fresh parent重编码或test结果；两个原模型都精确再现保存的逐query排名。

| 指标 | A12 epoch22 | A22 epoch28 | 固定等权cosine | 相对A12 |
| --- | ---: | ---: | ---: | ---: |
| Top-1 | 17.3351% | 18.9260% | 21.2840% | +3.9489个百分点 |
| Top-5 | 40.7301% | 38.8251% | 42.9182% | +2.1881个百分点 |
| Top-10 | 55.6557% | 49.7040% | 56.2889% | +0.6333个百分点 |
| Top-20 | 67.5900% | 62.6525% | 69.2478% | +1.6578个百分点 |
| MRR | 0.292534 | 0.292857 | 0.325042 | +0.032508 |

相对A12，Top-1获得1,354/丢失587，Top-20获得1,048/丢失726；五项均改善，预登记门槛
通过。它支持“已有不同训练目标得到的表示存在可利用互补”，但不证明A22遗忘、MCL、
蒸馏、或同容量单模型能复制收益。组合本身需要两套编码器及表示存储；不是免费提升。
仍保留A12作为正式incumbent，不扫描融合比例，不追加test探索。

CPU计算30.74秒、峰值RSS1.58 GiB，独立重放6.54秒、0.82 GiB；不含预检和审批。
工件根`/data1/zyl/SpecEmbedding/audits/c1_complementarity_20260916/`集中保存
`ops/`中的固定脚本、测试、命令和request，`run_receipt.json`、`exit_code.txt`与原日志，
`result/report.json`、`receipt.json`、`query_ranks.jsonl`及`result/independent_review/`。
完整输入、checkpoint/selection/audit链、source/output SHA和逐query三模型排名均已复核。
不调用原诊断的独立审计再现全部排名、五项指标、获得/丢失命中和筛选决定。

**执行方向**：优先设计固定A12/A22教师对单个原512维双塔的蒸馏，并设置同A12起点、
同预算、重建优化器的dense续训对照。参考
[Hinton等，arXiv1503.02531v1](https://arxiv.org/html/1503.02531v1) §1–2和§4：
ensemble的soft targets与真实标签配合、相同高温及T²补偿提供机制先例；原文使用分类/
语音任务，未提供本地结构互斥检索消融，本次未确认其官方代码。
同温度下对mean cosine作softmax对应归一化几何平均概率，不能写成算术概率平均。
正式配置、teacher完整train绑定、初始化/预算及验收在下述批次与实验卡冻结；执行状态见实验卡。

重复结构频次方向已被[F1完整诊断](identity_frequency_20260915.md)覆盖且未通过原筛选，
本次复查不新增相同报告、不扫描逆频次指数，也不把C1的互补性解释为频次的因果证据。

## A31/A32受控批次

状态：**A31验证与完整分组测试审计完成；A32验证审计、配对及决定完成，完整分组补测已派发；两项均未晋升**。本批最多两项，
[A31](../attempt_31.md)普通续训控制与[A32](../attempt_32.md)固定教师蒸馏共享已审计A12
起点、seed42、完整数据、原512维结构与100轮上限/T_max100/patience5。重建AdamW
而非恢复旧优化器；相同预算上限不意味着实际早停轮数相同。C1是执行依据，不是教师
效果或单模型容量充分的证明。A31可独立执行，A32依赖完整教师分数审计。

A31的固定普通续训五项验证指标均退步超容差，详细同checkpoint结果和fresh parent
比较见实验卡及完成决定。这削弱本配方下单纯重启优化过程的收益假设。A32五项验证
指标均高于A31，通过预登记教师价值标准，但未通过相对fresh A12的晋升规则；
胜过已退步的控制项不代表改善了现有最优检索。

固定A32在原`L_inbatch + 2*L_candidate`外增加
`0.5*2²*mean_query KL(softmax(c_teacher/0.14) || softmax(c_student/0.14))`。
`c_teacher=(c_A12+c_A22)/2`；同一原始query及hard CE实际正例/至多16负例的source
条目查表，保留全部query分母，无负例时贡献0。学生沿用增强，教师规范输入；这是
必要配套及额外不确定性。只复用当前forward，不增加参数或推理塔；不是全256候选
学生forward，也不是把融合模型直接作为新incumbent。

选择softmax指导而非绝对cosine MSE的旁证为
[Menon等，ICML2022原文](https://proceedings.mlr.press/v162/menon22a/menon22a.pdf)
§2.3/§4.3与Table1：softmax CE蒸馏改善其文本双塔，朴素MSE并非总有效；原文主要
使用BERT cross-attention教师和文本重排，不是本地同容量两个cosine教师。本文的
M3SE还有特定margin目标，本轮没有实现，不能把本项称为M3SE复现。原文机制、温度
补偿只支持可尝试性，不提供本地权重0.5/T2的最优性证据；这两个值一次固定，不扫描。
本次未确认与该论文绑定的官方实现，因此独立实现并手算梯度核验。

已只读核验D33 A12完整train矩阵可复用：`194119×256`、raw cosine、有效mask与原
candidate索引一致，query binding与raw query/target row逐项相同；每target row
唯一正例与exact SMILES和二维身份均一致，但实现仍从positive mask定位source列。
A12 score SHA为`da5f051c34bbd1e8dc32159ec1fb217db0e92bb028a2b20b4e5a8e6df9055f61`，
candidate metadata SHA为`da003b6b022310a1875ba770046436c5efb497415f1a79fb106a5ed93f429163`。
来源位于`/data1/zyl/SpecEmbedding/audits/train_candidate_refresh_feasibility_20260912/`
下`gpu_queue/measurement/`，保留原measurement与query/mask/graph绑定。A22 epoch28
完整train分数已新编码完成并与A12绑定，实际恢复工件及验收入口见A32实验卡；没有
使用历史source epoch25缓存或静默降级，公共loader、完整输入预检及正式训练审计均已通过。

两项保持原晋升门槛和fresh A12比较；教师价值另要求A32相对A31 Top-1增加超过0.2
个百分点、其余Top-k退步不超过0.2个百分点且MRR退步不超过0.002。先分别完成审计，
再用同query排名比较，不混淆“续训改善”与“教师指导改善”。辅助KL下降不替代检索
结果；完成后冻结选择并补测完整test及固定分组，不据test调参。本批结束后更新判断，
不自动接第三项或扫描教师权重。

### 本批验证结论与下一步

A32选中同一epoch3，完整八轮train/val计数、教师来源、首批KL与候选绑定审计通过。
独立CPU重放从两张原始教师矩阵逐source查表，首批2,176个有效教师分数与训练保存值
完全一致。相对普通续训A31，Top-1提高0.7465个百分点且其余四项也改善；相对本轮
fresh A12，Top-1仅提高0.1287个百分点，Top-5/10/20退步超容差，因此保留A12。
具体五项指标、同checkpoint比较和成本集中于[A32卡](../attempt_32.md)，不混用旧parent成绩。

每轮KD均值下降，支持学生在实际训练采样上拟合教师；不同轮次的增强与负例会改变，
它不是固定留出样本的拟合测试。结果支持“本固定教师有助于这个续训对照”，削弱
“该蒸馏配方足以把互补收益转移为整体晋升”的假设；尚不能区分容量、视图差异、
监督冲突或候选预算，不据此扩大模型或机械增加负例。
跨run fresh parent有少量排名差异，五项差值均在预定容差内，配对报告明确为描述性比较。

完整证据集中于`/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/`的
`final_comparison/{summary.json,per_query.npz}`与`teacher_value_replay/review.json`；
最终验证决定及测试前冻结见A32审计根`decision.json`、`selection_freeze.json`。
首轮完成审计的JSON/NPZ格式问题已修复为从绑定JSON读取KL，修复提交`9c56c6e`；
原失败回执保留，独立固定审计源码重跑通过，没有重训、替换训练工件或放宽晋升规则。
本批不加第三项训练；完整分组测试仅作冻结后的报告，不用于制定下一设置。

## 其它文献线索

**FALCON**：实际阅读[arXiv 2505.11192v1](https://arxiv.org/html/2505.11192v1)
§3.2–3.3与§4.3 Table4；按样本预测Beta分布的难度分位数，并以更新前后MLM改善训练
调度器。原文消融反对用对比loss直接替代奖励。[官方代码](https://github.com/ku-dmlab/FALCON)
入口已确认，未审计固定commit；CVPR2026最终PDF请求失败，不能混用两个版本的消融。
本地缺少对应生成目标，且二维身份正例语义与图文多对多不同，因此不直接启动。

**MS²-SMILES AlignNet: A cross-modal contrastive learning framework for direct alignment
of tandem mass spectra and molecular structures**：
[出版社页面 / DOI 10.1016/j.talanta.2026.130121](https://www.sciencedirect.com/science/article/pii/S0039914026007770)
的摘要及片段可核验，全文请求失败。页面列为 Talanta 310、2026-12-01 卷期，不能把
该卷期日期写成本次实际访问日期或已核验的在线首发时间。双分支与 hybrid loss 仅作为
线索，不引用未看到的消融；当前未确认可与原文绑定的官方代码，不下载未知权重。

MSAlign v1 Appendix B.2/Table9 的 adduct 专家微调在 Spectraverse 上有有限改善，
但它是依据已知 adduct 选择独立模型，不是 learned-router MoE；其外部冻结编码器和
数据条件不同。本次重新阅读[原文](https://arxiv.org/html/2605.19752v1#A2.SS2)，
沿用已有条件建模记录，不将该结果当作本地 MoE 或 MassSpecGym 官方划分的证据。

## 等待期间的跨领域研究

2026-09-16用户授权在等待时继续设计下一批，并扩展到其它领域。新增
[跨领域筛选与条件计划](cross_domain_research_20260916.md)：沿图文微调阅读WiSE-FT与
ICLR2025 DaWin，沿推荐排名阅读KDD2025 SL@K；复核DCL/MVP已有反证及官方代码。
固定parent权重插值诊断的优先触发条件未被A32验证结果满足，本次暂缓；
排名阈值方法先核对单正例/小负例预算，DCL和完整MVP保持延后。
本轮没有新增正式模型尝试或GPU派发，不把文献线索写成已排队实验；A31/A32批次上限不变。

## 登记与执行

达到执行证据门槛后，在 `attempts.md` 与对应实验卡登记唯一主要假设、固定 parent、
初始化方式、必要配套、反证条件、完整预算和成本，再完成实现、输入预检及资源核验。
可用 cuda:0/1 各一个项目阶段，CPU 准备/审计并行；固定源码和工件隔离、原单次锁保留。
普通研究/实现节点不重复请求授权；改变数据、输入协议或研究范围才请求具体决定。
训练后同一选中 checkpoint 的五项完整验证指标、fresh parent 和审计决定统一记录，
冻结后报告完整 test 和所有既定条件组；失败方向需新证据才能恢复，不做无依据扫描。
