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
| 谱图投影头条件专家，复制 A12 后续训 | 当前泛化差距大，额外容量有风险；尚未证明存在稳定可分工残差 | Sparse Upcycling 有 dense continuation 对照；LIMoE 双塔检索比较并非一致占优；本地全局向量专家是新适配 | 固定 M1 train-only 四分区残差诊断；随后检查路由梯度、成本和公平续训对照 | **优先完成诊断**，见[MoE集中记录](moe_feasibility_20260916.md)，未排 GPU 训练 |
| 分阶段学习新特征并保留原表示 | A22、A19 等前列/深层存在取舍，但还不证明特征互补或遗忘 | MCL 同簇负例与跨阶段拼接是配套；图文大规模微调与本地自然候选不同 | A12/A22同query/candidate保存分数已定位，固定等权cosine诊断C1预登记如下 | **CPU诊断准备**；不把普通分数平均或 A22 重跑称为 MCL |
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

状态：**预登记，尚未计算融合结果**。唯一固定设置为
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

## 登记与执行

达到执行证据门槛后，在 `attempts.md` 与对应实验卡登记唯一主要假设、固定 parent、
初始化方式、必要配套、反证条件、完整预算和成本，再完成实现、输入预检及资源核验。
可用 cuda:0/1 各一个项目阶段，CPU 准备/审计并行；固定源码和工件隔离、原单次锁保留。
普通研究/实现节点不重复请求授权；改变数据、输入协议或研究范围才请求具体决定。
训练后同一选中 checkpoint 的五项完整验证指标、fresh parent 和审计决定统一记录，
冻结后报告完整 test 和所有既定条件组；失败方向需新证据才能恢复，不做无依据扫描。
