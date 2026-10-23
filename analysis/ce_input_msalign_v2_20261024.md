# MSAlign v2 CE 输入：依据与受控实验

状态：原文与官方编码器已核验，A35准备中，未启动；暂无模型收益结论。

## 文献与版本

本次将用户所称“MSAlign2”对应到 MSAlign 的 arXiv v2，而非旧的同名色谱对齐软件。
论文为 *MSAlign: Aligning Molecule and Mass Spectra representations for Metabolite
Identification*，arXiv:2605.19752v2，2026-09-25修订。
[原文附录B.3](https://arxiv.org/html/2605.19752v2#A2.SS3)与
[官方仓库](https://github.com/KrzakalaPaul/MSAlign-NeurIPS2026)均已实际访问。
2026-10-24查询官方HEAD为`d365d1fd7ffb2872cbaef7c7d810ad1962ff0acc`；
[固定版本编码器](https://github.com/KrzakalaPaul/MSAlign-NeurIPS2026/blob/d365d1fd7ffb2872cbaef7c7d810ad1962ff0acc/models/MSAlign/encoders.py#L25)
第25–44行与论文的CE公式一致：64维、32个正弦/余弦对，先除以100，
再除以`10000^(j/32)`；缺失使用独立可学习向量，代码初始化标准差0.02。
CE除以100是该编码的数值缩放，不能据此声称原始字段均为统一的NCE单位。
固定编码器原文已归档于
`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/literature_01/`，
`manifest.json`记录来源、commit和SHA-256；只读原文，未导入执行官方代码或安装依赖。

原模型还使用加合物、独立MLP和冻结外部DreaMS/MolDeBERTa；A35只借鉴CE编码。
不会下载或使用来源未验收的权重，不改变本地划分，也不把论文成绩和本地结果直接排序。
v2附录描述了实现，但不能将整套模型的收益归因于CE64或除以100；未见将二者单独
隔离的v2消融证据。A26引用的v1附录B.1/Table8是另一个版本的消融，不移植为v2收益。

## 本地证据与竞争解释

已读A12晋升原始决定`/data1/zyl/SpecEmbedding/audits/optimization_a12_a13_decisions_20260911/decision.json`
及A26原始`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a26_20260914_topk256/optimization_audit.json`。
A12为已审计parent；A26联合adduct与未经缩放的128维CE，使验证前列改善而深层退步，
不能据此隔离CE的作用。A33最终完成审计也确认A12/A33均未显式输入测量条件。

| 解释 | 已有支持 | 反证或缺口 | 本轮可区分现象 |
| --- | --- | --- | --- |
| 缺少CE条件限制谱图表示 | A26联合条件提高Top-1/MRR | 联合输入未隔离；深层退步 | CE-only在fresh A12上改善且不出现超容差退步 |
| A26的数值表示或联合通路造成取舍 | v2给出不同的平滑尺度与缺失初始化 | 没有本地因果证据，也没有v2缩放独立消融 | 新CE通路是否仍产生相同排名取舍；失败仅否定本配方 |
| 新通路只利用CE是否缺失这一群体标记 | 数据存在缺失，unknown可学习 | 该标记与分子/仪器组成混杂 | 验证已知CE组将值替换为训练集已知CE中位数后，排名是否改变 |
| 谱图已隐含CE效应，显式输入贡献有限 | 当前无CE基线已能检索，通用结构多次未晋升 | 不能说明显式条件必然无用 | 通路梯度/权重非零但完整验证无改善，削弱当前融合假设 |

正式训练前的低成本诊断仅检验公式、已知零与缺失分离、非有限值拒绝、初始函数/RNG
隔离及两步优化后的通路梯度；这些不能预先证明收益。训练后的中位数替换只使用完整
验证的已知CE查询，保留同一选中checkpoint与候选，不改变正式选优、晋升或test输入；
中位数取训练集已知CE，预登记单一替换，不扫描设置。它是通路敏感性检查而非因果证明。
若该诊断开销不满足资源预算，先暂缓诊断并记录，不能用test替代。

## 候选决定

| 候选机制 | 本地瓶颈证据 | 原文直接证据 | 协议差异 | 与既有尝试区别 | 可证伪诊断 | 成本/决定 |
| --- | --- | --- | --- | --- | --- | --- |
| A35：CE-only64、除以100、缺失向量 | A26未隔离的前列增益值得检查 | v2 B.3与官方编码器公式一致；无独立收益消融 | 本地全量可训练双塔、原split、无外部预训练 | 无adduct；新版CE尺度/维度/unknown初始化 | 数值对照、通路梯度、验证替换及整体晋升 | 小输入增量，准备实现与资源测量；通过后一次正式训练 |
| 完整替换为官方MSAlign与外部模型 | 本地尚无迁移可用性验收 | 论文整套模型结果 | 外部训练/冻结模型与split均不同 | 超出本轮CE输入控制 | 须另行研究权重/输入/资源 | 本轮延后，不混入A35 |

A35是一个完整CE通路配方的检验；与A26的比较不能把差异单独归因于维度、尺度、
unknown初始化或移除adduct。正式对照为本次重新编码的A12，实验约束与工件见
[A35卡](../attempt_35.md)。不预设收益，不以test子集选择参数。
