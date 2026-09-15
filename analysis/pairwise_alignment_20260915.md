# 双塔多正例目标：受控批次

状态：**A29完成验证审计与决定，整体退步、未晋升；固定分组测试待执行**。
完整训练、fresh A12验证与独立CPU诊断已完成。本批最多两项正式尝试，先评估一项；
不沿用上一负例批次的名额或启动条件，不为用满名额安排第二项。
目标仍为完整协议下提高Top-k、MRR为辅；A12是已审计parent，未接近SOTA，不能将
损失重放、实现测试或单seed验证改善当成这一目标已经完成。

## 竞争性解释

| 假设 | 能解释的观察 | 反证或限制 | 应额外观察什么 | 能改变决定的低成本诊断与训练依据 |
| --- | --- | --- | --- | --- |
| H1：平均多正例softmax的竞争限制同结构异质谱图对齐 | H2中M2S正例分数不等，部分正例有压低分数的梯度；S2M同身份分子分数几乎相同 | M2S与候选CE的全参数梯度在8批均同向，不能称整个方向有害；训练集已拟合较好 | 独立成对目标应改变正例梯度分配；若有用，困难测量的排名改善应伴随完整Top-k无明显退步 | 复用H2正例数、logits及梯度证据，明确新目标尺度与初始化；原文有独立loss消融且实现无额外编码成本时，值得一次干预，不要求事前证明收益 |
| H2：重复高频结构挤占有效监督 | A22的query与结构等权结果方向不同 | F1完整train未支持预登记的高频组占多数残余假设；不能由频次相关性推出因果 | 重加权须有高频结构对目标梯度的新增证据 | F1已完成并独立复核，不重复扫描指数或改门槛；本批不启动频次重加权 |
| H3：自然负例选择过度集中前列，牺牲较深排名 | A10、A22前列改善及深层取舍 | A17不证明负例普遍无效；N1/N2只检验各自具体适配 | 新采样应提供不同且可执行的监督集合 | 复用已完成N1/N2；当前没有足以恢复这两个固定方案的新证据 |
| H4：全局嵌入丢失区分异构体所需的局部化学对应 | FLARE/GLACIER提示峰—结构联系可能重要 | 本地多项结构改造未晋升；FLARE输入含真值母分子式，其整体成绩不能归因于局部匹配 | 不引入真值分子式时，局部对应须带来可利用的新信号 | 先需同协议输入与成本可行证据，不能把注意力汇聚等简化模块称为原方法验证 |

H1的原始证据与局限见[H2结果](research_gradient_alignment_20260912.md#结果与决定)及
[正负耦合重放](research_generalization_20260913.md#正负耦合数学现象不等于训练收益)。
原8批仅1,024条训练query、A12选中epoch附近的eval模式观察；不代表全轨迹。
H2/H3复用[F1](identity_frequency_20260915.md)及[负例批次](negative_sampling_batch_20260915.md)，
不重新生成相同报告，也不读取test设计新设置。

## 本轮实际检索与原文

2026-09-15实际检索多正例、sigmoid、MS/MS retrieval及相关引用。直接相关的FLARE已在
[R14](massspecgym_optimization.md)记录完整原文及官方固定源码，本轮重读已有核验记录；
其PMC页面本次返回验证页，不能把本次请求称为重新读到全文。

**Sigmoid Loss for Language Image Pre-Training**：
[arXiv 2303.15343v4原文](https://arxiv.org/abs/2303.15343v4)，方法§3.2、Algorithm1及
§4.9 Table4给出独立成对sigmoid、可学习缩放和bias，并隔离比较bias/初始化。
Fig2的较小batch收益主要是图文预训练；从头SigLIP的batch仍远大于本地128，
冻结图像塔的SigLiT不能当作本地两塔从头训练证据。§4.3的检索结果含多语言训练配套。
官方[固定实现46b2456](https://github.com/google-research/big_vision/blob/46b2456f54b9d4f829d1925b78943372b376153d/big_vision/trainers/proj/image_text/siglip.py#L257)
已核对：`t*cos+b`、对角正例、负log-sigmoid求和后除以batch；没有二维多正例接口。
不引入其图像/文本编码器、外部数据或权重，不承诺本地速度或收益幅度。

**FFF: Fixing Flawed Foundations in Contrastive Pre-Training Results in Very Strong
Vision-Language Models**：
[CVPR2024出处](https://openaccess.thecvf.com/content/CVPR2024/html/Bulat_FFF_Fixing_Flawed_Foundations_in_Contrastive_Pre-Training_Results_in_Very_CVPR_2024_paper.html)，
[arXiv v1全文](https://arxiv.org/html/2405.10286v1#S4.SS4)。§4.4 Eq2使用多正例binary mask，
在固定随机模型的训练batch分数上估计初始bias。§6末尾同设置的loss对照报告ImageNet
19.0%（监督对比）与21.3%（sigmoid）；这是分类消融。Table2的检索收益属于包含
重新标注、外部captioner及多描述的整套方法。本地已有准确二维身份，不挖新正例，
也不加入生成描述；截至本轮未找到作者公开的训练实现，不能称为FFF复现。

**Analysis of Using Sigmoid Loss for Contrastive Learning**：
[AISTATS2024原文](https://proceedings.mlr.press/v238/lee24a/lee24a.pdf)，§4–5、Theorem2
分析固定缩放/bias条件下的嵌入几何，含合成验证。它提醒sigmoid不自动保证良好几何；
其一一正例、维度条件与本地多正例及共享可学习缩放不同，不能套用阈值证明本地收敛。

## 候选决策

| 候选机制 | 本地证据 | 原论文直接证据与协议差异 | 与既有尝试区别 | 可证伪观察 | 成本与决定 |
| --- | --- | --- | --- | --- | --- |
| S1 正例均值的成对sigmoid | H2存在正例竞争；保留候选CE可保留已知收益路径 | SigLIP的loss/bias对照、FFF多正例loss对照；主要是大规模图文分类，缺本地检索保证 | 不改负例来源或预算；不删除M2S，不对正例集合作边缘化；继承正例均值是明示本地适配 | 正例梯度改变但若完整验证无改善或深层退步，不能晋升；尺度及偏置须实际记录 | A29已完成，五项均退步，未晋升；不自动扫描该变体 |
| S2 从分母去掉正例的DCL | H2负梯度耦合存在 | DCL与后续反证已在既有研究核验；单正例结论不能直接外推 | 多正例时并非整行统一缩放，困难正例拉力持续不衰减 | 训练拟合强、泛化弱时，更大持续拉力可能无益 | 延后，新增证据优先支持S1的有界成对目标 |
| S3 正例集合边缘化 | M2S存在正例分数差异 | MPP及前列/深层取舍见既有研究 | 可能主要拉近易测量，削弱困难正例，与S1不同 | 困难测量监督进一步下降会削弱方案 | 延后，不将Jensen gap当收益 |
| S4 峰—原子局部匹配 | 化学局部对应有机制动机 | FLARE官方代码与输入差异已核验；现有两个配置不是同seed同日程消融 | 比全局汇聚改造更完整，逐候选局部匹配成本也不同 | 原条件移除后的收益与成本尚未知 | 延后，避免无依据地简化原方法并宣称失败 |

## S1实施边界与解释限制

保持A12全部两塔结构、初始化顺序、缩放初值、增强、采样、数据和选优规则，只替换
in-batch目标。自然候选CE仍为16负身份、权重2；双塔输出和检索cosine不变。
精确定义、首批bias校准、保存重载与诊断要求见[A29](../attempt_29.md)，正式训练前已登记。

H2保存矩阵共有15,176个正例对，平均每query14.820个。直接求和会改变相对当前
“每行正例均值”的尺度，因此正式方案显式保留正例项的`1/m_i`，负例项仍逐对求和，
最后除以batch。它在每query一正例时等于SigLIP，在多正例时是本地适配；不冒充原文
全部配方。此选择在任何新模型训练或重放前固定，不扫描权重或按结果选择归约。
两种目标的实际梯度尺度仍会不同，不能把最终差异全归因于消除正例竞争。
不得静默改成B²归约或遗漏非对角同身份正例。
数值可行及梯度符号仅证明干预实现到位，模型收益由完整验证与fresh A12比较决定。
最终选择冻结后才执行完整test及所有固定条件组；不据test得分调整方案。

原文归档：`/data1/zyl/papers/SigLIP_2303_15343.pdf`、`FFF_2405_10286v1.pdf`、
`Sigmoid_Analysis_AISTATS2024.pdf`及各自`.source.json`。FFF的arXiv下载返回406后使用
作者公开PDF；阅读使用上述完整HTML。独立原文/本地评审原稿已归档于
`/data1/zyl/SpecEmbedding/audits/optimization_a29_sigmoid_20260915/research/receipt.json`；
同目录`siglip_version_binding.json`记录归档PDF与v4下载逐字节一致。
原始评审包含讨论阶段的未加权求和建议；本文与实验卡保留最终采纳的正例均值定义，
不继承评审建议中的任意筛选门槛。

## A29结果与决定

完整训练18轮及19,423条有效验证的独立审计通过。既定规则选中的epoch13五项指标均
低于本轮fresh A12，全部Pareto候选未通过，保持A12；同checkpoint完整指标与成本只在
[A29实验卡](../attempt_29.md)列出。原始完成审计位于运行根`optimization_audit.json`，
决定与测试前冻结位于审计根`decision.json`、`selection_freeze.json`。

完整配对排名中，A29新增Top-1命中1,244条，却丢失1,838条原命中；Top-20新增1,522条，
丢失2,150条。预登记的单/多测量组分别为362/19,061条，互斥分组覆盖19,423条且贡献
守恒。多测量且parent rank2–20的组新增1,106条Top-1命中，同时丢失1,916条Top-20；
改善部分较难query不足以抵消原有正确query退步，未出现预期的整体改善。

分组以parent排名定义，方向本身受条件约束；多测量占绝大多数，不能把迁移数量解释为
重复测量造成退步的因果证据。已实现的正例梯度符号变化没有转化为本轮检索收益，
这削弱H1对应的本地sigmoid适配，而不是否定原始异质性观察、SigLIP或FFF的全部方法。
不据此扫描loss权重、bias或温度；独立第二项须具备新的机制依据。

逐query记录、各组五项指标及SHA集中于
`/data1/zyl/SpecEmbedding/audits/optimization_a29_sigmoid_20260915/paired_validation/`的
`summary.json`与`rank_migration_per_query.npz`；CPU执行退出码见同审计根
`paired_validation_control/exit_code.txt`。测试尚未执行，后续固定分组结果不用于改此决定。
