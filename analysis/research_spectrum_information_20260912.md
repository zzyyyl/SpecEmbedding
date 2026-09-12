# 谱图输入信息损失及表示：研究备忘录

状态：**研究完成；当前不派发输入诊断，也不启动新的正式训练。**

本备忘录只讨论 MassSpecGym v1.5 当前双塔检索中的谱图输入通路。固定范围是官方
structure-disjoint 划分、Mass 自然候选、二维身份、194,119 条 train、六项验证排除后
19,423 条有效 val、seed42；不读取 test 预测或分数，不改变候选池、query 权重、模型
选优和评价分母。本轮只读了已有本地审计和验证排名，并联网阅读原文及官方代码；没有
下载外部权重、执行外部代码、启动 GPU、训练、监测器或新的长 CPU 任务。

## 待保留的一个机制（尚无派发依据）

一个仍可保留、但目前没有本地支持证据的机制是：**固定 `max_len=100` 时按强度保留前 99 个碎片峰，可能丢掉强度较低但
能区分结构的尾部峰；当前谱图塔无法从缺失的 token 恢复这些信息。** 这比笼统地说“需要
更多 token”更具体：它预测错误应集中在“被强度排序截掉、且尾部峰带来额外 m/z 信息”的谱图，
而不是所有长谱图都变差。

当前 tokenizer 在 [`SpecEmbedding/data/tokenizer.py`](../SpecEmbedding/data/tokenizer.py)
第 75–91 行读取原始峰，取 `np.argsort(intensity)[::-1][:max_len - 1]`，再按原始 m/z
顺序排序；第一个 token 是记录的 `precursor_mz`、强度标记 2，剩余位置不足时才 padding。
因此 `max_len=100` 实际表示母离子加最多 99 个强度最高的碎片。谱图塔随后对 m/z 做正弦
嵌入、对强度做 MLP，将两者拼接后送入 Transformer，并对有效 token 做均值汇聚；这些路径
见 [`SpecEmbedding/models.py`](../SpecEmbedding/models.py) 第 108–138、208–221 行。尾部峰
一旦未进入 token，连续 m/z 嵌入或均值汇聚都不能补回它。

本地证据同时支持和反驳这个解释：

| 观察 | 对尾部信息假设的意义 | 限制 |
| --- | --- | --- |
| D14 的完整输入审计显示，原始碎片超过固定预算的 query 有 train 18,098 条（9.32%）、val 1,192 条（6.14%）。截断标记由原始碎片峰数 `>99` 决定，因为100个位置中的首位留给母离子。 | 确实有非空的潜在丢失通路。 | 只说明发生截断，不说明被丢峰是判别峰；截断组和未截断组按原始峰数没有可重叠的匹配层。 |
| D14 中固定 A04 epoch20 的历史描述性分组 Top-1 为截断 24.50%、未截断 16.66%。 | 说明简单的“截断必然更差”命题不成立。 | 这是 A04 的历史分组，且截断与谱图质量、峰数、前体质量、加合物及候选难度混杂；不能作为后续当前模型诊断证据。 |
| D17 正常输入 Top-1 17.1446%，只保留母离子为 10.5185%；正常相对母离子高 6.63 个百分点。 | 冻结模型确实使用碎片信息，值得定位哪一部分碎片有效。 | D17 已经是四视图对照，不能把该差值再包装成新的尾峰实验；置换视图同时改变了母离子。 |
| D17 的常量输入仍有 8.6289% Top-1。 | 候选池和分子评分先验贡献明显，尾峰改动不一定解释总体成绩。 | 需要控制候选池和身份组成后观察尾部效应。 |
| D18 发现 val 有 20,208 个负的母离子–碎片差值、279 个 query 含保留碎片 m/z>1005。 | 尾部 m/z 范围和相对质量值得作为描述变量。 | 不能把差值当中性损失，不能据此裁零或删除峰。 |

所以当前结论是“有可定位的输入通路，但没有被丢峰具有判别力的证据”。A04 的分组只能作为
历史背景；若以后重新打开诊断，主排名必须改用已选 A12 的完整有效 val 保存排名，不能继续
以 A04 的分组结果充当当前证据。由于截断完全由原始碎片峰数 `>99` 定义，任何按原始峰数做
匹配的截断/未截断比较都没有组间重叠；这个限制必须在设计中显式保留。

## 三个竞争解释

### E1：强度排序丢失结构性尾峰（待检验解释）

E1 若要成为可检验解释，需要证明被排除峰携带可重复的结构判别信息，而不只是说明原始峰
数较多。当前没有预先定义“非重复 m/z”“尾部丰富”或相应阈值；val 截断样本只有 1,192
条，若再做多维分层会进一步放大不确定性，不能据此宣称该机制最有信息价值。由于原始峰数
决定截断状态，按原始峰数无法构造同峰数的截断/未截断匹配。若日后获准诊断，应使用已选
A12 的完整 val 排名、保留全部分母和身份等权敏感性，并把阈值在读取排名前冻结；当前不派发
这项诊断。

A07 的有符号母离子–碎片差值分支选中模型五项
指标均低于 A04（Top-1 16.4753% 对 17.1446%，MRR 0.278376 对 0.286658），因此
“增加一个化学含义的相对 m/z 特征”并没有证明尾峰问题；这次应把信息选择与编码表示分开。

### E2：保留下来的精确 m/z 表示仍不适合高分辨率或范围变化

E2 认为问题主要在连续 m/z 的尺度、频率或范围，而不是 token 数。D18 的负差值和高 m/z
统计使它可检验；DreaMS 原文也把 mass-tolerant Fourier features 与按质量分箱的 masked
m/z 分类列为关键设计。但本地 A07 已经直接增加了相对 m/z 分支而未晋升，D18 也没有证明
裁剪或固定范围是瓶颈。目前不足以在 E1/E2 之间排序，两者均延后。

若 E2 成立，控制峰数和截断状态后，错误应在高 m/z、近质量候选、不同仪器分辨率或同一
身份的精确质量变化上聚集；尾部峰是否被保留不应是主要分界。只有出现这种模式，才应另行
登记质量分辨率/频率编码实验，不能把它并入尾峰训练。

### E3：共享谱图表示混合不同测量条件

D14 记录了 train/val 的 `[M+H]+`、`[M+Na]+`，且大约一半 query 没有有限 CE；D29 证明
同一二维身份有大量不同测量谱。共享表示可能学到测量条件或重复频次，而没有稳定聚合结构
信息。A13 的 adduct FiLM 和 A16 的 adduct-conditioned 辅助谱预测都未晋升，说明简单条件
层或辅助目标已经是反证，不能直接重复。

若 E3 成立，同身份重复谱的 rank 一致性、Top-k 得失和测量条件应有稳定关系；该关系在身份
等权和固定难度分层后仍应存在。若差异在身份平衡后消失，原因更可能是 query 组成。A20
已完成同结构谱图表征预训练尝试，五项检索指标退步且未晋升；最终证据见[A20](../attempt_20.md)。
它削弱该初始化配方，但未独立测量同结构一致性或信息丢失，不能将退步归因为该机制。

## 外部证据与协议边界

**Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS**
（Bushuiev et al., *Nature Biotechnology* 44, 630–640；在线发表 2025-05-23）
是与输入选择最相关的原文。论文将谱图表示为连续的二维 m/z–intensity token，随机 mask
约 30% 的 m/z 且按强度比例抽样，并保留独立 precursor token；方法段还明确说明模型注意力
偏向高强度、看起来像碎片的峰。论文同时使用 Fourier mass features、峰间质量差和按质量
分箱的 masked-m/z 分类。见原文 [DreaMS Nature Biotechnology 文章](https://www.nature.com/articles/s41587-025-02663-3)，
尤其 Fig. 3a–e、Methods 的 “DreaMS neural network architecture” 式 (2)–(7)，以及
“Hyperparameters, ablation studies, implementation details and benchmarking” 中的
Extended Data Fig. 3b–d。Fig. 3a–b 描述 token 和网络，Fig. 3d 展示注意力偏向高强度且
可解释碎片的例子；Extended Data Fig. 3b 比较峰数，Fig. 3c 比较架构组件，Fig. 3d 比较
masked-m/z 损失。

把论文中的机制写成输入层面的简式，就是
`h_i = FFN([Fourier(m/z_i), intensity_i])`，再将峰间 Fourier 差值提供给注意力；对被 mask
的质量用约 0.05 Da 的离散 bin 做交叉熵，而不是直接回归。论文报告预训练保留 60 个最高峰、
微调使用 100 个最高峰，并用统一的 m/z shift 增强提高质量变化鲁棒性；Extended Data 的
架构消融把 mass-tolerant Fourier features 与分类式 masked-m/z 目标列为关键项。这里的峰数和
预训练目标与本地双塔不同，所以只支持“高强度选择及质量表示应分别做控制”，不支持照搬一个
更大峰数或 DreaMS 权重。

其官方仓库 `pluskal-lab/DreaMS` 的归档 `/data1/zyl/repos/DreaMS/upstream_commit.json`
记录源码commit `dbec3a0b514a99e5056cfccde4559fda8cfe8129`；该目录是归档而非Git checkout。官方
[`dreams/utils/spectra.py`](https://github.com/pluskal-lab/DreaMS/blob/main/dreams/utils/spectra.py#L1937-L2045)
直接实现 `n_highest`/`trim_peak_list`：按 intensity 的 argsort 取最高峰，再按原始位置排序。
论文的预训练/微调峰数、数据规模和任务与本项目不同；这里仅绑定源码 commit，不能当作
本地可复现权重或本项目模型 pin。
它支持“强度优先选择是一种合理基线”，却没有给出本项目 `99` 个碎片与更大预算的直接消融，
也不能抵消 D14 的本地反向分组结果。

**Annotating metabolite mass spectra with domain-inspired chemical formula transformers**
（Goldman et al., *Nature Machine Intelligence* 5, 965–979, 2023；MIST）的官方仓库把另一条
解释具体化：当前 `main_v2` 的
[`FormulaTransformer`](https://github.com/samgoldman97/mist/blob/main_v2/src/mist/models/modules.py)
显式使用 peak formula、formula differences、intensity，并可选 instrument/adduct embedding；
其 README 也说明模型输入是化学式 token，而不是直接把原始 binned spectrum 输入 Transformer。
这是对“条件和化学中间表示可能减少测量变化”的外部代码证据，但 MIST 依赖子分子式/化学式
标注、不同数据集和 fingerprint/数据库检索，本项目 Mass 协议没有已知 formula，不能直接引入。
原文 Fig. 3 比较 contrastive fine-tuning 对数据库检索的作用，Fig. 6 汇总模型组件消融；这些
不是本项目的峰截断或固定候选池消融。
参见 [MIST 官方仓库](https://github.com/samgoldman97/mist) 和其发表版本
[Nature Machine Intelligence 文章](https://www.nature.com/articles/s42256-023-00708-3)。

作为表示选择的第三方背景，Giné 等的 **Benchmarking MS/MS Featurization Strategies for
Machine Learning-Driven Metabolite Structure Annotation**（*Journal of the American Society
for Mass Spectrometry*, 2026）对 fixed/adaptive binning、
frequent peaks、Spec2Vec、MS2DeepScore、DreaMS 和 SpecEmbedding 做了系统比较；其代码/数据
说明见 [benchmark_ms2_featurization 官方仓库](https://github.com/RogerGinBer/benchmark_ms2_featurization)，
论文 DOI 为 [10.1021/jasms.5c00428](https://doi.org/10.1021/jasms.5c00428)。该工作使用合并能量
谱、Mol2Vec 目标、多个数据集/容差和五折实验，且 README 明确需要外部大型数据与预计算特征；
它提示质量精度与 featurization 会改变结果，但不是当前官方 structure-disjoint、固定候选、二维
身份检索的直接消融，不能转成一条本地分数或收益承诺。

## 可复核的本地原始工件

当前结论只绑定以下可读回工件；它们不是新的预测或训练输出：

- D14 的完整 train/val 元数据、截断标记和独立复核位于
  `/data1/zyl/SpecEmbedding/audits/query_metadata_a04_e020_20260910/`，其中
  `receipt.json` SHA-256 为
  `61a93ebcfaf4b4728683b0a968505fbdee98e464b295827805703636722429cf`，
  `verification.json` SHA-256 为
  `2df2dc7b0d22c8555f91129561ad3c052a1ebee84bea7397f501899b7c38eec5`。
- A04 epoch20 的历史完整验证排名是
  `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a04_20260909_topk256/alignment42_topk256/validation_retrieval/stage2_epoch020.pt`；
  A04 完成审计回执是
  `/data1/zyl/SpecEmbedding/audits/optimization_a04_20260910_r2/receipt.json`。
- D17 固定 A04 的输入对照工件根是
  `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_a04_spectrum_controls_20260910_topk256/`；
  该根只作为碎片整体敏感性的历史审计，不作为尾峰反事实证据。
- D18 的有符号母离子–碎片输入审计根是
  `/data1/zyl/SpecEmbedding/audits/precursor_delta_inputs_20260910/`，其中保留完整
  train/val 逐 query 统计和 `verification.json`；它没有模型 forward 或 test 读取。
- 若未来重新打开输入诊断，主排名必须改用已选 A12 的完整有效 val 工件
  `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/alignment42_topk256/validation_retrieval/stage2_epoch022.pt`
  （SHA-256 `61243df0b8d1b708ce342f257619495231fa4beb32639cbfb496cf5a6be1c277`），
  而不是 A04 的历史排名。

## 诊断与训练均暂缓

初审不批准当前 CPU 分层诊断。原始峰数超过 99 才会触发截断，因此截断/未截断两组在原始
峰数上没有可匹配的重叠；现有 1,192 条 val 截断 query 也不足以在未预注册阈值的情况下同时
切分 m/z 重复度、尾部跨度、强度和仪器条件。当前没有证据证明被排除峰具有结构判别力，不能
把某个“尾部丰富”分层称为最有信息价值，也不能把 A04 的历史方向写成当前模型结论。

若后续由主代理重新批准，最低绑定条件是：只读 D14 元数据、A12 完整 val 排名和既有候选/身份
元数据；在读取排名前冻结字段定义和阈值；保留所有 query、候选和身份分母；明确报告原始峰数
造成的无重叠限制；不读取 test，不重新编码，不做 model forward，不依据描述性关联直接注册
训练。现阶段不创建该诊断目录，不生成新的输入或排名工件。


## 正式训练边界

当前不注册 tail-preserving selector。此前提出的未冻结分配、尾部分类门槛及其固定 m/z 分层
规则均已撤回；缺少被排除峰有判别力的证据，不能用这些未验证数字形成训练计划。若将来
A12-based 诊断和独立预注册结果支持该机制，应另建研究计划并重新冻结输入 SHA、随机性、
选优规则和完整 train/val 协议；在此之前保留 `max_len=100`。A20已完成但未晋升，
其结果不构成增加token预算或更换输入表示的直接证据。

任何未来正式训练仍须使用完整 194,119 train、19,423 val、原候选和二维身份，沿用 A12 的
选优和五项整体晋升门槛；不能只看截断组或辅助诊断分数。A07/A08/A13/A16 已分别说明相对
m/z、Q/K 归一化、简单 adduct 条件和谱预测辅助目标均不足以支持把“换一个表示模块”当作
普遍解法。

## 结论与边界

当前证据只支持两点：碎片整体对固定模型有用，且输入预算确实会丢弃部分峰；它不支持“被
丢弃的尾峰具有判别力”，也不支持立即扩大 token、改频率、引入 formula 条件或新增模型队列。
D14/A04 分组是历史描述，后续若重开必须使用 A12 完整 val 排名并显式承认峰数造成的无重叠。
外部 DreaMS、MIST 和 JASMS benchmark 提供了质量表示和峰选择的研究背景，但其数据、预训练
目标、formula 输入、任务和候选评价都不同，不能转成本地收益承诺。
