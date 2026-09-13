# In-batch 对比目标与自然候选 CE 的梯度关系

状态：**固定训练输入的梯度诊断与独立复核已完成；未观察到跨批次稳定主塔冲突，不启动投影训练。未更新参数、未读取 test 结果**。

本备忘录针对受控批次 H2：双向 in-batch 多正例对比目标与 query 内自然候选 CE 是否在共享双塔参数上产生有害梯度关系。它区分三件事：损失的数值尺度、梯度方向的冲突、负例来源带来的任务难度。A12 的候选 CE 权重为 2 已经改变了训练结果，但损失曲线、验证排名取舍和候选 CE 的标量下降都不能单独证明梯度冲突。

## 结论和边界

上一受控批次A14/A22及H3补充诊断已完成，均未找到通过整体晋升的新模型。按持续优化
授权，已完成下述预先固定的H2无更新诊断，包括实现、合成验证、输入与源码绑定、
隔离GPU观察和独立CPU复核。它最多回答“两个已有目标在当前参数和固定输入上怎样相互作用”，
不能单凭负 cosine 判断这种关系损害检索，不占用正式模型尝试，也不预登记PCGrad训练。

观测前登记的三个竞争解释如下，实际结果与决定见文末：

1. **方向冲突**：in-batch 的跨 query 排斥和自然候选 CE 的候选池内排斥，在共享谱图或分子参数上有稳定负 cosine；若梯度大小差异和局部高曲率同时存在，合成更新可能产生真实干扰。
2. **尺度或方向不对称**：两个梯度大多同向，A12 的权重 2 主要改变候选梯度的幅度；或者候选 CE 只做 spectrum→molecule，而 in-batch 同时做两个方向，差异集中在 molecule→spectrum 分量。此时 PCGrad 没有明确适用条件。
3. **负例来源和估计目标不同**：in-batch 负例来自质量分块后的其他 query 正例，候选 CE 负例来自当前 query 的 Mass 自然候选池，并按二维身份去别名后抽取最多 16 个身份。候选池更难或更贴近评价池，可以改变梯度统计而不构成“任务冲突”；也可能出现采样分布导致的估计偏差或误标风险。

若固定输入上梯度大多同向，或负方向仅见于温度标量/极小参数组，则削弱投影的适用性。单位归一化不会改变 cosine，不能作为独立检验；负例分数不同也只是另一种解释线索，不能证明它解释了梯度差异。联合目标接近驻点时，两项梯度仍可能反向抵消，这是正常取舍的另一解释。实测主塔未出现稳定跨批次冲突，故继续延后投影方向；这不要求训练前证明收益，而是避免把定义性的负内积当成充分启动理由。

## 本地协议和审计证据

本轮固定 MassSpecGym v1.5、官方 structure-disjoint 划分、Mass 自然候选、二维 InChIKey 正例别名、已审计图排除、seed 42 和完整训练 194,119 queries。相关实际完成审计回执为：

- A04：`/data1/zyl/SpecEmbedding/audits/optimization_a04_20260910_r2/receipt.json`，运行源码 commit `82c20dd8b79fe88e91c14455202ad484d144db91`。
- A12：`/data1/zyl/SpecEmbedding/audits/optimization_a12_20260911/receipt.json`，运行源码 commit `e4b6ca5672d5741285cd62bde4d8693cea42101f`。
- A19：`/data1/zyl/SpecEmbedding/audits/optimization_a19_20260911/receipt.json`，运行源码 commit `eed942690195e9c7d4b07dc2d7ce1ee6d3d31224`。
- A21：`/data1/zyl/SpecEmbedding/audits/optimization_a21_20260912/receipt.json`。
- 受控批次总登记和 D04/H2/H1 约束：[`analysis/optimization_batch_20260912.md`](optimization_batch_20260912.md)。

本地完成结论只作假设背景，完整同checkpoint五项成绩和fresh parent保持在原实验卡：

- [A04](../attempt_4.md)加入自然候选CE后晋升，支持监督来源贴近检索任务；不证明与in-batch冲突。
- [A12](../attempt_12.md)将候选权重1→2后晋升，但没有保存分项参数梯度，标量loss下降不代替方向证据。
- [A19](../attempt_19.md)关闭图扰动后前列/MRR改善、深层退步；输入增强也能产生这种取舍，不能据排名取舍定位H2。
- [A21](../attempt_21.md)只改候选分母而五项退步；它没有测量梯度方向，不能直接支持或否定H2。

固定候选元数据SHA为`da003b6b022310a1875ba770046436c5efb497415f1a79fb106a5ed93f429163`，
数据manifest SHA为`967bed53ade38b1a8581138c43f382eb9f907996d927a95057d7f9d68f7c5678`。

实际模型构造为 `SpecMolAlignModel`：`spec_encoder`、`spec_proj`、`mol_encoder`、`mol_proj` 和可学习 `logit_scale`。分数使用归一化后的谱图/分子 embedding 内积乘 `logit_scale.exp().clamp(max=100)`。A12 选中权重为：

```text
/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/alignment42_topk256/best_model_stage2.pth
SHA-256: dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584
```

MassBlockBatchSampler 使用 batch 128、block 32：先按分子精确质量排序，再随机循环移位和局部 block 混排。A12 epoch 22 的 query 顺序工件为：

```text
/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/alignment42_topk256/candidate_training/stage2_epoch022.npy
SHA-256: ca6284667131d85f108ee52b060198771aa331bfef88c3d8d5760f113aef03c6
```

自然候选索引只读绑定上述 metadata、完整 source order 和原始 query；候选采样是 `SeedSequence(seed=42, epoch=22, raw_query_index)`，每个 query 从排除全部二维正例别名后的身份池无放回抽取最多 16 个身份，再在选中身份内均匀抽一个源条目。候选图仍按正式训练语义参与分子塔；诊断应保存 sampled molecule/source positions 的顺序指纹。

## 两个损失的实际数学关系

令 `z_ij = scale * <normalize(f_spec_i), normalize(f_mol_j)>`。in-batch 代码对 labels 相同的样本构造多正例 mask：

```text
P_i = {j: label_j == label_i}
L_s2m = mean_i [ -(1 / |P_i|) * sum_{j in P_i} log softmax(z_i,:)_j ]
L_m2s = mean_j [ -(1 / |P_j|) * sum_{i in P_j} log softmax(z_:,j)_i ]
L_IB  = (L_s2m + L_m2s) / 2
```

这使得谱图到分子方向把 batch 内其它分子作为负例，分子到谱图方向又把其它谱图作为负例；重复身份不会简单地被当作单一负例。

候选代码对每个 query 构造一个正例和该 query 的扁平负例 CSR 段：

```text
L_C = mean_i CE([z_i,+, z_i,1,-, ..., z_i,K_i,-], target=0)
L_A12 = L_IB + 2 * L_C
```

候选 CE 是 spectrum→molecule 单向项，候选负例来自该 query 的 Mass 自然候选池，过滤二维正例别名。A21 的可选校正只给负例 logit 加 `log(N_i / K_i)`；A12 正式权重 2 没有启用该校正。两项共享谱图塔、分子塔和 `logit_scale`，但负例集合、方向和每 query 的分母不同。

因此，比较两个目标时必须保存：

| 量 | 用途 | 不能替代的量 |
| --- | --- | --- |
| `L_IB`, `L_C`, `2*L_C` 的标量及分位数 | 记录损失尺度和困难度 | 梯度方向 |
| `||g_IB||`, `||g_C||`, `2||g_C||/||g_IB||` | 记录候选权重后的幅度贡献 | cosine conflict |
| `cos(g_IB,g_C)` | 判断方向关系，尺度不变 | loss 数值差 |
| `cos(g_s2m,g_C)`、`cos(g_m2s,g_C)` | 分离候选单向项与 in-batch 反向项 | 总 in-batch cosine |
| 每组/每层 cosine 和 RMS | 检查冲突是否集中于有效共享参数 | 全模型一个平均值 |
| in-batch 与候选负例的 score、质量/候选池和身份重合统计 | 解释负例来源与任务难度 | 证明 PCGrad 必要性 |

梯度 RMS 以 `||g|| / sqrt(number_of_parameters)` 同时报告，方向则报告未缩放的 cosine。`logit_scale` 只有一个标量参数，单独记录有符号导数和绝对值，不能把它的 cosine 与高维塔参数等量汇总。

## 文献和代码核验

### MSAlign：同一分子检索任务的 loss 来源对照

《MSAlign: Aligning Molecule and Mass Spectra Foundation Models for Metabolite Identification》，arXiv `2605.19752v1`，2026-05-19。原文 §2 Eq.(4)/(5) 区分两种目标；§5.3 的 Table 4 比较训练目标，Table 5 比较编码器，正文有交叉引用错位，应按表题判断。作者在 **Formula-based split**、冻结 DreaMS/ChemBERTa 加 MLP 的设置中发现候选目标较好；这不隔离模型分数挖掘，也不等同于本地两项损失的联合训练。

这提供了负例来源假设的直接检索证据，但没有测量本项目两个目标的参数梯度，也没有使用本项目 Mass 自然候选、二维别名、可训练 GINE/谱图塔或官方 structure-disjoint 协议。其结果不能作为本项目收益预测；它只支持把候选池难度和 in-batch 来源分开记录。

来源：[MSAlign 原文](https://arxiv.org/html/2605.19752v1)；版本、官方代码访问缺口及完整协议差异集中于[批次 P1](optimization_batch_20260912.md#可核验原文及机制边界)。

### PCGrad：方向冲突的定义和必要条件

版本为 NeurIPS 2020 论文《Gradient Surgery for Multi-Task Learning》。§2.2 定义两个梯度冲突为 `cos(phi_ij) < 0`，并把高梯度幅度差异和高正曲率列为可能使冲突造成损害的另外两个条件。§2.3 Algorithm 1 在负内积时使用：

```text
g_i' = g_i - (g_i · g_j / ||g_j||^2) * g_j
```

§5 的消融比较了方向和幅度修改；论文结论不是“任何两个损失都应投影”。官方代码仓库的 README 明确说明它对共享参数上的 task gradients 做投影，并可与 Adam 组合，但代码主要是 TensorFlow 多任务实现，未提供本项目双塔候选 CE 的 PyTorch 适配。

来源：[PCGrad 论文 PDF](https://papers.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf)、[官方代码仓库](https://github.com/tianheyu927/PCGrad)。

反证条件很明确：如果 `cos(g_IB,g_C)` 大多非负，PCGrad 的触发条件不存在；如果只有 norm 差异，应先报告 A12 权重和梯度 RMS，不能把它叫方向冲突。双塔的两个 loss 也服务同一个检索目标，是否把它们视为“tasks”必须由诊断结果而不是方法名称决定。

### Gradient Vaccine：测量正 cosine 和层级差异的参考

《Gradient Vaccine: Investigating and Improving Multi-task Optimization in Massively Multilingual Models》，ICLR 2021/arXiv `2010.05874`。本轮实际阅读[作者原文存档](https://par.nsf.gov/servlets/purl/10379224)：§2.2 测量不同步骤/层级的 cosine；§3.1 指出 PCGrad 不改变正 cosine；§3.2 Eq.(2)/(3) 用目标 cosine 与 EMA 调整梯度。Appendix E 给出目标为0时与PCGrad的关系；§4 Table 1比较PCGrad、固定目标、whole-model与all-layer版本。

它说明可以测量层级差异，但没有本地依据定义怎样的正 cosine 算“异常低”。原任务是高度不平衡的多语言翻译，使用 EMA 和训练干预；本地两个目标服务同一 Mass 检索任务，不能据此设定希望达到的 cosine 或采用 GradVac。当前仅保留其测量思路。

来源：[GradVac 原文](https://arxiv.org/abs/2010.05874)、[公开实现（作者未标注为官方）](https://github.com/chenllliang/Gradient-Vaccine)。该实现和论文的 Fairseq/翻译设置不进入本项目环境。

### Hard-negative NCE：负例分布可造成梯度估计差异

版本为 NAACL 2021《Understanding Hard Negatives in Noise Contrastive Estimation》。§2 Eq.(1)–(4) 将 NCE 与全标签 CE 联系，§3 Eq.(5) 引入条件化负例分布。Theorem 3.1 给出偏差系数 `p_theta(y|x) - gamma_theta(y|x)`；Theorem 3.2 的充分条件是负例从模型分布独立抽取，且模型分布已等于真实条件分布，不能推广为任意top-k混采都无偏。§6 的实体链接实验比较负例来源和评分架构。

这直接支持第三个解释：候选 CE 和 in-batch CE 可能在优化不同的负例分布，而不是两个任务互相破坏。它的理论对象是文本标签全空间、条件 hard-negative 和 sampled softmax；本项目候选池受质量过滤、二维别名和图资格约束，训练时均匀抽身份而非按当前模型分数抽取。因此只能用于构造“负例分布/估计误差”诊断，不能直接声称 A12 梯度有偏或需要 hard-negative mining。

来源：[ACL Anthology 页面](https://aclanthology.org/2021.naacl-main.86/)、[论文 PDF](https://aclanthology.org/2021.naacl-main.86.pdf)。原文§6.1脚注2给出官方代码；现已在固定commit上审核训练、混采及正例处理，原文和代码的差异、真实源码行号与下载指纹集中于[批次P2补充](optimization_batch_20260912.md#可核验原文及机制边界)。未运行外部实现。

补充的 [ANCE 官方仓库](https://github.com/microsoft/ANCE) 和其 [`run_ann_data_gen.py`](https://github.com/microsoft/ANCE/blob/master/drivers/run_ann_data_gen.py) 显示另一种负例来源：由新 checkpoint 重新编码训练语料并刷新 ANN 负例文件；它要求版本化刷新和正例排除。本项目 D31/D32 已显示模型分数池与结构池不同，D33及正式A22的成本和最终未晋升结论现已完成，见批次文档。ANCE 的刷新循环不构成当前梯度冲突证据。

### 多正例目标：概率分配与前列/深层取舍

Wang等《Training Dense Retrievers with Multiple Positive Passages》，本轮绑定实际读取的
[arXiv 2602.12727v2](https://arxiv.org/pdf/2602.12727v2)（2026-08-11；PDF注明KDD 2026）。
§3.2 Eq.(6)/(7)分别为平均正例log-prob与正例集合边缘化；§3.3 Eq.(10)/(11)表明后者
偏重当前高分正例。Table 4的人工/LLM混合正例对照中，前者MRR@10为28.45%、R@1000
为95.65%，后者30.43%/93.10%，并非整体改善。Table 2/3/5也不支持边缘化普遍占优。
文本相关性及LLM标签质量不同于同分子的真实重复测量；没有S2M-only/M2S-only隔离证据。
本地D04只证明质量batch中正例重复较多，还未证明概率均分有害；因此当前只支持下方
共享forward原始分数的CPU诊断，不启动loss改动。

[官方实现](https://github.com/Trustworthy-Information-Access/Multi-Positive-Passages/blob/a3b7d8f12d218205d712e5dd6298eba20a74aa7c/src/tevatron/modeling/encoder.py)
固定commit为`a3b7d8f12d218205d712e5dd6298eba20a74aa7c`；`joint_lh`仅在
`normalize_loss_by_positive=true`时除以正例数，而其参数默认false，不能将默认分支
直接当作Eq.(6)或当前生产loss的复现。没有执行外部代码。
原文归档为`/data1/zyl/papers/2602.12727v2_Training_Dense_Retrievers_with_Multiple_Positive_Passages.pdf`，
PDF SHA为`dc845cbd2946f709e2ae189d78ddfa47cc4a7889560e57729f30d1c24439371e`；
来源及官方commit见同名`.source.json`。v1网页也已读取，新增结论以v2原文和固定代码为准。

## 固定梯度观察（执行与独立复核已完成）

以下范围与判读规则在真实梯度观测前固定；准备通过后保存单次派发回执。实现阶段不
增加batch、不读取val/test、不试探更高学习率或更新参数。首轮仅执行eval模式；训练
模式敏感性和负例source-swap仍需由首轮证据决定，不与首轮自动串联。

### 固定工件和 query

使用 A12 选中权重、A12 已审计 candidate metadata、A12 epoch 22 的已记录 query 顺序。预登记从 `stage2_epoch022.npy` 的位置切出 8 个真实 batch，每个 128 query，位置起点为：

```text
0, 24576, 49152, 73728, 98304, 122880, 147456, 193920
```

每个 batch 保留该工件中的原顺序；不重新随机 query，不读取 val/test。对每个 raw query 按已审计的 `seed=42, epoch=22` 重新生成最多 16 个二维身份负例，保存 candidate molecule indices、source positions、identity keys、negative_ptr 和输入 SHA。query 的正例标签和 in-batch multi-positive mask 从同一训练 source 映射构造。

这 8 个 batch 取自质量分块顺序的不同位置，同时维持 `batch_size=128` 和负例预算16。它们不是独立随机样本，只能逐批描述固定输入；对其 bootstrap 不能建立总体显著性。该观察不替代完整训练覆盖，也不产生 checkpoint 或训练候选文件。

### 前向和随机性

首轮使用 `model.eval()`，保持 autograd 开启，关闭 dropout；使用固定的原始谱图和未增强合规图张量，候选负例仍按正式身份和 source order 选择。这样测到的是目标函数和负例来源在固定 checkpoint 的几何关系，避免 dropout、worker RNG 和图扰动把方向差异混在一起。记录 `eval_mode=true`、`graph_augmentation=false`、`spectrum_augmentation=false`。

如果首轮结果接近决策边界，只允许在同一 8 个 batch 上做一次敏感性复查：固定 NumPy/Torch RNG、预物化每个正负图和谱图 augmentation，使用 `model.train()` 但不更新参数；同一 shared forward 中先得到谱图和正例分子 embedding，再得到候选负例 embedding，所有分项 loss 都复用这次 forward。敏感性复查不改变 batch、候选采样或权重，也不扩展 query。

`logit_scale` 直接从 checkpoint 原 tensor 执行 `exp().clamp(max=100)`，不重估温度。分数和梯度统计使用 float32 forward；统计时另以 float64 累加标量和 cosine 分子，避免先转 float64 改变模型数值路径。

### 分项 loss 和梯度

对每个 batch 只做一次 shared forward，然后通过 `torch.autograd.grad(..., retain_graph=True)` 取得下列分项梯度，不调用 optimizer、不写 `parameter.grad`、不执行 `step`：

1. `g_s2m = grad(L_s2m)`：in-batch 谱图→分子方向。
2. `g_m2s = grad(L_m2s)`：in-batch 分子→谱图方向。
3. `g_IB = grad((L_s2m + L_m2s)/2)`：代码实际的 bidirectional in-batch loss。
4. `g_C = grad(L_C)`：自然候选 spectrum→molecule CE，候选计数和 source positions 使用真实 16 预算。
5. `g_A12 = g_IB + 2*g_C`：只作为算术合成对照，不更新模型。

参数组逐一报告：

```text
all_trainable
spec_encoder
spec_proj
mol_encoder
mol_proj
logit_scale
```

每组保存参数数量、非零梯度参数数量、`||g||`、RMS、`2||g_C|| / ||g_IB||`、`cos(g_IB,g_C)`、`cos(g_s2m,g_C)`、`cos(g_m2s,g_C)`、最小/中位/最大分层 cosine。高维组的总梯度向量按固定 `named_parameters()` 顺序拼接；缺失梯度按零填充并记录，不能静默丢层。

每 batch 记录：

- `L_s2m`, `L_m2s`, `L_IB`, `L_C`, `2*L_C` 及 query loss 分位数；
- 原始 norm、每参数 RMS、单位归一化后的 cosine、负 cosine 是否触发；
- `g_A12` 相对 `g_IB` 的方向变化和 norm 变化；
- candidate negatives 与 batch molecule identities 的重合数、二维别名排除计数、当前正负 logit 分位数、每 query 实际负例数；
- 质量分块位置、raw query 顺序 SHA、candidate sample SHA、checkpoint/model/config/source SHA。

同时保留这次shared forward的原始in-batch logits、positive mask和候选CSR logits，
以独立float32/bool NumPy工件绑定上述query顺序，JSON只记录路径和SHA。增加
`cos(g_s2m,g_m2s)`复用已有梯度；不增加forward或反向次数，不保存学习embedding缓存。
这使后续CPU能够核对多正例概率分配，而无需重复GPU诊断。对每个方向与batch分别计算：

```text
L_avg  = -mean_{p in P} log softmax(z)_p
L_marg = -log sum_{p in P} softmax(z)_p
dispersion_gap = L_avg - L_marg - log(|P|)
               = log(mean_{p in P} exp(z_p)) - mean_{p in P} z_p >= 0
```

该gap由正例logit不均等决定；它不是负例难度或模型收益，不能把恒成立的非负值视为
改loss的依据。若同身份分子表示相同，S2M正例项可只相差常数；不同测量谱导致的M2S
差异则需结合真实方向梯度和正例概率集中度判断。集合边缘化会降低弱正例的相对拉力，
可能放弃困难测量，不能预设优于当前平均log-prob目标。首轮只报告这些训练输入统计，
不据此自动注册单向训练、边缘化训练或新的正式attempt。

候选源解释首先比较 `g_C` 与 `g_s2m`，再比较 `g_C` 与 `g_m2s`。如果 `g_C` 只与 `g_m2s` 冲突，问题更接近双向不对称；如果与 `g_s2m` 冲突且候选负例明显更高分/更接近质量池，才支持候选难度和目标几何共同作用。首轮不添加结构相似池、模型分数池或额外负例；如果 source 解释仍不清楚，后续最多在同一 batch 做一个 16 负例的 batch-molecule source-swap 对照，并单独登记。

### 判读规则

以下现象可以使 H2 更值得继续检验，但不证明有害冲突或自动支持训练：

- `cos(g_IB,g_C)` 在不同固定 batch 中重复为负，报告全部原值及其选择范围，不作总体置信区间或显著性解释；
- 负方向在 `spec_encoder/spec_proj` 或 `mol_encoder/mol_proj` 等有效参数组重复出现，而非只由 `logit_scale` 或极小层贡献；
- 分开报告梯度 norm 和 cosine，避免把幅度变化写成方向变化；单位化后的 cosine 不重复计为证据；
- `g_s2m` 与 `g_C` 的关系能解释候选方向，且不是某一批身份重复/别名异常独占；
- 投影前后的方向和范数变化仅用于说明干预幅度；变化本身由投影定义保证，不是模型收益证据。

支持“尺度主导”的证据是 cosine 大多非负、`2||g_C||/||g_IB||` 明显改变而单位化方向稳定。支持“负例来源/任务难度”的证据是候选负例的 logit 和身份池统计明显不同，`g_C` 与 `g_s2m` 方向没有稳定负值，或 source-swap 能解释差异。上述两种结果都不足以派发梯度投影训练。

即便这些现象出现，也应先讨论近驻点正常取舍、固定 checkpoint 局限，以及为何投影比现有 H1 方案有更高信息价值。满足机制适用性和成本条件后才考虑受控训练，不要求先证明训练收益；当前条件尚未满足。诊断草案不改变候选采样或损失，不占用第二项正式尝试。

## 与现有尝试的关系

A04/A12 的结果支持自然候选 CE 对 Mass 检索有用；A12 的权重 2 是当前 incumbent 条件，但它只提供一个加权合成目标。A19 的前列/深层 trade-off 来自图增强开关，A21 的失败来自候选分母校正；二者都不能替代分项梯度测量。H1的D31–D33及A22已经完成，本诊断不改写其结果，也不自动组合模型分数负例或其它未晋升设置。

本轮不使用 A19/A21 的 checkpoint 进行梯度诊断，不拼接不同 run 的损失或分数。固定 A12 epoch22 是当前可复核 incumbent；它的 selection 和 source fingerprints 已在 A12 完成审计中绑定。所有后续输出若实际派发，必须放在外部 `/data1/zyl/SpecEmbedding/audits/` 的全新目录，不写 `/home`，并保留失败现场。

## 本次实现与资源隔离

新增诊断入口独立于训练器，只读共享已审计输入；模型state、参数及buffer在执行前后
核验不变。分项梯度用`autograd.grad`取得，缺失梯度明确记录，所有`parameter.grad`
保持未写入；不调用optimizer、不保存新checkpoint。合成测试须验证两个方向的多正例
分解与既有loss一致，覆盖同向、反向、零梯度、缺失参数和非法输入，不能以测试通过
替代真实梯度证据。CPU准备仅物化这8个训练batch，保留完整训练来源与精确采样指纹。

原登记要求GPU派发前等待21模型分组补测的原控制器退出，并核验其结果，不能改动
活跃计划或guard。首项补测现已因Unix socket临时路径过长故障退出，原进程/worker
退出及现场保留已独立复核，详情见[补测故障处置](grouped_test_evaluation_v15_20260912.md#已冻结批次与运行入口)。
本诊断接着执行现有GPU0/1显存准入、UUID绑定及每卡任务限制；诊断结束后再以修复的
独立源码恢复补测，不并发派发两条GPU流程。本次GPU观察和独立CPU复核现已完成，
结果与下一步决定见下文。

实现已提交为`82a0e23`：入口`diagnose_alignment_gradients.py`、独立梯度helper与
多正例CPU统计helper均不改变生产训练路径。独立验收165项相关CPU测试通过，Ruff、
compileall、`git diff --check`通过；回执及JUnit集中于
`/data1/zyl/SpecEmbedding/audits/h2_gradient_acceptance_20260913/`。

CPU准备正常退出，用时88.84秒；原controller/child均已退出。独立CPU复核通过：
194119条完整来源顺序为无遗漏排列，8个固定位置对应1024条不重复训练query，每条
16个不同二维身份自然负例且排除正例。61份绑定文件的SHA、有限float32谱图数组与
manifest/receipt一致；没有使用验证或测试记录。集中工件入口：

- 固定源码：`/data1/zyl/repos/SpecEmbedding-h2-gradient-20260913`，detached
  `82a0e23cbb1887fecfabfd04fbe5b49d8be59c0a`；不修改活跃源码。
- 派发根：`/data1/zyl/SpecEmbedding/audits/h2_gradient_prepare_launch_20260913/`；
  `launch.json`绑定命令、源码及A12输入SHA，SHA为
  `ab22350144e3afe4e09c7d266117901b0a35a86f7c6e496ec6edb39f46ffba07`。
  同目录`runtime_params.yaml`为原A12配置的逐字节副本；`dispatch_request.json`、
  `dispatch_receipt.json`、`dispatch.lock.json`、`child_launch.json`记录单次启动，
  `prepare.log`保留轨迹，`exit.json`记录`returncode=0`。
- 输入输出根：`/data1/zyl/SpecEmbedding/audits/h2_gradient_inputs_20260913/`；
  `manifest.json` SHA为`5407ff39fe134f1f8e06c097bb5edc4b5fbd6da251120d9617a3745eb06d3e0b`，
  同目录保留8个batch工件、完整来源顺序和`receipt.json`。
- 独立复核：`/data1/zyl/SpecEmbedding/audits/h2_gradient_input_verification_20260913/verification.json`，
  SHA为`4080a8465ffeaca06287e1fcdc76b2380dc0c92f48d8485e2b3194a9251c63e4`；
  逐批统计集中于此，不把重复身份数量本身当作损失有害的证据。
- 独立runtime：`/data1/zyl/SpecEmbedding/runtime/h2_gradient_preparation_20260913/`。
- 预登记GPU模板：`/data1/zyl/SpecEmbedding/audits/h2_gradient_gpu_plan_20260913/plan.json`，
  SHA为`e3bd5a72d1f6f94afc97fa63ed8b9f338e0cd250e761ff72fb76e4669bede050`。
  模板由下述单次启动回执绑定；不能直接执行未绑定GPU的模板。
- GPU启动根：`/data1/zyl/SpecEmbedding/audits/h2_gradient_gpu_launch_20260913/`；
  `launch.json` SHA为`b55b9ba0ba965a6eb1e5ede484b058b02f746a11e21f4b9e0d7a34933ae75713`。
  `controller.py`及其8项独立CPU回归集中于相邻`h2_gpu_controller_acceptance_20260913/`；
  `host_preflight.json`核验来源与原进程退出，`gpu_admission.json`绑定物理GPU1至显式
  `cuda:0`，`child_launch.json`和`exit.json`记录唯一子进程正常退出。
- GPU结果：`/data1/zyl/SpecEmbedding/audits/h2_gradient_observations_20260913/`；
  `receipt.json` SHA为`3b0e2cff586294803e9186f0a763f4af5f92d24a2cf4deb7d89c137e717c0500`，
  `raw_forward_observations.json`绑定8份原始分数/正例mask/候选CSR工件。
- 独立CPU结果复核：`/data1/zyl/SpecEmbedding/audits/h2_gradient_result_audit_20260913/audit.json`，
  SHA为`34dd27c899a3c3c4c8be85d3c7ed8de222fc51e19f21e6a3fa384c546b45c003`；
  同目录保存按方向的逐query多正例统计，完整逐batch、逐组与逐层轨迹仍引用原receipt。

CPU准备、原补测及GPU诊断等待均已由指定`gpt-5.6-luna/low`子代理完成。主代理复核
实际工件；GPU子进程总用时82.76秒，其中诊断函数21.47秒。没有optimizer调用、参数
更新或`.grad`写入，模型state SHA和RNG前后不变；不生成checkpoint或新增attempt。

### 结果与决定

固定8批中，`cos(g_IB,g_C)`仅1批为负，范围−0.1117至+0.5244；谱图塔聚合8批全部
为正，分子塔仅1批为负。局部层确有冲突，不能写成“完全没有冲突”，但没有观察到
预登记所要求的跨批次稳定主塔冲突。`cos(g_m2s,g_C)`在全参数层面8批均为正，故
本结果也不支持删除M2S方向。**不启动PCGrad或其它梯度投影正式训练。**

候选加权梯度幅度比`2||g_C||/||g_IB||`为1.040–3.415，中位数1.989；两类负例身份
重叠很低。这更符合尺度及负例来源不同的解释线索，尚不证明某一项有害，也不足以
决定自适应权重、增加负例或新的loss配方。固定选中checkpoint附近的正常取舍、eval
模式及8个非独立随机batch的局限仍保留，不把此结果推广至整个训练轨迹。

CPU原始分数重放的最大loss绝对误差为`2.58e-7`，梯度范数组合恒等式最大相对误差为
`7.61e-8`。每批119–126/128条query含多个正例；S2M正例分散gap仅约`2e-13–4e-13`，
M2S平均gap为0.0509–0.2368。前者符合相同分子重复表示，后者显示同结构测量谱的
得分差异；两者都不是训练收益。M2S集合边缘化可能减少困难测量的拉力，仍不据此
启动边缘化或单向训练。

下一步优先复用已有训练/验证候选分数检验泛化差距，并补充与本地多正例/尺度现象
匹配的原文证据；不重复GPU观察、不机械增加正式尝试，不使用测试分组选择方案。
当前模型incumbent仍为A12，本诊断没有新的验证、测试或SOTA结论。
