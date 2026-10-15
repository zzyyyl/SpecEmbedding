# 等待期间的跨领域方法筛选

状态：**A32验证审计后暂缓W1；A33成本超门槛暂缓；P1/A34验证、冻结后完整分组测试与配对诊断完成，整体退步且未晋升；本批结束，第二机制延后。**
本页接续[研究队列](research_queue_20260916.md)，不取代A31/A32批次或实验卡。
本批最终证据与后续停止/延后理由见[A34交付](a34_completion_20261016.md)：验证目标间隔和
parent命中保留预测未出现，削弱这一具体PA适配；不从测试子集选择新设置，不机械补第二项。
研究目标仍是单谱图到分子的双塔检索，Top-1优先、MRR为辅；完整train/val、Mass自然
候选、二维身份、无forcing和晋升门槛不变。W1初始条件在A32结果未知时登记，现已按其
完整验证审计更新执行判断；后续分子塔研究另列于文末，不使用中途成绩或任何test分组结果制定下一设置。

## 当前问题与竞争解释

| 假设 | 能解释的验证观察 | 反证或缺口 | 应额外出现的现象 | 最小区分动作与启动条件 |
| --- | --- | --- | --- | --- |
| 续训偏离了已有有效表示 | A31普通续训五项退步；A32也有前列/深层取舍 | 不能单独证明遗忘；A32前列收益未达预登记实用幅度，A22从头训练 | 同起点模型之间的固定参数插值有机会恢复parent命中，同时保留新增命中 | W1优先触发条件未满足，本次暂缓；不降低门槛扫描插值系数 |
| 候选目标对容易/困难query的梯度分配不合适 | A12候选增权有效，A22负例改变带来取舍；F1已有小q | 训练拟合已强，减弱容易样本梯度也可能保护泛化；q小不是因果证据 | 适合的重分配需改善未见结构，而非仅降低训练loss | 复用F1/H2，DCL不因小q重新开训；SL@K先过单正例及阈值可实现性检查 |
| 同结构不同测量的表示不稳定 | 既有H2/G5显示多正例分数与条件差异 | 条件差异未证明一致性训练有效；A20/A26未整体晋升 | 训练一致性若有效，单谱完整验证也应改善，而不依赖测试多谱合并 | MVP原文/源码未隔离出符合本协议的足够证据，保持延后；不重做身份计数报告 |
| 教师互补存在，但未能充分传给当前学生 | C1固定融合改善；A32优于A31却未晋升；D2完整验证KL大于fresh A12及A31 | 固定温度KL不等于检索，A12占教师一半；未隔离容量、增强或校准 | 泛化或视图解释应额外预测训练采样以外的教师拟合行为 | [D2已完成](research_queue_20260916.md#d2教师信息在完整验证候选上的传递诊断)，削弱已充分传递分布的解释；先补机制依据，不直接扩大模型或扫权重 |

以上是竞争解释，可能共存；排名迁移、固定分数统计和参数插值都不能独立建立因果。
原始证据沿用[A31卡](../attempt_31.md)、[C1](research_queue_20260916.md#c1固定a12a22表示互补性检查)、
[H2](research_gradient_alignment_20260912.md)、[F1](identity_frequency_20260915.md)和
[泛化诊断](research_generalization_20260913.md)，不复制原实验表或生成相同报告。

## 候选决策表

| 候选机制 | 本地瓶颈证据 | 原论文直接证据 | 协议差异 | 与既有尝试区别 | 可证伪诊断 | 成本与决定 |
| --- | --- | --- | --- | --- | --- | --- |
| W1：parent与续训模型固定参数插值 | A31退步；A32共享A12权重起点，但其Top-1收益未达优先触发幅度 | WiSE-FT同一次微调前后插值的独立对照；固定0.5另列结果 | 外部CLIP预训练、图像分类和分布偏移，不是未见分子检索 | A23末段五个epoch参数均值；本项固定起点与选中终点，不是C1分数融合或A12/A22跨初始化混权 | 一次完整val、固定0.5、不更新参数；保留原启动条件 | 实现小；需重新编码一套模型及fresh parent；**本次暂缓** |
| 按预测熵动态混合参数 | C1只支持互补，没有熵能识别可靠模型的本地证据 | DaWin比较动态选择、输出融合与参数融合；含温度校准/分布修正 | 分类任务、可利用整批无标签test；本地候选池随query变化 | 每query不同模型，区别于固定W1 | 先需要可靠性和候选量控制证据；本轮不启动新的熵扫描 | 多模型编码及动态分子缓存成本高，**延后** |
| Q1：Top-k分位数加权候选目标 | 前列/深层取舍使其有研究价值，尚无阈值病因证据 | SL@K固定backbone替换loss的排名对照 | 多正反馈推荐、NDCG、多负例；本地单目标、16负身份 | 是query正例权重，不是A22负例采样或A21分母校正 | 先检查目标未命中时的权重及阈值误差；代码已发现本地预算无法直接运行K=20 | 损失算子小，刷新阈值可能昂贵；**保留研究，不登记训练** |
| 候选CE去耦 | F1可复用q；不需要新增模型编码 | DCL图像正证和句子相似度反证均已核验 | 单正例固定温度与本地学习scale/多正例不同 | 候选单正例与此前M2S去耦不是同一计算路径 | 小q只说明梯度乘数；现有泛化差距未消除，见下 | 代码小但可能强化过拟合，**保持延后** |
| 多测量一致性视图 | H2/G5提供异质性线索，A20/A26也是反证 | MVP含多视图训练与共识输入；全文消融没有全rank一致收益 | 目标分子式峰标签、跨谱共识与query分母不同 | 不是现有多正例mask；需要真实新视图 | 新增代码核验未消除输入差异；不重算旧报告 | 新视图缓存及forward成本，**延后完整MVP** |

## 原文与官方实现核验

### W1与动态插值：同一研究线的两种成本

**Robust fine-tuning of zero-shot models**，读取
[arXiv 2109.01903v2](https://arxiv.org/html/2109.01903v2) §3 Eq.(1)、§4 Table1、
Appendix C.3.2。核心是`theta=(1-alpha)*theta_parent+alpha*theta_finetuned`。
Table1分别列固定`alpha=0.5`和按结果选择的最优alpha，不能混用；全网络参数平均
不等于输出平均。[官方实现](https://github.com/mlfoundations/wise-ft/blob/master/src/wise_ft.py)
的`_merge`及`wise_ft`已读：普通路径逐参数加权，另有Fisher路径；本计划只考虑普通固定
路径。主分支内容用于机制核验，实施前仍要固定本地源码，不把可变分支当复现实验commit。
本地A12是同任务监督训练模型，不能称为原论文的零样本基础模型；正证支持低成本检验，
不证明已有排名损失源于灾难性遗忘。

沿此线读取**DaWin: Training-free Dynamic Weight Interpolation for Robust Adaptation**，
[ICLR2025会议原文](https://proceedings.iclr.cc/paper_files/paper/2025/file/1fa1ab11f4bd5f94b2ec20e794dbfa3b-Paper-Conference.pdf)
§3.2 Eq.(1)、§4.2 Table5及Appendix A.1；
[官方代码](https://github.com/naver-ai/dawin)README伪代码明确先编码两个模型求预测熵，
再按query插值。正文默认的分布offset使用整批test信息，并在ID val校准温度；不能省略
这些条件而归因全部结果于简单熵权重。本地分子塔随query改变会使单一候选embedding
缓存不再通用，这是本地计算路径的推断。当前没有采用其test适配、动态路由或多模型推理。

### Q1：直接面向Top-k的目标也需要检查适用条件

**Breaking the Top-K Barrier: Advancing Top-K Ranking Metrics Optimization in
Recommender Systems**，读取[arXiv 2508.05673v1](https://arxiv.org/html/2508.05673v1)
（KDD2025）§3.1 Eq.(3.5)、§3.2 Theorem3.2及§4 Table2。
损失用`sigmoid((s_positive-beta_K)/tau_w)`乘softmax项；beta是排名阈值。
Table2在相同推荐backbone上比较loss，提供直接证据；不同模型组合不是本地收益预测。
其界的推导区分至少两个命中、一个命中，零命中不在同一保证内；我们单目标query的
未命中不能被忽略。论文实验使用较多负例估计阈值，不能从有界误差定理推断16个负例足够。

[官方实现](https://github.com/Tiny-Snow/IR-Benchmark/blob/main/src/itemrec/optimizer/optim_SLatK.py)
的`cal_loss`、`cal_quantile`及`step`已读取（2026-09-16 main，尚未冻结复现commit）：
`cal_quantile`对正例和采样负例直接取第K大，并周期性刷新；`cal_loss`权重参与反传，
其softmax项只累加负例差值，不能直接等同本地包含正例的CE。单正例加16负例只有17项，
原`topk(...,20)`在该预算下不可运行。简单改成第17大、固定旧教师阈值或增加负例预算
都改变机制/预算，不能静默处理。当前无需GPU就能排除“直接替换即可”的方案。

若后续恢复Q1，只复用D33完整train分数及F1原采样source，先一次性对照完整自然池
阈值与原16负例估计，报告阈值排序误差、目标在阈值内/外的权重和梯度分配，含零命中
query。保持二维身份、原source及全分母，不扫描K/温度，也不把固定分数上的loss降低
称为检索改善。正式训练前必须解释小预算阈值如何成立及难query不会被不合理忽略；
目前这两项证据缺失，故不新增attempt。

### DCL和MVP：复查既有方向，不重新包装

[DCL v3](https://arxiv.org/html/2110.06848v3) §3 Eq.(7)–(9)（HTML编号）的单正例梯度乘数为
`q=1-p_positive`。本次重新打开原文和[作者代码入口](https://danielchyeh.github.io/DCL/)，
沿用[既有正反文献证据](research_generalization_20260913.md#本次实际检索与原文证据)。
F1的同A12原16负身份、完整train离线CE/q已经覆盖该量，不重新生成同一报告。
小q不等于有害饱和；当前明显train/val差距使持续增大容易训练样本梯度可能适得其反。
学习scale下去耦还需检查温度行为，多正例M2S不再满足单正例统一倍数关系。
不把A29 sigmoid失败或A21分母校正失败当作DCL实验，也不因换个损失名自动重启。

**Learning from All Views: A Multiview Contrastive Framework for Metabolite Annotation**，
[Analytical Chemistry 2026 / DOI 10.1021/acs.analchem.5c05675](https://doi.org/10.1021/acs.analchem.5c05675)。
本次复用完整PMC JATS与来源SHA，复核Eq.(1)–(4)、§3.5–3.6及正文对Table S4/Figure S8
的讨论，未把无法访问的附件数值当作新核验。沿用[R14输入边界](massspecgym_optimization.md#r14多视图与局部匹配的输入条件)。
新增核验[官方MVP源码](https://huggingface.co/spaces/HassounLab/MVP/tree/d9df2102746ae662c69f6ff7c52c02a46cf1fb18)：
`MultiViewContrastive.compute_loss`遍历视图pair，`ContrastiveDataset`按SMILES选谱，
`generate_cons_spec_formulas`构造同身份共识。默认YAML开关不等同论文完整四视图配置；
按身份每次取一谱也不能直接继承本地每轮全query覆盖。原文训练一致性和测试共识可在
概念上拆分，但现有证据没有证明删去目标分子式、共识测试后仍有独立收益，暂不训练简化版。

## W1条件诊断计划

这是一项**下一批候选的固定诊断**，不是A32的新选优策略，也未派发。
本次判定：A32完整验证审计后，Top-1相对fresh A12增加0.1287个百分点，未达到下述
优先触发的0.2个百分点；虽然深层排名退步，本次仍暂缓W1，不降低门槛或扫描alpha。
详见[批次结论](research_queue_20260916.md#本批验证结论与下一步)，保留原登记条件如下：

1. 先完成A32完整验证、教师机制审计及A31配对比较，冻结其原选中checkpoint和决定。
   若A32已整体晋升，先以新incumbent审视剩余瓶颈；若五项均无实用改善，不机械进行
   插值。优先触发情形为相对fresh A12的Top-1增加超过0.2个百分点，但Top-10/20
   有超容差损失，且审计排除了输入/实现错误。
2. 只绑定A12 epoch22与A32按原规则选中的同一起点续训权重，固定`alpha=0.5`。
   不把随机初始化的A22直接混权，不扫描层、比例、epoch或多个失败模型。
3. CPU先核对两checkpoint来源、参数键/shape/dtype、全部构造参数及buffers，逐项确认
   可合并性；浮点模型参数一次取均值，非浮点buffer必须相同，否则停止并重新说明配方。
   输出为独立衍生checkpoint及manifest，保留两侧原件；不继承optimizer或更改A32 selection。
4. 使用冻结源码、独立runtime和新embedding缓存，经原显存准入后完整重编码val19,423。
   不复用旧模型embedding冒充新模型；图/token等确定性缓存仅在原指纹一致时只读复用。
   同时核对fresh A12、完整candidate/index/source、二维正例及原并列规则。
5. 报告同一个衍生checkpoint的Top-1/5/10/20、MRR及相对两端的命中获得/丢失。
   研究门槛固定为相对fresh A12 Top-1增加超过0.2个百分点，其余Top-k不低于−0.2
   个百分点、MRR不低于−0.002；不拿两端不同指标拼成新结果。未通过则停止本固定
   插值，不靠更小alpha退回parent来声称恢复成功；通过后作为独立模型接受完整审计和
   既定晋升复核，而非自动晋升或替换A32的结论。
6. 这项无需新训练，成本是一套新模型的完整验证编码及fresh父比较；实际耗时/显存
   由准入后记录，不继承文献的“无额外成本”说法。若进而提出表示保持的正式训练，
   必须单独预登记唯一机制及对照，不能从插值有效直接推出正则或蒸馏配方有效。

任何后续正式训练仍按最多两个的新批次受控推进，先执行证据最强的一项再判断第二项。
正式模型登记才添加`attempts.md`/实验卡；本页研究候选不占编号、不冒充排队。
本轮新增三篇PDF已保存于`/data1/zyl/papers/`：`2109.01903v2_WiSE_FT.pdf`、
`ICLR2025_DaWin.pdf`、`2508.05673v1_SL_at_K.pdf`，相邻`.source.json`保存原文URL、
版本和SHA。DCL/MVP复用已有原文，不重复下载。未执行外部训练代码或加载外部权重。
单seed与反复使用验证集做研究选择的边界不变；test只在选择冻结后完整报告，不能追加
子集探索来决定上述机制、温度、权重或启动条件。

## D2之后：区分分数尺度与相对关系

以下是D2完成后实际联网补读的机制，尚未新增训练。D2没有证明泛化不足的具体成因；
固定温度KL同时受候选相对关系和分数离散程度影响，须分别检查，不能用较小辅助损失
代替检索收益，也不能改写A32的冻结结论。

| 候选 | 原文直接证据与协议差异 | 本地依据、反证和执行判断 |
| --- | --- | --- |
| S1：每query标准化后蒸馏 | Logit Standardization的Table4固定温度及各行loss权重，对照有/无标准化；任务为CIFAR-100分类，固定类别而非动态分子候选 | D3中A32相对A31的尺度和关系误差都降低，未触发预登记的尺度失配条件；小样本方差还可能放大梯度。**本轮不优先，不登记训练** |
| R1：只传递有效难负例间的排序 | CPRD §3.2、Table4–5比较分数蒸馏、归一化margin和局部排序；含冻结ALBEF、CC3M预训练及momentum队列 | 本地没有跨编码教师的匹配概率，原有效负例阈值不能套在cosine上；完整机制改变采样/队列，成本高于S1。暂缓，不简化成任意pairwise loss后声称复现 |

**Logit Standardization in Knowledge Distillation**：读取
[arXiv 2403.01427v1](https://arxiv.org/html/2403.01427v1) §4.2–4.3、Algorithm1–2、Table2–4；
[CVPR2024会议页](https://openaccess.thecvf.com/content/CVPR2024/html/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.html)
核对出版信息，会议PDF访问失败，细节引用以上v1。
核心是在softmax前分别计算`(s-mean(s))/std(s)`，再用共享base temperature。
[作者KD.py](https://github.com/sunshangquan/logit-standardization-KD/blob/master/mdistiller/distillers/KD.py)
已读，std参与反传，教师与学生使用同一image输入；实际采用`torch.std`默认样本标准差
及`1e-7`，与Algorithm1的总体方差表达不同，小候选池须明确选择，不能忽略。
目前只核验可变master机制，未冻结本地实现commit；大容量分类教师及其权重不引入本项目。

**How to Make Cross Encoder a Good Teacher for Efficient Image-Text Retrieval?**：读取
[arXiv 2407.07479v1](https://arxiv.org/html/2407.07479v1) §3.2、§4.3、Table2–5，
[CVPR2024会议页](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_How_to_Make_Cross_Encoder_a_Good_Teacher_for_Efficient_CVPR_2024_paper.html)
核对发表信息。方法按学生分数挖难负例，用教师匹配分数区分有效负例，再用对比目标
学习局部顺序；Table4包含不筛选时退步的反证。实验有3M图文预训练与大队列，本地
固定cosine双塔教师和结构互斥划分不同。本次未找到可与作者确认绑定的官方代码，
不把二手实现当作原实现；完整方法仅作机制参考。

两篇v1 PDF分别归档到`/data1/zyl/papers/2403.01427v1_Logit_Standardization_KD.pdf`和
`/data1/zyl/papers/2407.07479v1_CPRD.pdf`，相邻`.source.json`含URL、版本与SHA。

### D3条件诊断预登记

状态：**按预登记完成并复核，未满足S1优先条件**；执行前计划为`5c80a1c`。
仅复用D2已绑定的全部19,423条val保存分数与原candidate
mask，C1等权教师不变。每个query分别报告有效候选的总体标准差、学生/教师标准差比、
Pearson相关系数，以及`E=mean((z_student-z_teacher)^2)/2=1-rho`。
这里`z=(s-mean)/std`只用于尺度无关的关系诊断，不是新的训练目标或温度选优。
汇总A32、A31、本轮fresh A12的均值、中位数和配对差值；方差不超过`1e-12`或少于
两个有效候选的query单列数量与原因，完整清单不丢弃、不改变检索分母。

若A32相对A31的E均值和中位数均降低，而`abs(log(std_student/std_teacher))`均值
和中位数均升高，则支持“相对关系与尺度出现不同变化”这一有限解释，S1可进入下一批
实现评估；反向或不一致则不优先S1，不扫描温度求有利KL。正式训练还须检查原17项
采样的方差与梯度稳定性，固定标准差定义、mask、退化行处理、权重和唯一对照；
静态标准化只保序，绝不称为已提高Top-1。本诊断不覆盖视图差异，不追加test读取。

实际全部19,423条均可诊断，无退化或缺失行。以下四列均为固定教师上的描述性量：

| 对象 | E均值 | E中位数 | abs(logratio)均值 | abs(logratio)中位数 |
| --- | ---: | ---: | ---: | ---: |
| fresh A12 | 0.029715 | 0.023571 | 0.171259 | 0.165828 |
| A31选中epoch3 | 0.065241 | 0.050588 | 0.152677 | 0.144840 |
| A32选中epoch3 | 0.065012 | 0.049060 | 0.123842 | 0.107846 |

A32−A31的逐query E差均值/中位数为`−0.000229/−0.001559`，尺度误差差为
`−0.028835/−0.034369`，两类误差均下降；相对fresh A12则E升高、尺度误差降低。
因此预登记的“关系改善而尺度失配加重”未出现，**不优先执行S1**。这不否定原论文，
也不代表完整分布已经匹配：D2的KL与D3的全池二阶汇总权重不同，后者不能刻画所有
候选关系，且A12参与教师构造；不将这些描述性量替代Top-1/MRR或强行归因视图。

CPU耗时8.57秒、峰值RSS904.86 MiB；5项synthetic测试通过，root重算逐query汇总、
配对差值并核验`E=1-rho`、sigma/ratio等恒等式。集中入口仍为
[`a31_a32_20260916`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/)下
`d3_scale/{summary.json,per_query.npz,output_manifest.json}`、`d3_scale_preparation/`和
`d3_scale_control/{launch.json,exit_code.txt,root_verification.json}`。
summary SHA为`55726c47e2f4c435d504a0541173c1d1405f0a2b7b397dc324d3e11fd17f3119`；
root回执SHA为`6871467a6f1ece8e82b94bf63221ecf35d4f6ef27add1dce6ada645404f0852b`。

### S2：师生视图一致性，保留相反证据

**Knowledge distillation: A good teacher is patient and consistent**，
[arXiv 2106.05237v2](https://arxiv.org/html/2106.05237v2) §3.1.1/Figure2–4直接比较固定、
独立和相同增强视图，支持其函数匹配目标下的同视图训练。其BiT教师使用ImageNet-21k
预训练，学生没有本地hard CE配套，优化周期及调参规模远大于本地；不能移植其收益或
长训结论。[作者代码入口](https://github.com/google-research/big_vision)为`proj/distill`，
本次核验原文及项目入口，尚未完成本地可复现训练算子审计。

反证来自**Self-training with Noisy Student improves ImageNet classification**，
[arXiv 1911.04252v4](https://arxiv.org/html/1911.04252v4) Algorithm1、§4.1/Table6：
clean teacher/noisy student可有效。Table6既有仅去掉student augmentation的行，
也有联合去掉augmentation/dropout/stochastic-depth和给teacher加噪的对照；噪声改动
针对未标注图像，已标注分支保持原增强。它依赖大量未标注数据，其整体收益不能归于
单项增强，也不证明本地无需视图一致性。[作者代码](https://github.com/google-research/noisystudent)
仅作官方入口，不引入其外部权重或数据。

本地A32从A12完整权重续训；canonical教师与增强学生的差异只是已知实现事实。
对同一学生比较canonical/augmented forward，即使前者更接近教师，也可能只是一般
增强扰动，不能据此证明蒸馏视图是瓶颈。此类诊断必须加入A31控制并预先说明能区分
蒸馏特有变化的量；目前不启动新的GPU probe。若未来只改KD视图，仍应保留原hard
监督的增强路径；在线同步两教师视图或增加canonical学生forward都会增加计算。
**S2延后**，待有能改变决策的特异预测及完整成本核验，不直接去掉所有增强或延长训练。

## Graphormer分子塔与相关机制

用户已澄清要替换的是**分子侧**。本次重新核对A12实际
`runtime_params.yaml`、`SpecEmbedding/models.py`和`models_align.py`：谱图塔为
4层、512维、16头、FFN宽512的标准Transformer，m/z正弦编码与强度融合后做masked mean
pooling；分子塔为4层、128维GINE，最终投影到共同512维空间。峰序列已有全局注意力，
尚无显式峰对关系偏置；不能把“缺少全局注意力”当作谱图侧瓶颈。

[GLACIER v1 §3.1](https://arxiv.org/html/2606.29161v1#S3.SS1)的Graphormer编码的是
分子原子/键，而非实验谱图。其[MassSpecGym训练配置](https://github.com/coleygroup/ms-pred/blob/main/configs/glacier/joint_train_msg.yaml)
以及本地复现的`/data1/zyl/GLACIER/audit/checkpoint_environment.json`均为5层、隐藏256；
本地`joint_model.py`为8头、FFN宽1024。整套模型另有碎片检测及强度预测，不能将其
总体收益归因于Graphormer，也不能把谱图峰按序连接后的最短路径当作已知化学键图。
本地源码核验commit为`c0cb5bc0c81ca13c8390754bf23ae8c205f6e584`；这不是新增GLACIER实验。

| 候选机制 | 原文和直接证据 | 本地区别、成本和决定 |
| --- | --- | --- |
| 小型Graphormer分子塔 | [Graphormer v5](https://arxiv.org/html/2106.05234v5) §3.1–3.2、§4.3/Table5隔离结构编码；本地D26/D30及A14机制分析提供局部传播相关线索 | 原子对可按距离/路径键作选择性全局交互，区别于A14广播同一均值向量；A14未整体改善仍是反证。优先准备[A33](../attempt_33.md)，先核验增强关系与成本 |
| P1：谱图峰对m/z差值注意力偏置 | Pairwise Attention，J. Proteome Res. 2025，DOI 10.1021/acs.jproteome.5c00063；Methods Eq.(3)–(11)、Table2–4直接比较有/无PA | 区别于A07单峰母离子差值残差；本批A34已受控训练且独立验证审计整体退步，不晋升；保留原文适用条件差异，不追加参数扫描 |
| 分子塔GINE与全局注意力结合 | [GraphGPS v4](https://arxiv.org/html/2205.12454v4) §3.3、§4.1/Table2及App.B；[官方代码](https://github.com/rampasek/GraphGPS) | 框架而非Graphormer直接升级；需保留局部消息及合适结构编码。不同于A14均值context；原消融也有加全局注意力不改善的任务。分子性质预测不等于质谱检索，暂列第二方向 |
| 分子塔可更新的节点对表示 | [GRIT v1](https://arxiv.org/html/2305.17589v1) §3、§4.2/Table5及App.B.6；[官方代码](https://github.com/LiamMa/GRIT) | 使用真实邻接的随机游走相对编码、节点对更新及degree scaler。Table5支持配套机制，不能删到普通attention后称GRIT；还需维护可学习的节点对状态，其激活不能跨优化步缓存，优先级低于A33 |

另核验较新的[Topology-Informed Graph Transformer v3，2026-01-08](https://arxiv.org/html/2402.02005v3)
及[官方实现](https://github.com/leemingo/tigt)：App.B/Table4有环拓扑、双路径MPNN、
全局注意力消融；原始工作为2024年workshop，不能表述为新发表的2026年顶会模型。
需要cycle/clique图输入，当前没有环结构瓶颈的特异证据，暂不增加候选训练。
Exphormer/Spexphormer面向稀疏大图效率；D26训练目标图平均约26个原子，尚无必须稀疏化的证据，
不因新模型名优先替换。上述图方法的研究证据不能直接用于承诺MS/MS Top-1改善。

### P1的证据与反证

已取得并读取[Pairwise Attention全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235698/)，
核心是`attention = softmax(QK^T/sqrt(d) + g_layer(MLP(Fourier(m_i-m_j))))`。
MLP含SiLU并跨层共享，投影到head偏置的线性层逐层独立；论文没有要求小分子真值
分子式、碎片标签或外部教师才能计算该偏置。[作者代码](https://github.com/statisticalbiotechnology/pairwise)
的encoder/model_parts路径须与生效配置一起绑定，不能把仓库里的可选triangle模块
当作本论文必用机制。尚未执行外部代码或引入其权重。

2026-10-02通过作者GitHub API取得并按Git blob SHA-1核验固定源码：
[`model_parts.py`](https://github.com/statisticalbiotechnology/pairwise/blob/main/src/models/model_parts.py)
blob `2455792b84fcbdff31ecc91d9cd748f000d59f2b`，
[`encoder.py`](https://github.com/statisticalbiotechnology/pairwise/blob/main/src/models/encoder.py)
blob `410e750b418965f9adead0035aeacf9dc333b1f0`。
上述网页是可变main导航；实际核验版本以blob为准，不能将tree SHA称为commit。
`FourierFeatures`第406–412行使用等比波长、相位`2πΔm/λ`及先全部sin后全部cos，
解决XML中cos公式渲染疑点；`delta_tensor`第429–430行保留有符号差值。
encoder第148–155行是共享两层线性MLP，中间仅SiLU；第259–265行区分
subdivide和直接差值编码，后者波长为0.001至10000。
第29–31行初始化函数对逐head的`Wpw`权重和bias置零；本地零偏置起点有代码依据，
但保留A12共享层初始化、隔离新分支CPU RNG仍是本地适配。
当前作者主分支包含不同规模及subdivide变体，不能据这些源码推断论文表格使用的
完整运行配置；A34绑定原文公式与直接差值路径，不称为完整原模型复现。

Table2的Base/PA均值在nine-species V1为0.464/0.523、V2为0.471/0.538；这是肽段
de novo sequencing的全覆盖precision，**不是本地Mass候选检索**。Table3的更大规模训练
改善较小，且PA仍低于reported Casanovo。肽残基质量和断裂系列较规则，小分子可能
有不同电荷、加合物、重排及不相关峰；m/z差值不自动等于中性损失。已有QK路径也能
隐式利用峰关系，因此新假设是显式关系偏置改善学习，而非原输入完全丢失质量差。

DreaMS也提供谱图侧Graphormer-like设计，但其大规模外部预训练与本地不同。
本次复核原文Extended Data Fig.3和已归档源码后，保留[R05的实现区分](massspecgym_optimization.md#r05dreams原文与差值编码的实现区分)：
`linear(f(m_i)-f(m_j))`不同于`MLP(Fourier(m_i-m_j))`，前者的query行常数在softmax中
抵消。不能照搬该分支再宣称实现了非可分离的峰对质量关系。A07未晋升是相关反证，
但只检查了母离子到单峰的输入残差，未检验P1的峰—峰注意力偏置。

补充检索到[InstaNovo-FM预印本v2，2026-09](https://www.biorxiv.org/content/10.64898/2026.09.03.747733v2.full)
的作者正文检索片段，描述masking×PA的四组对照且部署版本不需要PA。目前全文入口
不可用，**仅正文片段可核验**，不引用未读附件或具体消融数字。这提示PA并非通用收益，
仍需保持原训练目标做本地受控检验。

### 本机可行性与下一步边界

宿主机只读核验为两张RTX4090，每张24,564 MiB。两卡显存不能直接视作单任务48 GB，
仍按原每卡一个项目GPU阶段和显存准入执行。参数规模与运行成本分开判断：

| 结构 | 参数数目 | 计数范围与依据 |
| --- | ---: | --- |
| A12分子GINE，4层128维 | 304,584 | 当前`GINEEncoder`完整分子编码器，CPU仅构造计数、未forward |
| A33分子Graphormer，4层128维、FFN512 | 864,344 | 当前实现完整分子塔，CPU仅构造计数；其中四层attention/FFN/LayerNorm块793,088 |
| GLACIER配置的5层256维、FFN1024 | 3,948,800 | 同样仅计标准Transformer块，不含条件输入、结构编码及碎片/强度预测头 |

标准块按每层`4d²+2dF+9d+F`计，保留线性bias及两次仿射LayerNorm。
A12完整双塔的9,046,985参数另由原`alignment_selection.json`中stage2资源记录核验；
A33保留本地类别embedding输入，完整双塔CPU构造计数为9,606,745；分子塔参数约为
原来的2.84倍，双塔总参数增加约6.19%，都不能用于推算训练时间或激活显存。
原工件位于`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/`
下`alignment42_topk256/alignment_selection.json`。

当前每步batch128、每query最多16个负例，意味着**至多2,176次分子图编码**，并非只有
128张图；负例分支仍需反向传播。原子对attention及路径偏置随图大小近似二次增长，
稠密padding还受该批最大图影响。D26的最大72原子仅约束训练目标图，不能代替完整
负候选的大小预检。A33先采用4层128维、最多10跳路径键，不照搬GLACIER整套规模。

实施前额外读取完整验证候选图缓存的`node_ptr.bin`，重算并核对其manifest中SHA
`0943835ef19b0f6fe937969ce6b87c0c0bd8d0e24fb6cb2db99a01fc55de2aca`：827,600图，
平均33.4466原子，p50/90/95/99为31/50/60/68，最大309原子（索引88,261），
`ΣN²=1,030,050,119`。来源为
`/data1/zyl/SpecEmbedding/graph_cache/massspecgym_v15_validation_20260909_topk256/`；
这里只核验输入尺寸，没有执行模型或读取测试成绩。
若全部保存int16的十跳、三键属性张量，仅paths即57.5585 GiB，distance另1.9186 GiB；
这是未压缩有效数据量，尚不含其他字段。两份int16的前驱/距离矩阵约3.8372 GiB，
但从前驱展开路径仍有运行时成本，不能把该估算写成已实现缓存或实测加速。
小型LRU不能保证按序遍历完整验证库时跨epoch命中；实际成本检查须覆盖canonical验证
预处理、稀有大图导致的padding及紧凑磁盘表示，不能只测常见小图后直接派发。

按用户提出的增强缓存思路，固定每次增强的完整随机输入可以重现该图；无需因此固定
每个分子永远使用同一视图。A33照常抽样增强后，以实际图内容及构造版本缓存离散度数、
距离和路径；缓存命中不改变后续随机序列。先测有界缓存的命中率、CPU节省及字节量，
不预生成全部epoch。缓存减少结构预处理，但学习中的attention/embedding仍须重新算。
具体指纹、失效规则、资源准入及超过两倍step耗时的延后条件集中于[A33卡](../attempt_33.md)。
正式计时必须覆盖完整正负例forward/backward/optimizer及验证编码；尚不能给出训练时间
倍率或显存保证。

已对提交`a6af2ec`的关系组件完成合成链/环图CPU测量，原始脚本、结果及绑定源码SHA的
回执集中在`/data1/zyl/SpecEmbedding/audits/optimization_a33_graphormer_20260916/cpu_relations/`。
Numba首次编译加5节点图调用约1.16秒；下表的稳态不含该编译成本，未执行真实模型forward。

| 合成图节点数 | 无缓存重算，ms | 缓存命中，ms | 首次未命中，ms |
| --- | ---: | ---: | ---: |
| 26 | 0.325–0.333 | 0.339–0.342 | 0.540–0.560 |
| 72 | 0.793–0.852 | 0.425–0.501 | 1.105–1.170 |
| 309 | 20.879–27.950 | 1.082–1.191 | 23.125–29.614 |

区间为链/环两种图；重算各取5次中位数、命中各取10次中位数，首次未命中每种图只测
一次。小图缓存未显示额外节省，未命中还增加哈希/复制成本；大图重复命中能明显减少
关系准备耗时。本表仅衡量CPU关系预处理，不能推断真实增强命中率或A12/A33训练倍率。
固定源码`93ce2e1`已完成真实数据的CPU资源准备，清单为
`/data1/zyl/SpecEmbedding/rt/a33_graphormer/probe/probe_manifest.json`，
原命令、日志与退出回执在A33审计根下`cpu_probe_prepare/`。
输入核验覆盖194,119条训练query及827,600个验证候选图；资源批次仍是预登记的
128条query（128正图、2,048负图），以及两个512图的验证批次，后者包含309原子尾部。

| CPU数据准备范围 | 首次准备，秒 | 同视图重放，秒 | 首次关系缓存命中 | 重放命中 |
| --- | ---: | ---: | ---: | ---: |
| 训练资源批次，2,176图 | 2.672 | 1.148 | 338/2,176 | 2,176/2,176 |
| 验证资源批次，1,024图 | 0.804 | 0.460 | 64/1,024 | 1,024/1,024 |

训练与验证使用独立256 MiB缓存；这两组视图分别占约47.7/157.5 MiB。
重放从完全相同的Torch/NumPy/Python随机状态开始，批次内容指纹、采样和结束随机状态
一致，随后恢复首次准备结束的随机状态。首次训练准备包含Numba编译、基础建图及关系
缓存未命中；验证计时不含其前置完整输入加载与核验。各项仅测一次，不能将差值全归于
关系缓存，也不能当作跨epoch命中率、纯预处理吞吐或端到端训练提速。CUDA完整step
及候选编码现已完成资源测量，结果见下文；缓存存在不代表正式训练成本通过。

完整训练负候选的尺寸与可采样性也已复核，复用D33已审计基础图缓存
`/data1/zyl/SpecEmbedding/graph_cache/massspecgym_v15_train_candidates_20260912_topk256/`，
没有重新构建数百万张图。5,711,753个候选图平均25.8576原子，p95/p99为43/58，最大
391原子；大于128/256/309原子的图分别为14/5/4个。14个图均为可采样的自然负例，
涉及20个target rows和151条训练query，未被二维正身份过滤。
按原采样器、seed42和16负例重放已登记的epoch1–100，14个图均至少被选中一次：
350及336原子图在epoch1即出现；最大391原子图首次在epoch9的raw query87688出现。
这不是实际训练记录：早停可能不走到epoch9，且抽中的原图还会经过随机增强。

可复用诊断为[`a33_train_graph_tail.py`](a33_train_graph_tail.py)，执行入口为
`python -m analysis.a33_train_graph_tail`；完整索引、query、首次采样epoch及输入/源码
前后SHA集中于A33审计根下`train_graph_tail/receipt.json`，SHA为
`3a099c693c079de649374dcb384bfd3d6385652d20ed6ad5e13df3e7eb093d08`。
本次重新核验metadata及node_ptr字节指纹，继承既有完整图/候选审计，不称fresh全图审计。
没有运行模型、读取测试得分或改变候选协议。

这些大图构成**正式训练前尚未解决的资源条件**。当前负图整体补齐到批内最大N；若
2,048负图中的增强后最大图仍为391原子，仅一份FP32八头attention bias便为9.3789 GiB，
当前scatter及连续化副本同时存在时为18.7578 GiB，尚未计attention激活。这是代码形状
估算，不是显存峰值测量或已发生OOM。缓存关系不能消除学习张量的这部分成本。
已有首批资源输入及309原子验证批次不覆盖上述训练尾部；保留原GPU预检，但其通过
也不足以直接派发正式训练。须进一步覆盖实际增强后的尾部批次，并在需要时核验保留
原logical batch/负例预算的编码方式、输出/梯度和随机语义；不以删除大候选解决资源问题。

为处理该实现瓶颈，下一版资源实现预先固定为**保持图顺序的分块编码**：每块最多128图，
并限制`图数×(块内最大原子数+1)² ≤ 1,048,576`；超过单图预算时明确失败，不删除图。
所有块的embedding按原序拼接后，仍一次计算原完整in-batch及自然候选损失，一次
backward/clip/optimizer step。训练logical batch128和每query16负例不变，不按块拆损失。
此上限将单份FP32八头bias限制为32 MiB，但不等于整体显存上限；关系输入、重算时
激活与两塔其余部分仍须实测。参数与图关系定义不变，执行配置单独保存并严格重载。

训练分块使用`torch.utils.checkpoint(..., use_reentrant=False, preserve_rng_state=True)`，
在反向时重算块内编码，避免同时保留所有块的内部激活；评价关闭重算。
[PyTorch 2.5原文](https://docs.pytorch.org/docs/2.5/checkpoint.html)说明它以额外计算换显存，
并保存CPU及识别到的设备随机状态；未识别的新设备不能保证重放一致。因此CUDA张量
须显式作为参数传入，不能依赖闭包内隐式移动设备，也不能只依赖默认的shape/dtype
检查证明梯度正确。版本对应本机2.5.1，不把较新版本特性假定为可用。

验收区分两种比较：关闭dropout时，分块与整批的输出、完整损失及全部参数梯度应在
浮点容差内一致；非零dropout时，checkpoint与**同一分块、不重算**的参考须保持输出、
梯度和后续随机状态一致。分块相对旧整批会改变dropout具体采样轨迹，不能称逐位或
随机轨迹等价；保留的是独立dropout的机制与概率，以及全部训练样本、增强和损失定义。
此执行调整在正式A33尚未派发时预登记，不从模型结果倒推设置；不更改缓存随机输入。
主工作树已实现packed连续切片，运行时不逐图拆解并重新拼批。CPU合成检查覆盖生产
双向多正例in-batch与2倍候选CE、分子塔/投影/温度的梯度、同分块checkpoint的输出及
后续CPU RNG、391原子形状的完整覆盖，以及执行配置的严格checkpoint重载；专项和
模型/正式构造回归58项通过，候选训练/验证/分组/原资源探针相关回归120项通过。
实现与入口为`SpecEmbedding/utils/graphormer_execution.py`、`models_graphormer.py`和
`tests/test_graphormer_execution.py`；`params.yaml`只新增未激活的执行预设。
CUDA RNG重放、显存与耗时已按下文完成实测；仅覆盖登记批次，计算成本未通过门槛。现有trainer
仍先搬运完整关系输入，分块不会消除这部分内存；它限制的是attention补齐与激活保留。
活跃的旧资源预检源码与请求保持原样；新方案须另行冻结配置/源码、复测常见及训练尾部后才能采用。

新版资源验收固定三个完整训练批次：复用原`probe/prepared_inputs.pt`中的首批；另按
seed42的真实质量分块排列，分别定位dataset epoch9的raw query87688（可采样391原子
候选955539）和epoch1的raw query113311（可采样350原子候选1651890）所在批次。
sampler内部计数从0起，需与dataset从1起的epoch明确绑定。每批仍为128条query、最多
16个自然负身份；不得手工插入尾部负例或跳过原增强。CPU准备独立从固定seed42重放
各批，记录原图与增强后节点数、完整批次排列、负例及分块指纹；这不是历史训练RNG
轨迹的复现。完整输入与D33尾部证据须重新核对，旧payload及其原源码绑定只读继承。
两个原验证512图批次（含309原子尾部）复用并测量一次。正式资源测量先做小型合成
CUDA checkpoint重放检查，再交错测A12与新分块A33的完整step，分别记录transfer、
compute、audit耗时和峰值；任何case失败即停，不缩小输入或自动重试。新schema使用
`a33-graphormer-chunk-probe-v1`，工件放在独立`rt/a33_graphormer/chunk_probe/`及审计根的
`chunk_probe/`，继续使用同一项目GPU claim目录；这是资源验收方案，不是新模型attempt。

上述CPU准备已从固定源码`981eb610d573eb831817d7e918b3d5b406cd10b6`执行完成，退出码0。
完整输入仍为194,119条train和19,423条有效val；继承首批和两个新尾部批次各有128条
query、128张正图和2,048张自然负图。两个尾部批次分别使用1个正图块和18个负图块，
这些是执行分块数量，不是缩减后的样本数。

| 尾部批次 | 目标候选原始原子数 | 本次增强后原子数 | 冷/暖重放输入及后续RNG |
| --- | --- | --- | --- |
| tail391 | 391 | 361 | 一致 |
| tail350 | 350 | 350 | 一致 |

输入manifest为`/data1/zyl/SpecEmbedding/rt/a33_graphormer/chunk_probe/run1/probe_manifest.json`，
SHA-256为`91b6cad4302328c9f0b11c75bf55c9a8ebe55a00f39b1eb29cf9319cbd22c8c7`。
独立复核重新核对源码、输入/payload指纹、逐query分段与全部分块覆盖/预算，回执为
`/data1/zyl/SpecEmbedding/audits/optimization_a33_graphormer_20260916/chunk_probe/cpu_prepare1/root_verification.json`；
同目录保留请求、日志和退出码。该CPU准备步骤未执行模型forward或GPU计算；后续
CUDA尾部测量仍是361原子增强视图，不能写成已实测391原子图的显存。
缓存重放不代表跨epoch命中率。

原整批资源测量和独立分块资源测量均已完成并退出。分块入口及控制器来自固定提交
`8520783782cd1c61826dd6f6bfee20f947e781f3`，相关综合测试65项通过；实际输入预检后才
单次派发。两次均使用物理GPU0，各自与同设备、同输入的A12交错比较；每步恢复初始
参数并新建AdamW，分别测冷启动1步、预热1步和稳态重置2步，不是持续训练吞吐。

| 执行方案/批次 | A12计算秒/步 | A33计算秒/步 | A33/A12 | A12/A33训练峰值allocated，MiB |
| --- | ---: | ---: | ---: | ---: |
| 原整批/首批 | 0.05859 | 0.19048 | 3.25 | 2253 / 5598 |
| 分块重算/首批 | 0.05544 | 0.61682 | 11.13 | 2253 / 1854 |
| 分块重算/tail391（实际361原子） | 0.05802 | 0.75554 | 13.02 | 2515 / 2307 |
| 分块重算/tail350（实际350原子） | 0.06188 | 0.78975 | 12.76 | 2631 / 2723 |

每批均保留128条query、128张正图和2,048张自然负图。计算列取两次稳态重置step均值，
含forward/backward/clip/optimizer及该路径的Python调度、同步，排除CPU取数/图关系
预处理，transfer和audit另存原报告。峰值取冷/预热/稳态全部步骤；reserved受同进程
分配器历史影响，不将两模型reserved相加。分块方案在这些批次降低了显存占用，但
增加了明显计算开销；不能把短测比值写成整轮耗时，也不能把开销全部归因于重算。
实际分块准入时空闲24,203 MiB，未在仅10,000 MiB余量下复测，不宣称该门槛绝无OOM。

两个512图验证批次也已编码，含309原子尾部；小型真实Graphormer的同分块CUDA重放
通过输出、损失、梯度及CPU/目标CUDA随机状态比较，确认两条路径确实消费目标设备
随机数。这些检查证明资源流程及特定重放成立，不证明检索收益或所有增强视图可运行。

原整批报告为`rt/a33_graphormer/probe/resource_report.json`，独立复核在A33审计根下
`gpu_probe_result/root_verification.json`；分块报告为
`rt/a33_graphormer/chunk_probe/measure1/resource_report.json`，独立复核为审计根下
`chunk_probe/gpu_result1/root_verification.json`，均相对于`/data1/zyl/SpecEmbedding/`。
分块审计重新校验输入/源码绑定、三case计数和成本算术；控制器的原子进程身份以
`chunk_probe/gpu_result1/start.json`为准，退出后`exit.json`中已消失的进程starttime为空
不表示启动身份未记录。完整命令、入场快照、日志及退出回执保留于同一审计根。

**当前决定：正式A33训练暂缓。** 全部资源case超出预登记两倍计算门槛；先定位可证伪
的实现开销，有明确修复再用新冻结源码和新输出复测，否则延后。保持原训练样本、
候选预算、增强分布与晋升规则；不把增强图缓存当作学习embedding缓存，不追加模型
attempt或宣称模型失败。原资源队列和新控制器均已结束，无待重启任务。

下一项低成本诊断只区分两个实现假设：其一，
[`graphormer_execution.py`](../SpecEmbedding/utils/graphormer_execution.py)每次forward读取
`ptr`到CPU、重新生成span及每块Batch的slice/inc元数据；其二，每块checkpoint会在反向
重新执行编码器。首批共17块、尾部共19块，当前计时未隔离这两部分，不将静态调用
次数当成已测瓶颈。固定输入、初始化、块布局和dropout种子，分别测元数据构造成本及
同分块无重算参考的时间/峰值；保留输出、完整损失、梯度和后续RNG核验。若将规划移到
CPU准备阶段，还须报告该阶段与完整路径成本，不能通过移出计时窗口宣称加速。
只有观察到可修复开销占比，才实现对应优化并登记独立资源复测；不预设能降到两倍以内。

P1原论文仅增加约29.5k参数，却报告batch100/150峰时显存9.3→17 GB，吞吐7.17→4.95
step/s，说明pair激活才是主要成本。原任务含9层编码器及肽解码器、使用A100，其数字
不能外推本地。以本地batch128、100峰为例，一份128通道float32 pair特征就需625 MiB，
尚不含梯度和其他中间张量。若单独恢复P1，则保持现有4层512、峰预算、GINE及监督，只新增关系
偏置；先验证分块计算与直接计算的输出/梯度一致及实际峰值，不能靠参数少判断免费。

P1若后续恢复，正式训练前必须固定PA源码/公式对应关系、padding及峰排列性质、m/z差符号、关闭
开关时的A12等价路径、保存重载、全输入预检和每步显存/耗时。若成本可接受，P1有
足以支持**一次**受控试验的相关任务模块对照，不要求诊断提前证明检索收益。
正式卡另行预登记A12 parent、随机初始化、唯一主要改动与原Top-k/MRR晋升标准；
保留完整train/val、自然候选、二维身份和现有增强，不同时增加CE输入、改负例或扩容。
SpecEmbedding质谱侧预训练的共享结构不改，使用独立下游分支。学习embedding重新
编码，构造变更的缓存按新指纹隔离；不删除活跃任务引用的缓存。

本节是受控批次的研究依据，P1已登记为[A34](../attempt_34.md)，完成全量训练和独立验证审计，五项指标均退步，测试前已冻结不晋升；分子塔A33资源测量完成但成本超门槛，正式训练
暂缓，尚无新模型收益。A31/A32批次已结束，新批次先准备一项，不自动用满两项名额。
本次判断仅来自既有训练/验证证据和文献，不用刚完成的A32测试分组筛选方法。
原文XML保存于`/data1/zyl/papers/JPR_2025_Pairwise_Attention.xml`，来源为Europe PMC
`PMC12235698/fullTextXML`，SHA-256为
`25d876b7c8dbf905d2e4391300a6bb0b78110243c615eb11e742b7b64e6974bd`；PDF入口失败，
不把XML归档写成已取得PDF。P1的当前参数和状态统一见A34，分子塔A33的参数与成本验收另列实验卡。
