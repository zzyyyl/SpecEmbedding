# 自然负例采样后续受控批次

状态：**N1主诊断及独立读回已完成，早晚阶段敏感性检查在CPU运行；尚未派发新增训练**。
用户已授权比较不同负例采样，并在资源允许时使用物理GPU0/1运行独立实验。
本批最多新增两项，先核验A27，再依据诊断与完整验证决定是否执行A28；不以填满两卡或
尝试数量代替依据。A26及其完成审计、分组评价保持原计划。

## 当前基线与已完成证据

A12是当前已审计incumbent。A12/A26的batch包含128条query，按中性分子精确质量排序后
以32条为局部块再打乱；双向in-batch对比把同二维身份全部视为正例，其他身份为负例。
另外每条query从其合法自然Mass池按二维身份均匀无放回抽最多16个负例，身份内均匀选
一个源条目，随机流绑定seed、epoch、raw query；每轮重新采样。候选CE权重为2。
这不是当前模型分数挖掘；图缓存只复用构造，入选分子仍由当前塔带梯度编码。

现有证据只支持有针对性的下一步：

| 已有尝试/诊断 | 已观察事实 | 对新批次的约束 |
| --- | --- | --- |
| A04/A12 | 加自然候选CE及提高其权重均晋升 | 保持自然池监督及A12其它配方 |
| A10 | 结构相似混采改善前列，损害Top-10/20 | 不是模型分数难负例，也不是所有结构信息无效 |
| A17 | 在CE权重1下把均匀预算16增至32，整体退步 | 不再次无依据增加预算 |
| A21 | 固定预算的池大小分母校正未晋升 | 固定分数目标近似改善不等于训练改善 |
| A22 | 当前分数top32混采8+8，Top-1提高但Top-5/10/20退步；身份等权Top-1亦下降 | 不扫描原比例、预算或刷新周期；新机制须超出单调追逐最高分 |
| H2/训练验证差距 | 主塔梯度未表现稳定冲突；固定采样目标train明显比val容易 | 不据此删除双向loss或只追求更低训练loss |

完整数字、版本、原始轨迹及决定分别引用原实验卡；A22本次重新读取的是
`/data1/zyl/SpecEmbedding/audits/optimization_a22_decision_20260913/decision.json`
与`audits/optimization_a22_mechanism_20260913/results/migration/summary.json`。
H2及固定模型差距见[梯度证据](research_gradient_alignment_20260912.md#结果与决定)与
[泛化诊断](research_generalization_20260913.md#固定模型训练验证候选差距cpu重建与采样回归已完成)。

## 本轮实际检索与原文机制

本轮实际搜索并读取下列原文，不把摘要或论文排行榜作为本地收益证据。
JESTR正式版§2.3采用末段附加候选余弦正则；MSAlign v1 §3 Eq.(5)、§5.3支持自然
候选对比。前者并非A10的完整复制，后者的主要思想已经用于A04/A12，均不另计新机制。
原文：[JESTR](https://academic.oup.com/bioinformatics/article/41/7/btaf354/8165426)、
[MSAlign v1](https://arxiv.org/html/2605.19752v1)。MSAlign相关消融使用其formula-based
split及冻结的外部基础编码器，不能直接排到本项目官方split成绩旁。

重新联网读取[MS-MOLE v1附录D/Table 5](https://arxiv.org/html/2602.16507v1#A4)：
其Emb-Cos模型改用PubChem中按Morgan Tanimoto排序的负例，并未超过原Mass候选训练。
这同时改变候选来源、结构分布与池大小，不能隔离证明“难负例无效”，也不是模型分数
采样；它支持本轮保留自然池、只检验池内选择。其指纹身份与逐指标checkpoint选优差异、
官方源码版本和已保存PDF沿用[R02](massspecgym_optimization.md#r02指纹学习目标与额外输入条件)，
本次重读不改变既有候选预算及评价协议。

**N1：正例相对分数采样。**
[SimANS，EMNLP 2022正式版](https://aclanthology.org/2022.emnlp-industry.56.pdf)，
另已读取[arXiv 2210.11773v1](https://arxiv.org/html/2210.11773v1)。§4.1 Eq.(4)以
`exp(-a*(s_negative-s_positive-b)^2)`分配概率；§5.3/Table5替换两种检索器的采样，
Table6比较确定性近邻与概率采样。参考取值a=0.5、b=0来自该文，非本地调优结果。
原文是文本检索、外部语言预训练与已有模型续训；本地固定
Mass池、二维去重、随机初始化及热身属于明确适配。尤其不能把合法异构体负例称为
原论文讨论的漏标正例，不能预设“去除伪负例”是本地收益原因。

**N2：谱图—正分子—负分子的联合几何。**
[TriSampler，arXiv 2402.11855v1](https://arxiv.org/html/2402.11855v1)，Method Eq.(5)
先按正负得分差构造中间池，Eq.(6)再用`ReLU(s(pos,neg)-s(query,neg))`采样。
实验Table4/5分别检查候选来源与分布；并非单独增加正负分子相似度就代表完整方法。
本轮未找到可核验的原作者官方实现；论文没有给出唯一中间池数量及零支持处理。
不以ReSa2仓库替代TriSampler原作者实现。文本点积尺度和模型续训与本地归一化
跨模态空间不同；直接复用数值阈值或把第二阶段删掉都不能当成原方法复现。

原文已归档为`/data1/zyl/papers/SimANS_EMNLP2022.pdf`与
`/data1/zyl/papers/2402.11855v1_TriSampler.pdf`，各自相邻`.source.json`保存来源、字节数
和SHA-256；未下载外部模型权重或训练数据。

### SimANS官方实现与原文的区别

主代理独立沿MS-Pas训练入口核验官方commit
`0163380c69533be0112142ee6ba25f43bc9246bc`：

- [README示例](https://github.com/microsoft/SimXNS/blob/0163380c69533be0112142ee6ba25f43bc9246bc/SimANS/README.md)
  为平方分数差核及`random.choices`；不能以README代表全部实际接线。
- [实际数据集类](https://github.com/microsoft/SimXNS/blob/0163380c69533be0112142ee6ba25f43bc9246bc/SimANS/utils/MARCO_until_new.py#L124)
  的`Rocketqa_v2Dataset`使用`exp(-3*abs(negative-positive))`，再以重复抽样、set去重、
  移除已选条目和截断构造最终集合。最终集合非有放回，也不应声称等同标准加权无放回。
- [候选生成](https://github.com/microsoft/SimXNS/blob/0163380c69533be0112142ee6ba25f43bc9246bc/SimANS/co_training/co_training_generate.py#L153)
  取前200条并排除已知正例，未召回的正例分数置0；数据集类对此另取尾部负例。
  本地不能把真实零分数当成缺失，也不沿用该隐式分支。

A27诊断明确采用论文平方核，不在上述核之间扫描；精确正例分数、二维去重及稳定
无放回是本地明示定义。只读源码归档在`/data1/zyl/repos/SimXNS/`，版本及逐文件SHA见
`/data1/zyl/papers/simans_source_20260915_r1.json`；没有执行外部实现。

## 竞争解释、诊断与决定

| 假设/候选 | 本地依据与反证 | 可证伪诊断 | 成本及当前决定 |
| --- | --- | --- | --- |
| N1：相对正例的难度比绝对最高负分更合适 | A22前列/深层取舍值得检验；但没有证明最高分负例有错，train/val差距可能主导 | 复用完整train刷新分数，检查正负间隔、采样有效身份数、与均匀/A22的差异；若几乎退化为原最高分选取或少数身份，则削弱新假设 | 不增模型参数；需周期全train刷新，A22已测得可承担但非免费。A27优先准备 |
| N2：正负分子的关系能约束仅看谱图分数的偏差 | A10结构指纹与A22分数池均有取舍；学习空间几何仍未验证，不能直接继承Tanimoto结论 | 在同一源权重的完整train分子表示上测第二约束支持数、零支持及与N1的差异；若只靠补采或几乎没有独立选择，延后 | 增加CPU分子间点积及两阶段池构建；A28候选，待诊断与A27结果 |
| 更广的自然池曝光，而非更难负例，才是问题 | 16预算可能遗漏候选；重复结构测量又可能已经提供充分曝光 | 优先复用已有采样重放，区分单query与目标身份聚合曝光；不把解析覆盖提高当成收益 | 作为上述诊断的竞争解释，不另建训练 |

诊断不读test，不更新参数，不重新生成已有A22排名迁移报告。首选D33保存的完整
194,119条训练query原分数与分子表示，并使用A22首个和最后一个已保存刷新来源作为
训练阶段敏感性检查；来源间不可混合分子表示和分数。不挑选有利epoch作为主证据。
原始目录为`/data1/zyl/SpecEmbedding/audits/train_candidate_refresh_feasibility_20260912/`
下`gpu_queue/measurement/`，以及A22运行根`score_pool_refresh/`。
新增诊断另存`/data1/zyl/SpecEmbedding/audits/negative_sampling_20260915/`。

首轮N1实现与生产采样回归已完成，源码提交`8459cf4`；已用独立固定源码完成完整train
CPU重放。A12均匀参考直接调用生产采样器，A22参考用同一D33分数调用生产池构建与
采样分支，均固定seed42、采样epoch22；后者不是A22实际训练刷新序列。既有epoch23
工程采样文件不作为主对照，外部参考缺少或不匹配seed/epoch绑定时拒绝。
正例分数固定取该query
监督exact-target-SMILES在自然池中的源分数；缺失时明确记录并阻止正式准入，不改为
有利的正例聚合。负身份分数沿用A22的logmeanexp，使用来源checkpoint的同一scale。
checkpoint的scale通过CPU float32 `exp().clamp(max=100)`读取；float32原分数先提升到
float64，再缩放并做稳定logmeanexp。概率核以Gumbel top-k在log空间无放回抽最多16个
身份，小池全取，无补采。N1保存的源条目只是各身份首个合法代表；A12/A22参考另存实际
生产采样源索引，不声称N1已重放正式训练的身份内选择。按固定分数下的正例身份rank1、
2–20、>20分层；同分沿原候选身份顺序，仅作诊断分层，不是官方检索指标。
不从这些结果挑核参数。N2先检查同源分子表示的几何支持，不假造完整
两阶段实现，也不将几何支持当作梯度改善或检索收益。

本次诊断集中工件位于`/data1/zyl/SpecEmbedding/audits/negative_sampling_20260915/`：
`dispatch/request.json`与`archive.json`绑定命令、源码及启动器，`controller/`保存单次锁、
真实进程身份、日志及终态回执，结果目标为`results/summary.json`和`results/per_query.npz`。
固定源码为`/data1/zyl/repos/SpecEmbedding-n1-diagnostic-20260915/`，runtime为外部项目根
`rt/n1_20260915/`；CPU显式隐藏CUDA。独立读回记录在`verification.json`，N2未执行。

### N1主结果与下一步决定

全194,119条query均有合法exact-target正例；三种采样的实际预算均为11–16个身份，
共3,105,854个，N1无重复身份。主进程CPU诊断墙钟608.67秒、峰值RSS约3.13 GiB；
不含排队，也没有模型forward或训练。以下均是A12固定训练分数的采样行为，非检索提升：

| 固定分数下的正例身份排名 | query数 | 首次抽样分布ESS中位数 | 最高负分身份实际入选率 | 与A22参考平均重合身份数 |
| --- | ---: | ---: | ---: | ---: |
| rank1 | 128,254 | 2.20 | 99.55% | 4.40 |
| rank2–20 | 61,030 | 9.32 | 81.84% | 4.28 |
| rank>20 | 4,835 | 58.82 | 17.17% | 2.69 |

N1与均匀参考总体仅重合1.07个身份，与A22重合4.32个；它并未简单复制任一参考。
困难query上最高负分身份入选率较低，符合相对正例的非单调选择预测。但总体ESS中位数
仅3.17，58.07%的query低于4；rank1组的前16个最高概率身份合计平均持有99.23%的
首次抽样概率，体现明显集中风险。ESS不是最终不同负例数量；无放回采样仍保留实际预算，
不能把低ESS误报成重复采样或数值失败。

当前决定：继续预登记的A22 source5/source30分数敏感性检查，尚不批准正式A27。
主快照同时支持“困难query上有独立选择”与“已排对query上强化高分挖掘”两种解释；
需要确认训练早晚是否同样集中，再判断其信息价值与A22深层排名退步风险。固定分数
分布改变不证明梯度、训练或验证收益，也不根据这些结果扫描Gaussian核参数。

阶段敏感性检查已用独立CPU进程实际启动，每阶段完整194,119条，分别绑定A22自身
source epoch5/30的模型状态、scale、scores/mask及query映射。复用固定`8459cf4`的
N1纯数组诊断，不重复采样A12/A22参考，不读取分子embedding bank、val或test；输出
明确标为`sensitivity_only`，缺少参考所致的`formal_report_eligible=false`不代表数据失败。
工件根为`/data1/zyl/SpecEmbedding/audits/n1_a22_stage_sensitivity_20260915/`：
`dispatch/`保存固定适配器、单次启动器、测试及精确请求，`controller/`保存实际身份、
日志、永久锁及最终退出回执，`results/`保存两个来源各自的summary/逐query NPZ与总manifest。
runtime为外部`rt/n1stage/`，独立socket为`rt/n1stage.sock`；CPU显式隐藏CUDA、线程数1。
审核修正了丰富文件记录比较及分析后重哈希的位置，独立11项合成检查通过；
尚无阶段检查结论，不将启动或测试通过视为正式模型收益。

原CLI在汇总嵌套工件记录时漏存了部分后置指纹，独立读回发现后已用原绑定D33回执
逐项重哈希scores、mask、query映射及encoded标记，全部一致；未使用的分子bank只核对
大小。原结果保留，补充核验集中于`verification.json`，CLI修复为`ca8a7d2`。

在写入实际训练配置前，固定正例/别名分数定义、无放回规则、短池与零支持处理和
数值尺度；完成官方代码对照、真实全量CPU重放及成本检查。若需要修改这些选择，
在看任何本批模型验证成绩前更新卡并说明原因；不在测试组得分上选规则。

## 执行、资源与旧计划

训练继承A12：seed42，完整train194,119/有效val19,423，原六条排除，Mass自然池及
二维身份、无forcing，batch128/block32、16负例、候选CE权重2、原增强、优化器、
学习率及100轮上限/余弦周期、patience5。同一checkpoint按Top-1优先、MRR破同分选优，
fresh parent比较及原整体晋升阈值不变；完整test与条件分组仅在选优冻结后评价。

准备完成后直接调用既有GPU显存准入流程，后台detached运行、单次派发；不因一张卡
当前不足显存就要求人工再次启动。空闲至少10,000 MiB，利用率只记录，30秒轮询、
连续120秒、UUID与派发前复查。使用明确设备、独立源码/config/output/runtime与任务锁；
一张卡最多一个本项目GPU阶段。并行可按物理卡分别固定入口，或用带现有任务保护的
GPU池；不能给两个无相互保护的入口同时传`--gpus 0 1`后假定不会抢同一卡。
GPU阶段之间重新等待。脚本派发不代表训练或审计完成，失败保留工件，不自动重试训练。

A11、A15、A25的延后理由本次重新读取。A11汇聚和A25初始化可在新的本地诊断支持后
恢复；A15仍只有跨任务依据。用户允许恢复旧计划，但目前没有新证据使它们优于这次
负例诊断，因此不启动旧队列、不机械按编号派发。谱图预训练迁移诊断另有独立显存等待，
实际状态及工件入口见[泛化与预训练迁移诊断](research_generalization_20260913.md)。
本批最终结论必须回答机制现象、完整Top-k/MRR、取舍、实际成本及是否停止该方向。
