# 自然负例采样后续受控批次

状态：**N1全量CPU适用性诊断运行中，尚未派发新增训练**。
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
新增诊断另存`/data1/zyl/SpecEmbedding/audits/negative_sampling_20260915/`，当前尚未生成结果。

首轮N1实现与生产采样回归已完成，源码提交`8459cf4`；已用独立固定源码启动完整train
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
`rt/n1_20260915/`；CPU显式隐藏CUDA。当前尚无完整结果或训练准入结论，N2未执行。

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
