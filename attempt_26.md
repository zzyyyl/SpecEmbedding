# A26：在全局谱图表示中联合编码加合物与碰撞能量

## 状态与范围

状态：**训练、完成审计、最终决定与完整分组测试均已完成；部分指标改善，未晋升**。
2026-09-14用户在讨论条件输入方法后明确授权安排本项。它是A23/A24批次之外新增的
一次受控尝试，不扩大其他延后候选队列。A25继续延后；当前完整协议incumbent为A12。
实现`baa35ce`及CE精度绑定修复`5bdb5a6`已通过相关回归；完整条件缓存、正式输入预检
与固定数据导入均完成。fresh A12完整验证及A26全量stage2训练已结束，原runner退出码为0，
固定源码完成审计及173项工件独立读回通过。正式初始化与预登记构造指纹一致，未加载
parent或预训练权重。以下均为seed42、Mass自然候选、有效验证集19,423条的同一选中
checkpoint：按Top-1优先、MRR破同分选中epoch28，训练在epoch33提前停止。

| 指标 | 本轮fresh A12 | A26 epoch28 | 相对parent |
| --- | ---: | ---: | ---: |
| Top-1 | 17.3403% | 18.2104% | +0.8701个百分点 |
| Top-5 | 40.7352% | 41.5847% | +0.8495个百分点 |
| Top-10 | 55.6660% | 53.5808% | −2.0852个百分点 |
| Top-20 | 67.5436% | 65.3555% | −2.1881个百分点 |
| MRR | 0.292512 | 0.298190 | +0.005678 |

最终决定：Top-1/5与MRR改善，但Top-10/20退步超过既定0.2个百分点容差，**不晋升，
A12继续作为完整协议基线**。预登记的兼顾前列与深层排名预测未通过；这削弱当前具体
全局融合配方能解决瓶颈的假设，不代表所有条件建模无效，也未隔离CE或adduct的因果作用。
不自动追加维度、CE变换或seed扫描。选中权重与决定已在test前冻结；完整同evaluator
分组报告及配对复核已完成，测试不改变决定，单seed与反复验证选模边界保留。

## 假设、依据与反证

唯一主要假设：谱图整体表示之外显式提供原始观测adduct和CE，有助于将不同测量条件
下的谱图映射到同一结构空间；在完整训练数据上学习这条条件通路，可能改善未见结构
的检索。保留原Transformer谱图塔、GINE分子塔和嵌入相似度，仅扩展谱图侧对齐投影的输入。

外部主要依据是[MSAlign，arXiv 2605.19752v1，附录B.1/Table 8](https://arxiv.org/html/2605.19752v1#A2.SS1)。
该文将128维adduct编码和128维CE正弦编码拼接到全局谱图向量，缺失值用可学习unknown；
无元数据、仅adduct、仅CE、联合输入的R@1分别为51.67、52.38、52.44、53.83。
这是另设formula split、外部预训练且冻结DreaMS/ChemBERTa下的消融，不能与本地成绩
排序或预设收益；本项仅借鉴条件融合机制，不是原完整模型复现。
2026-09-14官方代码入口仍不可访问，原文可核验而官方实现尚未审计。
详细原文、协议差异和本地诊断集中在[研究记录](analysis/research_generalization_20260913.md)。

本地已确认A12/A24的谱图网络仅接收母离子、碎片m/z、强度和mask，未显式输入adduct
或CE。A13只试过峰层adduct FiLM，相对其fresh A04五项验证指标均退步；这是一项
实质反证，不能由“字段可用”推断新方法有效。本轮新增CE并改在全局向量处融合，
要检验的是与A13不同的条件通路，同时保留A12的候选监督配方。
A24仅限制simulation数据从头训练也未改善验证；它没有检验条件输入，不能支持
继续删除训练数据，也不能否定本假设。以上判断不使用测试子集成绩选设置。

完成后的[A26验证条件配对补查](analysis/research_generalization_20260913.md#a26验证条件配对补查已完成)
定位了原CE缺失组的深层排名退步，且严格H/Na匹配仍有排序取舍；不足以直接指定新的
CE处理或融合方式。详细配对指标与原始工件集中在研究记录，不改变本次最终决定。

优先级来自同类双塔任务的直接元数据消融、明确未使用的输入，以及较小的实现/训练
增量；不是因为条件组成绩不同就认定CE造成错误。已独立复核的[G5验证诊断](analysis/research_generalization_20260913.md)
在同身份、同候选且控制仪器/CE可用性的匹配中，A12的H−Na差异仍存在；CE已知组则有
前列与深层排名取舍，且匹配覆盖有限。A13在匹配H/Na两侧相对fresh A04仍退步。
这些证据支持检验不同的全局通路，同时要求保留缺失组及完整评价，不能代替正式训练收益。
若字段语义无法可靠绑定、输入预检失败或必要路径无法保持原协议，先修复/说明冲突，
不静默填补CE、丢弃query或换训练子集。

## Parent与固定实现意图

Parent为已审计A12 epoch22，checkpoint：
`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/alignment42_topk256/best_model_stage2.pth`，
SHA-256 `dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
本项seed42从头随机初始化，parent权重只用于本run fresh完整验证，不作续训。

本轮固定计算路径为
`normalize(spec_proj(concat(h_spectrum, embed_adduct, encode_CE)))`，分子侧保持原计算路径。
`h_spectrum`为原谱图塔整体输出；新增两种条件编码均128维，不新增Transformer层或
峰token，不引入逐峰FiLM、仪器embedding、辅助谱预测、专家网络或新预训练。
原谱图侧预训练结构不改。初始化先按原顺序构造完整A12模型，再于隔离CPU随机流
（本轮seed42派生为2,600,042）中扩展投影：原512列及bias保留，新增256列置零；
adduct三项词表与CE unknown用标准正态初始化。还原全局RNG，使非目标参数和
原随机流保持，初始函数与同seed A12一致。条件权重开始更新后，其embedding才获得
学习信号；测试须覆盖至少两个优化步骤，防止误把初始零梯度视为死分支。
正式训练前核验并保存完整初始化回执，不实施A25逐层独立初始化。

CE已知与缺失显式分开：已知值用固定正弦编码，缺失用独立可学习unknown向量，
不把缺失等同于零能量，不使用GLACIER填补或外部模型预测的CE。
原始CE、单位/来源及实际模型输入分别绑定。主代理与子代理各自遍历原始TSV核验：
train已知101,609、缺失92,510；有效val已知9,969、缺失9,454。全部非空值为有限数，
范围分别为[0,358.40016]、[0,301.486212]，缺失原文为空字符串。
固定变换为`raw_reported_identity`：原值转float32直接输入标准128维正弦/余弦编码，
第i对频率分母为`10000^(2i/128)`，不按训练/验证分位数归一化、不裁剪、不作仪器换算。
当前不足以确认统一物理单位，不能称作NCE；原文/float64原值、实际float32值、
known mask与来源分别保留。数值零是合法已知CE，不能与缺失合并。
adduct固定使用观测值，缺失/未知有独立编码；不从候选真值反推元数据。
仪器仅用于来源核验和固定分组报告，本项不增加第三种条件输入。

## 继承设置与验收

| 项目 | 固定设置 |
| --- | --- |
| 数据 | MassSpecGym v1.5官方structure-disjoint；完整train194,119，val19,429保留六条排除后19,423 |
| 排除 | 原val索引7686、7687、7688、8464、8465、8466；逐query绑定 |
| 候选与身份 | Mass自然候选最多256、二维InChIKey、原图排除/别名/并列规则、无forcing |
| 训练 | seed42、batch128、mass block32、均匀自然负例16、候选CE监督权重2、原双向in-batch目标 |
| 日程 | AdamW lr1e-4、weight_decay1e-4、上限100/T_max100、patience5、原增强及裁剪 |
| 选优 | 完整有效val，Top-1优先、MRR破同分；保存同一选中checkpoint及完整轨迹 |
| 晋升 | 至少一项Top-k提高超过0.2个百分点，各Top-k退步不超过0.2个百分点，MRR退步不超过0.002 |

预期完整val的Top-1改善、兼顾MRR且不明显损害深层排名；条件分组及同身份匹配群体
用于描述收益来源，不能替代整体验收或调整晋升门槛。若只有局部分组改善，或整体
未晋升，记录取舍并降低本具体融合配方的优先级，不追加维度/归一化/seed扫描。
若训练收敛但全局检索不改善，则削弱此条件表示能解决当前瓶颈的预测；不能推广为
所有条件建模无效。缺失组变差须报告，不能将其剔除后宣称成功。

实现验收覆盖观测元数据到训练/完整验证/fresh parent/严格checkpoint重载的绑定、
已知与未知编码、finite梯度、条件变化确实能影响启用分支、未启用分支保持旧行为，
以及错误字段/来源/配置拒绝。实现测试与辅助敏感性不代表检索收益。
完成后核对每轮完整计数、同一选中checkpoint、fresh A12和独立完成审计，再冻结决定。
随后保留完整17,556条test及全部固定条件组，Mass与Formula-conditioned使用同一
evaluator；不能根据test或其子集得分选择CE处理、checkpoint或超参数。
单seed、反复使用验证集选模的限制保留，不预设显著性、泛化或SOTA。

## 缓存、资源与工件

元数据需独立版本化cache，绑定原数据SHA、raw query、编码/缺失规则、构造代码与
配置。固定峰/图/候选载荷仅在原字节和来源核验一致后只读复用；学习embedding重新
编码。变更构造规则必须停用失效cache并按活跃引用约束处理，保留旧工件与审计。

数据、缓存、模型、日志和runtime均存于`/data1/zyl/SpecEmbedding/`，正式源码使用
独立固定worktree；不修改活跃源码、共享环境或其他任务输出。
显式CUDA，GPU0/1在资源允许时择一卡，空闲10,000MiB、利用率仅记录、30秒轮询、
连续120秒和最终复查，每卡最多一个本项目GPU阶段；复用既有等待约束，不重复派发。
两组128维条件编码只增加全局投影计算，不增加候选图数或峰序列长度；按固定shape
计算增加131,584参数（投影131,072、adduct384、CE unknown128），实际CPU构造为9,178,569。
原模型116项state tensor及全局CPU随机流一致，新增投影列为零；正式运行初始化回执
已与该构造指纹比对通过。33轮训练/验证/保存合计6.28小时，runner合计6.65小时；
每轮平均684.62秒。PyTorch峰值allocated约3.67 GiB、reserved约8.29 GiB，主进程
峰值RSS约5.72 GiB（不含DataLoader workers）；不把这些测量当部署延迟或算力独占。
总预算为一次原日程完整训练，
未晋升后不自动追加正式训练。

首轮缓存准备拒绝的原因是pandas与Python解析各一条train/val CE时产生float64末位
差异，实际float32输入完全相同。修复仅接受这种精度等价，仍拒绝float32差异；
原失败目录保留。新缓存完整绑定train194,119/有效val19,423，原始CE与实际输入独立
复核通过，缺失样本保留且无预处理CE丢失，未改动CE变换、候选或划分。

完整test的Mass/Formula输入与分子图缓存已在训练期间完成CPU准备和审计。新旧输入的
全部query、候选顺序、二维身份及峰序列一致；因评价构造代码指纹变化，使用重新绑定的
独立缓存，未放宽来源检查。该准备不产生模型分数。最终验证选优、完成审计和决定冻结后，
A12与A26已使用同一新版evaluator重新推理并作配对分组比较，不直接混用旧版A12预测。

当前集中工件入口：

- 正式固定源码：`/data1/zyl/repos/SpecEmbedding-a26-conditions-r1-20260914/`（`5bdb5a6`）；
  原准备源码`/data1/zyl/repos/SpecEmbedding-a26-conditions-20260914/`（`baa35ce`）保留。
- 独立配置、实现验收与构造复核：`/data1/zyl/SpecEmbedding/audits/optimization_a26_conditions_20260914/`，
  读取`params.yaml`、`implementation_acceptance.json`、`constructor_review.json`；相关175项
  中唯一沙箱IPC失败项在主机重跑通过，原失败与重跑记录均保留于`checks/`。
- 同审计根的`ce_binding_fix/root_review.json`保存精度诊断、独立复核与8项回归回执；
  `cache_preparation_r1/exit.json`、`formal_preflight/exit.json`保存实际成功退出，
  `formal_preflight/cache_root_review.json`保存完整原始元数据复核。
- 成功条件缓存：`/data1/zyl/SpecEmbedding/condition_cache/massspecgym_v15_a26_20260914_r1/`，
  读取`manifest.json`、`audit.json`、`preparation.json`及逐query的`train.json`/`val.json`。
- 原CPU准备失败：同审计根的`cache_preparation/exit.json`与日志；
  `/data1/zyl/SpecEmbedding/condition_cache/massspecgym_v15_a26_20260914/`保留，不作成功缓存复用。
- 单次派发请求及审核：同审计根的`dispatch/request.json`、`dispatch/root_review.json`；
  `controller/start.json`与日志记录原进程，结束后才生成`controller/exit.json`。
- 实际设备、原进程与初始化验收：同审计根的`formal_start_review.json`，对应运行根
  `alignment42_topk256/initialization_receipt.json`；只证明正式启动与配置一致。
- 分组评价CPU准备验收：同审计根的`grouped_cpu_readiness.json`，对应
  `grouped_input_review/`、`grouped_input_preparation/`及`grouped_graph_preparation/`；
  两种候选各保留17,556条query，图缓存分别完整审计782,687/549,672个分子。
- 测试输入与图缓存：`/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a26_new_evaluator/`，
  读取`inputs/{mass,formula}/receipt.json`及`graph_cache/{mass,formula}/audit.json`。
  原预备命令与依赖集中在上述审计根`completion_plan/`，实际测试队列见下文独立工件。
- 实际运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a26_20260914_topk256/`，
  `inputs_and_commands.json`固定全量输入与阶段命令；`status.json`、`runner.log`为实时入口。
  独立socket为`/data1/zyl/SpecEmbedding/rt/a26.sock`，运行缓存为`/data1/zyl/SpecEmbedding/rt/a26/`。

正式工件集中于该运行根：`alignment42_topk256/alignment_selection.json`、
`baseline_validation/metrics.json`、`alignment42_topk256/align_train.log`、
`alignment42_topk256/resources/`；fresh parent验证与训练已结束，选优文件以
最终完成审计为准。完成审计为运行根`optimization_audit.json`；独立读回、审计会话说明
与最终决定位于`/data1/zyl/SpecEmbedding/audits/optimization_a26_decision_20260914/`
的`independent_review.json`、`audit_session_receipt.json`及`decision.json`。
审计工具会话未保留退出码；完整审计工件及原进程终态已独立核验，不补写退出0或重复运行。
测试冻结文件为`/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/metadata/a26_selection_freeze.json`，
绑定选中checkpoint SHA `b665708db266b9bd45b0bb2e4661899b1b5cf7d99e7a666633a997ec8ec02405`。
分组测试队列已完成四项CPU模型预检、物理GPU1上的四次预测、四份独立CPU排名重放、
两份汇总及配对比较。15个stage记录均为returncode=0；controller status为complete，
但没有controller/exit.json，因此不写成存在独立总体退出码。入口复用已验证的GPU准入
控制函数，预测保留完整17,556条。

实际队列工件为`/data1/zyl/SpecEmbedding/audits/grouped_a12_a26_20260915/`：`dispatch/`
保存固定编排、精确请求、SHA与验证，`controller/controller_status.json`及`stages/`、`logs/`
记录实际阶段与退出状态；永久锁保留。输出为`/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a26_20260915/`，
`{a12,a26}/{mass,formula}/{preflight,prediction,audit}`保留逐query分数、记录与审计，
`{a12,a26}/report/`和`a12_vs_a26_compare/`保存已完成的汇总与配对比较。
固定源码继续为`5bdb5a6`，独立socket为`/data1/zyl/SpecEmbedding/rt/a26group.sock`，
15个阶段各用独立短runtime `rt/a26ge01`至`rt/a26ge15`。未使用已有旧evaluator预测或覆盖旧目录。

完整测试五项指标、全部固定条件组的收益与退化、coverage及成本集中于
[A26分组结果](analysis/grouped_test_evaluation_v15_20260912.md#a26联合条件模型的完整分组测试)，
不在实验卡重复结果表。独立复算已通过，回执为上述队列根
`independent_review/review_r1.json`、`exit_r1.json`及`archive_receipt_r1.json`；原r0保留。
该复算读取已有test逐query预测记录，未再次读取原始谱图、权重或分数张量；测试不改变
已冻结的不晋升决定。
