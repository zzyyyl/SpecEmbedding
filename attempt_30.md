# A30：按化学键同步遮盖两个方向

## 当前状态

状态：**训练、验证审计、最终决定及固定分组补测均已完成，未晋升**。
正式队列、独立验证审计和分组复核实际退出码均为0；保留A12。
本项是[双塔受控优化批次](analysis/pairwise_alignment_20260915.md)的第二项；A29已完成且
未晋升，本批不再新增第三项。实现与输入检查不代表检索收益。

按既定Top-1优先、MRR破同分规则选中**epoch20**，在epoch25早停。以下均为同一选中
checkpoint的seed42完整有效验证集19,423条结果，Mass自然候选、二维身份及原排名规则；
parent使用本次运行重新编码的A12 epoch22，不使用历史实验卡数字替代。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮fresh A12 | 17.4226 | 40.8485 | 55.7072 | 67.5797 | 0.293457 |
| A30 epoch20 | 17.5514 | 39.7467 | 52.8961 | 64.9951 | 0.289843 |
| A30 − A12 | +0.1287 pp | −1.1018 pp | −2.8111 pp | −2.5846 pp | −0.003614 |

选中checkpoint SHA256：`19165503490ead06f5af94ec6599bfe974a346be3a26e630fa641662acf96db2`。
Top-1小幅增加未达到预登记的实质增益门槛，其余四项退步超容差；审计中的Pareto候选
也均不合格。完整轨迹保留在原始统计与日志，不拼接其它epoch的较高指标。

## 假设、依据与parent

唯一主要假设：在自然候选CE监督下，保留随机图增强、同时让同一化学键的两个方向
同步遮盖，可能保留拓扑扰动的正则作用并减少单向消息传递视图对候选区分的影响。
这是一个待检验的干预，独立有向边采样不是已证实的bug，GINE本身可以接受有向图。

固定已审计A12 epoch22为parent，checkpoint SHA256为
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
两塔按seed42从头初始化，A12权重仅用于本轮fresh完整验证比较，不继续训练该权重。
不继承A29的sigmoid、A19的零扰动或其它未晋升配置。

本地依据：D04覆盖完整训练清单，其固定随机输入检查发现单向边；A19关闭删点和删边后
Top-1/5及MRR改善，但Top-10/20退步超容差。二者支持检验扰动形式，却不能证明单向边
导致退步，也不能推出完全保留图更优。本轮保留删点率、删边率及增强概率，只改变边
采样的相关性，与A19具有可区分的新假设；不扫描增强率。原始证据、反证与局限集中于
[候选决策](analysis/pairwise_alignment_20260915.md#S5化学键成对遮盖)。

外部参考为[MolCLR预印本v2](https://arxiv.org/pdf/2102.10056v2)的图增强方法及Figure 2(a–b)，
以及[官方固定代码](https://github.com/yuyangw/MolCLR/blob/3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab/dataset/dataset.py#L112)。
其实现按化学键同时删除两个方向，提供实现先例；没有“独立有向边与成对边”的直接
消融，分子属性预训练任务也不同，不能将其整套收益作为本地MS/MS检索提升的证明。
本轮不引入其外部数据、权重、预训练或其它增强。

## 关键配置与实现边界

仅将`augmentation.edge_mask_mode`设为`bond_pairs`；原配置缺少该字段时继续使用
`independent_rows`。保持`prob=0.5`、`node_drop_rate=0.1`、`edge_mask_rate=0.1`。
节点筛选之后，根据无向端点匹配反向边，单个Bernoulli决定两个方向及对应edge_attr；
支持行顺序变化，不盲目假定相邻行成对。新的严格模式拒绝缺失/重复反向边或属性不一致。
正例和自然负例使用同一规则，增强只作用于副本，不修改规范图缓存。

每条有向边的边际保留概率不变，但两个方向的相关性、边数方差及图级正则强度改变。
实现保留原边数对应的随机抽样量，尽量减少无关随机流漂移；这不保证全训练轨迹相同，
也不声称完全隔离了方向对称性与所有正则因素。

保持原谱图Transformer、GINE、双向多正例softmax及候选CE权重2；batch128、mass
block32、均匀16个自然负身份、AdamW lr/weight_decay均1e-4、100轮上限、余弦T_max100、
patience5、全局梯度裁剪1、原dropout和谱图增强不变。模型参数与初始化应与A12一致。
不增加reranker、生成模型、元数据输入或来源不明权重。

MassSpecGym v1.5完整train194,119、有效val19,423，保留六条既定排除索引
`[7686,7687,7688,8464,8465,8466]`；Mass自然候选最多256、二维身份、无forcing、完整
验证重编码与原去重/并列规则不变。训练和验证均不额外筛选simulation子集。

## 预登记诊断、反证与验收

启动前检查历史默认路径的独立张量/RNG oracle、任意边行排列、节点过滤后的成对性、
正负图两条实际路径、缓存不变、空边和单节点图、配置拒绝及有限forward。对真实训练
图做CPU输入检查，记录覆盖清单和实际作用范围；它不冒充完整worker随机轨迹。
核对完整输入与parent指纹、初始化一致性、可写目录和固定源码。若需要真实模型forward，
使用独立GPU准入及外部runtime，不进行CPU真实数据训练或优化器更新。

实现预测是：增强后的图不再有孤立的单向化学键记录，目标和负例路径一致。该不变量
只是实施检查。检索预测是：完整验证前列改善，同时Top-10/20不出现A19式的超容差退步。
若仍出现深层损失，或五项无改善，削弱这种扰动形式能解决取舍的假设，不自动扫率。
如仅辅助统计改善而检索无收益，仍记未晋升；不能据失败否定MolCLR完整方法。

checkpoint按完整验证Top-1优先、MRR破同分选择，五项指标必须来自同一checkpoint。
至少一项Top-k改善超过0.2个百分点，所有Top-1/5/10/20退步不超过0.2个百分点且MRR
退步不超过0.002，才进入晋升复核；沿用原规则，不按中间结果放宽。完成审计核对每轮
全量计数、实际增强配置、完整轨迹、选优绑定及本轮fresh A12，不用历史卡片分数替代。

最终验证决定冻结后，保留模型并补测完整test17,556条和全部固定测量条件组，报告
Mass/Formula、覆盖与失败分母，和同query同evaluator的A12配对比较。test及子集成绩
不用于选择增强形式、率或模型。保留单seed和反复验证选模的边界，不宣称统计显著性
或达到SOTA；本批完成后总结，避免无限扩展队列。

独立CPU审计已用本轮固定源码完成，状态为`complete_validation_audit`；25轮均核对
train194,119、val19,423及完整唯一query覆盖，自然负例采样已重放核验。选优、fresh parent、
输入和源码绑定均通过，未使用恢复选项。决定与测试前冻结清单已保存。

分组补测采用已有S29固定评价源码`bcb7928`，两类候选的CPU formal preflight均已通过，
各覆盖完整17,556条query，模型、输入和缓存兼容性已确认；双预测、排名审计、分组汇总
与A12配对均已完成，独立CPU复核通过。
补测只读复用同evaluator的A12报告。
S30新增训练增强字段使其evaluator源码指纹不同，不能将旧A12报告直接当作S30报告。
预检失败时先排查，不绕过指纹或自动重试。补测队列、逐query与完整分组结果入口见下表。
操作参数差异明确保留：A30分组分子编码batch为512，已有A12预测为1024，谱图batch均128；
源码、float32评分、候选身份及CPU去重/并列排名规则一致，不宣称GPU输出位级等价。

## 最终决定与机制判断

**未晋升，保留A12**。输入检查观察到预期成对性，正式训练绑定了该固定实现与配置；
没有归档每一次worker随机增强图，不能将输入检查当作完整训练视图的实测轨迹。
“前列改善且无深层回退”的检索预测未出现，削弱本轮成对遮盖能解决A19取舍的假设。
这不证明一般图增强无效，也不否定MolCLR的整套方法。没有新的训练/验证证据时停止
该变体，不扫描遮盖率；已完成冻结的分组补测，本批结束。测试结果不会改变此决定。

同一epoch20的完整test结果为Mass Top-1/5/10/20：15.1686/38.1978/51.7430/65.3851%，
MRR0.268674；Formula-conditioned：12.1725/29.4942/41.1085/55.2689%，MRR0.215040。
Mass完整Top-1/MRR下降但较深排名略升，Formula完整五项均下降；simulation组两种
候选的五项均下降，补集和其它条件组有取舍。完整表、覆盖、失败及配对变化集中于
[分组评价记录](analysis/grouped_test_evaluation_v15_20260912.md#a30成对边遮盖模型的完整分组测试)，
不以这些测试观察选择MoE或下一轮配置。

## 缓存、资源与工件入口

tokenizer、规范图和候选构造不变，来源指纹匹配后只读复用；新学习embedding、模型、
日志和可写runtime独立。构造参数或输入来源改变时停用旧缓存，不能删除活跃任务引用。
本轮没有增加模型参数或候选数。实测25轮累计墙钟20,584.06秒（5.72小时），其中训练
阶段19,219.90秒；完整队列墙钟22,949.17秒（6.37小时），另含准备、准入、fresh parent及
runner内部审计，不含后续独立CPU审计。PyTorch峰值allocated约3.67 GiB、reserved约
6.74 GiB；不代表整卡占用或部署延迟，也不能把与历史运行的耗时差归因于单个CPU改动。

GPU0/1可分别运行独立项目阶段，显存空闲至少10,000 MiB、利用率仅记录、30秒轮询、
连续120秒及最终复查；同一GPU的项目阶段使用共享占用锁协调。CPU准备/审计可以并行。
每阶段使用显式CUDA、固定源码和独立runtime，不修改活跃任务，不覆盖失败目录或自动
重试。前台等待交给指定luna/low子代理。

实现已提交`20adc33429e29f9546ef62fb4f3f0a3a75b926ce`，固定源码已建立。相关实现测试、
完整CPU预检及真实训练图实施检查均通过：覆盖194,119条记录对应的25,046个唯一SMILES，
逐图检查无不成对边、属性错配或缓存修改；同seed的A12/A30初始参数完全一致。
每个唯一SMILES仅检查一个进入增强分支后的视图，不代表完整worker随机轨迹，也没有
执行真实数据forward或训练。该范围内成对索引平均增加约0.32毫秒/图，不是端到端耗时估计。
完整回执见审计根`formal_preflight/`、`input_acceptance/report.json`及
`input_acceptance_control/`；早先实施测试回执的“输入检查待完成”属于保留的历史状态。

训练单次派发与退出证据集中于审计根`dispatch/`和运行根`status.json`；共享文件锁仅在
GPU阶段持有，阶段结束后释放。分组评价使用另外的固定请求、输出和逐阶段runtime。

集中工件如下；分组输出及独立复核现已完成：

| 内容 | 路径 |
| --- | --- |
| 运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a30_20260915_topk256/` |
| 审计根与独立决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a30_bond_pairs_20260915/`，其下`decision.json` |
| 固定源码、配置 | `/data1/zyl/repos/SpecEmbedding-a30-bond-pairs-20260915/`（`20adc334`）；审计根`params.yaml` |
| 分组评价源码 | `/data1/zyl/repos/SpecEmbedding-a29-sigmoid-20260915/`（`bcb7928`） |
| 私有runtime | `/data1/zyl/SpecEmbedding/rt/a30/` |
| 选优、原始轨迹、模型 | 运行根`alignment42_topk256/alignment_selection.json`、`align_train.log`、`best_model_stage2.pth` |
| 本轮fresh parent | 运行根`baseline_validation/metrics.json` |
| 资源、验证分数 | 运行根`alignment42_topk256/resources/`、`validation_retrieval/` |
| 完整输入与最终审计 | 运行根`inputs_and_commands.json`、`optimization_audit.json` |
| 独立CPU审计控制与退出回执 | 审计根`audit_control/`下的`start.json`、`audit.log`、`exit_code.txt`、`root_verification.json` |
| 测试前冻结 | 审计根`decision.json`、`selection_freeze.json` |
| 分组队列与状态 | `/data1/zyl/SpecEmbedding/audits/grouped_a30_20260915/`下的`dispatch/`、`controller/controller_status.json` |
| 分组结果与逐query | `/data1/zyl/SpecEmbedding/evaluations/grouped_a30_20260915/`下的`report/`、`a12_vs_a30_compare/paired_changes.json` |
| 分组独立复核 | `/data1/zyl/SpecEmbedding/audits/grouped_a30_20260915/independent_review/`下的`review.json`、`execution.json`、`exit_code.txt`及冻结脚本 |
| 输入实施验收与单次派发 | 审计根`input_acceptance/report.json`、`dispatch/`下的`acceptance.json`、`request.json`、`start.json`、`exit.json` |
| 现有研究证据 | 审计根`research/a30_bond_evidence.json`、`root_verification.json` |

研究回执中的其它候选只是筛选记录，不构成额外正式训练授权或结果。
