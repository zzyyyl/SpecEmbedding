# A30：按化学键同步遮盖两个方向

## 当前状态

状态：**正式训练与fresh parent验证已结束，独立审计中；暂无最终结果**。
正式队列实际退出0，四阶段均完成；独立审计与晋升决定尚未完成。
本项是[双塔受控优化批次](analysis/pairwise_alignment_20260915.md)的第二项；A29已完成且
未晋升，本批不再新增第三项。实现与输入检查不代表检索收益。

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

训练成功后的独立CPU审计使用本轮固定源码的`audit_alignment_optimization.py`，新写
`optimization_audit.json`并核对实际退出码、完整四阶段、同一选中checkpoint及fresh parent；
不通过恢复选项跳过未完成阶段。审计和验证决定冻结后，优先以已有S29固定评价源码
`bcb7928`对A30进行新的CPU formal preflight：只有模型结构、权重、选择清单、输入及
缓存绑定均通过，才用该同一evaluator补算A30并只读复用A12分组预测。

本轮`type.py`增加训练增强字段，已使S30 evaluator源码指纹不同，不能直接把旧A12
报告当作S30报告。S29评价加载器在代码边界上支持相同plain GINE结构，实际兼容性仍须
等待A30选中checkpoint后验证；其新冻结清单必须绑定A30自己的模型、选优和决定。
若兼容预检失败先排查原因，再决定是否需要在S30下重新评价双方，不绕过指纹或自动重试。

## 缓存、资源与工件入口

tokenizer、规范图和候选构造不变，来源指纹匹配后只读复用；新学习embedding、模型、
日志和可写runtime独立。构造参数或输入来源改变时停用旧缓存，不能删除活跃任务引用。
本轮不增加模型参数、候选数或预期边张量量级，但成对索引会增加CPU工作，边数方差也
改变；先做实现成本检查，不预设提速。A12累计逐轮墙钟5.284小时仅作粗略参照，排队、
CPU准备和最终审计另计，实际成本由本轮资源记录确认。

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

已通过派发器验收并单次启动独立队列，先完成CPU导入，再对fresh parent验证和正式训练
分别等待GPU0/1；共享文件锁仅在GPU阶段持有，阶段结束后释放。派发与输入指纹集中于
审计根`dispatch/`，退出和实际阶段状态以运行根`status.json`为准，启动不代表训练完成。

以下列出固定路径与预登记输出，尚未生成的训练/审计工件不得视为已完成：

| 内容 | 路径 |
| --- | --- |
| 运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a30_20260915_topk256/` |
| 审计根与独立决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a30_bond_pairs_20260915/`，其下`decision.json` |
| 固定源码、配置 | `/data1/zyl/repos/SpecEmbedding-a30-bond-pairs-20260915/`（`20adc334`）；审计根`params.yaml` |
| 分组评价拟用源码，须后置兼容预检 | `/data1/zyl/repos/SpecEmbedding-a29-sigmoid-20260915/`（`bcb7928`） |
| 私有runtime | `/data1/zyl/SpecEmbedding/rt/a30/` |
| 选优、原始轨迹、模型 | 运行根`alignment42_topk256/alignment_selection.json`、`align_train.log`、`best_model_stage2.pth` |
| 本轮fresh parent | 运行根`baseline_validation/metrics.json` |
| 资源、验证分数 | 运行根`alignment42_topk256/resources/`、`validation_retrieval/` |
| 完整输入与最终审计 | 运行根`inputs_and_commands.json`、`optimization_audit.json` |
| 独立CPU审计控制与退出回执 | 审计根`audit_control/start.json`、`audit.log`、`exit_code.txt` |
| 输入实施验收与单次派发 | 审计根`input_acceptance/report.json`、`dispatch/`下的`acceptance.json`、`request.json`、`start.json`、`exit.json` |
| 现有研究证据 | 审计根`research/a30_bond_evidence.json`、`root_verification.json` |

研究回执中的其它候选只是筛选记录，不构成额外正式训练授权或结果。
