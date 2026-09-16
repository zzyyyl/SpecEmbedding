# A31：完整A12权重的普通续训对照

## 结果与决定

状态：**训练、完整验证审计与固定checkpoint的完整分组测试均已完成，未晋升，保留A12**。
seed42，Mass自然候选、二维身份，有效验证19,423条；按Top-1优先、MRR破同分选中
同一epoch3 checkpoint，训练在epoch8按patience5结束。以下均来自该checkpoint，
parent为本轮重新编码的A12，不拼接不同epoch成绩。

| 指标 | fresh A12 | A31 epoch3 | 变化 |
| --- | ---: | ---: | ---: |
| Top-1 | 17.3351% | 16.7173% | −0.6178个百分点 |
| Top-5 | 40.7764% | 40.0813% | −0.6951个百分点 |
| Top-10 | 55.6814% | 53.4315% | −2.2499个百分点 |
| Top-20 | 67.6260% | 65.9527% | −1.6733个百分点 |
| MRR | 0.292686 | 0.284007 | −0.008679 |

五项均超容差退步，没有符合晋升条件的已审计Pareto候选，保留A12。所有8轮均完整
训练194,119条query；初始化、空优化器、采样重放、保存分数排名及选优绑定审计通过。
此固定普通续训没有出现预登记的检索改善，削弱该配方下重启优化过程的实用性，
不能推广为所有续训无效。保留本项作为A32的对照，不据此更改已登记的蒸馏配方。

## 固定checkpoint的完整测试与分组结果

以下为同一epoch3 checkpoint的官方test全部17,556条query；复用同一evaluator的A12
固定测试预测作配对比较，不是上表fresh parent验证结果。验证选择与未晋升决定在
测试前已冻结，测试不改变决定或用于下一设置选择。Formula为已知分子式条件检索。

| 候选与比较 | Top-1 | Top-5 | Top-10 | Top-20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mass A31 | 15.8692% | 37.9585% | 50.9626% | 64.0066% | 0.271043 |
| Mass 相对A12 | +0.3418个百分点 | +0.1937个百分点 | −0.7120个百分点 | −1.1335个百分点 | −0.000350 |
| Formula A31 | 11.8991% | 29.4144% | 40.7154% | 54.2550% | 0.212644 |
| Formula 相对A12 | −0.9114个百分点 | −0.3702个百分点 | −0.5867个百分点 | −1.3784个百分点 | −0.007950 |

Mass的simulation True/False Top-1分别为13.3313%/19.1923%，相对A12增加0.4219/0.2368
个百分点，但两组Top-20都下降；原始CE缺失且为[M+Na]+的Top-1下降0.5479个百分点。
Formula的simulation两组Top-1均下降；CE已知的[M+Na]+组有改善，但仅205条，不能用
这个较小分组替代完整结果。这些是描述性差异，不证明CE或加合物导致变化。

两类候选均保留全部query、失败数为0，目标覆盖率及合规候选预测覆盖率均为100%。
Mass原始候选4,457,058个条目中31项被既定图规则排除，原始候选预测覆盖率为
99.999304%，不能与合规候选覆盖混称100%；Formula原始候选预测覆盖率为100%。
simulation、原始CE×加合物及仪器三个分区分别互斥且总数均为17,556，无重复或遗漏。
CE缺失样本正常评价，原始条件与模型未使用条件的记录分开保存。

全部固定分组、覆盖与配对变化见[完整分组表](/data1/zyl/SpecEmbedding/audits/grouped_a31_20260916/independent_review/core_table_zh.md)；
逐query记录为测试输出根`report/mass_queries.jsonl`与`formula_queries.jsonl`，包括条件、
候选覆盖、排名、命中及失败原因。原始分数CPU重放审计与独立JSONL指标/覆盖重算均
通过，核验入口见下表。不将单seed测试的局部提升解释为统计显著性、泛化性或SOTA。

## 主要假设与依据

本项与[A32](attempt_32.md)组成一个最多两项的受控批次，集中依据及冻结机制见
[持续方法筛选记录](analysis/research_queue_20260916.md#a31a32受控批次)。

唯一主要假设：从已选中的A12完整权重重新建立优化器继续训练，本身可能改变完整
验证检索表现。必须测量这一作用，才能判断A32新增教师指导是否有独立价值。
这是必要的训练对照，不是已有证据证明“多训练必然更好”。A18已显示训练上限与
余弦周期会产生指标取舍，因此不把任何续训收益自动归因于蒸馏。

C1固定分数诊断与独立复核支持A12/A22的表示互补，但没有训练新的模型，也不证明
普通续训能够获得组合收益。外部Hinton原文§2及Menon原文§4.3/Table1仅提供蒸馏
机制依据；本控制项用于隔离该机制，原文版本、链接和差异集中于上述记录。

## Parent、初始化与固定配置

Parent及初始化均为已审计A12 epoch22完整双塔checkpoint，SHA256
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`；
selection SHA为`28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af`。
严格加载全部参数后重新建立AdamW与余弦调度器；原工件没有可恢复的optimizer状态。
这属于权重续训，不是随机初始化、谱图侧预训练或原优化器轨迹的无缝恢复。
不冻结任何塔，不触发原谱图预训练的stage1路径。

保持原512维双塔、plain GINE、谱图Transformer、双向多正例softmax、候选CE权重2、
均匀最多16个自然负身份、batch128、质量block32和原谱图/分子图增强。
AdamW lr/weight_decay均1e-4，最多100轮、余弦T_max100、patience5、全局裁剪1、seed42。
这是A31/A32相同的预算上限及停止规则，不保证实际停止轮数或耗时相同。
教师项显式禁用，不查教师分数，不引入额外采样、模型参数或模型forward。

使用MassSpecGym v1.5完整train194,119和有效val19,423，保留排除索引
`[7686,7687,7688,8464,8465,8466]`，Mass最多256自然候选、二维身份、无forcing。
不改变划分，不读取test选择设置，不增加外部训练数据或未知来源权重。

## 预登记诊断、反证与验收

初始化检查须证明全部state严格匹配parent、优化器状态为空、模型参数可训练，且两项
相同seed/config下的初始化及普通计算路径一致。完整训练计数、原采样、验证排名及
checkpoint选优规则不变；仅实现测试通过不能视为续训收益。

机制预测：若单纯重启优化过程已经改善检索，A31相对本轮fresh A12应出现收益；若
未改善或出现超容差取舍，则削弱普通续训的实用性，但不据此提前宣告A32无效。
与A32比较前先完成两项各自的同checkpoint审计，不使用中途最佳或拼接epoch指标。

完整验证Top-1优先、MRR破同分选择唯一checkpoint。沿用原晋升标准：至少一个Top-k
提高超过0.2个百分点，所有Top-1/5/10/20退步不超过0.2个百分点、MRR退步不超过
0.002；对照使用本次重新编码的A12。完整计数、原轨迹、配置/输入指纹和选优绑定
审计通过后才记录决定。A31未晋升仍保留完整权重与轨迹作为A32控制，不自动重试。

冻结验证选择与决定后，保留模型，完成官方test17,556条Mass/Formula及全部既定
测量条件分组评价；测试只报告，不反向决定设置。单seed和反复验证选模的边界保留。

## 缓存、资源与工件入口

token、规范图和自然候选构造不变，指纹一致后只读复用；新的embedding、checkpoint、
训练日志及runtime隔离。原A12和活跃固定源码不改；构造参数变化时停用旧缓存。
8轮累计训练阶段4,432.89秒，包含验证和保存的逐轮总耗时4,820.48秒（约1.34小时）；
整个队列耗时15,044.94秒，包含GPU等待、fresh parent及runner审计。PyTorch显存峰值
allocated为3,938,275,328字节，reserved为7,243,563,008字节；不代表隔离算力下的速度
比较或部署latency。完整成本见`resources/`及决定文件。

GPU0/1各最多一个项目阶段，空闲至少10,000 MiB，利用率只记录，30秒轮询、连续
120秒及最终复查，使用已有共享占用锁。独立固定源码、配置、输出和runtime；不在CPU
做真实数据模型forward或训练，不叠加监测器、不覆盖失败工件或自动重试。

固定源码为`352822f6a60025ffae26c7892fdb3c61a3fcab76`。完整输入预检、A12全部权重
严格加载及空优化器审计通过。队列已正常退出；独立CPU完成审计及root复核均通过。
选中checkpoint SHA256为`1579af61b9a06d8a99fd7df909fdfc1c7d40b0548dd857bb69d1ac792bb4d701`。

审计根的`implementation_acceptance.json`、`input_acceptance/report.json`、
`formal_preflight/exit_code.txt`及`dispatch/request.json`保存实现、输入与派发证据；
实际状态见运行根`status.json`和审计根`dispatch/start.json`、`dispatch/exit.json`。
独立审计回执为运行根`optimization_audit.json`；审计根
`audit_control/root_verification.json`保存复核，`decision.json`冻结未晋升决定。
完整分组测试沿用A12报告的固定evaluator、候选与身份规则，旧loader的CPU严格加载
兼容性检查通过，没有删除初始化元数据。独立CPU排名重放、逐query配对比较、完整
计数及覆盖核验均已完成；测试未参与选择，单seed与反复使用验证集选模的限制保留。

| 内容 | 工件入口 |
| --- | --- |
| 运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a31_20260916_topk256/` |
| 审计与决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a31_continuation_20260916/`，其下`decision.json` |
| 固定源码 | `/data1/zyl/repos/SpecEmbedding-a31-continuation-20260916/` |
| 私有runtime | `/data1/zyl/SpecEmbedding/rt/a31/` |
| 选优、日志、资源 | 运行根`alignment42_topk256/`下的`alignment_selection.json`、`align_train.log`、`resources/` |
| fresh parent、输入、完成审计 | 运行根`baseline_validation/metrics.json`、`inputs_and_commands.json`、`optimization_audit.json` |
| 分组补测与配对比较 | `/data1/zyl/SpecEmbedding/evaluations/grouped_a31_20260916/`；独立队列及验收见`/data1/zyl/SpecEmbedding/audits/grouped_a31_20260916/`，冻结选择见原审计根`selection_freeze.json` |
| 分组完成审计 | 测试输出根`mass/audit/`、`formula/audit/`、`report/`及`a12_vs_a31_compare/`；分组审计根`independent_review/acceptance.json`、`root_verification.json` |
