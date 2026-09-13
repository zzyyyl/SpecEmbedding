# A24：沿用A12配方，在官方simulation子集上从头训练

## 状态与结果

状态：**已完成训练、验证审计、完整测试及分组配对；未晋升，保留A12**。
按既定Top-1优先、MRR破同分规则选中epoch35，epoch40早停；以下五项指标均来自同一
checkpoint，与本轮重新编码的A12在同9,728条有效simulation验证query上比较。

| 模型 | 最佳epoch | Top-1（%） | Top-5（%） | Top-10（%） | Top-20（%） | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 本轮fresh A12 | 22 | 13.8877 | 34.5806 | 46.9058 | 61.2767 | 0.246321 |
| A24 | 35 | 13.5999 | 33.5835 | 44.6957 | 57.4836 | 0.237874 |
| A24−fresh A12（Top-k为百分点） | — | −0.2878 | −0.9971 | −2.2101 | −3.7932 | −0.008447 |

五项指标均退步，未达到预登记子集改善门槛，完整协议继续保留A12。
子集专门训练改善该群体的预期未出现；本轮同时改变训练量、分子覆盖、测量组成和
更新数，不能据此分离这些因素的因果贡献。验证决定已在测试前冻结，A25不自动接续。

同一epoch35随后完成完整test与所有预登记条件组评价。完整test的Mass Top-1/MRR为
10.1219%/0.195175，Formula-conditioned为9.0966%/0.178937；相对fresh A12均退步。
simulation测试组也未改善：Mass Top-1为12.8592%（A12为12.9094%），MRR为0.233353
（A12为0.243031）。完整Top-1/5/10/20、MRR、所有群体及配对变化统一见
[分组结果](analysis/grouped_test_evaluation_v15_20260912.md#a24完整测试与a12配对结果)。
两类候选均保留全部17,556条query，执行失败为0；不因CE缺失剔除query或计失败。
测试仅作冻结模型的描述性报告，不修改验证决定或据此选择下一项设置。
2026-09-13用户明确要求先执行本项，随后
再继续其他优化和分组补测，并确认沿用A12配方、随机初始化从头训练。A23因此延后。
这是用户授权的独立受限训练协议，不改写既有全量实验结果或完整测试分组口径。

原始官方fold保持；训练/验证取`simulation_challenge=True`，验证保留原六条排除：

| 官方划分 | 原始全部 | simulation=True | 本轮使用 |
| --- | ---: | ---: | ---: |
| train | 194,119 | 99,341 | 全部99,341条训练 |
| val | 19,429 | 9,734 | 原六条排除后9,728条选优 |
| test | 17,556 | 9,954 | 9,954条为预登记主要子集，同时保留完整17,556条和全部条件组指标 |

当前仍以已审计A12作为完整协议incumbent。A24子集成绩不直接与历史完整验证成绩
相比，也不据子集收益宣布完整协议晋升、显著性、泛化或SOTA。

## 对照、假设与执行理由

固定[A12](attempt_12.md) epoch22的架构、训练配方和已选中checkpoint作为对照，
其checkpoint SHA为`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
A24重新随机初始化双塔；A12权重仅用于fresh评价，不写入A24初始模型。
A12原按完整有效val选优，A24按simulation有效val选优；这种选择口径差异须随比较披露。
本轮fresh A12已与历史epoch22分数的同query投影复核，各项Top-k一致；固定A12的
simulation验证组指标低于其补集，详见[集中诊断](analysis/research_generalization_20260913.md#simulation子集与条件建模仅固定元数据和验证诊断范围)。
这不改变本轮对照或验收标准，也不是A24收益的证据。

主要问题：限定在测量条件较一致的simulation数据上训练，能否改善该子集的分子检索？
该字段全部且仅对应原CE已知、Orbitrap/QTOF、`[M+H]+`；并非仅按加合物过滤，也不是
GLACIER填补CE标记。原始全231,104条逐条检查及竞争解释见
[研究证据](analysis/research_generalization_20260913.md#simulation子集与条件建模仅固定元数据和验证诊断范围)。

执行理由是用户明确要求这一对照，以回答现有全量模型是否受到训练测量分布影响。
没有已有本地训练证据保证子集训练更好。它同时减少训练谱、分子覆盖、每epoch更新数，
并改变仪器/CE/加合物组成及选优分母；单次结果不能把收益或退步唯一归因于数据质量、
CE、加合物或跨条件干扰。GLACIER的test分组差异只是问题背景，不能作为本地因果证据。

[MSAlign v1附录B](https://arxiv.org/html/2605.19752v1#A2) Table8的adduct/CE消融支持
研究条件信息，但使用外部预训练和另设formula split；Table9的加合物专用模型比较
来自Spectraverse，总体上保留全量预训练有利。这是子集训练未必更好的反证，
不能将其描述为MassSpecGym simulation消融。本轮不新增条件层或专家模型，
与A13加合物FiLM、A20谱图预训练以及A23参数平均的主要假设均不同。

## 固定参数与子集绑定

| 项目 | 预登记设置 |
| --- | --- |
| 模型与初始化 | A12原谱图Transformer＋GINE双塔、原512维嵌入与相似度；seed42默认初始化，不加载预训练或parent权重 |
| 训练 | batch128、mass block32、均匀自然负例16、候选CE权重2、原双向in-batch目标 |
| 日程 | AdamW lr1e-4、weight_decay1e-4、上限100/T_max100、patience5、原裁剪及图/谱增强 |
| 候选 | 原Mass自然池最多256、二维InChIKey、原有效图及别名规则、无forcing；不加入池外分子 |
| 选优 | 完整9,728条simulation有效val，Top-1优先、MRR破同分；保留原Pareto与耐心计数规则 |
| 原始数据 | 官方v1.5 TSV SHA `50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a`，原始fold与稳定query ID不变 |
| 排除项 | 原val索引7686–7688、8464–8466；过滤后位置5513–5515、6283–6285，必须同时绑定官方query ID |
| 输入条件 | simulation仅用于固定数据视图；不额外把flag、CE、adduct或instrument送入网络 |

不得把原val数字索引直接套在过滤后数据上。子集清单必须保留原fold、query ID、
原raw index、子集位置、排除理由与来源SHA，逐条绑定原始和prepared记录。
显式版本化profile将官方全集、训练/验证视图、实际计数及完整测试入口分别绑定；
旧fulltrain严格检查保持，新协议不能伪装成194,119条训练或复用旧完整输入回执。

本轮每epoch应完整访问99,341条train与9,728条有效val；末批不丢弃，实际步数、
负例来源、模型配置、初始化指纹和训练数量均保存。初始化方案的后续候选单独登记，
不因用户讨论而静默改变本轮已确认的A12初始化。

## 验收、预期现象与反证

1. 完整CPU预检核对原始/子集所有ID、fold、六项排除、候选覆盖及二维身份，确保无
   train/val/test混入、无遗漏或重复；所有cache及正式profile由来源指纹绑定。
2. 训练与独立审计须覆盖全部已完成epoch、完整计数、选优轨迹及同一checkpoint。
   在同一9,728条query上重新编码固定A12，报告Top-1/5/10/20、MRR与逐query排名迁移。
   预期A24在该固定群体提高Top-1、兼顾MRR；若未提高或深层排名明显退步，降低
   此受限训练配方优先级，不继续靠删query或调整测试子集寻求更好数字。
3. 子集比较沿用原数值门槛：至少一项Top-k改善超过0.2个百分点，全部Top-k退步
   不超过0.2个百分点、MRR退步不超过0.002。通过只支持该预登记子集的改善复核，
   不自动替代完整协议A12；选优分母和训练规模变化必须保留在结论中。
4. 选优、配置和验证决定冻结后，用同一完整test evaluator分别评价A12和A24的
   Mass及Formula候选，保留17,556条分母，报告9,954条simulation及False等全部
   预定条件组、覆盖率、失败原因及逐query记录。缺失CE不导致本模型自动失败。
   Formula明确为formula-conditioned retrieval；不据test或其子集再改设置。

本项结果回答受限训练协议的实际效果，不能区分训练量与组成的独立因果贡献。
单seed且反复使用验证集选模的限制保留；完成后先记录决定，再恢复其他任务。

## 缓存、资源与成本

数据与缓存放在`/data1/zyl/SpecEmbedding/`，已有活跃或冻结工件保留。固定分子图等
构造没有改变时可在核验后只读共享；子集token/query映射、候选输入回执、训练embedding、
checkpoint、日志和runtime必须独立。源码或构造参数变化导致的缓存失效按实际来源处理，
不改旧receipt来绕过保护。

从已提交且不含A23未提交实现的源码建立独立开发worktree，测试通过后另建固定
正式源码，核对模块搜索路径、完整配置与环境。训练严格显式CUDA；GPU0/1候选池
按实际资源择一卡，空闲10,000MiB、利用率仅记录、30秒轮询、连续120秒及最终复查，
每卡最多一个本项目GPU阶段。分组42项大队列暂缓，避免抢占本项；不删旧锁或重发旧命令。

模型和batch未增大，训练样本约为原来的51.2%，但不同候选图、验证规模和资源竞争
会影响耗时，不能直接承诺减半；最大轮数和余弦周期按A12保持，实际总步数将改变。
本项40轮训练/验证/保存合计13,564.19秒（3.77小时），其中训练11,956.04秒；
峰值CUDA allocated为3,629,078,528 bytes（3.38 GiB），reserved为4.58 GiB。
控制器含排队、fresh parent、训练与CPU审计共15,550.58秒（4.32小时），不含此前输入准备。
原A12 27轮同类epoch累计约5.28小时仅作背景；数据范围、停止轮数及共享资源不同，
不能据此推断同协议加速。完整资源范围与原始记录见集中工件。
补测Mass/Formula实际forward分别117.66/106.51秒，峰值CUDA reserved约1.01/0.80GiB。
续接控制器含排队、两类预检/预测/CPU审计、汇总和配对共2,388.00秒（39.80分钟），
不含此前原等待控制器或A12补测时间，不作为纯推理延迟。

## 集中工件入口

实际运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a24_simulation_20260913_topk256/`。
正式固定源码：`/data1/zyl/repos/SpecEmbedding-a24-simulation-20260913/`，commit `3cdb692`；
独立controller/阶段runtime分别为外部项目根内`rt/a24_c/`、`rt/a24_s/`。
实现验收回执见`audits/optimization_a24_code_review_20260913_r2/implementation_validation.json`；
历史失败与复测回执保留于原工件；实现检查不代表模型收益或模型完成审计。
训练与验证审计工件已生成；A12/A24完整Mass/Formula测试、独立CPU重放和分组配对
均已完成。评价终态见评价根`launch_r2/status.json`及`exit.json`。
原等待控制器在A24尚未开始预测时已停止，续接使用GPU0/1候选池及新输出目录，
停止核验与原锁保留；不重复A12预测，详见分组评价集中记录。

| 内容 | 位置 |
| --- | --- |
| 元数据、ID映射与CPU输入准备 | 外部项目根`audits/optimization_a24_simulation_preparation_20260913/` |
| 正式profile/配置、命令、状态 | run内`simulation_subset.json`、`preflight.json`、`runtime_params.yaml`、`inputs_and_commands.json`、`status.json` |
| 训练控制器回执 | run内`execution_request_r2.json`、`controller_identity_r2.json`、`runner_r2.log`及`controller_exit_r2.json` |
| 同一选中checkpoint | `alignment42_topk256/best_model_stage2.pth`、`alignment_selection.json` |
| 同query fresh A12 | `baseline_validation/metrics.json` |
| 完整轨迹及资源 | `alignment42_topk256/align_train.log`、`resources/`、`candidate_training/`、`validation_retrieval/` |
| 完成验证审计 | 外部项目根`audits/optimization_a24_simulation_20260913/receipt.json` |
| 测试前验证决定及独立复核 | 外部项目根`audits/optimization_a24_simulation_decision_20260914/decision.json`、`independent_review.json` |
| 固定完整test/各子集交付 | 外部项目根`evaluations/grouped_a12_a24_20260914_topk256/`；A12完成报告为`a12/report/`，A24续接为`a24_r2/`，最终配对为`a12_vs_a24_compare_r2/`；`metadata/`分别冻结两模型，不覆盖原21模型计划 |
| 最终完成汇总与分组独立复核 | 外部项目根`audits/optimization_a24_completion_20260914/receipt.json`、`independent_test_review.json`；绑定原验证决定及完整测试，不重新选模 |

已有CPU准备证据位于上述准备根的`identity_aware_v2/`（完整原始记录绑定、计数和
六条排除映射）及`coder_profile_v2/candidate_v2_acceptance.json`（完整子集的候选身份与
采样检查）。候选矩阵保留原目标分子轴，只投影query映射；修复前的失败回执保留。
这些是输入机制的历史核验，绑定开发中的源码；固定源码下的正式准备记录位于
`formal_3cdb692/`的`request.json`、`identity.json`、`prepare.log`、`exit.json`。
正式输入准备结果见run内`preflight.json`；实际训练/验证计数与初始化证据见训练目录
的原始资源记录及初始化回执，设备与启动身份见`alignment42.child.json`。
控制器修复与退出记录由`execution_request_r2.json`、原`runner.log`及`controller_exit.json`
保留，不在本卡复述运行经过。独立复核已重放选中checkpoint分数、fresh parent、全轮
计数及输入绑定；每轮完整访问99,341条train与9,728条val。原`training_status.json`
保留训练结束时的`audit_pending`字段；后置审计终态以独立审计回执及`one_shot_receipt.json`
为准，不改写旧状态快照。完整test在上述验证决定冻结后执行。

完整测试口径沿用[分组评价预登记](analysis/grouped_test_evaluation_v15_20260912.md)，
总体阶段仍见[唯一阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。论文更新保持暂停。
