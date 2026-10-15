# A34受控批次完成审计与完整分组测试

状态：**本批完成；A34未晋升，保留A12；第二个正式机制延后。** 核验日期2026-10-16。
本批只新增一个正式模型机制；重跑基础设施失败不是新增attempt。完整验证结果与参数见
[A34卡](../attempt_34.md)，文献、竞争解释与候选决策见
[集中研究](cross_domain_research_20260916.md)。本页集中测试交付及完成证据。

## 固定决定与评价口径

A34按原验证Top-1/MRR规则选中epoch5，独立审计五项均退步，决定先于测试冻结。
完整测试只描述A12 epoch22和A34 epoch5，不改变决定；不根据测试子集选择模型或后续超参数。
两模型都使用固定R10源码、完整官方test17,556条、同一query manifest与各类候选，
二维InChIKey身份、自然源顺序、审计后的图排除及既定torchmetrics1.8.2 CPU argsort。
Mass与formula-conditioned retrieval分别报告。测试分子batch512/谱图batch128/workers0；
正式验证1024/128/workers4，执行设置差异明确记录，不复用旧评价器成绩。

共同evaluator SHA为`19bd964ecb85f4fb1327bbe544385182bc7eb013de7d1b235fee4cdd39287f87`。
两模型query、候选池/正例mask、身份/并列规则及evaluator指纹已逐query配对核验。
该协议与GLACIER谱图模拟/entropy及其CE填补协议不同，不能直接排列数值比较。

## 完整test结果

| 模型 | 候选 | Top-1 | Top-5 | Top-10 | Top-20 | MRR |
|---|---|---:|---:|---:|---:|---:|
| A12 | mass | 15.5275% | 37.7649% | 51.6803% | 65.1401% | 0.271419 |
| A12 | formula | 12.8161% | 29.7790% | 41.3021% | 55.6334% | 0.220642 |
| A34 | mass | 9.7289% | 29.1183% | 39.7186% | 52.9107% | 0.197283 |
| A34 | formula | 10.9193% | 24.2538% | 34.5409% | 48.1488% | 0.187048 |

所有表项使用完整17,556分母。目标在源/有效候选中覆盖率均100%，四份预测全部query成功，
无法评价/执行失败均0、失败原因集合为空。Mass源候选4,457,058，有效/已预测4,457,027；
31个候选身份不可用，无目标或query因此丢失，源预测覆盖率99.999304%而非精确100%。
Formula源/有效/已预测候选均2,909,859，预测覆盖率100%。
按组的覆盖、Recall@1/5/10/20、MRR、失败原因及可评价补充口径均在下列完整表和JSON中。

## 固定测量条件分组

| 固定分组 | 查询数 | Mass A12→A34 Top-1 | 差值/百分点 | Formula A12→A34 Top-1 | 差值/百分点 |
|---|---:|---:|---:|---:|---:|
| full_test | 17556 | 15.5275% → 9.7289% | -5.7986 | 12.8161% → 10.9193% | -1.8968 |
| simulation_true | 9954 | 12.9094% → 7.0524% | -5.8569 | 8.3886% → 5.9574% | -2.4312 |
| simulation_false | 7602 | 18.9555% → 13.2334% | -5.7222 | 18.6135% → 17.4165% | -1.1971 |
| ce_known\|[M+H]+ | 9957 | 12.9055% → 7.0503% | -5.8552 | 8.3861% → 5.9556% | -2.4305 |
| ce_known\|[M+Na]+ | 205 | 6.3415% → 5.3659% | -0.9756 | 7.8049% → 8.2927% | 0.4878 |
| ce_missing\|[M+H]+ | 4109 | 21.1000% → 13.7260% | -7.3741 | 20.6863% → 19.2261% | -1.4602 |
| ce_missing\|[M+Na]+ | 3285 | 17.0776% → 13.1202% | -3.9574 | 16.7123% → 15.7382% | -0.9741 |
| instrument_missing | 409 | 19.0709% → 17.8484% | -1.2225 | 16.1369% → 12.9584% | -3.1785 |
| instrument_Orbitrap | 14723 | 15.9954% → 9.7263% | -6.2691 | 13.7472% → 11.7503% | -1.9969 |
| instrument_QTOF | 2424 | 12.0875% → 8.3746% | -3.7129 | 6.6007% → 5.5281% | -1.0726 |

simulation两组9,954+7,602=17,556；CE×adduct四组9,957+205+4,109+3,285=17,556，
原始CE缺失合计7,394；仪器分组409+14,723+2,424=17,556，other为空保留计数。
主代理重新核验每个分组族互斥、无重复遗漏；仪器缺失独立标注，不把9,957条CE已知H+
全部叫simulation。Orbitrap/QTOF组达到固定报告规模。

A34两类候选的simulation与非simulation Top-1均下降；Mass各非空组Top-1均下降。
Formula CE已知Na+组增加1个命中（205条中12新增/11丢失），但MRR和较深排名下降；
CE缺失Na+的Mass Top-5、Formula Top-10等有局部改善，不能据此掩盖整体退步。
完整配对变化保留全部固定组，不挑选好看的子集。
本模型不使用CE/仪器输入：逐query实际值为null、来源`unused_by_model`，原始字段保留；
没有因原始CE缺失自动计失败。这些分组是描述性关联，未隔离CE、加合物、仪器或分子组成的因果作用。

## 预登记机制预测与下一步

验证分数诊断复用正式03的19,423条完整query、同一fresh parent与选中epoch5，不重新推理、
不读取测试预测。Top-1新增1,116、丢失2,311、保留1,083；Top-20新增1,161、丢失3,232。
来源核验表明两边均为L2归一化float32 embedding原始点积，检索不应用训练tau/logit scale。
配对目标相对最强错误身份的间隔平均下降0.01444058、中位下降0.00762165，
仅45.3843% query间隔增加；全部19,423条间隔有定义，目标缺失0。

因此“该峰对偏置配方改善验证区分并保留parent命中”的预测未出现，削弱这一具体适配假设。
这不定位唯一退步原因，也不证明关系表示普遍无效或原肽段方法无效。
本批停止同配方和无新增证据的PA参数扫描，不使用测试组制定下一设置。

第二项暂不训练：A33超过既定成本门槛；W1未满足已登记触发条件；SL@K在16负例预算下
缺少阈值有效性及零命中query证据；DCL的小q不证明有害饱和；MVP输入/多谱协议差异未隔离。
不因这些方法热门或实现容易填满第二个名额。后续值得做的是集中研究中已登记、只使用
train/val的阈值误差与梯度分配诊断，须先给出预算，达到原启动条件再另行登记正式批次。
单seed和重复使用validation的边界仍在，不报告统计显著性、泛化保证或SOTA。

## 实际资源与范围

A34正式03训练守卫墙钟6,191.144秒，10轮完整训练、验证、保存重载，
任务RSS峰约20.18 GiB、低频PSS7.11 GiB，CUDA allocated/reserved约6.11/7.00 GiB；
独立验证审计283.358秒，配对分数诊断20.433秒/RSS约1.20 GiB。保护终态及全部子进程清理通过。

本次测试15个守卫阶段串行墙钟之和1,110.889秒（约18.5分钟），包含四次各约120秒GPU准入，
不含审批/人工间隔和前期输入缓存冷准备，不是端到端部署延迟。
四项预测守卫墙钟A12 Mass/Formula为227.767/205.652秒，A34为229.704/207.793秒；
相应forward为73.130/51.936/75.381/55.132秒。测试任务RSS最大约3.912 GiB；
A34最大CUDA allocated/reserved约2.12/3.38 GiB，A12约0.41/1.01 GiB。
更早CPU输入/图构建、资源预检及正式02中断的成本另存原回执，不能把上述成功阶段耗时冒充全部研发成本。

首次正式单卡完整阶段验收通过；用户接受的每进程限制+进程树RSS/主机余量看门狗仍非
cgroup任务总RAM硬限，采样突增、共享映射/文件缓存/部分驱动分配有缺口。
原主机OOM已证实global OOM，具体被杀argv/分配栈未保存，不能补造唯一根因；见
[事故与恢复审计](host_oom_recovery_20261001.md)。本批没有恢复双卡训练。

## 交付索引与验收

测试根：`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/`。
资源根：`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/`。

| 交付 | 路径 |
|---|---|
| 冻结决定与固定配置 | 测试根`metadata/{decision.json,selection_freeze.json,params_workers0.yaml}` |
| A12完整分组表与全精度计数 | 测试根`summaries/A12/{report.md,metrics.json,receipt.json}` |
| A34完整分组表与全精度计数 | 测试根`summaries/A34/{report.md,metrics.json,receipt.json}` |
| 逐query全部条件/候选/排名/失败 | 测试根`summaries/{A12,A34}/{mass,formula}_queries.jsonl`，每文件17,556行 |
| CPU独立预测重放 | 测试根`phases/{A12,A34}/{mass,formula}/audit/receipt.json` |
| 配对组差值与新增/丢失命中 | 测试根`comparison/paired_changes.json` |
| 15阶段命令/终态索引 | 测试根`metadata/{dispatch,phase_receipts}/` |
| 各阶段内存保护与GPU准入 | 资源根`grouped_test_r10_20261016/`下各`*_guard/receipt.json`及准入回执/计时 |
| 配对验证诊断与逐query | 资源根`paired_selected_diagnostic_01/{summary.json,per_query.jsonl,receipt.json,wrapper_receipt.json}` |
| 诊断保护 | 资源根`paired_selected_guard_01/receipt.json` |
| 冻结调用脚本 | 资源根`specembedding_a34_grouped_{stage04,gpu_adapter04}.py`、`grouped_remaining_04.sh`、`a34_paired_margin_diagnostic_01.py` |
| 可复用evaluator入口 | 仓库`grouped_retrieval_evaluation.py`及`SpecEmbedding/utils/grouped_retrieval*.py`；本次固定R10 `9c47d15` |

主代理重新核验15份阶段成功终态、四份独立重放可报告状态、汇总文件SHA、
两模型逐query同协议、三组互斥分区守恒及原串行bash退出；不依赖等待代理最后的容器可见性推断。
模型实现/保护回归记录集中在A34卡和保护文档；本次调用脚本通过指定Python Ruff、
语法、实际CLI参数/回执接口及同PID超时合成检查。所有正式测试阶段退出0，失败数0。
没有修改训练、选优、晋升规则、test划分或论文，没有新增外部训练数据/权重。
