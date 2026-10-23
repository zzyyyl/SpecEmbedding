# A33：小型Graphormer分子编码器

## 最佳结果与决定

状态：**已完成，未晋升，保留A12**。正式训练34轮，按原patience5早停；按完整验证
Top-1优先、MRR破同分选中epoch29。全量计数、自然负例回放、checkpoint选择、机制
诊断、完整/分组test及配对审计均通过。同一选中checkpoint SHA-256为
`63043378631195d124a0d130f7efb0e45cf0f642c6535718870ac112cd90eb32`。

以下为seed42、MassSpecGym v1.5、Mass自然候选、二维身份、19,423条有效验证query。
parent取本次r3重新编码的A12 epoch22，不混用其他run或epoch。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮fresh A12 | 17.3815 | 40.8382 | 55.7123 | 67.6106 | 0.293079 |
| A33 epoch29 | 13.3553 | 33.8053 | 45.0909 | 57.0973 | 0.236454 |
| A33−A12（Top-k为pp） | −4.0262 | −7.0329 | −10.6214 | −10.5133 | −0.056625 |

五项均超原容差退步，不满足“至少一项Top-k提高超过0.002、五项均不退步超过0.002”
的既定规则。决定与checkpoint在test前冻结，没有因子集表现放宽标准。
单seed、反复验证集选模不支持显著性、泛化或SOTA主张；不追加更大Graphormer扫描。

## 完整测试与分组评价

两类候选均保留官方全部17,556条test，无排除、forcing或执行失败。使用同一epoch29
及同一evaluator；Formula是formula-conditioned retrieval。对照复用A34补测中已审计的
固定A12权重，完整evaluator对象、query、候选池、正例mask、二维身份、去重/并列规则
及逐query配对门槛均通过，没有直接套用旧版A12报告。

| 候选/对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mass A12 | 15.5275 | 37.7649 | 51.6803 | 65.1401 | 0.271419 |
| Mass A33 | 10.5947 | 29.6024 | 41.2566 | 54.6651 | 0.206864 |
| Formula A12 | 12.8161 | 29.7790 | 41.3021 | 55.6334 | 0.220642 |
| Formula A33 | 9.5466 | 22.6589 | 33.0998 | 46.7988 | 0.171951 |

两类完整test的五指标均退步。simulation=True（9,954条）的Top-1为Mass6.0478%、
Formula3.9381%，相对A12下降6.8616/4.4505 pp；simulation=False（7,602条）下降
2.4073/1.7232 pp。退步不是仅由非simulation群体造成。
局部取舍仍保留：CE已知/[M+Na]+仅205条，Mass Top-1提高2.4390 pp，但MRR及更深
排名退步；CE缺失/[M+Na]+的部分Top-5/10/20改善也未带来Top-1/MRR改善。
这是描述性观察，不能把差异单独归因于CE、加合物或仪器，不能据test再选设置。

原始CE已知/缺失×两类adduct互斥分组为9,957/205/4,109/3,285条，总和17,556，
无重复遗漏；原始CE缺失7,394条。仪器缺失409、Orbitrap14,723、QTOF2,424条。
**A33与A12均不显式使用CE、adduct或instrument输入**；逐query保留原始条件，实际
模型条件为null/`unused_by_model`，没有CE填补或因缺CE自动计失败。
各组目标覆盖率与图合格候选预测覆盖率均100%；Mass原始/合格候选数
4,457,058/4,457,027（31个按既定原图审计排除的query加权条目），Formula均2,909,859。
完整分母保留，原始候选预测覆盖率另报，不将图排除写成成功预测。

[完整分组表](/data1/zyl/SpecEmbedding/evaluations/grouped_a33_20261023/run_01/report/report.md)、
[机器指标](/data1/zyl/SpecEmbedding/evaluations/grouped_a33_20261023/run_01/report/metrics.json)、
[配对变化](/data1/zyl/SpecEmbedding/evaluations/grouped_a33_20261023/run_01/paired_vs_A12/paired_changes.json)
包含全部simulation、原始CE×adduct与仪器视图，Recall@1/5/10/20、MRR、覆盖及失败原因。
逐query文件见工件表；不与不同执行/评价协议的GLACIER数值直接排序。

## 假设、依据与反证

唯一主要假设：用带度数、最短路径和路径键偏置的原子对全局注意力替代4层局部GINE，
在原自然候选监督下改善未见结构区分。这是整个分子塔替换，不能单独归因于attention、
路径偏置或参数增加。本地[D26](analysis/massspecgym_optimization.md#d26完整训练目标图的局部传播覆盖)与
[A12诊断](analysis/validation_locality_a12_20260912.md)支持检查四跳覆盖瓶颈；
[A14](attempt_14.md)只广播相同全局均值，没有原子对/路径选择，低覆盖组线索与深层
退步并存。这些关联没有证明全局交互有效；GINE读出本已汇聚全图，候选难度/结构混杂
和训练验证差距也反对盲目扩容。

[Graphormer v5](https://arxiv.org/html/2106.05234v5) §3.1–3.2定义机制，§4.3/Table5
分离空间、度数及边编码消融；[官方代码](https://github.com/microsoft/Graphormer)归档于
`/data1/zyl/repos/Graphormer/`，commit `a04573c40705fb174db261bb746a8258d00992f5`。
[GLACIER v1 §3.1](https://arxiv.org/html/2606.29161v1#S3.SS1)提供分子编码相关性，
其碎片监督、谱预测、测量条件和训练规模不同，整模型收益不能归因于Graphormer。
本项不用其权重、外部数据、3D构象或生成模型，不照搬其5层256维。
原文/替代方案集中于[研究记录](analysis/cross_domain_research_20260916.md#graphormer分子塔与相关机制)。

## Parent、初始化与关键设置

固定已审计并晋升的[A12 epoch22](attempt_12.md)，checkpoint SHA-256为
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
两塔随机初始化，A12仅作fresh验证对照，不继承中途/失败权重或外部预训练。
先复现A12初始化顺序，再以隔离CPU seed33042构造新分子塔，保留谱图塔、投影、温度
初始张量及外部RNG；线性`N(0,0.02/sqrt(4))`、embedding `N(0,0.02)`、padding行置零。
SpecEmbedding谱图预训练结构未修改，本项未使用谱图预训练权重。

| 项目 | 固定配置 |
| --- | --- |
| 分子塔 | 4层128维、8头、FFN512、pre-LN/GELU、dropout0.2；graph token及原图大小分支，投影到512维 |
| 关系/路径 | 原子/键类别、入出度、最短路径、多跳键最多10跳；精确0–128/overflow129，不可达距离130、距离padding131、degree padding130；增强保留原图稳定ID，有向BFS按ID选等长路径，不保证不同SMILES路径相同 |
| 谱图塔 | A12原4层512维Transformer、16头、FFN512/SELU、原m/z/强度与masked mean pooling |
| 监督 | 双向多正例in-batch + 2×自然候选CE；均匀无放回采样16个不同二维负身份，无forcing |
| 训练 | seed42、batch128、质量block32、AdamW lr/weight decay均1e-4、clip1、tau0.07及原学习scale |
| 调度/选择 | max100、cosine T_max100、patience5；完整验证Top-1优先/MRR破同分、原Pareto保留规则 |
| 数据 | 全train194,119；原val19,429固定排除[7686,7687,7688,8464,8465,8466]后19,423；test17,556；官方划分不变 |
| 执行 | worker0、CPU线程1、无预取；greedy每块最多128图且`图数×(最大节点数+1)²≤1,048,576`；activation checkpoint关闭，原RNG契约保留 |

逻辑batch/负例/完整损失和一次优化更新不变。分块会改变相对旧整批的dropout轨迹，
不宣称逐位相同；同分块ON/OFF已核验梯度、优化器、RNG及严格重载。
GINE/Graphormer分子塔参数304,584/864,344，完整双塔9,046,985/9,606,745，不是参数匹配消融。

## 预登记机制预测与结果

预测为相对本轮fresh A12，低四跳覆盖组Top-1/MRR改善，且增益高于高覆盖组。
固定A14方法：覆盖率切点0.5、质量100 Da分箱、峰数1–10/11–30/31–60/61–99、
adduct/instrument分层；query权重为完整验证二维身份频率倒数，两侧各至少5个身份，
层权重取两侧权重和之较小值。来源SHA、query/目标身份/元数据及选中分数均核验，
不复用旧A12排名，不重新选切点或epoch。
20个有效层覆盖8,911条query、2,130个身份，权重总和319.237817。
低覆盖组Top-1/MRR变化−7.3092 pp/−0.108245，高覆盖组−7.0726 pp/−0.100871；
低减高变化差−0.2366 pp/−0.007374。两侧均退步，**预登记预测未获支持**，削弱本配置
缓解局部传播限制的解释；不证明所有全局注意力无效，不改变冻结决定。

## 缓存、资源预算与实测

保留原删点/有向删边`independent_rows`增强及随机消耗，不补反向边。关系LRU按原图
来源、实际拓扑/属性和构造指纹命中，训练/验证runtime各64 MiB、Numba后端；基础/
负例原图LRU各10,000项，负例miss读取已审计只读原图库。只缓存离散关系或固定原图，
不存跨更新学习embedding；构造改变停用不兼容缓存，不删除活跃引用/原始工件。

原两倍成本线未通过，用户随后接受本项成本，验收后仅恢复单卡。原RAM事故、参数
候选、分阶段预算和修复详见[硬件恢复报告](analysis/a33_oom_hardware_recovery_20261019.md)。
不把缓存短窗/单步加速写成整轮或检索收益。正式r3启动预算RAM8–16 GiB（准备、训练、
完整验证、保存重载）、显存11–18 GiB；每轮1.1–1.5小时，最大100轮110–150小时，
排队/冷启动/最终审计另计，早停不作保证。完成叶/公开审计各RAM8–16 GiB、10–180分钟。
机制/CPU尾图预算RAM2–8 GiB、5–30/1–15分钟；尾图CUDA/完整预测各RAM8–16 GiB、
显存8–16 GiB，尾图每类5–45分钟，完整预测每类20–90分钟；CPU重放/分组/配对各5–45分钟。

派发前复查主机/共享cgroup余量。CPU AS32 GiB、CUDA AS64 TiB、DATA16 GiB；AS是
虚拟地址兼容，不是RAM额度。树RSS停止24 GiB、主机余量321 GiB、最多4个helper各
DATA8 GiB；绑定前按各继承16 GiB计瞬态名义80 GiB，另留系统128 GiB/其他CPU32 GiB。
worker0与helper预算分开；rlimit/看门狗不是整组RAM原子硬限，瞬时、共享映射/文件缓存
及驱动覆盖缺口保留，身份/限额/失联/清理均有回执。物理GPU0按UUID显露为`cuda:0`，
空闲20,000 MiB、利用率仅记录、30秒/连续120秒及派发前复查，逐阶段继承共享claim；
未并行新增本项目训练，不终止他人任务，失败保留工件排查而非自动重试。

| 阶段 | 实测墙钟/峰值（GiB） |
| --- | --- |
| r3训练，含每轮验证/保存 | guard40.53小时；34轮70.38–75.44分钟/轮、中位71.19；任务采样RSS/PSS11.40/11.37，主进程HWM11.42；CUDA allocated/reserved13.70/15.24 |
| 完成叶/公开验证审计 | 13.77/15.14分钟；完整采样回放与选优，峰值/限额见各guard及最终回执 |
| 机制诊断 | 10.94秒，任务采样RSS约0.82 |
| Mass完整预测 | guard11.37分钟，编码/评分8.77分钟；任务采样RSS4.29，CUDA allocated/reserved0.51/1.55 |
| Formula完整预测 | guard8.47分钟，编码/评分5.90分钟；任务采样RSS3.48，CUDA allocated/reserved0.41/0.78 |
| 两类CPU重放、分组及配对 | 合计约1.20分钟；各阶段任务采样RSS不超过1.34 |

guard墙钟含准入、导入和校验；训练内验证时间不重复相加。allocator数不是设备总占用/
部署latency，采样不是瞬时峰值保证。此前中断训练另花28.26小时，不混入r3结果。
补测全序扫描782,687/549,672个test图，最大285/102节点，资源各维度全局最大代表按固定
次级元组打破平局，保留末批/全集计划hash。6/4关键批用真实选中checkpoint做eval/
inference forward；不穷举所有内存组合、不保证无OOM。旧inputs_r3构造指纹不符即拒绝，
复用既有指纹匹配的A34完整输入/缓存后，正式loader重验index、原始源及全部图tensor SHA，
没有重写旧receipt或跳过校验。

## 工件与实现入口

运行根 **R**：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a33_20261022_r3_topk256/`。
审计根 **A**：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/`。
测试根 **E**：`/data1/zyl/SpecEmbedding/evaluations/grouped_a33_20261023/run_01/`。

| 内容 | 位置 |
| --- | --- |
| 选优、完整轨迹/权重 | R下`alignment42_topk256/alignment_selection.json`、`best_model_stage2.pth`及原Pareto权重 |
| fresh parent | R下`baseline_validation/metrics.json`、`baseline_epoch000.pt`；A下`root_pretrain_verification_01.json` |
| 日志/资源/采样证据 | R下`alignment42_topk256/align_train.log`、`resources/`、`validation_retrieval/`、`candidate_training/` |
| 输入/配置/命令/缓存后验 | R下`inputs_and_commands.json`、`runtime_params.yaml`、`candidate_training_input.json`、`alignment42_topk256/candidate_negative_graph_cache_receipt.json` |
| 完成审计/决定 | A下`completion_audit_01/completion_audit_receipt.json`、`public_audit_02.json`、`validation_decision_01.json`、`test_selection_freeze_01.json` |
| 机制/成本 | A下`mechanism_02/receipt.json`、`root_mechanism_verification_01.json`、`training_cost_summary_01.json`及各`*_guard_*/` |
| test表/逐query/原始分数 | E下`report/`中的`report.md`、`metrics.json`、`mass_queries.jsonl`、`formula_queries.jsonl`；`predictions/{mass,formula}/`保存scores、mask、失败原因，`audits/{mass,formula}/`保存CPU重放 |
| 公平比较 | E下`paired_vs_A12/paired_changes.json`；A12报告`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/summaries/A12/` |
| test固定输入/图缓存 | `/data1/zyl/SpecEmbedding/evaluations/grouped_a34_20261014/{inputs,graph_cache}/{mass,formula}/`；A下`test_input_reuse_verification_01.json`、`root_tail_scan_verification_02.json`、`root_tail_cuda_verification_01.json` |
| 最终逐项复核 | [final_completion_audit_01.json](/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/final_completion_audit_01.json) |
| 一次性编排/核验脚本 | A下`orchestration_20261023/manifest.json`及逐脚本原字节/SHA归档；各派发回执保留实际argv |

训练/正式test源码：`/data1/zyl/repos/SpecEmbedding-a33-formal-20261022-r3/`，commit
`7412b7def52e9f7887a2eba380b342e5f6ca81bd`；CPU完成审计源码
`/data1/zyl/repos/SpecEmbedding-a33-completion-audit-20261022-r3/`，commit `e5b6740`。
机制入口`diagnose_a33_mechanism.py`固定于`/data1/zyl/repos/SpecEmbedding-a33-posttrain-20261023-r2/`
（`30f6ad9`）；尾图入口`analysis/a33_grouped_test_tail_preflight.py`固定于
`/data1/zyl/repos/SpecEmbedding-a33-posttrain-20261023-r3/`（`5ca8000`）。
复用正式入口`grouped_retrieval_evaluation.py`的predict/audit/summarize/compare。
诊断24项、尾图23项受限CPU测试及Ruff/语法检查通过；实际收益以审计为准。

基础设施仅保留证据入口：旧两次正式运行与锁/日志/权重全保留，stat/pidfd竞态不是已
证实的新OOM。生产保护修复/科学源码等价见A下`source_equivalence_01.json`与
`guard_fix_source_verification_01.json`；status漏记候选输入SHA见
`candidate_input_status_reconciliation_01.json`。历史决定schema、helper预算、尾图平局、
旧构造拒绝的失败回执保留，未放宽选优或数据规则。不事后改写审计绑定的status/冻结决定；
最终状态以最终复核为准。完整修复过程引用硬件恢复报告与原工件，不追加操作/epoch流水账。
