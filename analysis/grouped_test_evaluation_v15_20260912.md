# MassSpecGym v1.5：测量条件分组测试口径与结果

状态：**原冻结21模型、A23/A24及A26的完整Mass/Formula测试、分组审计和已登记配对均已完成；A26仍按验证集决定不晋升**。
用户已授权对保留了来源可核验模型的前序尝试补测，并为后续实验保留权重和同步分组报告。
本文件集中维护口径、模型清单、实现/审计和最终表格；不改变划分、训练配置或验证选优。

## 模型冻结与测试隔离

前序模型只使用各自原已审计选优规则选中的checkpoint，不因测试成绩改选epoch。
逐项清点权重、构造配置、选优及来源指纹；缺失或不完整者列明无法补测，不补造结果。
基线与改进模型共用同一test清单、Mass/Formula候选、二维身份、去重/并列规则和evaluator。
主要比较保留各实验原parent；共同A12比较另标背景，不能把不同parent混为同一对照。

当前受控批次A14/A22已仅凭训练/验证证据完成模型、超参数、CE处理与checkpoint的最终
决定，两项均未晋升；批次决定提交为`ee343b9`。测试选择清单在该决定后冻结，才启动
补测。不按epoch运行测试或用测试组成绩晋升，也不据测试分组得分选择后续设置。
未晋升但有合格权重的前序尝试也纳入清单，不只保留表现好的模型。单seed结果不证明
显著性或SOTA，反复验证集选模的边界保持。

## 固定清单与核心分组

读取本项目绑定的原始MassSpecGym v1.5记录，保持全部官方test 17,556条及原顺序，
不应用训练阶段冻结的六条val排除。以官方query ID一一匹配处理后谱图和预测，不依靠位置猜测。
原始CE是否缺失以官方原字段为准；实际输入或填补不改变原始分组。

- 完整官方test。
- `simulation_challenge=True`与`False`：分别报告，互斥且完备。
- 原始CE已知/缺失 × `[M+H]+`/`[M+Na]+`：四个互斥组，计数之和必须为17,556。
- 仪器缺失单独标注；同时保留原始仪器类型。Orbitrap/QTOF组若各自至少30条就报告
  独立指标，门槛在查看成绩前固定；小组仍列人数，缺失组不隐藏，避免仅展示优势子集。
- 若出现预期词表外的加合物、不可解析标记或未知fold，预检明确失败并记录，不能静默丢query。

用户提供的原始审计背景为：simulation 9,954条、原始CE缺失7,394条；simulation标记
与“原CE已知、仪器为Orbitrap/QTOF、加合物为[M+H]+”一致。实现须在本项目原始数据
重算并校验；该关系只作标记一致性审计，不替代官方字段，也不是模型效果结论。

## 排名、覆盖与失败分母

Mass称为质量候选检索，Formula明确称formula-conditioned retrieval。保留各自官方
自然候选的完整成员与源顺序，不forcing、不人为截断、不按成绩去重或改变候选。
按本项目固定二维InChIKey正例身份和已审计图策略处理所有模型，记录原候选及图排除后的
候选数与目标覆盖；编码去重只减少重复计算，源列表内别名/重复项仍恢复到原位置。
主排名沿用既定torchmetrics 1.8.2 CPU降序argsort并列语义，所有对照用同一实现。

每组、每模型、每候选类型至少报告：query数、Recall@1/5/20、目标候选覆盖率、
有预测/完整预测的query数量、候选预测条目覆盖、无法评价/执行失败人数及原因分布。
为衔接当前实验，同时保留Recall@10和MRR。完整分母包括全部query，无法形成有效结果
的query记未命中且MRR为0；自然目标缺失单独计候选覆盖缺失，不能当模型执行错误隐藏。
预测不完整及图排除须明确披露；可评价query上的指标仅为附加视图，不替换完整分母。
原始CE缺失不让不使用CE的模型自动失败，本轮不继承GLACIER填补策略。

## 逐query工件与复核

每个模型、候选类型保存记录：query ID、官方fold、simulation标记、原始加合物、
原始CE及缺失标记、模型实际CE与来源、原始/实际仪器条件及来源、候选类型、原始/有效/
已预测候选数、原始/有效池目标存在性、二维目标身份、排名、各hit标记、评价状态、失败原因。
模型不使用某项条件时明确记`unused_by_model`及空实际值，不把“未使用”写成“填补”。
另保存源顺序候选分数、有效/预测mask和来源指纹，支持独立CPU排名及分组重放。

审计至少核对：query ID唯一且与官方test集合/顺序一致；simulation二分及CE×adduct
四分计数完备无交；所有失败仍在分母；全组hits加和与完整指标一致；同一query的对照
候选成员、顺序、二维正例和评价规则一致。先核验已有逐query预测是否足以复用；仅在
缺少兼容预测时重新GPU推理，使用隔离源码、配置、输出与外部runtime，不覆盖原结果。

分组比较报告同query配对的指标变化、获得/丢失命中数，描述收益群体与退化群体。
暂不新增置信区间；若后续需要，预先固定按相同query配对的方案并说明重复结构相关性。
分组差异可能混杂分子组成、候选覆盖、仪器等，不能断言由CE或加合物因果造成。

## 参考与工件入口

已读取用户给定的[simulation审计](/data1/zyl/GLACIER/audit/simulation_subset_diagnostics_20260912.json)
及[复现报告](/data1/zyl/GLACIER/GLACIER_REPRODUCTION_REPORT_zh.md)。其中“作者填补CE”及
“CE仍不可用”是该次GLACIER执行条件；其entropy距离、输入规范化及并列视图也不同。
本项目使用双塔嵌入相似度，不能把补测分组表与其数字直接排列为同协议模型排名。

用户补充的本地参考仓库`/data1/zyl/repos/ms-pred`已只读查看，版本为
`c0cb5bc0c81ca13c8390754bf23ae8c205f6e584`，查看时工作树干净、无CodeGraph索引。
以下是实现参考，不是本项目新结果，也不运行该仓库的复现队列：

| 参考位置 | 可复用的做法 | 本项目保留的差异 |
|---|---|---|
| `scripts/glacier_prepare_msg.py:61` | 原始CE、实际CE及来源分开记录；只共享全部模型条件相同的输入 | 当前模型未使用CE/仪器时记为空及`unused_by_model`；不继承作者CE填补或仪器回退 |
| `scripts/glacier_evaluate.py:124` | 保留源候选位置、二维目标、预测可用mask及逐候选分数 | 图资格沿用本项目既有审计；无效原候选仍列出未知身份和排除情况 |
| `scripts/glacier_evaluate.py:137` | 区分空谱、目标缺失、目标预测缺失与部分候选预测 | 该脚本允许部分候选预测时继续排名；本项目已登记完整候选预测才形成主排名，失败仍计完整分母 |
| `scripts/glacier_evaluate.py:153` | 将并列与二维去重敏感性分开 | 其主hits用`torch.topk`，另有稳定/保守排名；本项目保留现有CPU降序`argsort`及原候选重数，不能将二者视为同一并列口径 |
| `scripts/glacier_evaluate.py:177` | 为未进入评价循环的官方query补失败记录，核对完整人数 | 本项目从固定官方清单逐条输出，失败记录也保留全部原始条件；simulation真/假及CE×adduct组均按完整组分母报告 |

该脚本的`simulation_evaluable`/`known_ce_evaluable`属于可评价样本附加视图，不能替代
本项目已固定的完整条件组；其独立二项抽样区间也不作为同query模型差异的配对区间。
详细实现以对应源文件为准，本项目继续复用自己的完整清单和统一evaluator。

本项目输出统一位于`/data1/zyl/SpecEmbedding/`下新版本评价目录。实际清单、脚本、
完整/分组指标表、逐query记录、独立审计及运行成本集中于本文末的独立补测入口。

## 已固定的元数据清单与CPU入口

本项目脚本已逐条读取官方原始TSV的231,104条记录，核验simulation条件规则无冲突。
`evaluations/grouped_v15_20260912/metadata/`（相对上述外部项目根）保存
`query_manifest.json`及`metadata_audit.json`，绑定原始TSV SHA、完整query顺序和组成员。
互斥CE×adduct组为9,957 / 205 / 4,109 / 3,285条，合计17,556；simulation为
9,954 / 7,602条，原始CE缺失7,394条。仪器缺失409条，Orbitrap 14,723条、QTOF 2,424条。
这只是元数据审计，不是模型测试成绩或执行成功率。

入口为[`grouped_retrieval_evaluation.py`](../grouped_retrieval_evaluation.py)：

```bash
python grouped_retrieval_evaluation.py prepare-manifest --source-tsv RAW_TSV --output NEW_METADATA_DIR
python grouped_retrieval_evaluation.py prepare-inputs --data-path V15_DATA --manifest QUERY_MANIFEST --candidate-type mass --config PINNED_PARAMS --workers 4 --output NEW_MASS_INPUT_DIR
python grouped_retrieval_evaluation.py prepare-inputs --data-path V15_DATA --manifest QUERY_MANIFEST --candidate-type formula --config PINNED_PARAMS --workers 4 --output NEW_FORMULA_INPUT_DIR
python grouped_retrieval_evaluation.py summarize --manifest QUERY_MANIFEST --mass-predictions MASS_JSONL --formula-predictions FORMULA_JSONL --output NEW_REPORT_DIR
python grouped_retrieval_evaluation.py compare --baseline BASELINE_REPORT_DIR --candidate CANDIDATE_REPORT_DIR --output NEW_COMPARISON_DIR
```

输出目录必须不存在。汇总同时要求Mass/Formula完整逐query记录；生成`report.md`、
`metrics.json`、两份`*_queries.jsonl`及SHA回执。配对比较重放双方逐query统计并检查
query、候选顺序指纹、二维positive mask、图排除范围与evaluator指纹一致，保存
`paired_changes.json`。不能直接把旧缓存局部排名或GLACIER记录冒充该格式的兼容预测。
实际CE/仪器值与来源必填；模型不使用时明确`unused_by_model`，原字段保持不变。

输入准备逐条绑定处理后谱图的官方ID、fold、simulation、加合物、原始CE和仪器；保留
完整test，不套用val排除。新索引保存源候选位置、二维正例及图排除后的覆盖，分别绑定
候选池和positive mask指纹。构造代码、依赖版本、tokenizer或源数据变化时拒绝复用缓存。
实际命令通过`run_with_storage.py`及独立外部runtime执行，路径均使用绝对路径。

71项合成及既有验证器检查通过，覆盖完整分母、缺失CE/填补区别、互斥分组、重复/遗漏、
源候选别名、多正例、图排除、无目标与执行失败的区别、公平配对及工件篡改拒绝。
回执位于外部项目根`audits/grouped_input_checks_20260912_r2/`的`junit.xml`、`pytest.log`
和`exit.json`。首个主机测试调用因相对路径不适应外部工作目录而未执行测试，原回执保留；
修正绝对路径后全部通过。完整输入预检发现pickle将409条缺失仪器保存为浮点NaN，
已补齐NaN与原始空值的等价处理；仍拒绝将已知值变为缺失，且不修改pickle或官方分组。
逐条诊断确认17,556条CE/仪器无其他差异，回执为`evaluations/grouped_v15_20260912/`
`input_preparation/metadata_representation_diagnostic.json`，修复后的完整测试回执为同目录
`nan_fix_junit.xml`。旧失败日志保留，后续输入准备使用新固定源码和独立运行回执。
测试候选中有8个源条目已被既有图审计排除；其中无法解析的二维身份明确记为未知，
保留源位置与原候选数，不要求为无效图补造身份，也不放回有效候选池。该边界修复的
51项分组专项检查回执为同目录`rejected_identity_junit.xml`，原失败日志为
`input_preparation_r2/mass.log`；新输入回执另列无法确定身份的候选条目计数。

## 完整测试输入与可补测模型

实际新输入位于外部项目根`evaluations/grouped_v15_20260912/inputs_r3/{mass,formula}/`，
各自`index.pt`和`receipt.json`绑定完整17,556条query；`input_preparation_r3/`保存固定
源码、命令、日志和退出回执。两阶段均成功，共408.63秒；这是CPU输入准备成本。

| 输入 | 查询数 | 唯一有效分子 | 原候选条目 | 图资格后条目 | 原始/有效目标覆盖 |
|---|---:|---:|---:|---:|---:|
| Mass | 17,556 | 782,687 | 4,457,058 | 4,457,027 | 17,556 / 17,556 |
| Formula | 17,556 | 549,672 | 2,909,859 | 2,909,859 | 17,556 / 17,556 |

Mass的8个无效源条目随重复测量形成31个query加权候选条目，原始列表和未知身份计数
均保留；不是31条测试query被删除。双方无forcing、limit=0、test排除列表为空。
完整图缓存及Morgan radius2/bits2048缓存均已构建，并完成全部782,687/549,672个
分子的逐图张量或逐位重算审计，累计767.10秒。`cache_preparation/prepare.py`保存
实际准备入口，`mass.json`、`formula.json`及`exit.json`绑定完整审计与成本。
缓存位于项目外部根`graph_cache/massspecgym_v15_grouped_test_20260912/`及
`fingerprint_cache/massspecgym_v15_grouped_test_20260912/`；它们只保存固定输入，不含
可跨checkpoint共享的学习嵌入。正式加载仍须核验index、分子顺序、构造及版本指纹。

`model_inventory/inventory.json`已重新计算并比对17个历史selected checkpoint、selection、
原完成审计和各自parent的指纹：A01–A10、A12、A13、A16–A19、A21。
这些尝试均纳入补测准备，不以是否晋升过滤。新增
`model_inventory_addendum_20260912/addendum.json`保留原库存并补入[A14](../attempt_14.md)
选中epoch25，绑定其完整审计与未晋升决定；再次核对原17项库存的权重、selection、完成
审计和run manifest。使用时合并原库存与此增补，并消除原A14待完成项；不是覆盖历史记录。
后续`model_inventory_addendum_a20_20260913/addendum.json`补入[A20](../attempt_20.md)选中
epoch16及其完成审计、最终不晋升决定；从相同固定评价源码完成CPU严格构造与加载。
该增补SHA-256为`3c1dd30d35af1c43a862d772a1a162929e6cc98716ea0731bfa1cba93469d767`，
原库存和A14增补均保留；使用时合并两份增补并解除A20待完成项。
`model_inventory_addendum_a22_20260913/addendum.json`进一步补入[A22](../attempt_22.md)选中
epoch28及其恢复审计、最终未晋升决定，SHA-256为
`74be3707fd6dc5d752c8c27368daca0e576ef5bfa2200e0038cc8471b6d71d17`。
该增补重新核验82项模型来源工件绑定，从相同预测源码完成A22严格CPU构造；未执行forward。
目前为20个已完成尝试及早期r4 parent，共21个模型；A11/A15延后，无可补测训练结果。
全部tokenizer均为max_len100；完整冻结清单与校验回执见下节，不覆盖上述历史库存。

`r4_alignment_scope_audit/receipt.json`核对了r4原固定源码、配置、数据指纹、20轮原始
train194,119/val19,423日志及选优文件，保留当时按验证contrastive loss选出的epoch15。
全轨迹日志仅保留四位小数，epoch15仍是分离的唯一最小值，与selection的完整精度值
一致到日志精度；不声称重放过训练或恢复了全精度轨迹。原status的alignment阶段完成，
后续rerank阶段中断；该审查仅支持将原选中权重纳入补测，不证明整条历史pipeline完成，
也不改用当前检索选优规则重新选它。其正式GPU预测和测试审计现已完成，见下述20模型续接结果。

两份新增回执及各自`read_only_review.txt`均位于外部评价根；库存增补SHA-256为
`2181929fab435900215ff03ce313ae862d1e4f06ce2e5076077d897affe0ab95`，绑定r4范围审查和
A14完成证据。主代理复核全部新增绑定；这不替代正式输入预检、GPU执行及独立测试审计。

在实验目录按test/prediction命名检索现存`.pt`、`.jsonl`和指标文件，仅发现r4的
Mass/Formula两个完整test rerank缓存。每个含17,556条query，原始候选文件SHA与本次
输入一致，全部有效候选的分数均保留、没有query被跳过；未据此计算或查看测试组成绩。
但实际`mol_embs`为float16，`spec_embs`为float32；原固定源码
`/data1/zyl/repos/SpecEmbedding-v15-fulltrain-20260908-r4`的
`prepare_rerank_cache.py`中`encode_molecules`先将归一化分子嵌入转为半精度存储，之后转回float32打分。
来源commit为`ad81b6159ad07e6bc08442ce54b2833ba017feca`，同run的
`rerank_topk256/inputs_and_commands.json`绑定`mol_embedding_dtype: float16`。
当前验证与新评价保留float32分子嵌入，旧缓存的精度损失不能通过恢复源顺序或重排消除。
因此它不能直接替代统一主评价；早期r4也按本次统一流程重新编码，原缓存仍保留为历史
工件。不将数值路径差异断言为模型准确率差异，也不以旧局部排名冒充二维身份新审计。

## 预测入口实现与模型构造核验

实现提交`a6ada3d`增加`preflight`、`predict`和`audit`：按各checkpoint自身完整配置严格
构造双塔，绑定参数文件、选优文件、输入、缓存、模型来源和evaluator；保存源候选位置、
float32分数、预测mask、二维正例mask和逐query失败原因，CPU审计重新计算排名与分组。
实际CE/仪器及加合物条件根据模型配置和固定清单独立复核。中途失败保留已产生的分数与
全部query，返回非零；来源变化的工件隔离，CPU能复算不代表具备正式结果资格。
没有CPU回退、缩小batch自动重试或既有输出覆盖。
正式预测的独立源码已准备在`/data1/zyl/repos/SpecEmbedding-grouped-predict-20260912/`，
detached HEAD为`a6ada3dffb815feedc393fc90d5f74bdbef64511`，准备后工作树干净。
该固定源码由下述独立批次入口调用；保持源码与配置不变。

七个相关测试模块共123项通过，覆盖并列与完整分母、第二个谱图batch失败后保留此前
结果、条件重放、来源隔离及CUDA计时API；Ruff、compileall与`git diff --check`通过。
另对库存中的17个尝试及r4 parent逐一执行CPU严格构造与权重加载，18个均通过；未进行
模型forward，该次构造检查未生成测试freeze或读取测试成绩。回执集中于外部评价根的
`model_construction_audit/{summary.json,protocol.json,models/}`；主代理复核了51个绑定
文件的实际SHA。该检查不替代正式GPU执行前的完整输入预检和运行后审计。

本批train/val决定已完成，不可变的`selection-freeze`已通过21个模型的逐项校验：使用
`model_choices_frozen_before_test`状态、`test_used_for_selection: false`，列出允许的
checkpoint SHA及每个对应的selection路径/SHA，并绑定独立最终决定文件的路径/SHA。
仅从`--params`读取`retrieval_validation`设置；不使用命令行覆盖batch或workers。
对每个模型和候选类型使用全新输出目录，GINE提供图缓存，指纹模型提供自身构造参数
匹配的指纹缓存，融合模型同时提供二者。例如固定源码中的入口支持：

```bash
python grouped_retrieval_evaluation.py preflight --checkpoint SELECTED_CHECKPOINT --input FIXED_INPUT_DIR --manifest QUERY_MANIFEST --selection-freeze FROZEN_CHOICES --params PINNED_PARAMS --graph-cache FIXED_GRAPH_CACHE --output NEW_PREFLIGHT_DIR
SPECEMBEDDING_REQUIRE_CUDA=1 python grouped_retrieval_evaluation.py predict --checkpoint SELECTED_CHECKPOINT --input FIXED_INPUT_DIR --manifest QUERY_MANIFEST --selection-freeze FROZEN_CHOICES --params PINNED_PARAMS --graph-cache FIXED_GRAPH_CACHE --device cuda:0 --output NEW_PREDICTION_DIR
python grouped_retrieval_evaluation.py audit --prediction NEW_PREDICTION_DIR --input FIXED_INPUT_DIR --manifest QUERY_MANIFEST --output NEW_AUDIT_DIR
```

以上展示参数接口；正式运行仍由既有GPU准入与每卡任务限制安排，包在外部独立runtime
的`run_with_storage.py`中，从固定源码运行。完成两类候选的逐query审计后，再使用
上文`summarize`和`compare`生成完整报告，不把命令就绪或CPU构造通过写成补测完成。
原21模型批次的预测、独立测试审计与配对分析已完成；完整续接结果见上文，A12独立补测结果见本文末。测试组成绩仅用于已冻结模型
的完整描述与公平比较；不改变本批最终决定或指导下一批模型选择。

## 已冻结批次与运行入口

`metadata/selection_freeze.json`绑定21个唯一checkpoint与各自selection，状态为
`model_choices_frozen_before_test`，`test_used_for_selection: false`；决定文件为
`/data1/zyl/SpecEmbedding/audits/optimization_batch_decision_20260913/decision.json`。
`metadata/frozen_model_inventory.json`保存合并库存及原parent映射；
`metadata/selection_freeze_verification.json`记录实际预测入口逐模型校验通过。
冻结清单SHA-256为`b2ea75e8af4d105243071a170751082de909d4d445bda3baff033ba64eedaeae`。

[`run_grouped_retrieval_batch.py`](../run_grouped_retrieval_batch.py)及公共实现
[`grouped_retrieval_batch.py`](../SpecEmbedding/utils/grouped_retrieval_batch.py)提交为`238ccaa`，
运行副本`/data1/zyl/repos/SpecEmbedding-grouped-batch-20260913/`固定在该提交。
批次按不可变`metadata/batch_plan_20260913.json`执行21模型×Mass/Formula，共42次预测，
逐项先CPU预检，再GPU推理、独立CPU审计；每模型两类完成后汇总，最后完成20项原parent
配对比较。A06提供指纹缓存，A09提供图及指纹缓存，其余GINE模型只提供图缓存。
主预测统一使用固定参数中的分子batch512、谱图batch128、workers4，不通过CLI覆盖。

新批次入口的41项相关回归检查、Ruff、compile及diff检查通过，回执集中于
`/data1/zyl/SpecEmbedding/audits/grouped_batch_acceptance_20260913/`。
`metadata/batch_plan_verification_20260913.json`再次核对全部来源绑定、输出隔离及固定
源码，状态为`complete_batch_plan_validation_no_dispatch`；这些均不代表测试成绩。
计划SHA-256为`718d33a2f8b462b6b2da6e58dfb26addcefba454f35aaab2ed670b2952749d2b`。

正式控制器由`run_with_storage.py`在独立tmux server中后台运行；每次GPU阶段重新等待
物理GPU0/1中任一卡空闲显存至少10,000 MiB，利用率仅记录，30秒轮询、连续120秒并在
派发前复查，按UUID映射到显式`cuda:0`。各阶段串行，本批同时至多占用一张GPU；
既有项目GPU任务冲突在启动前核查，其他用户任务保持不动。该规则不保证算力独占。
首次r4/Mass预检已通过全部17,556条query核验，随后通过GPU准入进入预测，但多进程
Tensor传输因`OSError: AF_UNIX path too long`反复失败，没有生成预测完成回执。
确认故障后仅停止原预测子进程，原batch正常记录阶段失败并退出；controller、runner、
predictor及五个worker/资源跟踪进程均已核验退出，未停止外部GPU任务。
不复用已有输出、不自动重试；失败保留日志、状态和锁，先诊断再决定恢复方式。

故障证据、停止回执与独立处置复核集中于
`/data1/zyl/SpecEmbedding/audits/grouped_ipc_failure_20260913/`；`review.json` SHA为
`4adb68e3489d94236317358d992bfb8661b4c5947c2e88dab6e5d57ca87b3a29`。
原始stage临时路径过长，触发Python multiprocessing Unix socket长度限制。
修复`0504e72`将子阶段IPC目录映射到`/data1/zyl/SpecEmbedding/.ipc/<stage-hash>`，
Python 3.12完整socket路径72字节，低于含NUL字段对应的107字节可用上限；启动子进程
前按实际字节数检查，逻辑runtime/cache路径和模型/evaluator保持不变。
50项独立CPU回归通过，包含真实spawn Tensor传输、107/108字节边界及非ASCII路径；
Ruff、compileall、diff检查通过，回执集中于
`/data1/zyl/SpecEmbedding/audits/grouped_ipc_acceptance_20260913/`。
新恢复源码`/data1/zyl/repos/SpecEmbedding-grouped-batch-recovery-20260913/`固定于
`0504e7271bc88ac5a01d38c888ec4b7e2e9f77be`，原失败源码保持不变；恢复仍须使用新输出。
21模型清单、候选、参数与evaluator继续冻结，原失败目录不覆盖。
已先完成[H2模型诊断](research_gradient_alignment_20260912.md)，再单次启动恢复补测。
恢复计划`metadata/batch_recovery_plan_20260913.json`的SHA为
`fd46da523813de93ac410855fa2cd60bd927631bc12c822731263dee31c42868`；相对原计划仅
迁移输出和runtime，21模型、42次预测、20项比较及全部输入绑定不变。首项完整17,556条
CPU预检和GPU准入通过，但预测器读取清单中不存在的`smiles`字段，触发`KeyError`并
返回2；controller/runner最终返回1。主机只读复查确认原controller、runner及predictor
均已退出。接口修复`3e4e515`已提交推送：目标SMILES取自已审计index，按query ID
和原顺序校验后再forward；inputs构造模块保持原SHA，旧receipt未修改。合成完整
预测/分组输出及错误绑定拒绝已覆盖，主代理另运行19项目标回归、Ruff及diff检查通过。
新固定源码和r2恢复准备已保留，按用户要求先完成A24，暂不派发原42项队列。
本次失败目录、锁和退出回执不变，不重发原命令。
该原批次尚无成功预测或新测试成绩；任何新GPU派发前仍需重新核验本项目各阶段的资源占用。

集中运行与结果入口（下列相对路径均位于外部评价根`evaluations/grouped_v15_20260912/`）：

- `batch_recovery_launch_20260913/{launch.py,launch.json,dispatch_request.json,dispatch_receipt.json,host_preflight.json,child_launch.json,runner.log,exit.json}`：固定源码、实际命令、资源、进程身份及失败退出回执。
- `batch_recovery_20260913/status.json`及`logs/`：阶段状态和完整原始日志；等待不等于预测已启动。
- `batch_recovery_20260913/models/<model>/{mass,formula}/{preflight,prediction,audit}/`：逐模型逐候选的预检、分数/逐query证据及独立重放审计。
- `batch_recovery_20260913/models/<model>/summary/`：完成后生成`report.md`、`metrics.json`、`mass_queries.jsonl`、`formula_queries.jsonl`及回执。
- `batch_recovery_20260913/comparisons/<model>__vs__<parent>/paired_changes.json`：完成后生成同query收益/退步配对结果。
- 控制器runtime为`/data1/zyl/SpecEmbedding/runtime/grouped_recovery_controller_20260913/`，各子阶段runtime为独立的`grouped_recovery_20260913/`；只读输入缓存共享，学习嵌入与输出按模型隔离。
- 原`batch_launch_20260913/`和`batch_20260913/`保留失败回执、日志及锁，不用于恢复结果。

该原批次尚无完整或分组测试指标表，不以缺少结果挑选性排除模型或查询；A12独立结果见下节。

r2恢复准备位于同一外部评价根：`metadata/batch_recovery_plan_20260913_r2.json`及
`batch_recovery_launch_20260913_r2/`。predictor固定为
`/data1/zyl/repos/SpecEmbedding-grouped-predict-20260913/`的`3e4e515`，runner仍为
`0504e727`；新计划仅允许物理GPU1，原21模型/42预测/20比较清单不变。两类真实输入
各17,556条query绑定检查与r4/Mass完整CPU formal preflight已通过；不等于推理完成。
该r2 controller和batch未启动，保留其准备工件；后续使用下述新请求，不重发r2。

### 20模型独立续接与最终结果

v10修复通过主机38项CPU回归与外部固定副本的计划、来源校验后单次派发，现已完成
全部40次预测、40次独立CPU排名重放、20份汇总及20项原parent比较；控制器返回0，
原控制器与adapter均已在主机核验退出。所有GPU阶段均保留实际准入记录。
修复仅在桥接审计边界接受fixed runner原有的严格十进制字符串starttime，
保留原始回执表示；真实CPU子进程契约及隔离tmux成功、失败退出均已测试。
此前v9在首项完整CPU预检后、任何预测前停止，原控制器及adapter已核验退出，
预测阶段数为0；`v9/stop_waiting_receipt.json`及旧锁、日志、工件保留并绑定到新请求。
不把基础设施停止记作模型退步，也不把CPU检查当作模型预测完成。
固定预测源码沿用A12/A24已成功使用的`3cdb692`，原21模型冻结清单、候选输入和评价器不变；
复用已完成的A12 Mass/Formula报告，只对其余20模型执行40次预测。
每项仍先运行完整17,556条query的formal preflight，再经GPU准入推理和独立CPU重放。
13项parent比较在新批次内部完成，另7项CPU比较复用外部A12，合计仍为20项原parent比较。
不改变已冻结的模型选择，也不依据补测分组成绩安排后续模型。

本续接仅使用物理GPU1，按UUID显露该卡并使用逻辑`cuda:0`，与物理GPU0的模型训练隔离。
仍为10,000MiB、利用率仅记录、30秒轮询、连续120秒及派发前复查；另检查同卡本项目进程。
外层和各CPU阶段隐藏CUDA，使用固定存储入口；控制器原子单次锁、request SHA及失败退出回执
独立保存，失败不自动重试、不覆盖旧目录。模型源码、配置、可写缓存和日志与其他训练隔离。

集中入口（相对外部项目根`/data1/zyl/SpecEmbedding/`）：

- `audits/grouped_continuation_20260914/v10/`：实际固定桥接脚本、`plan.json`、`request.json`、
  `preflight.json`、`root_acceptance.json`及主机`root_review_v10_junit.xml`；
  `host_dispatch_request.json`、`host_tmux_receipt.json`、`initial_identity.json`记录派发与原进程身份；v8/v9归档保留。
- `evaluations/grouped_v15_20260912/batch_continuation_20260914_r1/`：新批次的`status.json`、
  `logs/`与`models/<ID>/{mass,formula}/{preflight,prediction,audit}/`保存实际完整工件，
  `models/<ID>/summary/`保存完整分组报告、指标、两份逐query记录及SHA回执。
- 同一新batch的`comparisons/`、`external_comparisons/`：已完成13项内部和7项外部配对工件。
- `rt/gc14rc/`、`rt/gc14r/`、`rt/gc14re0`–`rt/gc14re6/`：独立控制器、子阶段及外部CPU比较runtime；
  控制器保存`dispatch_status.json`、`dispatch_receipt.json`和stdout/stderr。各阶段短IPC路径单独绑定。
- 专用tmux socket为`rt/gc14rc.sock`，session为`gc14-r1-20260914`；所有tmux操作须显式指定该socket。

独立完成验收集中于`audits/grouped_batch_completion_20260914/receipt.json`，绑定控制器终态、
原冻结模型、40份完整预测与排名审计、20项原parent比较及两份全分组导出。
结构复核逐条检查702,240份query记录的完整性、候选绑定和失败语义；主代理补核实际
checkpoint、输入索引、分数/mask等载荷与报告文件SHA，并独立核对全部导出数字。
自然候选少于256合法，不能当缺失预测；审核脚本原不准确的计数字段已修正并保留r0。
旧`batch_continuation_20260914/`与`rt/gc14c/`保留停止现场，不能复用已消费的v9目录或锁。

以下是本续接20模型的**完整test**摘要，均为seed42各自原选中checkpoint，N均为17,556；
R@1/5/10/20以百分数显示，MRR为0–1值。按实验编号列出，不按测试成绩重新排序或晋升。
A12已完成结果在下一节单列；其同一报告用于7项外部parent比较，未重复推理。

| 模型 | Mass R@1 / 5 / 10 / 20（%） | Mass MRR | Formula R@1 / 5 / 10 / 20（%） | Formula MRR |
| --- | --- | ---: | --- | ---: |
| r4 parent | 5.6562 / 19.0021 / 28.7936 / 43.3755 | 0.136390 | 5.4796 / 16.0743 / 25.4899 / 36.9275 | 0.120856 |
| A01 | 5.1663 / 19.2014 / 28.7537 / 43.3812 | 0.132373 | 5.0923 / 16.1882 / 25.0114 / 37.3206 | 0.117359 |
| A02 | 8.2080 / 27.5974 / 39.3484 / 53.6455 | 0.183354 | 8.5897 / 20.9273 / 30.9581 / 43.0451 | 0.157526 |
| A03 | 8.9200 / 28.1898 / 40.9148 / 54.6252 | 0.192407 | 8.6808 / 21.9754 / 32.6954 / 46.4172 | 0.164536 |
| A04 | 14.9294 / 38.4541 / 51.5379 / 65.0433 | 0.267229 | 12.2067 / 29.2379 / 40.7382 / 53.8619 | 0.213001 |
| A05 | 14.6503 / 37.3661 / 50.4557 / 64.0920 | 0.261638 | 12.1269 / 29.2948 / 40.8237 / 53.7366 | 0.211317 |
| A06 | 10.8567 / 26.5152 / 36.2725 / 49.1228 | 0.194880 | 12.3775 / 24.3905 / 33.4416 / 46.2178 | 0.195631 |
| A07 | 14.0864 / 37.1668 / 50.1595 / 64.5819 | 0.258013 | 12.6965 / 28.6626 / 40.0262 / 54.4144 | 0.214886 |
| A08 | 15.4477 / 38.7275 / 50.1766 / 63.2832 | 0.271376 | 13.5395 / 29.3290 / 40.9547 / 54.5113 | 0.221826 |
| A09 | 11.6940 / 24.5215 / 32.9232 / 45.5514 | 0.192021 | 11.7908 / 24.8120 / 33.8631 / 45.1868 | 0.193010 |
| A10 | 16.4502 / 39.7756 / 52.4778 / 65.2711 | 0.282188 | 13.2661 / 31.0036 / 43.2217 / 57.8663 | 0.228026 |
| A13 | 13.7959 / 37.1098 / 49.6639 / 63.4541 | 0.256098 | 11.1415 / 27.1987 / 39.8382 / 53.7765 | 0.201681 |
| A14 | 16.7236 / 39.8553 / 52.1588 / 64.5306 | 0.283483 | 13.1237 / 29.8929 / 42.3103 / 57.5871 | 0.224649 |
| A16 | 15.3452 / 37.1212 / 49.9544 / 63.6705 | 0.264487 | 12.6396 / 27.9335 / 40.3566 / 54.0442 | 0.213057 |
| A17 | 14.3085 / 36.6826 / 49.1684 / 63.2149 | 0.259043 | 12.1896 / 29.1467 / 40.6812 / 54.9841 | 0.212463 |
| A18 | 17.0996 / 39.3996 / 52.0278 / 65.0376 | 0.282762 | 12.3548 / 30.7986 / 42.8173 / 57.2568 | 0.220306 |
| A19 | 16.1369 / 39.5933 / 52.0563 / 65.2313 | 0.279693 | 13.4655 / 30.2062 / 42.4185 / 57.6156 | 0.226181 |
| A20 | 13.8927 / 36.6484 / 49.5899 / 63.0725 | 0.253847 | 12.0529 / 29.1296 / 40.6129 / 54.4999 | 0.211730 |
| A21 | 15.1059 / 35.5662 / 48.0861 / 62.6794 | 0.258185 | 12.1041 / 28.1499 / 40.2313 / 52.8082 | 0.208407 |
| A22 | 16.5641 / 39.3882 / 51.1449 / 63.8585 | 0.279411 | 12.6737 / 30.3600 / 43.0508 / 56.4024 | 0.221553 |

[全部模型与固定分组指标CSV](/data1/zyl/SpecEmbedding/audits/grouped_batch_completion_20260914/all_model_group_metrics.csv)
和[全部原parent分组配对CSV](/data1/zyl/SpecEmbedding/audits/grouped_batch_completion_20260914/all_parent_group_changes.csv)
各保留440行，包括simulation真/假、全部CE×加合物组、仪器缺失及其他仪器空组；
CSV中的Recall和delta为0–1值，乘100才是百分数/百分点。CSV每行带原始报告及审计路径，
不只导出表现好的子集。所有非空组的目标覆盖与有效候选预测覆盖均为100%，无法评价/
执行失败均为0，失败原因分布为空；Mass原始候选覆盖为4,457,027/4,457,058，
Formula为2,909,859/2,909,859。
原CE缺失7,394条保留；原始/实际CE与仪器来源见各模型完整逐query记录。

描述性配对显示，群体改善与退化可以同时存在。例如A22相对A12，Mass完整Top-1
净增182次命中，其中simulation净增1次、补集净增181次；simulation的MRR下降0.010228，
Top-20下降3.4961个百分点。Formula的simulation Top-1净少53次、补集净增33次，
完整Top-1仍下降。A10相对A04的完整Mass/Formula五项指标均提高，但Mass simulation
Top-10/20分别下降1.1352/1.1855个百分点；补集改善没有消除该群体的取舍。
这些测试观察不更改A10/A22原验证不晋升决定，不据此恢复失败方向或选下一模型；
其他模型与每个条件组的收益、退化和获得/丢失命中数均保留在完整配对表。

本续接batch从启动到内部汇总结束共46,268.57秒（12.85小时），其中GPU准入累计
37,006.04秒；40次预测的报告forward区间合计4,630.10秒（77.17分钟），最大CUDA
reserved为1.0234GiB。上述为多模型累计补测成本，排除更早失败批次与预先缓存构建，
不是单模型训练时间或端到端部署latency；7项外部比较的独立回执另保留于控制器runtime。

## A12/A24独立补测

用户优先执行的[A24](../attempt_24.md)已完成验证审计，按同query fresh A12比较未晋升。
测试前决定与独立复核集中于外部项目根
`audits/optimization_a24_simulation_decision_20260914/{decision.json,independent_review.json}`；
不使用后续测试结果修改该决定、训练范围、条件处理或初始化方案。

新评价根为`evaluations/grouped_a12_a24_20260914_topk256/`；其中
`metadata/a12_selection_freeze.json`绑定A12 epoch22，
`metadata/a24_selection_freeze_schema2.json`绑定A24 epoch35及独立simulation profile。
固定预测源码为`/data1/zyl/repos/SpecEmbedding-a24-simulation-20260913/`的`3cdb692`。
该实现保持旧fulltrain分支严格，单独绑定A24的99,341/9,728训练验证范围与完整
17,556条test入口。新旧profile分别冻结，双方使用同一evaluator、候选输入和图缓存。

本项复用上述已审计`inputs_r3`、query manifest与Mass/Formula图缓存，保存独立学习表示
和输出。A12/A24均已完成Mass/Formula预测、独立CPU重放和分组汇总；配对比较完成。
A24续接阶段使用
GPU0/1候选池逐阶段准入，每卡最多一个本项目GPU阶段；其Mass/Formula顺序执行，
独立固定配置和短外部runtime，保持10,000MiB门槛、120秒连续满足及最终复查。
两模型均报告完整test及全部预定条件组，simulation9,954条为A24预登记主子集，
CE缺失不自动计失败。原21模型freeze和r2恢复计划不混入A24、也不重复派发。
原控制器在A12完成、A24尚未开始任何预测时停止，原退出和无模型子进程核验见
`launch/stop_waiting_a24.json`。新控制器只续接A24及配对比较，复用A12已完成报告，
新输出为`a24_r2/`，不覆盖原目录或删除锁；实际命令与关键输入仍绑定原不可变请求。

集中入口（相对新评价根）：

- `launch/{controller.py,build_request.py,request.json,review.json,check_only.json}`：外部固定编排脚本、完整命令及审核回执；实际模型/evaluator仍来自上述固定源码。
- `launch/{dispatch_request.json,dispatch_receipt.json,identity.json,wrapper.log,exit.json}`：独立tmux派发、身份及最终退出；tmux返回成功不等于预测成功。
- `run/status.json`、`run/logs/`、`run/exits/`：原控制器阶段快照和退出回执；终态结合停止回执，不改写旧快照。
- `launch_r2/{controller.py,dispatch_request.json,dispatch_receipt.json,status.json,runner.log,exit.json}`及`logs/`、`exits/`：已完成A24续接的命令、状态和回执；单次锁保留。
- `{a12,a24_r2}/{mass,formula}/{preflight,prediction,audit}/`：完整预检、逐query分数/记录与独立CPU重放；原`a24/mass/preflight/`保留。
- `a12/report/`、`a24_r2/report/`、`a12_vs_a24_compare_r2/`：已完成的两模型报告及同query配对变化。
- 原控制器runtime为外部项目根`rt/g24c/`，原阶段为`rt/g240/`至`rt/g2414/`；新A24八阶段为`rt/g24r0/`至`rt/g24r7/`，可写缓存和日志均不复用。

### A12已完成的完整测试与固定分组

A12为seed42、原完整验证选中的epoch22。以下均为**测试集**结果，R为Recall；
Formula是formula-conditioned retrieval。所有非空组的目标覆盖率和有效候选预测覆盖率
均为100%，执行失败和无法评价query均为0；Mass原无效图造成31个候选条目排除，
保留原始分母及源候选覆盖统计，不能把报告四舍五入的100.00%视为所有源条目都可预测。
原始CE缺失7,394条均保留；本模型未使用CE/仪器输入，实际值来源记为`unused_by_model`。

| 分组 | N | Mass R@1 / R@5 / R@20（%） | Mass MRR | Formula R@1 / R@5 / R@20（%） | Formula MRR |
| --- | ---: | --- | ---: | --- | ---: |
| 完整test | 17,556 | 15.53 / 37.76 / 65.14 | 0.271398 | 12.79 / 29.78 / 55.63 | 0.220396 |
| simulation=True | 9,954 | 12.91 / 34.60 / 61.54 | 0.243031 | 8.36 / 26.86 / 53.44 | 0.181990 |
| simulation=False | 7,602 | 18.96 / 41.91 / 69.85 | 0.308541 | 18.59 / 33.60 / 58.51 | 0.270684 |
| 原CE已知 × [M+H]+ | 9,957 | 12.91 / 34.59 / 61.53 | 0.242967 | 8.36 / 26.86 / 53.42 | 0.181940 |
| 原CE已知 × [M+Na]+ | 205 | 6.34 / 32.68 / 74.15 | 0.198777 | 6.83 / 21.95 / 52.20 | 0.165176 |
| 原CE缺失 × [M+H]+ | 4,109 | 21.10 / 45.92 / 69.14 | 0.332889 | 20.69 / 36.16 / 61.55 | 0.293251 |
| 原CE缺失 × [M+Na]+ | 3,285 | 17.08 / 37.50 / 70.50 | 0.285191 | 16.71 / 31.14 / 55.16 | 0.249276 |
| 仪器缺失 | 409 | 19.07 / 46.70 / 77.51 | 0.323936 | 16.14 / 32.27 / 59.90 | 0.254049 |
| Orbitrap | 14,723 | 16.00 / 38.13 / 64.84 | 0.275232 | 13.71 / 30.60 / 56.02 | 0.228968 |
| QTOF | 2,424 | 12.09 / 34.03 / 64.89 | 0.239248 | 6.60 / 24.38 / 52.56 | 0.162652 |

simulation二分和CE×加合物四分分别互斥且各自合计17,556，无重复或遗漏；仪器视图
另外列出，不与这些行求总和。其他仪器组为0条，原报告保留该空组。
主代理已重新校验报告文件SHA，并从逐query排名独立复算全部非空组的Top-1/5/10/20和MRR。
完整精度、Top-10、覆盖计数和失败原因见
[完整报告](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a12/report/report.md)、
[机器可读指标](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a12/report/metrics.json)；
同目录`mass_queries.jsonl`、`formula_queries.jsonl`、`query_manifest.json`和`receipt.json`
保存逐query交付及来源。Mass/Formula实际forward分别128.76/112.47秒，峰值CUDA reserved
约1.01/0.80GiB；这是预测阶段测量，不含排队、预检、CPU审计或训练成本。

A12在simulation群体的描述性指标低于其补集，但群体组成、候选难度等同时不同，
不能归因为CE或加合物。A24的同清单配对结果如下；不根据这些test
分组修改A24已冻结决定，也不据此选择A23/A25的设置。

### A24完整测试与A12配对结果

A24为seed42、simulation有效验证集选中的epoch35，A12为原完整验证集选中的epoch22；
双方从同一固定evaluator重新编码完整test，训练范围与选优分母差异保留。
[A24完整分组指标表](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a24_r2/report/report.md)
报告每组N、Recall@1/5/10/20、MRR、原始/有效目标及候选预测覆盖和失败情况；
[逐查询与机器指标目录](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a24_r2/report/)
保存`mass_queries.jsonl`、`formula_queries.jsonl`、`metrics.json`、`query_manifest.json`与SHA回执。
以下列出相同query上的A24−A12变化，Top-k为百分点，MRR为绝对差；所有非空预登记组均保留。

| 分组 | N | Mass ΔR@1 / ΔR@5 / ΔR@20 | Mass ΔMRR | Formula ΔR@1 / ΔR@5 / ΔR@20 | Formula ΔMRR |
| --- | ---: | --- | ---: | --- | ---: |
| 完整test | 17,556 | −5.4056 / −10.2073 / −12.7933 | −0.076223 | −3.6910 / −4.9157 / −5.8669 | −0.041459 |
| simulation=True | 9,954 | −0.0502 / −1.4165 / −2.4915 | −0.009679 | −0.3818 / −1.6476 / −1.7983 | −0.008178 |
| simulation=False | 7,602 | −12.4178 / −21.7180 / −26.2826 | −0.163355 | −8.0242 / −9.1949 / −11.1944 | −0.085037 |
| 原CE已知 × [M+H]+ | 9,957 | −0.0502 / −1.4161 / −2.5008 | −0.009675 | −0.3816 / −1.6471 / −1.7977 | −0.008175 |
| 原CE已知 × [M+Na]+ | 205 | +3.4146 / −6.8293 / −20.4878 | −0.013683 | +1.4634 / −0.4878 / −7.3171 | −0.004419 |
| 原CE缺失 × [M+H]+ | 4,109 | −12.4605 / −21.4164 / −21.1244 | −0.158581 | −8.9560 / −9.0046 / −9.8564 | −0.089103 |
| 原CE缺失 × [M+Na]+ | 3,285 | −13.3638 / −23.0441 / −33.0898 | −0.178818 | −7.4581 / −9.9848 / −13.1202 | −0.085062 |
| 仪器缺失 | 409 | −5.3790 / −12.7139 / −10.5134 | −0.071247 | −4.6455 / −5.8680 / −5.6235 | −0.052936 |
| Orbitrap | 14,723 | −5.9770 / −11.0372 / −13.0612 | −0.083107 | −4.0209 / −4.9922 / −5.8820 | −0.043820 |
| QTOF | 2,424 | −1.9389 / −4.7442 / −11.5512 | −0.035252 | −1.5264 / −4.2904 / −5.8168 | −0.025180 |

完整test上，A24的Mass R@1/5/10/20为10.1219/27.5575/38.0269/52.3468%，MRR为0.195175；
Formula-conditioned对应为9.0966/24.8633/35.7200/49.7665%，MRR为0.178937。
两种候选均完成17,556条，所有非空组的目标覆盖率及有效候选预测覆盖率均为100%，
无法评价/执行失败为0、失败原因空；原CE缺失7,394条全保留。原始Mass候选预测覆盖率
为4,457,027/4,457,058，Formula为2,909,859/2,909,859；query和候选没有因模型不同被删减。

完整Mass Top-1新增949次命中、丢失1,898次，净少949次；其中simulation组新增735、
丢失740，补集新增214、丢失1,158。因此本轮完整Top-1退步主要来自补集，simulation
组也没有获得预期改善，且R@5/20和MRR下降。Formula完整新增686、丢失1,334；
simulation组净少38次，补集净少610次。CE已知的`[M+Na]+`小组（205条）是Top-1
局部例外，Mass/Formula分别净增7/3次，但深层排名与MRR仍下降，不能据此称整体改善。
其余条件组均退步；这些是描述性关联，不能把退步唯一归因于CE、加合物或训练量。

[完整配对工件](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a12_vs_a24_compare_r2/paired_changes.json)
保留所有组的Top-1/5/10/20和MRR变化以及获得/丢失命中数，未新增置信区间或test选择。
A24两类实际forward为117.66/106.51秒，峰值CUDA reserved约1.01/0.80GiB；续接全部阶段
含排队共2,388.00秒，原控制器等待与A12评价不在此范围。八阶段均返回0，续接控制器
`complete/code0`且原PID已核验退出。模型最终决定仍为测试前冻结的“不晋升，保留A12”。
主代理核对关键回执及表中全部配对数字，另由独立CPU复核逐query元数据/候选绑定、
两套分组指标、配对命中变化及全部预测工件SHA。
[最终完成回执](/data1/zyl/SpecEmbedding/audits/optimization_a24_completion_20260914/receipt.json)
与同目录`independent_test_review.json`集中绑定原验证决定、两模型完整测试及配对报告。

## A23同一冻结checkpoint的分组补测

[A23](../attempt_23.md)已完成训练、独立验证审计、预登记末段诊断和最终验证决定，
Top-1/5与MRR改善但Top-10/20退步超容差，未晋升，保留A12。验证决定及所选epoch27
在读取test结果前冻结；不以分组得分另挑epoch、改变窗口或重新决定晋升。

复用上述A12已完成报告、同一query manifest、Mass/Formula输入和图缓存，以及固定
`3cdb692`评价器。两类均保留官方完整17,556条query和全部预登记条件组，缺CE不自动计失败。
A23两类预测、各自完整CPU审计、分组汇总及同query A12配对均已完成；未重复推理A12。
原控制器在成功汇总后误要求回执中不存在的顶层`queries`字段，故返回失败；七个
实际子阶段均为0退出。核验原进程已退出、完整结果与来源绑定后，仅在新目录恢复
尚未执行的CPU配对，未重启GPU预测或修改原锁。恢复专项检查、实际退出及独立
逐query复核均保留，原编排失败不冒充预测失败或模型退步。

完整test的A23结果为：Mass R@1/5/10/20为17.0369/40.5502/53.6113/67.0939%，
MRR 0.287184；Formula-conditioned为13.6535/30.1208/42.2761/56.8808%，MRR 0.227879。
[全部分组指标与覆盖表](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/a23/report/report.md)
保留全部预登记组；以下为A23−A12的配对变化，Top-k为百分点，MRR为绝对差。

| 分组 | query数 | Mass ΔR@1/5/10/20 | ΔMRR | Formula ΔR@1/5/10/20 | ΔMRR |
| --- | ---: | --- | ---: | --- | ---: |
| 完整test | 17,556 | +1.5095/+2.7854/+1.9310/+1.9537 | +0.015786 | +0.8658/+0.3418/+0.9740/+1.2474 | +0.007483 |
| simulation=True | 9,954 | +0.9243/+0.4420/+0.9845/+2.5116 | +0.006648 | +1.0448/−0.0703/+0.1306/+0.3315 | +0.007775 |
| simulation=False | 7,602 | +2.2757/+5.8537/+3.1702/+1.2234 | +0.027751 | +0.6314/+0.8813/+2.0784/+2.4467 | +0.007101 |
| 原CE已知、[M+H]+ | 9,957 | +0.9240/+0.4419/+0.9842/+2.5108 | +0.006652 | +1.0445/−0.0703/+0.1306/+0.3314 | +0.007774 |
| 原CE已知、[M+Na]+ | 205 | +9.2683/+5.8537/+3.9024/+0.4878 | +0.074460 | +9.7561/+8.2927/+2.4390/+1.4634 | +0.080645 |
| 原CE缺失、[M+H]+ | 4,109 | +2.6527/+3.5288/+2.6284/+2.0443 | +0.025820 | +0.0973/+1.2412/+1.9226/+1.3872 | +0.003464 |
| 原CE缺失、[M+Na]+ | 3,285 | +1.3699/+8.7671/+3.8052/+0.2435 | +0.027259 | +0.7306/−0.0304/+2.2527/+3.8356 | +0.007064 |
| 仪器缺失 | 409 | +3.6675/+4.1565/+7.3350/+3.4230 | +0.045123 | +0.2445/−0.7335/+3.6675/+1.4670 | +0.001708 |
| Orbitrap | 14,723 | +1.7184/+3.2738/+2.2278/+2.1599 | +0.018069 | +0.8966/+0.6452/+1.0188/+1.7456 | +0.008333 |
| QTOF | 2,424 | −0.1238/−0.4125/−0.7838/+0.4538 | −0.003030 | +0.7838/−1.3201/+0.2475/−1.8152 | +0.003298 |

其他仪器组为0条，只保留人数。所有非空组两模型均无无法评价或执行失败query，
原始/有效目标覆盖率100%，全部有效候选有预测。Mass原候选4,457,058条中沿用
图资格排除31个query加权条目，有效预测4,457,027条；Formula原始及有效2,909,859条
均有预测。两种互斥条件分组各自无重复、无遗漏地覆盖17,556条。

Mass的simulation补集增益较大，完整集Top-1获得1,201条、丢失936条；Formula获得807条、
丢失655条。收益并不均匀：QTOF的Mass Top-1/5/10与MRR退步，Formula Top-5/20也退步；
simulation组Formula Top-5略降。原CE已知Na仅205条，局部较大增幅不能外推或证明条件因果。
这些测试观察不改变原验证不晋升决定，也不用于选择A26或后续超参数。

Mass/Formula实际forward分别110.05/98.74秒；原控制器含等待及各阶段约2,300.34秒，
新CPU恢复15.98秒，独立排名分组复核8.28秒。它们是本次运行成本，不是部署延迟。

集中运行根沿用`/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a24_20260914_topk256/`：

- `metadata/a23_selection_freeze.json`：绑定唯一选中checkpoint及外部项目根
  `audits/optimization_a23_decision_20260914/decision.json`；冻结SHA为
  `5b962a7e9c193d0a5ca00282ddc692bcdd00626abc2f214543a7a70c60589de2`。
- `a23_launch/`：固定controller、原始测试、检查、`dispatch_request.json`、派发和实际身份回执，
  以及`status.json`、`runner.log`、`logs/`、`exits/`和终态`exit.json`；请求SHA为
  `d54f9d8ed3d75f22c14e2e799fe0804d362deee950170f88b2354fb18ea0667d`。
- `a23/{mass,formula}/`：各自`preflight/`、`prediction/`和`audit/`；`a23/report/`为全部分组汇总。
- `a12_vs_a23_compare_r1/paired_changes.json`：已完成同query配对，SHA为
  `7f5265c4057f091a718eb78c0309c8969dddec561493354c368742b9605068ab`；原计划目录未创建。
- `a23_recovery_r1/`及外部项目根`audits/optimization_a23_grouped_recovery_20260914/`：
  CPU恢复的绑定、脚本、命令、日志及实际退出回执，独立runtime为`rt/a23gr1/`。
- 外部项目根`audits/optimization_a23_completion_20260914/receipt.json`及相邻
  `independent_grouped_review.json`、复算脚本和实际退出回执：绑定原验证决定、两类
  完整预测审计、分组报告及配对；主代理再次核对分组完备性并复算全部组hits/MRR。
- 外部项目根`rt/a23gc/`及`rt/a23g0/`至`rt/a23g7/`：独立控制器和八阶段runtime；
  专用socket为`rt/a23gc.sock`，每个GPU阶段重新执行原10,000MiB/120秒及UUID复查。

GPU1的原20模型续接也已完成并通过独立验收，见上文；原锁、日志和停止现场继续保留。

## A26联合条件模型的完整分组测试

A26和fresh A12在测试前分别绑定各自的selection freeze与checkpoint，使用同一固定
evaluator、query manifest、Mass/Formula输入、二维InChIKey身份、图资格排除、候选源顺序
和CPU降序argsort并列规则。A12与A26各自完成Mass/Formula共四份完整预测、四份独立CPU
排名重放审计、两份汇总和一份配对比较；所有逐query记录均为test的17,556条。测试结果
未用于改选checkpoint、CE处理或后续超参数，A26仍沿验证集决定不晋升。

完整test的五项指标如下，Recall以百分数显示，MRR为0–1值；四种结果的失败query均为0。

| 模型 | 候选 | R@1 (%) | R@5 (%) | R@10 (%) | R@20 (%) | MRR | N |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A12 | Mass | 15.527455 | 37.764867 | 51.674641 | 65.140123 | 0.271393204 | 17,556 |
| A26 | Mass | 16.700843 | 37.394623 | 51.395534 | 65.624288 | 0.277264139 | 17,556 |
| A12 | Formula-conditioned | 12.810435 | 29.784689 | 41.302119 | 55.633402 | 0.220594420 | 17,556 |
| A26 | Formula-conditioned | 12.952837 | 30.872636 | 42.207792 | 55.946685 | 0.223319628 | 17,556 |

下表为同一query上的A26−A12配对变化；Recall变化单位为百分点，MRR为绝对差。它保留
全部10个非空固定组；`gained/lost`的逐项计数及每组精确coverage在机器可读审核中保存。

| 分组 | N | Mass ΔR@1 / ΔR@5 / ΔR@10 / ΔR@20 | Mass ΔMRR | Formula ΔR@1 / ΔR@5 / ΔR@10 / ΔR@20 | Formula ΔMRR |
| --- | ---: | --- | ---: | --- | ---: |
| 完整test | 17,556 | +1.173388 / −0.370244 / −0.279107 / +0.484165 | +0.005870935 | +0.142401 / +1.087947 / +0.905673 / +0.313283 | +0.002725208 |
| simulation=True | 9,954 | +0.954390 / −0.934298 / −0.140647 / +0.381756 | +0.002290544 | +0.462126 / +0.733374 / +0.773558 / +0.351617 | +0.006125243 |
| simulation=False | 7,602 | +1.460142 / +0.368324 / −0.460405 / +0.618258 | +0.010559070 | −0.276243 / +1.552223 / +1.078664 / +0.263089 | −0.001726771 |
| 原CE已知 × [M+H]+ | 9,957 | +0.954103 / −0.934016 / −0.140605 / +0.381641 | +0.002291554 | +0.461987 / +0.733153 / +0.773325 / +0.351511 | +0.006124549 |
| 原CE已知 × [M+Na]+ | 205 | +6.829268 / +15.121951 / +14.146341 / −1.463415 | +0.086739811 | −3.414634 / +3.414634 / −0.975610 / +0.487805 | −0.019622231 |
| 原CE缺失 × [M+H]+ | 4,109 | +2.214651 / −2.165977 / −1.508883 / +1.362862 | +0.009168113 | −0.705768 / +1.825262 / +0.924799 / −1.119494 | −0.002799789 |
| 原CE缺失 × [M+Na]+ | 3,285 | +0.182648 / +2.617960 / −0.060883 / −0.182648 | +0.007549372 | +0.456621 / +1.095890 / +1.400304 / +1.978691 | +0.000727097 |
| 仪器缺失 | 409 | −1.466993 / +3.667482 / +6.601467 / +3.178484 | +0.009805172 | −2.933985 / −0.977995 / +1.466993 / +0.733496 | −0.028803983 |
| Orbitrap | 14,723 | +1.317666 / −0.611288 / −0.441486 / +0.509407 | +0.005820552 | +0.264892 / +1.086735 / +0.563744 / +0.251307 | +0.002911080 |
| QTOF | 2,424 | +0.742574 / +0.412541 / −0.453795 / −0.123762 | +0.005513131 | −0.082508 / +1.443894 / +2.887789 / +0.618812 | +0.006916153 |

Mass的Top-1收益同时出现在simulation子集与补集，但Top-5/10存在取舍，不能称作
所有排名均改善。Formula完整结果小幅改善，simulation补集的Top-1和MRR却下降；
仪器缺失组的Top-1也在两类候选中退步。CE已知Na组仅205条，不能把局部差异解释为
CE或加合物的因果作用；这些测试描述不用于恢复晋升或选择下一轮条件处理。

simulation二分和CE×adduct四分均为完整互斥分区，分别为9,954/7,602和
9,957/205/4,109/3,285，均合计17,556且无重复遗漏。仪器视图为附加分组；仪器缺失409、
Orbitrap 14,723、QTOF 2,424，词表外仪器组为0。所有非空组的目标source/eligible
coverage和eligible candidate prediction coverage均为100%，failed/unevaluable均为0。
Mass原始候选条目为4,457,058，其中4,457,027条通过图资格并被预测，31条为图资格排除；
Formula为2,909,859/2,909,859。这里不把Mass source coverage四舍五入写成100%。

CE分组来自官方原始TSV的`collision_energy_raw`及原文文本，7,394条缺失CE保留在分母。
A12逐query记录把CE、adduct和instrument的实际模型输入写为`null`并标记
`unused_by_model`；A26对已知CE记录`raw_reported`及float32等价值，对缺失CE记录
`missing_unknown`，adduct记录为观测manifest值，instrument仍标记未使用。A26没有填补
缺失CE，也没有把仪器作为模型输入。审核明确记录`raw_test_spectra_loaded=false`、
`test_prediction_records_loaded=true`、`score_tensors_opened=false`和
`test_used_for_selection=false`：本次读了test prediction records用于复算，没有读取原始
test谱图、模型checkpoint或scores tensor。

队列从controller开始到完成的墙钟时间为1,691秒（约28.18分钟）；四次GPU forward
合计442.659秒，最高CUDA reserved为1,537,212,416 bytes。该成本包含等待、四次预检、
预测、CPU audit、汇总及compare时段的队列墙钟时间，不是训练时间或部署延迟。15个stage
的记录均为`returncode=0`且完成文件SHA匹配；controller status为`complete`，但没有
`controller/exit.json`，因此不把整个controller写成有独立总体退出码。

原始逐query报告、完整机器指标和配对文件位于
[`grouped_a12_a26_20260915`](/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a26_20260915/)：
`a12/report/metrics.json`、`a26/report/metrics.json`、各自`report.md`和
`a12_vs_a26_compare/paired_changes.json`。独立CPU复算脚本、review、退出回执和SHA归档位于
[`independent_review`](/data1/zyl/SpecEmbedding/audits/grouped_a12_a26_20260915/independent_review/)。
修正后的r1审核结果为`review_r1.json`，状态`independent_read_only_review_complete`、
issues为0；r1还保存`review_grouped_queue_r1.py`、`exit_r1.json`、`stdout_r1.json`和
`archive_receipt_r1.json`。初始r0文件保留以便追溯，没有覆盖任何审核工件。

## A30成对边遮盖模型的完整分组测试

A30已在测试前固定验证选中的epoch20和未晋升决定，现已完成两类候选预测、独立排名
审计、分组汇总及A12配对。两类均保留全部17,556条官方test，原query、候选、二维身份、
去重和并列规则不变；同一固定S29 evaluator下只读复用A12结果。

| 模型/候选 | R@1 (%) | R@5 (%) | R@10 (%) | R@20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| A12 Mass | 15.5275 | 37.7649 | 51.6746 | 65.1401 | 0.271393 |
| A30 Mass | 15.1686 | 38.1978 | 51.7430 | 65.3851 | 0.268674 |
| A12 Formula-conditioned | 12.8104 | 29.7847 | 41.3021 | 55.6334 | 0.220594 |
| A30 Formula-conditioned | 12.1725 | 29.4942 | 41.1085 | 55.2689 | 0.215040 |

以下不挑选有利组；完整精度、R@10/MRR、逐组覆盖与配对变化见
[A30完整报告](/data1/zyl/SpecEmbedding/evaluations/grouped_a30_20260915/report/report.md)
及同目录`metrics.json`。所有组的目标来源/有效候选覆盖均100%，query执行失败均0。
Mass预测覆盖有效候选100%，来源候选99.999304%（4,457,058个来源中31个按既定图策略
不可编码）；Formula来源/有效候选2,909,859个全部预测。完整指标未删去任何query。

| 固定分组 | N | Mass R@1/5/20 (%) | Formula R@1/5/20 (%) |
| --- | ---: | --- | --- |
| 完整test | 17,556 | 15.1686 / 38.1978 / 65.3851 | 12.1725 / 29.4942 / 55.2689 |
| simulation=True | 9,954 | 12.4975 / 32.8009 / 61.4125 | 8.2580 / 25.1055 / 52.4412 |
| simulation=False | 7,602 | 18.6661 / 45.2644 / 70.5867 | 17.2981 / 35.2407 / 58.9713 |
| 原CE已知、[M+H]+ | 9,957 | 12.4937 / 32.7910 / 61.4141 | 8.2555 / 25.0979 / 52.4254 |
| 原CE已知、[M+Na]+ | 205 | 10.7317 / 41.4634 / 73.6585 | 15.6098 / 26.3415 / 54.1463 |
| 原CE缺失、[M+H]+ | 4,109 | 21.6841 / 46.3616 / 69.2626 | 19.1531 / 37.0650 / 60.3797 |
| 原CE缺失、[M+Na]+ | 3,285 | 15.4033 / 44.1705 / 72.0548 | 15.0989 / 33.5464 / 57.5647 |
| 仪器缺失 | 409 | 17.1149 / 49.1443 / 79.7066 | 14.6699 / 29.3399 / 57.2127 |
| Orbitrap | 14,723 | 15.9071 / 38.6198 / 65.0139 | 13.0476 / 30.9584 / 56.1095 |
| QTOF | 2,424 | 10.3548 / 33.7871 / 65.2228 | 6.4356 / 20.6271 / 49.8350 |
| 其它仪器 | 0 | 不报告空组指标 | 不报告空组指标 |

simulation和CE×adduct两种互斥划分分别加总17,556且无重漏；原CE缺失共7,394。
仪器是另一观察视图，不能与CE组再相加。A30不使用CE/仪器，不填补后重标原始条件，
实际模型输入条件保持`unused_by_model`，也不让缺失CE自动计失败。

同query配对：Mass完整Top-1获得1,045、丢失1,108次，净少63次；Formula获得631、
丢失743次，净少112次。Mass simulation的五项均下降；补集Top-5/10/20与MRR改善，
Top-1仍降。Mass原CE缺失H组五项均改善，缺失Na组Top-1下降而其它项提高；Formula
simulation五项下降，补集Top-1/MRR下降而较深排名提高。已知CE的Na组仅205条，
有局部前列改善但不能解释为CE或adduct的因果收益。两个仪器主组的Top-1均下降。
所有变化均为冻结模型的描述性结果，不改变验证未晋升决定，不用于下一轮参数选择。

预测来源仍为`bcb79280e9b0d1ae7348bf3f0e2be28184aeed2a`，evaluator SHA为
`b9f11b71320d9cca7a3d9109849fe0b3312ee9473063a0cac2dfbc7a6651d508`。
A30/A12分子batch512/1024、谱图batch均128；协议/排名一致，不宣称GPU数值位级相同。
两次预测forward墙钟分别131.08/116.82秒，峰值allocated约0.406GiB、reserved约
1.012GiB；不含准入、预检、模型加载和后续CPU审计，不是部署延迟。

原始结果根为`/data1/zyl/SpecEmbedding/evaluations/grouped_a30_20260915/`：
`{mass,formula}/predict/`保存预测与资源回执，`{mass,formula}/audit/`保存独立排名审计，
`report/`保存完整表、两个逐query JSONL与汇总回执，`a12_vs_a30_compare/paired_changes.json`
保存全部组五项差值及获得/丢失命中数。分组控制根为
`/data1/zyl/SpecEmbedding/audits/grouped_a30_20260915/`，`dispatch/exit_code.txt`为0，
`controller/controller_status.json`八阶段全部complete/0；原进程已在主机确认退出。

额外独立CPU脚本从四份JSONL重算70,224条记录、35,112个配对结果、覆盖与互斥分组，
对齐报告全部通过；`independent_review/review.json`的SHA为
`d7e072a7a180ec26f25940c6a0458e40491bff0d4b0a1cbccadc07ff025661a2`，
脚本、测试、真实退出0和8.72秒成本见同目录`execution.json`与`exit_code.txt`。
历史`dispatch/start.json`仍记录派发时未完成，终态依据上述退出与完成工件，不改写历史。

## A29成对sigmoid模型的完整分组测试

A29已按验证规则固定epoch13并作出未晋升决定后补测。Mass/Formula各17,556条完整test
的模型推理、独立CPU排名重放、分组汇总与同evaluator的A12配对比较均完成；八阶段
实际退出码和整个派发shell退出码均为0。测试仅用于预登记描述，不改变验证决定。

| 完整test对象 | R@1 (%) | R@5 (%) | R@10 (%) | R@20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| A12 Mass | 15.5275 | 37.7649 | 51.6746 | 65.1401 | 0.271393 |
| A29 Mass | 12.7022 | 34.7687 | 47.0722 | 60.5605 | 0.239764 |
| A12 Formula-conditioned | 12.8104 | 29.7847 | 41.3021 | 55.6334 | 0.220594 |
| A29 Formula-conditioned | 10.8510 | 27.0107 | 38.5111 | 52.8936 | 0.197312 |

完整分组绝对指标、所有分母与覆盖情况见
[A29分组表](/data1/zyl/SpecEmbedding/evaluations/grouped_a29_20260915_r1/report/report.md)；
精确机器值见同目录`metrics.json`。以下列出核心互斥组相对A12的变化，Recall单位为
百分点，MRR仍为0–1差值；这些行与完整test、仪器附加视图不能重复相加。

| 分组 | N | Mass ΔR@1 / ΔR@5 / ΔR@20 | Mass ΔMRR | Formula ΔR@1 / ΔR@5 / ΔR@20 | Formula ΔMRR |
| --- | ---: | --- | ---: | --- | ---: |
| simulation=True | 9,954 | −3.2449 / −6.4095 / −6.0378 | −0.046493 | −1.6275 / −4.1993 / −4.8925 | −0.025377 |
| simulation=False | 7,602 | −2.2757 / +1.4733 / −2.6703 | −0.012166 | −2.3941 / −0.9077 / +0.0789 | −0.020540 |
| 原始CE已知、[M+H]+ | 9,957 | −3.2439 / −6.4076 / −6.0360 | −0.046473 | −1.6270 / −4.1981 / −4.8910 | −0.025370 |
| 原始CE已知、[M+Na]+ | 205 | 0.0000 / −4.3902 / −11.2195 | −0.017296 | −1.4634 / +1.9512 / −4.3902 | −0.018136 |
| 原始CE缺失、[M+H]+ | 4,109 | −2.6771 / −1.4115 / −1.9713 | −0.021712 | −3.2125 / −2.2147 / −1.7279 | −0.030339 |
| 原始CE缺失、[M+Na]+ | 3,285 | −1.9178 / +5.4490 / −3.0137 | +0.000066 | −1.4307 / +0.5479 / +2.6180 | −0.008451 |

整体退步伴随局部取舍：Mass simulation=False的R@5提高，主要来自原始CE缺失的
[M+Na]+群体，但其Top-1及Top-20下降；Formula同一群体的较深排名改善，Top-1/MRR仍降。
仪器缺失组409条中，Mass R@10提高1.7115个百分点，其余四项下降；完整Orbitrap/QTOF
视图的五项均下降。不能把这些关联解释为CE、加合物或仪器的独立因果作用，也不据此
恢复sigmoid方向或调整已冻结的A30配方。

两模型各组目标候选覆盖率均100%，所有可构图候选均产生预测，执行失败query为0。
Mass原始候选4,457,058条，其中31条按既定图协议排除，可评价候选4,457,027条，
原始候选预测覆盖为99.999304%，不能因格式四舍五入为100%而省略排除项；Formula
2,909,859条均被预测。完整17,556条query始终保留，CE缺失没有自动计失败。
simulation互斥组与四个CE×加合物互斥组均覆盖完整清单；仪器附加视图与逐query原始/
实际条件来源保存在上述完整报告与记录中，不沿用GLACIER的填补CE分组或直接比较其数值。

评价根为`/data1/zyl/SpecEmbedding/evaluations/grouped_a29_20260915_r1/`，集中工件包括
`mass/prediction/`、`formula/prediction/`、各自`audit/audit.json`、`report/`及
`a12_vs_a29_compare/paired_changes.json`。逐query文件为`report/mass_queries.jsonl`与
`formula_queries.jsonl`，保留query ID、原始/实际测量条件、候选计数、身份覆盖、排名与失败原因。
A12报告只读复用于`/data1/zyl/SpecEmbedding/evaluations/grouped_a12_a26_20260915/a12/report/`；
查询清单、候选集合、二维身份、并列规则、评价源码及版本兼容性见[A29实验卡](../attempt_29.md)。

单次派发及源码绑定位于`/data1/zyl/SpecEmbedding/audits/grouped_a29_20260915_r1/`；
`controller/controller_status.json`记录8阶段，`dispatch/exit_code.txt`记录实际退出0。
该队列墙钟731秒，包含GPU等待、预检、两次推理及CPU审计；两次forward合计241.096秒，
不能称为训练时间或部署延迟。首次因冻结清单多余时间字段而在forward前失败的目录、
锁和修复回执均保留；未改checkpoint、候选协议或测试前决定。

另由独立CPU脚本逐条复算A12/A29两类候选的四份JSONL记录，指标、分组分母与配对变化
均与正式报告一致，原始及实际条件来源也一致；这次复算没有再次调用模型或项目汇总函数。
脚本、结果及root指纹核验回执集中于
[`independent_review/`](/data1/zyl/SpecEmbedding/audits/grouped_a29_20260915_r1/independent_review/)，
不改变测试前的未晋升决定。
