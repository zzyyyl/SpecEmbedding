# MassSpecGym v1.5：测量条件分组测试预登记

状态：**执行中；完整元数据与固定输入审计、历史模型构造检查、预测及CPU汇总入口实现已完成，正式补测待完成，尚无本项目新测试结果**。
用户已授权对保留了来源可核验模型的前序尝试补测，并为后续实验保留权重和同步分组报告。
本文件集中维护口径、模型清单、实现/审计和最终表格；不改变划分、训练配置或验证选优。

## 模型冻结与测试隔离

前序模型只使用各自原已审计选优规则选中的checkpoint，不因测试成绩改选epoch。
逐项清点权重、构造配置、选优及来源指纹；缺失或不完整者列明无法补测，不补造结果。
基线与改进模型共用同一test清单、Mass/Formula候选、二维身份、去重/并列规则和evaluator。
主要比较保留各实验原parent；共同A12比较另标背景，不能把不同parent混为同一对照。

当前受控批次继续仅凭训练/验证证据决定第二项、超参数、CE处理及checkpoint；本批
尝试决定和选优冻结后才生成并查看测试分组成绩。不按epoch运行测试或用测试组成绩晋升。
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
完整/分组指标表、逐query记录、独立审计及运行成本在生成后回填；目前不预填成绩。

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
目前为19个已完成尝试及另一个早期r4 parent；A11/A15延后，新登记A22准备中。
所有入库模型的tokenizer均为max_len100；没有执行forward或生成测试freeze。

`r4_alignment_scope_audit/receipt.json`核对了r4原固定源码、配置、数据指纹、20轮原始
train194,119/val19,423日志及选优文件，保留当时按验证contrastive loss选出的epoch15。
全轨迹日志仅保留四位小数，epoch15仍是分离的唯一最小值，与selection的完整精度值
一致到日志精度；不声称重放过训练或恢复了全精度轨迹。原status的alignment阶段完成，
后续rerank阶段中断；该审查仅支持将原选中权重纳入补测，不证明整条历史pipeline完成，
也不改用当前检索选优规则重新选它。其CPU严格构造再次通过，正式GPU预测和测试审计仍待。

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
这里只准备固定源码，尚未派发预测或创建新的GPU等待器。

七个相关测试模块共123项通过，覆盖并列与完整分母、第二个谱图batch失败后保留此前
结果、条件重放、来源隔离及CUDA计时API；Ruff、compileall与`git diff --check`通过。
另对库存中的17个尝试及r4 parent逐一执行CPU严格构造与权重加载，18个均通过；未进行
模型forward，也没有生成可执行测试freeze或读取测试成绩。回执集中于外部评价根的
`model_construction_audit/{summary.json,protocol.json,models/}`；主代理复核了51个绑定
文件的实际SHA。该检查不替代正式GPU执行前的完整输入预检和运行后审计。

先完成本批train/val决定，再准备不可变的`selection-freeze`：使用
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
预测生成、独立模型测试审计及最终收益/退化分析尚未完成。当前批次模型决定冻结之前
不生成或查看测试组成绩；下一步使用上述共享清单和缓存逐项补测已冻结的模型。
