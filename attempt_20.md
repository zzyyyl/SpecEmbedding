# A20：仅用合规训练谱进行同架构监督对比预训练

## 状态与决定

状态：**已完成训练、独立完成审计及最终决定，未晋升；保留A12**。
固定50轮谱图预训练后，下游完成21个完整epoch，按验证Top-1、MRR破同分选中epoch16。
下表全部来自同一选中checkpoint；MassSpecGym v1.5完整有效验证集19,423条、Mass自然
候选、二维InChIKey、seed42，与本恢复运行重新编码的A12比较；不是测试集结果。

| 指标 | 本轮fresh A12 | A20 epoch16 | 变化 |
| --- | ---: | ---: | ---: |
| Top-1 | 17.3351% | 14.2872% | −3.0479个百分点 |
| Top-5 | 40.7815% | 37.9550% | −2.8265个百分点 |
| Top-10 | 55.6814% | 51.0683% | −4.6131个百分点 |
| Top-20 | 67.6106% | 62.7658% | −4.8448个百分点 |
| MRR | 0.292743 | 0.258839 | −0.033904 |

五项指标均退步超容差，全部五个保留Pareto候选也未通过既定晋升规则。预登记的下游
检索改善没有出现，削弱本次“50轮训练谱监督对比初始化＋A12配方”的假设；停止继续
扫描这份配方，不推广为所有预训练无效。没有独立测量同结构嵌入一致性，不能将退步
归因为抹去测量信息。下一步优先检验有新增证据的模型分数自然负例，仍须完成成本核验
与受控预登记。单seed及反复使用验证集选优的限制保持，不作显著性、泛化或SOTA结论。

## Parent、唯一假设与优先级

Parent固定为已完成审计并晋升的[A12](attempt_12.md) epoch22。下游继承A12的模型、
候选监督及训练日程；唯一主要干预是谱图塔从“随机初始化”改为“先在MassSpecGym v1.5
全部训练谱上进行来源可审计的监督对比预训练”。分子塔与跨模态投影仍按seed42初始化。
不继承A17的候选数、A18的日程或A19的图增强改动；parent权重仅用于本轮重新编码比较。

假设是：先学习同一二维结构在不同测量下的谱图一致性，可能为后续谱图—分子对齐提供
更好的起点，改善Top-k/MRR。新增计算预算属于本轮干预，若提升不能单独归因为某种
对比目标，也不能声称与随机初始化方案训练成本匹配。

依据、反证与优先级：

- 本地[D23](analysis/massspecgym_optimization.md#d23现存预训练权重与gnps缓存的来源审查)
  已确认旧谱图权重缺少完整训练来源指纹，不能进入正式优化；这证明需要新来源链，
  不证明预训练必然有效。本轮只用当前MassSpecGym训练划分，不复用旧权重或GNPS缓存。
- [D29](analysis/massspecgym_optimization.md#d29全训练谱的预训练配对可行性)核验全部
  194,119条train：190,101条存在训练划分内另一条同二维身份的谱，4,018条为单例。
  因而大部分query具有明确正例来源，无需引入验证/测试谱或伪正例；这是输入可行性
  证据，不能替代训练收益证据。相同二维身份的测量条件可能不同，过强一致性可能
  抹去有用差异；单例自配对也不等同于新增独立测量。
- [SpecEmbedding原论文](https://pubs.acs.org/doi/10.1021/acs.analchem.5c02655)
  的出版社摘要直接说明使用重复谱作为正例进行监督对比学习；其结果属于GNPS等
  谱库检索，不是本轮MassSpecGym分子候选检索。当前核验到摘要与本地实际实现，
  未获得可核验的完整正文消融，不引用其超参数或成绩作为本轮预期增幅。
- [DreaMS原文依据](analysis/massspecgym_optimization.md#r05dreams原文与差值编码的实现区分)
  来自大规模无标注掩码预训练；数据规模、目标和模型不同，不能证明19万条训练谱的
  监督对比阶段具有相同收益。MVP/FLARE的输入条件与多视图证据限制见
  [R14](analysis/massspecgym_optimization.md#r14多视图与局部匹配的输入条件)，不引入
  真值分子式、共识验证谱或未经证实的多视图组合。

预登记时优先于继续接入A11/A14/A15，是因为本轮复用原谱图架构和已有增强/损失，正例覆盖可以
直接核验，无需扩大推理模型。额外训练成本明显，证据仍属待检验假设；不挤占正在运行
或等待资源的A18/A19。没有改善时不自动扩大预训练语料、扫描温度或增加训练预算。

## 预训练协议与固定参数

原`SpecEmbedding/models.py`中的`SiameseModel`保持不变：512维、16头、4层、FF512、
输出512维，使用原m/z编码、Transformer、池化、解码及dropout默认值。运行清单须展开
包括隐式默认值在内的完整构造配置，保存源码SHA；严格加载全部谱图模型权重，不仅加载
部分Transformer层。预训练不增加分子塔或推理辅助头。

仅train的194,119条谱参与loss，每轮每条原始query恰好作为anchor一次，随机打乱且
`drop_last=false`。以二维身份给batch内同结构样本多正例标签；概率0.5对同一anchor
作两次原谱图增强，否则与另一条同身份训练谱配对，单例与自己配对。保留单例并单独
统计，不据此缩减训练集。两视图算一次anchor访问；不是旧入口按分子key随机重采样的
原样复现。配对由seed/epoch/query决定；增强沿用worker的NumPy RNG，epoch切换时
重建非persistent workers，不能把配对可重复性写成所有增强张量与worker顺序无关。

| 项目 | 预登记设置 |
| --- | --- |
| 数据、tokenizer | v1.5完整train；母离子+最多99个自然峰，max_len100；无旧TokenSet复用 |
| seed、batch、views | 42、128 anchors、2；末批71条保留 |
| loss | 原`SupConLoss`，temperature/base_temperature均0.05，保留原相似度处理 |
| optimizer | AdamW，lr7.5e-5，weight_decay0.1，原梯度裁剪0.5 |
| 日程 | 固定50个完整epoch，10% step warmup后cosine；75,850次optimizer更新 |
| 预训练权重选择 | 固定最后第50轮；不以val/test loss或检索成绩选预训练轮次，不启用提前停止 |
| 数据进程 | num_workers4，persistent_workers=false，每轮显式set_epoch |

50轮、lr、weight decay与温度取当前`params.yaml`原预训练设置，batch从其512改为128
以控制两视图资源；这是一份新的全query训练方案，不声称重现原论文完整recipe。
正式设置由`clean_spectrum_pretraining`保存；只有显式提供完整CPU输入检查回执的
优化运行才启用，不使用旧脚本代跑。`train_spectrum_full.py`分别执行输入检查、训练与
独立审计；每轮保存原query/正例映射、实际学习率、完整计数及资源，固定第50轮保存权重。

## 下游训练与评价

预训练完成并通过来源、完整计数及权重审计后，创建seed42的A12完整模型，只替换谱图塔
初始权重；独立核对其余初始化张量与RNG状态。直接进入与A12相同的全塔stage2训练，
不触发legacy预训练开关附带的冻结stage1或谱图学习率除10逻辑。

下游保持batch128、mass block32、16个均匀自然负例、候选CE权重2、lr1e-4、
weight_decay1e-4、100轮上限/T_max100、patience5、原图/谱图增强及梯度裁剪。
不改变两塔共享嵌入与相似度检索。每轮194,119条train、保留六条排除后的19,423条val；
完整Mass候选、二维身份、无效图排除及排名口径保持，test不用于调参。

仍按完整验证Top-1优先、MRR破同分选同一checkpoint，并保留Pareto候选供完成审计。
比较以本run重新编码的A12为准；若其它分支已晋升，另补当前incumbent同协议比较，
不静默替换绑定parent或拼接不同epoch的最好成绩。

## 缓存、资源与启动依赖

预训练token只来自重新核验的train输入；val/test只读取身份及文件指纹用于防止交集，
不生成预训练验证特征或选择权重。当前入口不创建持久TokenSet；若后续增加固定token
缓存，键必须绑定原始输入、tokenizer、源码及身份顺序。构造参数变化时停用旧缓存并重建，
保留活跃运行引用的工件；两轮学习embedding不共享。

全部可写数据/缓存/临时文件位于独立外部runtime根；下游固定验证图经SHA与只读检查后
可复用。已固定独立worktree `SpecEmbedding-opt-a20-20260912`、commit `0e41bbd`、
完整配置、六个阶段命令及输入SHA；固定第50轮预训练权重现已通过来源审计并绑定。
不得修改当前训练的源码/配置或共享Conda环境。缺少任何预训练完成回执或计数时拒绝下游。

预训练多一次完整50轮优化、每batch保留两份谱图激活，不能根据没有分子图断言更省显存。
预训练初始空闲显存门槛12,000 MiB，仅为待测准入值；下游保持A12阶段的10,000 MiB。
实际资源记录：预训练50轮的train阶段合计10,012.64秒（2.78小时），下游21轮完整epoch
合计14,075.13秒（3.91小时）；峰值CUDA allocated/reserved分别为预训练2.92/3.11 GiB、
下游3.67/8.23 GiB。模型参数9,046,985个；独立CPU完成审计594秒。
这些累计时间不含排队、初始化、独立审计或首次失败执行，不能视为独占计算或部署延迟。
利用率仅记录，30秒轮询、连续120秒及最终复查；每卡最多一个项目GPU阶段，显式cuda:N。
资源接续固定物理GPU1，绑定A18原runner/trainer身份；A18只提供资源释放条件，parent仍是A12。
不与A19争抢GPU0；每阶段按UUID映射到显式cuda:0，并按其预登记门槛重新等待。
OOM或失败保留原工件，排查后显式处理，不自动减样本、回退CPU、重试或加大等待范围。

## 验收标准

检查完整query配对、实际预训练保存/严格重载、完整计数、非有限值、下游初始化与学习率
继承，以及两阶段来源绑定；缺失或变化即拒绝。合成检查及输入可行性不替代正式检索收益。
完成后按同一选中checkpoint报告Top-1/5/10/20、MRR与本轮fresh A12比较；至少一项
Top-k改善超过0.2个百分点，所有Top-k不退步超过0.2个百分点且MRR不退步超过0.002，
才进入晋升复核。保留Pareto审计，不放宽标准，不作单seed显著性或SOTA结论。

## 统计文件与日志

当前恢复运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a20_r2_20260912_topk256/`。
原运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a20_20260912_topk256/`，
继续保存已完成预训练与首次OOM工件。以下相对路径默认以当前恢复根为基准。

| 内容 | 路径与状态 |
| --- | --- |
| 配置、输入、命令及阶段 | `runtime_params.yaml`、`inputs_and_commands.json`、`status.json`、`runner.log`，已生成 |
| 预训练权重及来源审计 | 原运行根的`spectrum_pretraining/model.pth`、`training_complete.json`、`audit.json`（同目录），已完成并只读复用 |
| 预训练配对、原始日志及资源 | 原运行根的`spectrum_pretraining/pairing/`、`train.log`、`resources/`（同目录） |
| alignment选优及权重 | `alignment42_topk256/best_model_stage2.pth`、`alignment_selection.json`（同目录），已完成审计，选中epoch16 |
| 本轮重新编码的parent | `baseline_validation/metrics.json`，本恢复流程已完成重新编码；不继承旧run指标 |
| 原始alignment训练日志 | `alignment42_topk256/align_train.log`、`logs/alignment42.log`，已生成；首次中断日志保留于原运行根同名路径 |
| 下游完整统计与资源 | `alignment42_topk256/resources/`、`validation_retrieval/`、`candidate_training/`（同目录），原训练轨迹已结束 |
| 模型完成审计 | 外部项目根`audits/optimization_a20_20260912/receipt.json`、`verification.json`、`audit.log`、`exit.json`；完整轨迹审计与独立指纹读回通过 |
| 最终决定 | 外部项目根`audits/optimization_a20_decision_20260912/decision.json`，保留A12；绑定选中权重、同run parent与审计 |

外部项目根为`/data1/zyl/SpecEmbedding/`；当前固定源码为`/data1/zyl/repos/SpecEmbedding-opt-a20-r2-20260912/`，
commit `1cfde55`，私有缓存为`runtime/a20_r2_20260912/`；原固定源码`SpecEmbedding-opt-a20-20260912`
的`0e41bbd`及`runtime/a20_20260912/`保持。配对诊断集中于[D29](analysis/massspecgym_optimization.md#d29全训练谱的预训练配对可行性)。
输入检查、实现检查及全量预检分别见`audits/pretraining_entry_20260912/`、
`audits/clean_pretraining_checks_20260912/receipt.json`、`audits/optimization_a20_a12_20260912_r2/`。
原队列及真实绑定见`audits/optimization_a20_slot_queue_20260912/`，已退出，锁和回执保留；
恢复派发与只读等待绑定见下述恢复目录，不再派发旧队列。

首次下游因同卡外部显存竞争在首轮完成前OOM；独立恢复只读导入已审计预训练权重，
未重做50轮，未改变模型、batch或样本协议，原失败工件及锁保留。必要恢复证据集中于
`/data1/zyl/SpecEmbedding/audits/optimization_a20_recovery_20260912/`的`receipt.json`、
`failure_binding.json`、`dispatch_result.json`、`verification.json`及`preparation_note.json`。
临时路径与预检输出解析修正属于基础设施处理，不新增模型尝试，完整经过引用原回执。

最终决定SHA-256：`6859f600f11ef801a31edded3c3c45632c0938517f44d95c1824ca97e9ec10ca`。
选中权重SHA-256：`ebcaa40288960855a0b07a670e9b2c28f739082fd24ba7d1bd7083ed0d37b2d5`。
完成审计重放完整训练与验证轨迹，独立核验再读回245个绑定文件并重算选优、五项指标与晋升规则。
