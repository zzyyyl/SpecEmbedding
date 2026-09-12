# A20：仅用合规训练谱进行同架构监督对比预训练

## 当前状态

**正式谱图预训练中，暂无最终结果。** 正式预训练入口、可追溯权重加载、下游衔接与
完成审计已接通并通过CPU实现检查；新入口全量输入核验与D29的原始token指纹一致。
固定源码下的整条运行预检已完成，原队列在A18正常结束后单次移交；RUN的状态和日志
确认数据与验证索引导入完成，实际预训练进程已通过GPU1准入。设备映射、私有配置、
固定源码与全量输入绑定已核验；固定第50轮权重审计及下游最终选优尚未完成。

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

优先于继续接入A11/A14/A15，是因为本轮复用原谱图架构和已有增强/损失，正例覆盖可以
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
完整配置、六个阶段命令及输入SHA；预训练权重SHA在正式训练完成后绑定。
不得修改当前训练的源码/配置或共享Conda环境。缺少任何预训练完成回执或计数时拒绝下游。

预训练多一次完整50轮优化、每batch保留两份谱图激活，不能根据没有分子图断言更省显存。
预训练初始空闲显存门槛12,000 MiB，仅为待测准入值；下游保持A12阶段的10,000 MiB。
实际耗时与显存由预训练和下游各自resources记录，完成后集中汇总。
利用率仅记录，30秒轮询、连续120秒及最终复查；每卡最多一个项目GPU阶段，显式cuda:N。
资源接续固定物理GPU1，绑定A18原runner/trainer身份；A18只提供资源释放条件，parent仍是A12。
不与A19争抢GPU0；每阶段按UUID映射到显式cuda:0，并按其预登记门槛重新等待。
OOM或失败保留原工件，排查后显式处理，不自动减样本、回退CPU、重试或加大等待范围。

## 验收、决定与工件入口

启动前须完成：全query配对/身份审计、synthetic实际预训练保存/严格重载、预训练完整
计数及非有限值拒绝、同结构下游初始化与学习率继承、两阶段来源绑定与缺失/变化拒绝、
固定源码及独立路径/资源检查。入口、真实小模型预训练到两次下游训练及完成来源绑定
已验证，只替换谱图权重、保留其它初始张量/RNG与联合训练学习率；正式GPU耗时和收益
仍待测量。预训练审计失败、工件变化或设备/增强配置不匹配时，编排拒绝继续下游。

完成后用同一个按规则选中的checkpoint列epoch、Top-1/5/10/20、MRR及fresh parent
差值；至少一项Top-k改善超过0.2个百分点，所有Top-k不退步超过0.2个百分点且MRR
不退步超过0.002，才进入晋升复核。这是既定工程阈值，非显著性结论；检查全部Pareto
候选，不将单seed验证提升写成SOTA达标。当前决定为**保持已验证方案和单次资源接续，尚无最终结果**。

外部项目根为`/data1/${USER}/SpecEmbedding`；下表明确区分实际准备工件与计划路径：

| 工件 | 路径与状态 |
| --- | --- |
| 实际配对组件审计 | `audits/pretraining_pairs_20260911/`；完整CPU输入诊断，非模型训练 |
| 实际入口输入检查 | `audits/pretraining_entry_20260912/receipt.json`、`input_check/inputs.json`（同目录） |
| 实际实现检查 | `audits/clean_pretraining_checks_20260912/receipt.json`、源码与JUnit快照 |
| 实际全量运行预检 | `audits/optimization_a20_a12_20260912_r2/`，包括`receipt.json`、`preflight.json`和`dataset_binding.json` |
| 实际固定源码 | `/data1/${USER}/repos/SpecEmbedding-opt-a20-20260912/`，commit `0e41bbd` |
| 实际接续队列 | `audits/optimization_a20_slot_queue_20260912/`，`manifest.json`、`launch.json`、`claim.json`、`runner_exec.json`与`verification.json`已生成 |
| 实际运行根RUN | `experiments/massspecgym_v15_opt_a20_20260912_topk256/`，`inputs_and_commands.json`、`runtime_params.yaml`、`status.json`与`runner.log`已生成 |
| 预训练权重与来源 | 实际`RUN/spectrum_pretraining/`已生成；固定最终权重与完成来源审计尚待 |
| alignment选优 | 计划`RUN/alignment42_topk256/alignment_selection.json` |
| 本轮重新编码parent | 计划`RUN/baseline_validation/metrics.json` |
| 原始训练日志 | 实际`RUN/spectrum_pretraining/train.log`；下游`RUN/alignment42_topk256/align_train.log`尚待 |
| 完整统计与资源 | 实际预训练`resources/`已生成；下游`resources/`、`validation_retrieval/`及`candidate_training/`尚待 |
| 完成审计、最终决定 | 尚未生成，部署与完成后回填实际路径 |

配对回执、原始映射、来源快照及独立复核由[D29](analysis/massspecgym_optimization.md#d29全训练谱的预训练配对可行性)
集中索引；本卡不追加逐epoch表或中途流水账。

测试发现过长临时目录导致多进程Unix socket创建失败；采用较短的外部runtime路径后
真实多进程检查通过，原始失败与中断回执保留在实现检查引用的目录中。此修正不改变
模型、采样或正式训练参数；部署时须核对临时路径长度及各任务的独立性。
首次整条运行预检的JSON序列化缺少末尾换行，字节SHA比较因此拒绝；两份JSON内容
完全一致。修正独立准备脚本后在新`_r2`目录通过，初始目录保留，不覆盖工件或放宽指纹检查。
私有可写缓存为`runtime/a20_20260912/`；唯一socket为
`/tmp/specembedding-a20-slot-20260912-1010/tmux.sock`，session `slot`、pane `%0`。
等待器仅在A18原进程正常结束且所有阶段完成后移交一次；实际是否训练以RUN阶段与进程为准。
