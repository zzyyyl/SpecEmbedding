# A21：固定负例预算下校正候选损失的归一化项

## 当前状态

**训练结束，独立完成审计中，暂无最终结果。** 固定已审计A12为parent，抽样公式和保存分数诊断
及独立重算已完成，正式损失、原query计数绑定与完成审计已接通，306项相关CPU检查通过；
固定源码全量预检通过，原唯一队列已在A19正常结束后移交正式入口。数据与验证索引
导入、本轮parent重编码已完成；实际设备、私有来源及完整训练/验证计数已核验。
原始训练日志和正式status确认全部阶段完成；独立CPU审计已启动，最终结论及决定尚待。
A20独立流程保持，未重复派发GPU工作。

## 假设、依据与优先级

唯一主要干预：保留每query最多16个均匀自然负例，在候选CE中按实际负例身份池大小
校正抽样的归一化项。假设是降低子集目标与完整身份池目标的差距，可能改善完整候选
检索；这是一项新的训练目标，不把现有子集CE称为实现错误。

- 本地[A04](attempt_4.md)的候选监督明显改善检索，[A12](attempt_12.md)增加该项权重后
  已晋升；这是继续研究候选目标的直接依据，不能推出任意加权都有效。
- [D27](analysis/massspecgym_optimization.md#d27固定a04验证分数下的候选预算差距与全量32负例输入)
  已核验完整train的负例身份池为11–255个，而当前每query最多编码16个。现有损失
  没有按抽样覆盖率调整分母。该差距支持检验目标近似，不证明当前训练过度自信。
- [A17](attempt_17.md)增加到32负例后五项指标退步，明确反对“更接近全池必然更好”的
  推断。本轮保持16负例，额外计算仅为损失中的标量校正；仍可能放大噪声或加剧过拟合。
- [Correcting the LogQ Correction，v1 §3.3、Table 1–2](https://arxiv.org/html/2507.09331v1)
  区分必然出现的正例与抽样负例；其Table 2的小k结果有退步，消融并非各项指标一致受益。
  推荐系统的非均匀抽样、
  候选规模与本轮不同，只借鉴分母与置信度推导，不套用其收益或SOTA结论。

优先于缺少直接本地证据的A11/A14/A15：本轮针对已有效的监督项，既有输入可以确定
准确抽样概率，不增加两塔参数、谱峰数或分子编码预算。证据仍不足以承诺收益；先检验
公式和输入绑定，若不适用则延后，不通过调整候选协议迁就实现。

固定版本论文已保存于`/data1/${USER}/papers/2507.09331v1_Correcting_LogQ.pdf`，
相邻`.source.json`记录下载来源、版本与SHA-256。

完整保存分数诊断：绑定A12选中epoch22及全部19,423条有效val，重算原Top-k/MRR一致。
在每query固定一次16负例抽样下，相对完整负例身份内指数分数均值之和，候选CE近似的
平均绝对误差由2.2724变为0.9710；这仅表示该固定分数上的目标近似更接近参考。
正例logit梯度幅度的校正前后比值均值4.42、中位数1.75，说明对不同query的作用差异
明显，也提示过拟合风险；不是两塔参数梯度范数或实测训练梯度。完整train的194,104条
query需要非零校正，15条小池保持原式。原始逐query数组、枚举反例及指纹集中于下表。
该诊断不包含模型forward、训练增强或新的检索成绩，不能据此提前晋升。

## 固定损失定义

沿用A12的“均匀无放回抽不同负例二维身份，再在身份内均匀抽一个自然源条目”。对query i，
N_i是排除全部正例二维别名后的可用负例**身份**数，K_i=min(16,N_i)，不是源条目数减一。
s表示原归一化两塔嵌入乘原可学习scale后的logit；正例仍用本batch实际正例表示。

```text
L_candidate(i) = log( exp(s_positive) + (N_i / K_i) * sum_j exp(s_negative_j) ) - s_positive
L_total = L_bidirectional_in_batch + 2 * mean_i L_candidate(i)
```

实现时等价于只给负例logit加`log(N_i/K_i)`，用稳定logsumexp/交叉熵；不给正例加相同
校正，不修改in-batch项。N_i=K_i时回到原候选CE；N_i=K_i=0时该query候选项为零，仍
保留原对比监督及完整query分母。拒绝负数、非整数、错配query或K_i>N_i。

这估计的是每个负例身份内`exp(logit)`的源条目均值之和。均匀无放回抽组的包含概率为
K_i/N_i，因此其负例分区和估计无偏；它既不是官方源条目逐项softmax，也不消除别名
和增强的方差。经过log与归一化后，损失及梯度仍可能有偏；不宣称无偏训练或完整候选训练。
K_i=N_i时也仅抽每组一个源条目，不能据此声称枚举了全部别名。

对给定抽样，此修改保留负例之间的相对softmax权重，但改变query的正例置信度及梯度
幅度；不是给所有query统一提高CE权重，也不能替代真正观察未抽到的难负例。
验证/test始终使用原始cosine分数、完整自然候选、原顺序及二维身份；不施加训练校正。

## Parent与固定参数

Parent为已审计A12 epoch22，权重只用于本run的fresh完整验证比较；两塔仍从seed42
随机初始化。保持原GINE与谱图塔、batch128、mass block32、CE16/权重2、原增强、
lr1e-4、AdamW/weight_decay1e-4、100轮上限/T_max100、patience5和梯度裁剪1.0。
不继承A18的30轮日程、A19的完整图或A20的预训练；不修改SpecEmbedding预训练结构。

MassSpecGym v1.5全部194,119条train、保留既定六条排除后的19,423条有效val，Mass自然
候选及二维身份协议保持。每轮完整遍历；按Top-1优先、MRR破同分选同一checkpoint，
保留Pareto候选。test不用于调参，不扩seed或模型矩阵。

## 缓存、资源与启动依赖

tokenizer、构图和候选采样分布均不变；来源仍有效的固定输入可只读复用，学习embedding
每轮重新编码。N_i必须由已绑定完整训练元数据推导并对应原始query，保存数量及顺序
指纹；若缓存该数组，键绑定数据/候选SHA、二维身份、正例排除和分组实现版本。
相关构造变化使对应缓存失效并重建，保留活跃运行引用的旧工件。

全部新增工件与私有缓存位于`/data1/${USER}/SpecEmbedding/`，固定源码位于外部repos。
相对A12不增加候选图张量或模型参数，初始显存门槛沿用10,000 MiB；实际峰值和耗时
仍须记录，不预设提速。利用率只记录、30秒轮询、连续120秒及最后复查，每卡最多一个
本项目GPU阶段。各阶段按UUID映射使用显式cuda:N，忙时等待，不转CPU或缩减数据。

已核验A19原runner/trainer结束及全部阶段完成，并由原队列接续GPU0；A19仅为资源
依赖。正式接入、原路径回归、全量预检和独立worktree冻结完成，唯一接续队列已核验。
失败保留日志和工件，排查后显式处理，不自动重试；不改现有三个固定运行源码或共享环境。

## 验收与决定

实现检查须覆盖：独立标量CE及梯度、无放回/别名枚举下的分区期望、小池/空池、极端
logit与scale梯度、错误population拒绝、真实worker原query绑定和完整计数、原模型
初始化/RNG保持、关闭开关时旧训练语义保持、checkpoint配置及完成审计的来源拒绝。
全量输入预检核验194,119条N_i、实际16负例重放与每batch校正绑定；明确仅支持本轮
均匀采样，不能把N_i/K_i静默套用到A10结构相似采样。

训练完成后核验原始全轨迹、同一选中checkpoint的epoch及Top-1/5/10/20、MRR，对比
本run重新编码的A12。至少一项Top-k改善超过0.2个百分点，所有Top-k不退步超过
0.2个百分点且MRR不退步超过0.002，才进入晋升复核；同时检查全部Pareto候选。
其它分支若已晋升，补当前incumbent的同协议比较，不静默换parent；阈值不是显著性标准。
目标仍为各项指标达到或接近同协议SOTA，不把分区估计更准确或单seed验证改善当作达标。

当前决定：**等待独立完成审计与最终决定，尚无最终结果。** 未晋升的完成尝试按规则
保留删除线；失败后不自动扫描校正强度、负例数或CE权重。

## 集中工件入口

外部项目根为`/data1/${USER}/SpecEmbedding/`；诊断、CPU实现检查和全量预检已完成，正式运行已启动。

| 内容 | 路径与状态 |
| --- | --- |
| 实际固定分数诊断 | `audits/candidate_partition_20260912/receipt.json`、`verification.json`、`inputs.json`、`query_partition.npy`、`formula.json`、`diagnose.py`、`verify.py`（同目录） |
| CPU实现检查 | `audits/candidate_partition_checks_20260912/receipt.json`；JUnit与启动记录在`runtime/a21_checks_20260912/` |
| 实际全量预检 | `audits/optimization_a21_a12_20260912/`：`receipt.json`、`preflight.json`、`params.yaml`、`commands.json`、`dataset_binding.json`、`partition_binding.json` |
| 实际接续队列 | `audits/optimization_a21_slot_queue_20260912/`：`manifest.json`、`launch.json`、`claim.json`、`status.json`、`verification.json` |
| 实际运行根RUN | `experiments/massspecgym_v15_opt_a21_20260912_topk256/`；入口状态、配置和输入清单已生成 |
| 选优与本轮parent | `RUN/alignment42_topk256/alignment_selection.json`与`RUN/baseline_validation/metrics.json`已生成；选优绑定待独立审计 |
| 实际训练轨迹与资源 | `RUN/alignment42_topk256/align_train.log`、`resources/`、`candidate_training/`、`validation_retrieval/`（同目录） |
| 独立完成审计 | `audits/optimization_a21_20260912/`：`audit_launch.json`、`audit.log`已生成，`receipt.json`与独立读回复核尚待 |
| 最终决定 | 尚未生成，完成后回填实际路径 |

本卡不追加逐epoch成绩；固定分数诊断不包含模型forward或新的检索评价。
诊断回执SHA-256：`db08fcdc1315afe46297fcee7287a81826220eff02408c5b3ddb98ac7c708f4b`；
主代理已重算全部绑定输入和输出指纹，原进程退出0。完整诊断日志为
`runtime/a21_diag_20260912/diagnostic.log`，原工件保留。

当前代码306项相关CPU用例通过，含独立CE/梯度、小池与错误计数、真实worker完整训练、
checkpoint重载和完成审计拒绝；旧候选、结构采样、指纹与辅助训练分支回归通过。
全仓Ruff、215份Python源码内存语法检查及`git diff --check`通过，未重跑全仓pytest。
检查回执SHA-256：`088a500abd5704de54164f5c5113ca236532ef03a36fdcdb0204357b4793f412`。
首次集成测试启动器引用了不存在的测试路径，未执行测试；已修正启动器后通过，原收集
错误与r2结果均保留在上述检查目录。这不是正式训练中断或模型失败。

固定源码为`/data1/${USER}/repos/SpecEmbedding-opt-a21-20260912/`、commit `12f05c9`，
私有缓存为`runtime/a21_20260912/`。全量预检核验全部194,119条train、19,423条有效val，
以及3,105,854个epoch1自然负例抽样；实际Dataset映射和完整mass batch输入计数一致。
这属于CPU输入预检，不是已观察到的正式训练epoch。新输入回执显式绑定全部原query
负例身份池计数；除校正字段及对应schema外，与A12训练候选回执内容一致。
接续队列16项生命周期检查、实际进程/私有环境与全部固定来源复核通过；专用socket为
`/tmp/specembedding-a21-slot-20260912-1010/tmux.sock`，session `slot`、pane `%0`。
预检及队列指纹集中于[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)第11节。
