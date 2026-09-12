# A21：固定负例预算下校正候选损失的归一化项

## 最佳结果与决定

状态：**已完成，未晋升，保留A12**。训练共26轮，按原patience5早停；
按既定Top-1优先、MRR破同分选中epoch21，完整训练与独立完成审计通过。

以下为MassSpecGym v1.5、Mass自然候选、二维身份、seed42、19,423条有效验证query结果。
各指标来自同一选中checkpoint；比较值取本次运行重新编码的A12，不混用其他run或epoch。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮A12对照 | 17.3454 | 40.8330 | 55.7380 | 67.6466 | 0.293005 |
| A21选中模型（epoch21） | 16.7688 | 38.1609 | 51.5523 | 64.2125 | 0.277903 |

五项均退步超容差，全部Pareto候选未通过，未晋升，保留A12。固定分数上的分区近似改善确实出现，但训练收益预测未出现，没有前列改善换取深层退步的取舍。这削弱本次校正的收益假设，不否定所有校正或模型分数难负例；本项没有改变负例选择。不自动扫描校正强度、负例数或CE权重。

晋升沿用各Top-k 0.2个百分点、MRR 0.002的原容差与整体改善规则，未因局部收益放宽。
这是单seed验证结果，未使用test；反复验证集选模存在选择偏差，不作显著性、泛化或SOTA结论。
累计逐轮同步墙钟4.890小时，含数据加载、训练、验证及保存，
不含准备、排队、parent编码及独立审计；峰值PyTorch allocated约3.667 GiB，详见原始资源文件。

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

预登记时优先于缺少直接本地证据的A11/A14/A15：本轮针对已有效的监督项，既有输入可以确定
准确抽样概率，不增加两塔参数、谱峰数或分子编码预算。证据仍不足以承诺收益；先检验
公式和输入绑定，若不适用则延后，不通过调整候选协议迁就实现。

固定版本论文已保存于`/data1/zyl/papers/2507.09331v1_Correcting_LogQ.pdf`，
相邻`.source.json`记录下载来源、版本与SHA-256。

A12 epoch22完整保存分数诊断显示，校正使固定抽样目标更接近完整身份池参考，同时改变
不同query的梯度幅度；它不是模型参数梯度或检索收益。全train中194,104条query需要
非零校正，15条小池保持原式。逐query数组、枚举反例及独立复核集中于下述诊断目录，
与[受控批次](analysis/optimization_batch_20260912.md)共同维护机制边界，不重复中间数值。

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

全部新增工件与私有缓存位于`/data1/zyl/SpecEmbedding/`，固定源码位于外部repos。
相对A12不增加候选图张量或模型参数，初始显存门槛沿用10,000 MiB；实际峰值和耗时
仍须记录，不预设提速。利用率只记录、30秒轮询、连续120秒及最后复查，每卡最多一个
本项目GPU阶段。各阶段按UUID映射使用显式cuda:N，忙时等待，不转CPU或缩减数据。

实际GPU0来自A19正常结束后的单次资源衔接；A19只提供资源依赖，不提供权重。
各批固定源码、配置与可写runtime独立，失败保留工件，不自动重试。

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

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a21_20260912_topk256/`。
以下路径以该根为基准；外部审计路径另注明。

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整轨迹及checkpoint指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的parent指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数及自然负例证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 配置、输入、命令及终态 | `runtime_params.yaml`、`inputs_and_commands.json`、`status.json`、`runner.log` |

固定训练源码：`/data1/zyl/repos/SpecEmbedding-opt-a21-20260912/`，commit `12f05c9`。
独立完成审计：[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a21_20260912/receipt.json)，
独立复核见同目录`verification.json`；最终决定：[decision.json](/data1/zyl/SpecEmbedding/audits/optimization_a21_decision_20260912/decision.json)。

以下准备、诊断与衔接路径相对外部项目根`/data1/zyl/SpecEmbedding/`：
固定分数诊断：`audits/candidate_partition_20260912/`；实现检查：`audits/candidate_partition_checks_20260912/receipt.json`；完整输入预检：`audits/optimization_a21_a12_20260912/`。
决定验证器曾因MRR约5.55e-17的求和差异停止，已沿用原审计精度修正；`verification.json`及决定目录`verify_r1.py`保留原因与原脚本。训练、模型、指标和晋升门槛未变。
单次部署和完成审计原始回执分别在`audits/optimization_a21_slot_queue_20260912/`、`audits/optimization_a21_20260912/`。
历史检查、修复与完整指纹清单见[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
完整轨迹和原始工件保留，本卡只展示选中结果。
