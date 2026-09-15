# A29：正例均值的批内成对sigmoid

## 状态与主要假设

状态：**训练已结束，完成审计中；暂无最终结果**。
正式runner正常退出，完整轨迹与选中权重已保存；独立完成审计尚未通过，不预填晋升结论。
本项属于[多正例目标受控批次](analysis/pairwise_alignment_20260915.md)，本批先执行一项，
完成审计后才决定是否需要第二项。已审计A12仍为完整协议incumbent。

唯一主要假设：当前平均多正例softmax对异质同结构谱图的概率竞争可能限制检索；
逐正例独立、强度有界的sigmoid监督有机会改变这种取舍。它不是已发现的训练bug，
也不是“梯度冲突已被证实”的修复。H2原分数与原论文的支持、反证、协议差异和候选
比较集中于批次文档。与去耦分母、集合边缘化和负例采样均不同。

## 固定目标与初始化

对本批B条query，`z_ij = scale * cosine(spec_i, mol_j)`，二维身份相同为`M_ij=1`，
`m_i=sum_j M_ij`，`a_ij=z_ij+b`，固定：

```text
L_IB = ( sum_ij M_ij/m_i * softplus(-a_ij)
       + sum_ij (1-M_ij) * softplus(a_ij) ) / B
L = L_IB + 2 * L_candidate
```

所有非对角二维正例保留。相同身份的m相同，因此上式转置对称，不再重复计算两遍。
每query正例项总权重1，负例逐pair权重1，保留A12正例均值的语义；一正例时与SigLIP
的sum/B相同。此多正例归约是明示本地适配，不声称复现FFF/SigLIP整套模型。
不引入真值分子式、同义新标签、外部预训练、reranker、负例挖掘或其它未晋升改动。

两塔按seed42原顺序从头初始化，A12权重只用作fresh验证对照，不用于续训。
原共有参数及随机状态须与A12构造一致；增加一个不消耗RNG的可学习float32 bias。
共享缩放继承`tau=0.07`的初始定义及学习方式，不另改候选CE温度。

bias在首个真实训练batch的**既有forward**上初始化一次：固定detached logits和M，
在CPU float64中以80次二分解加权BCE的一维驻点：

```text
sum_ij [ M_ij/m_i * (sigmoid(z_ij+b)-1)
       + (1-M_ij) * sigmoid(z_ij+b) ] = 0
```

边界为`±(max(abs(z))+80)`；必须有正负pair且输入有限。记录原logits/mask、query清单、
float64根、实际float32 bias及其残差。校准不读取val/test，不另取batch、不额外编码，
首批照常反传，完整训练计数不减少。validation/eval不得触发校准。bias及已校准标记
须进入checkpoint，并把bias加入stage2优化器和全局裁剪；检索编码与cosine不使用bias。
此首批单次校准与FFF先读取多个训练batch不同，不能声称完全隔离了归约或初始化效应。

## Parent、参数与完整协议

Parent为A12 epoch22，checkpoint SHA256
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`；
本次重新编码完整有效验证集后比较，不直接使用实验卡四舍五入数字。

继承MassSpecGym v1.5完整train194,119、有效val19,423、seed42、六条既定排除索引
`[7686,7687,7688,8464,8465,8466]`、Mass自然候选最多256、二维身份和无forcing。
batch128、质量block32、均匀16个自然负身份、候选CE权重2；原GINE/谱图塔、增强、
AdamW lr及weight_decay均1e-4、100轮及余弦T_max100、patience5、全局梯度裁剪1不变。
不借此次目标替换改动学习率、batch、预训练或样本范围。

## 诊断、反证与验收

实现先验证独立手算及梯度oracle、正负号、归约、转置、重复身份、首次校准、同批
继续训练、默认路径一致、bias真实优化及strict保存重载，缺配置/权重/校准标记拒绝。
完整输入预检绑定固定源码、参数、缓存、query、parent和命令后才使用现有GPU准入。

原始训练记录保存每轮批内正/负项、正例数量分布、bias与scale、反事实softmax正例
排斥质量；这类统计不直接决定checkpoint。数学上移除正例排斥只是实施检查。
机制预测是：保留困难测量监督时，完整验证前列收益不再以明显较深排名退步为代价。
选优后复用完整验证排名，按fresh parent的rank=1、2–20、>20以及验证二维身份
单/多次测量分组报告配对迁移，检查改善是否集中于少数组、是否伴随原正确query退步。
这些组仅作机制解释，不改完整验证选优规则，不据组分数追加参数扫描。
完成后使用`diagnose_paired_validation.py RUN_ROOT --output-dir NEW_DIRECTORY`，在独立
审计源码和外部runtime下执行。入口要求A29完成审计，绑定同一选中epoch/checkpoint及
本轮fresh parent分数，复用既有CPU排名重放；互斥组保留空组并核验计数、指标贡献守恒。
逐query排名、分组及输入SHA保存于新输出目录，不重新推理或改动原训练工件。
诊断固定源码为`/data1/zyl/repos/SpecEmbedding-a29-audit-20260915/`（`40a2fa8`），
实现验收见下述审计根的`paired_diagnostic_acceptance.json`；正式诊断仍待完成审计。

既定checkpoint规则为完整验证Top-1优先、MRR破同分。至少一项Top-k提高超过0.2个
百分点，全部Top-1/5/10/20退步不超过0.2个百分点且MRR退步不超过0.002，才进入晋升
复核。训练结束不等于完成审计；须核对每轮全量计数、实际loss配置、同一checkpoint、
原轨迹、fresh parent和最终决定。若只改善辅助统计、前列改善伴深层超容差退步，或无
检索收益，记录未晋升，不以数学性质解释成成功；不把本地适配失败外推为原论文无效。

冻结验证选择与决定后，保留checkpoint并补测完整test17,556条、simulation及全部
既定条件组，分别报告Mass/Formula、覆盖和失败分母。同query同evaluator比较，不用
test或其子集选择设置。单seed及反复验证选模的限制保留，不宣称显著性、泛化或SOTA。

## 缓存、资源与工件入口

token/规范图/候选构造不变，来源匹配时只读复用；新的loss配置、首批校准、学习
embedding、checkpoint、日志与runtime独立保存，不能继承旧模型分数。
所有数据工件位于`/data1/zyl/SpecEmbedding/`，固定源码位于`/data1/zyl/repos/`。
预计不增加峰/候选图编码量，仅增加一个参数和B×B小矩阵运算；实际耗时及显存仍须
测量。A12的27轮累计5.284小时只作已知成本参照，不是本次时长承诺。

GPU0/1使用已有准入：空闲10,000 MiB，利用率仅记录，每30秒、连续120秒及最终复查；
每卡最多一个本项目阶段。使用独立固定源码/config/output/runtime，后台单次派发，
每GPU阶段重新等待，不叠加监测器或自动重试。

实际运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a29_20260915_topk256/`。
实际审计根：`/data1/zyl/SpecEmbedding/audits/optimization_a29_sigmoid_20260915/`。
固定源码：`/data1/zyl/repos/SpecEmbedding-a29-sigmoid-20260915/`，detached commit
`bcb79280e9b0d1ae7348bf3f0e2be28184aeed2a`；配置为审计根的`params.yaml`，
实际阶段配置为运行根的`runtime_params.yaml`。输入配置与源码由预检绑定，阶段配置
指纹另见`status.json`，不随主仓文档提交变化。
独立runtime为`/data1/zyl/SpecEmbedding/rt/a29/`，tmux socket为
`/data1/zyl/SpecEmbedding/rt/a29.sock`，session为`a29`。

实现、初始化一致性及相关测试验收见审计根`implementation_acceptance.json`；完整输入
预检见`formal_preflight/exit.json`及运行根`inputs_and_commands.json`。这些仅证明实现和
输入可用，不代替训练收益。后台单次派发请求、进程身份与GPU映射集中于审计根
`dispatch/request.json`、`dispatch/process_verification.json`及
`dispatch/gpu_admission_verification.json`；监督器回执位于`controller/`。
真实首批校准与首轮完整query/正负例绑定的独立实现复核见审计根
`first_epoch_implementation_review.json`，不作为模型收益或完成审计。
首次完成审计因float32分项loss与总loss采用过严的相等容差而停止，原退出与日志保留于
审计根`completion_audit/exit.json`及`audit.log`。修复仅针对数值一致性核验，不改训练权重、
检索指标或晋升标准；修复后的独立审计须通过后再作决定。

后续分组测试可只读复用既有输入、图缓存及同evaluator的A12报告；兼容性依据、精确
路径与完整指纹见审计根`grouped_reuse_review.json`及`grouped_reuse_root_verification.json`。
原始查询清单和两类候选保持一致，模型/评价构造相关源码已逐项比较；无需重复准备缓存
或推理A12。A29仍须在验证选优和决定冻结后，用自己的选中checkpoint生成全新预测，
完成独立CPU重放、完整test及全部条件分组比较。当前只完成复用核验，未执行A29测试。

训练证据集中于运行根的`alignment42_topk256/alignment_selection.json`、
`baseline_validation/metrics.json`、`alignment42_topk256/align_train.log`、
`alignment42_topk256/resources/`、`status.json`和`runner.log`；首批校准记录位于
`alignment42_topk256/inbatch_sigmoid_calibration/`。选优文件与训练统计须以实际写入为准，
中间工件不代表完成。独立完成审计、晋升决定及固定测试分组入口在实际生成后回填。
