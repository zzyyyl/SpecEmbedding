# A29：正例均值的批内成对sigmoid

## 最佳结果与决定

状态：**训练、验证审计、决定与完整分组测试已完成，未晋升，保留A12**。
训练共18轮，按patience5早停，既定Top-1优先、MRR破同分规则选中epoch13。
完整训练计数、候选采样、首批校准、保存分数及资源审计通过，CPU配对诊断正常退出。
以下五项均来自该同一checkpoint，比较值为本轮重新编码的A12。

评价为MassSpecGym v1.5、Mass自然候选、二维身份、seed42、19,423条有效验证query。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮A12对照 | 17.3454 | 40.7661 | 55.6969 | 67.5436 | 0.292632 |
| A29选中模型（epoch13） | 14.2872 | 36.4413 | 51.4699 | 64.3104 | 0.257826 |

五项均退步超过原容差，全部Pareto候选未通过晋升规则。移除正例排斥的实现已核验，
但“改善困难测量而不牺牲完整Top-k”的机制预测未出现；本地适配结果削弱了此次目标
替换的实用性，不能推广为SigLIP/FFF或所有多正例方法无效。不自动扫描本变体的参数。
配对迁移解释与局限集中于[批次结论](analysis/pairwise_alignment_20260915.md#A29结果与决定)。

累计逐轮同步墙钟3.388小时，其中训练3.099小时；不含准备、排队、parent编码和
独立审计。峰值PyTorch allocated 3.668 GiB、reserved 8.236 GiB，非部署延迟。
单seed及反复使用验证集选模的边界保留；测试前选择已冻结，不用测试子集调参。
完整test17,556条的Mass/Formula推理、独立CPU排名审计和A12配对分组比较已完成，
两类检索的完整五项指标均退步；部分子集较深排名改善不改变验证决定。全部固定组、
覆盖率、失败分母和测试成本集中于[A29分组结果](analysis/grouped_test_evaluation_v15_20260912.md#a29成对sigmoid模型的完整分组测试)。

## 主要假设

本项属于[多正例目标受控批次](analysis/pairwise_alignment_20260915.md)，本批先执行一项，
完成审计后再判断独立的第二项。已审计A12仍为完整协议incumbent。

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
实现验收见下述审计根的`paired_diagnostic_acceptance.json`；正式诊断已完成，
结果为`paired_validation/summary.json`与`rank_migration_per_query.npz`。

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
实际仅增加一个参数及B×B成对运算，不增加峰/候选图编码量；实测成本见开头与
`resources/`。A12的27轮累计5.284小时仅作成本参照，不能因本轮更早停止就宣称提速。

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
审计根`completion_audit/exit.json`及`audit.log`。修复`81b0b59`仅针对数值一致性核验，
未改训练权重、检索指标或晋升标准；固定修复源码`SpecEmbedding-a29-audit-r1-20260915/`
重审已通过。`completion_audit_r1/verification.json`记录最终工件及来源核验，也明确该次
审计进程退出码未捕获，不虚填0；独立配对诊断的实际退出码另见`paired_validation_control/`。

后续分组测试可只读复用既有输入、图缓存及同evaluator的A12报告；兼容性依据、精确
路径与完整指纹见审计根`grouped_reuse_review.json`及`grouped_reuse_root_verification.json`。
原始查询清单和两类候选保持一致，模型/评价构造相关源码已逐项比较；无需重复准备缓存
或推理A12。A29仍须在验证选优和决定冻结后，用自己的选中checkpoint生成全新预测，
完成独立CPU重放、完整test及全部条件分组比较。选择与决定在测试前已冻结，分组测试
现已完成。首次预检因冻结清单额外时间字段失败，未进入模型forward；旧工件保留于
`/data1/zyl/SpecEmbedding/audits/grouped_a29_20260915/`及对应评价根。修正版只移除该
字段，未改模型选择或评价协议；真实固定evaluator验证见审计根
`selection_freeze_r1_validation.json`。新单次队列位于
`/data1/zyl/SpecEmbedding/audits/grouped_a29_20260915_r1/`，新评价输出为
`/data1/zyl/SpecEmbedding/evaluations/grouped_a29_20260915_r1/`；运行身份及退出回执见
其派发目录；八阶段及总体shell均正常退出，完整原始轨迹不追加到本卡。

训练证据集中于运行根的`alignment42_topk256/alignment_selection.json`、
`baseline_validation/metrics.json`、`alignment42_topk256/align_train.log`、
`alignment42_topk256/resources/`、`status.json`和`runner.log`；首批校准记录位于
`alignment42_topk256/inbatch_sigmoid_calibration/`。选优文件与训练统计须以实际写入为准，
中间工件不代表完成。独立完成审计为运行根`optimization_audit.json`；审计根
`decision.json`保存未晋升决定，`selection_freeze_r1.json`固定测试前唯一选中checkpoint，
SHA256为`837f85e1a6e8fc6c2293de91e53e6bb8bd8bc4a5ca6b7601dfe5c5d885a8fbb9`。
