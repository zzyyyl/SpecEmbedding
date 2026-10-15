# A34：谱图峰对质量差注意力偏置

## 状态与最终验证决定

**已完成全量训练、独立验证审计、不晋升决定及冻结后的完整分组测试，保留A12。**
seed42、Mass自然候选、二维InChIKey身份、无forcing，有效验证19,423条。按既定验证
Top-1优先、MRR次优选中epoch5，训练在epoch10按原patience5早停，不拼接其他epoch最高值。

选中正式03的`alignment42_topk256/best_model_stage2.pth`，SHA-256为
`dddc9533c1befc7206657cfb6bf2bb4da10336fd1d1124fc98c985756b01b501`。
同epoch候选权重文件序列化SHA不同，独立审计已确认张量一致；不得混用文件指纹。

| 完整验证指标 | A34 epoch5 | 本次fresh A12 | 差值 |
|---|---:|---:|---:|
| Top-1 | 11.321629% | 17.474129% | −6.152500个百分点 |
| Top-5 | 31.282500% | 40.869073% | −9.586573个百分点 |
| Top-10 | 45.482160% | 55.748340% | −10.266179个百分点 |
| Top-20 | 56.973691% | 67.636307% | −10.662616个百分点 |
| MRR | 0.216708140 | 0.293772785 | −0.077064644 |

独立审计核验全部10轮train194,119/val19,423及四个Pareto候选，均未达到原晋升标准：
至少一个Top-k增加超过0.002，且所有Top-k/MRR退步不超过0.002。
最终决定在测试前冻结；五项指标均明显退步，不能以训练loss、静态检查或部分epoch代替模型收益。
本阶段在最多两个正式机制的上限内完成一个A34；第二项证据不足，已决定延后，不凑尝试数量。
A33仍按原资源成本决定暂缓。

## 唯一假设、依据与反证

每层谱图self-attention加入由有符号峰对质量差计算的可学习偏置，可能帮助双塔学习
结构相关峰关系并改善未见结构检索。它是关系归纳偏置，不假定原Transformer不能表示质量差。
分子塔、损失、候选采样和单谱输入不变，不引入外部数据、权重、真值分子式或碎片标签。

集中原文与本地依据见[研究记录P1](analysis/cross_domain_research_20260916.md#p1的证据与反证)。
[Pairwise Attention原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235698/)
（JPR 2025，DOI 10.1021/acs.jproteome.5c00063）Methods Eq.(3)–(11)定义质量差Fourier、
共享MLP及逐层head偏置；Table2隔离Base/PA，Table3显示大规模训练后增益缩小。
[官方代码](https://github.com/statisticalbiotechnology/pairwise)的固定版本、公式核验及全文归档
指纹集中于研究记录。可选triangle模块不是本次必要机制。

原论文是肽段de novo sequencing，断裂规律、decoder、训练规模和评价不同，不能把其
precision收益直接映射到小分子检索，也不能把本地适配退步解释成原方法无效。
本地[固定模型诊断](analysis/research_generalization_20260913.md#固定模型训练验证候选差距cpu重建与采样回归已完成)
支持研究泛化差距，但没有定位唯一原因。A07母离子—单峰残差与A08 Q/K归一化均不同于峰对偏置。
小分子重排、加合物、电荷与噪声可能削弱质量差区分力；这是预登记反证风险。

预期可证伪现象是完整验证目标相对最强错误候选的间隔与parent命中保留改善，而非仅训练loss下降。
正式验证结果否定“该配方足以改善整体检索”的预测。配对验证诊断中Top-1新增1,116、
丢失2,311，受控尺度下平均目标间隔下降0.01444058，未出现预期改善；不能据此锁定唯一
退步原因或断言所有关系建模无效。不叠加扩峰、负例或分子塔改造来解释本次对照。
本批停止无新增证据的同方向扫描，第二项正式机制延后，理由见[批次决定](analysis/a34_completion_20261016.md)。

## Parent、初始化与关键参数

绑定已独立审计并晋升的[A12 epoch22](attempt_12.md)，checkpoint SHA为
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
A34从随机初始化训练seed42；A12权重仅用于本轮fresh完整验证，不作续训。
新分支使用隔离CPU RNG seed34042，head投影权重/bias零初始化，保持A12共享层初始化与
外部随机状态；这是本地适配，不称为原论文整套复现。

继承A12：谱图4层512维、16头、FFN512；GINE4层128维/dropout0.2，共同空间512维；
batch128、Mass block32、最多16个自然二维负身份、候选CE权重2、双向多正例批内目标；
AdamW lr/weight decay均1e-4、clip1、tau0.07；max100/cosine100/patience5。
原增强保持谱图概率0.5、峰删除上限0.2/强度阈值0.3、强度扰动0.15、node drop0.1、
edge mask0.1/`independent_rows`。完整train194,119，有效val19,423；
既定六项验证排除[7686,7687,7688,8464,8465,8466]不变。

偏置为`softmax(QK^T/sqrt(d)+g_layer(MLP(Fourier(m_i-m_j))))`。
Fourier128维、共享MLP128→128→64，中间一次SiLU，各层64→16 head投影；
波长0.001至10000、等比波长、先sin后cos，与固定作者实现运算顺序核对。
保留100 token预算，展开前检查max_tokens100/max_batch_size128，超限拒绝、不截断。
不修改SpecEmbedding谱图侧预训练共享结构，不加入FiLM或辅助loss。
严格配置与checkpoint保存全部构造字段；小型数值、padding、梯度和重建测试通过只证明实现可用。

## 资源、缓存与实际成本

[启动预算及保护验收](docs/unprivileged_memory_protection_zh.md)集中记录全部准备、完整step、
验证编码、保存重载、worker缓存压力、并发预算和真实回执。
用户接受的无管理员组合保护覆盖受管进程树，不等价于cgroup总RAM硬限；
main DATA32 GiB/worker8 GiB、任务RSS停止48 GiB、主机MemAvailable下限321 GiB，
启动瞬态按worker继承main限额计入。正式03只用物理GPU0/显式cuda:0，
空闲显存20,000 MiB、连续120秒、派发前复查；未恢复双卡训练。

| 范围 | 启动前预算/依据 | 正式03实际 |
|---|---|---|
| 训练RAM | 16–32 GiB；完整worker/缓存压力测量 | 进程树采样RSS峰值20.18 GiB，低频PSS7.11 GiB |
| 训练VRAM | 8–16 GiB；完整step与压力形状 | allocated/reserved峰值6.11/7.00 GiB |
| 训练时间 | 每完整轮650–1,500秒；100轮含核验19–44小时，early stopping不保证 | 10轮后早停；GPU守卫墙钟6,191.144秒（约1小时43分），轮内总计5,992.715秒 |
| CPU独立完成审计 | RAM8–24 GiB、0 GPU、3–30分钟 | 283.358秒，RSS约3.60 GiB，退出0/清理通过 |
| 完整分组测试 | 单项RAM8–24 GiB、VRAM3–6 GiB、保守3–30分钟；队列未知 | 两模型共15阶段守卫墙钟之和1,110.889秒，含四次准入；RSS最大3.912 GiB，A34显存allocated/reserved最大2.12/3.38 GiB |

RSS按进程树求和可能重复计共享页，PSS低频采样不是无遗漏峰值；allocator读数也不等于整卡实际占用。
GPU守卫登记120个worker，全部退出，保护与清理通过。首次单卡完整阶段验收不能自动授权更高并发。

正式03源码冻结R10 `9c47d158b38fba915080fe22c7e320d014d33162`；不编辑活跃源码或共享环境。
与R9的科学计算文件逐字节等价，仅保护器和存储路径等变化。
固定输入、图缓存只读复用须指纹一致；模型/embedding/日志/runtime独立，构造参数变更必须重新绑定或重建缓存。

必要基础设施说明：正式02在worker退出边界因/proc Vm字段组缺失被守卫终止，未达RSS止损线，
没有证据将其判作OOM。全部旧工件保留；修复只对同PID/starttime的全字段缺失作有界退出过渡检查，
持续异常失败关闭，37项回归及真实32小worker验收通过。正式03是新目录随机重跑同一A34，
不是新模型attempt，也未续训部分best。其他入口修复和回执集中于保护文档，不保留逐轮流水账。

同A12权重的两次fresh编码曾有float32近并列漂移：最大分数差约3.58×10⁻⁷，
27条Top-1翻转均在该量级；完整分数CPU重放与输入指纹一致。保留正式03fresh对照和
既定排序/晋升规则，不挑选有利baseline，不将漂移当新模型收益；当前退步远大于该量级。

## 冻结后的完整测试与分组评价

只用冻结的A12/A34 checkpoint，同一R10 evaluator、17,556条官方test清单、
各自完整Mass/Formula候选、二维身份及去重/并列规则。保留全部查询分母和失败原因，
simulation9954条、非simulation、原始CE已知/缺失×加合物交叉组、仪器缺失及足量仪器组均报告；
不依赖CE的模型不能因CE缺失计失败。原始条件与实际模型输入及来源分别保留。

本批测试采用分子batch512/谱图batch128/workers0，两模型共用；正式验证为1024/128/workers4。
该推理执行设置差异不改变训练或候选协议，近并列可能有数值敏感性，不混用旧A12评价器结果。
完整预测、CPU重放审计、汇总和配对比较已完成，四份预测均17,556条、失败0、目标覆盖100%。
完整test的Mass Top-1为A12 15.5275%→A34 9.7289%，Formula为12.8161%→10.9193%；
完整Top-k/MRR、所有固定组、逐query和成本集中于[批次交付](analysis/a34_completion_20261016.md)，不重复抄录。
主要群体均退步，局部较深排名改善不改变冻结决定，不能据test子集选择模型或CE策略。
验证集反复用于模型选择且仅seed42，本次结果不支持统计显著性、泛化保证或SOTA结论。

## 集中工件入口

下列资源审计根简称为
`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/`。

| 内容 | 实际路径 |
|---|---|
| 正式03运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a34_20261015_r10_topk256/` |
| 固定源码 | `/data1/zyl/repos/SpecEmbedding-memory-guard-20261015-r10/` |
| 独立runtime | `/data1/zyl/SpecEmbedding/rt/a34_pairwise_20261015_r10/` |
| 输入、命令与配置 | 运行根`inputs_and_commands.json`、`runtime_params.yaml`、`cpu_leaf_receipts/` |
| 同一选中权重与选优 | 运行根`alignment42_topk256/{alignment_selection.json,best_model_stage2.pth}` |
| fresh parent | 运行根`baseline_validation/{metrics.json,baseline_epoch000.pt}` |
| 完整轨迹与资源 | 运行根`alignment42_topk256/{align_train.log,resources/,validation_retrieval/}` |
| 分阶段终态汇编 | 运行根`status.json.leaf_execution_provenance`；不是原monolithic runner记录，不表示晋升或test完成 |
| 独立验证审计 | 资源审计根`completion_validation_01/receipt.json`；SHA `d4cbaa803495447f8df1703cc906b19a0e2a234712a6ca4a241a657711045cd1` |
| 完整阶段保护 | 资源审计根`formal_alignment42_guard_03/receipt.json`、`formal_cpu_audit_alignment_guard_03/receipt.json`、`validation_audit_guard_01/receipt.json` |
| 旧失败与修复验收 | 资源审计根`formal_alignment42_guard_02/`、`proc_exit_acceptance_guard_01/`；其他回执见保护文档 |
| baseline数值漂移诊断 | 资源审计根`baseline_drift_diagnostic_01/report.json`及`baseline_drift_guard_01/receipt.json` |
| 最终决定/测试冻结 | `/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/metadata/{decision.json,selection_freeze.json,params_workers0.yaml}` |
| 决定SHA | `b09138c3a90788a5ccd91112218d4cd53c4b74bac0682842f1e485eb3fa0c51b` |
| 分组测试只读输入/图 | `/data1/zyl/SpecEmbedding/evaluations/grouped_a34_20261014/{inputs,graph_cache}/{mass,formula}/`；全量审计完成 |
| 完整分组结果及逐query | `/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/`；两份`summaries/`及`comparison/paired_changes.json`完成 |
| 配对验证间隔诊断 | 资源审计根`paired_selected_diagnostic_01/{summary.json,per_query.jsonl,receipt.json,wrapper_receipt.json}`；完成 |
