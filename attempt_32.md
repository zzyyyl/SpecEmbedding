# A32：固定互补教师指导单个双塔

## 当前状态与主要假设

状态：**完整教师编码、真实输入验收及正式预检已通过，正式队列已单次派发；尚未完成训练与最终审计，暂无最终结果**。
本项与[A31普通续训](attempt_31.md)组成最多两项的受控批次，完整原文、竞争性解释、
C1诊断和冻结机制集中于[研究记录](analysis/research_queue_20260916.md#a31a32受控批次)。

唯一主要假设：在真实标签监督外，学习固定A12/A22组合对自然候选的相对分数分布，
可能把部分互补信息保留到单个原512维双塔。C1的同query完整验证五项指标改善提供
本地执行依据；它是两个现有模型的分数诊断，不是本项结果，也不能保证单模型能压缩
全部收益。A22未晋升且从头训练，不能将互补解释为A22遗忘A12或单模型容量不足。

原文Hinton§1–2/§4提供ensemble-to-single、soft/hard监督及温度补偿的先例；Menon
§4.3/Table1提供双塔检索softmax蒸馏旁证。其分类/语音或文本cross-attention教师与
本地谱图—分子双塔不同。本项不声称复现整篇论文，也不引入交叉编码器或新负例策略。

## 初始化、教师与固定目标

学生与A31从同一已审计A12 epoch22完整权重开始；checkpoint SHA256
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`，
selection SHA`28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af`。
严格加载全部参数后重建优化器；不冻结塔，不恢复旧optimizer，不走谱图预训练stage1。

教师固定为A12 epoch22与A22 epoch28的raw cosine等权均值；A22 checkpoint SHA为
`7141e5f95ff2f184f33d582d0f44d8168c9f76045c1c4a06acf932251ef2aecf`。
只生成完整train教师分数；不使用验证/测试标签生成训练目标。A12的D33分数可复用，
A22必须补编码选中的epoch28，禁止用source epoch25的历史刷新缓存替代。

对每query当前hard CE使用的同一个正例及至多16个自然负身份：

```text
c_teacher = (c_A12 + c_A22) / 2
p_teacher = softmax(c_teacher / 0.14)
p_student = softmax(c_student / 0.14)
L = L_inbatch + 2 * L_candidate_CE + 0.5 * 2^2 * mean_query KL(p_teacher || p_student)
```

固定cosine温度基准0.07、蒸馏T=2、权重0.5，不扫描；原hard CE的学习scale不变。
教师detached，学生cosine复用本批已编码的谱图/正负分子，不额外forward。
按原始query和source position精确查表，正例由positive mask定位，不硬编码列0，
不合并同身份候选取最大值、不forcing。变长池保留全部query分母；只有正例时KL为0。
教师使用规范输入，学生保持原训练增强；该视图差异可能造成指导冲突，是待检验风险。

除新增此项外，完全继承A31的seed42、batch128、质量block32、候选CE权重2、均匀16
负身份、原增强、AdamW lr/weight_decay均1e-4、100轮上限/T_max100、patience5和裁剪1。
完整train194,119、有效val19,423和六条既定排除不变；Mass自然候选、二维身份和原
验证排名规则不变。推理只有一个原双塔及512维cosine，不需要教师、不增加模型参数。

## 预登记诊断、反证与验收

启动前核验两张教师矩阵的checkpoint/source/config、完整query顺序、candidate metadata、
graph manifest、source positions、有效mask及SHA；缺失、错位、非finite或版本不符
即停止，不降级为另一教师。实现用独立KL/梯度oracle、变长归约、教师不反传、禁用
路径一致和strict初始化测试；静态与输入检查不证明模型收益。

训练保存每轮KD项和同一原始batch分项，首批保存足够的cosine/query/source绑定以独立
复算。机制预测是学生向教师分布靠近，且完整验证收益不以深层排名超容差退步为代价。
KL下降只是辅助证据；若相对普通续训没有检索收益，不能称教师成功，即使超过旧A12。
若KD未下降或出现非finite，先区分绑定/实现故障与训练冲突；不自动扫温度/权重。

两项均完成后，复用相同query/candidate/evaluator的完整验证排名进行A32/A31配对比较，
报告Top-1/5/10/20、MRR及命中获得/丢失。预登记教师实用性标准为：相对A31 Top-1
提高超过0.2个百分点，其余Top-k退步不超过0.2个百分点且MRR退步不超过0.002。
此标准用于判断教师价值，不替代既定相对fresh A12的晋升规则。

checkpoint仍完整验证Top-1优先、MRR破同分。相对本轮fresh A12至少一个Top-k增加
超过0.2个百分点，所有Top-k退步不超过0.2个百分点、MRR退步不超过0.002，且完整
训练/选优/输入审计通过才进入晋升复核。分别回答是否胜过A12、是否胜过普通续训；
不得按两个epoch拼接指标或放宽门槛。失败停止本固定变体，不泛化为蒸馏无效。

选择与决定冻结后，保留权重并补测完整官方test17,556条Mass/Formula及全部既定
条件分组，测试不参与下一设置选择；单seed和反复验证选模限制保留。

## 缓存、资源与工件入口

规范token/图/候选只读复用；教师分数为两个固定checkpoint专属工件，更新任何教师
或构造参数时必须重新校验并停用不匹配缓存。两张194119×256 float32分数各约0.199 GB，
按当前小候选池查表，不增加学生图编码量。A22需一次全train GPU编码，D33历史约10
分钟只作量级参考，包含数百万候选分子；实际成本和CPU准备另记录，保留全部输出银行。
训练速度与显存开销须实测，不把查表开销小写成实测加速。

使用与A31相同GPU准入和共享锁；CPU审计可并行，GPU0/1各最多一个项目阶段。
A32必须等待选中教师完整分数审计通过；A31不依赖该分数，可在独立资源上先执行。
不改活跃源码或配置，不做真实数据CPU神经forward，不覆盖目录/自动重试。

A22教师编码使用独立固定源码`c1da0c8229a349e586362d931df4024fdbc34821`，
完整CPU输入预检已覆盖194,119条训练query及5,711,753个候选分子，没有模型forward。
原编码任务因多进程通信`AF_UNIX path too long`卡住，经身份核验后已定向停止；
原日志、工件和锁保留，停止回执为下列教师审计根的`recovery_stop.json`。
修复仅涉及独立runtime和输出路径，不改变checkpoint、候选、编码参数或worker数；
主机Unix socket测试及完整输入绑定通过后，已使用原显存准入和共享锁重新单次派发。
恢复编码已正常退出，完整覆盖194,119条训练query、5,711,753个候选分子及49,126,117个
有效候选分数；输入与源码指纹前后一致。两套教师的矩阵绑定、配置派生、公共loader
与完整输入验收均已完成，正式队列在此基础上派发。
教师准备与队列工件集中于
`/data1/zyl/SpecEmbedding/audits/a32_teacher_candidate_refresh_20260916/`：
`teacher_binding.json`、`gpu_preflight/receipt.json`、`ops/acceptance.json`、
`ops/controller_request.json`和`dispatch/start.json`；终态见`dispatch/exit.json`。
原预定教师结果`teacher_queue/measurement/measurement.json`未生成，不复用部分编码工件。
当前恢复根为`/data1/zyl/SpecEmbedding/audits/a32_teacher_candidate_refresh_20260916_r1/`，
使用短runtime`/data1/zyl/SpecEmbedding/rt/a32t1/`；其下`ops/recovery_acceptance.json`、
`ops/actual_launch.json`、`dispatch/exit.json`及`teacher_queue/measurement/measurement.json`
分别保存修复验收、实际派发和后续终态证据。

续训/蒸馏实现已提交`352822f6a60025ffae26c7892fdb3c61a3fcab76`。
后续矩阵绑定与A32配置派生脚本、命令及检查回执集中于
`/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/a32_preparation_v2/preparation.json`。
已执行的构建命令见同一审计根的`a32_recovery_handoff.json`，显式绑定r1教师测量路径。
准备脚本已修正变长自然候选的填充校验，并通过真实A12训练分数的只读复核；旧版及
拒绝原因保留在该回执引用中。此修复没有改变候选池或训练计算路径。
真实teacher manifest已生成于该审计根`a32_teacher_manifest.json`，配置位于下表正式
审计根`params.yaml`；构建回执及退出证据见`a32_manifest_build_control/`。构建成功
不替代真实矩阵的公共loader、完整输入与来源审计；这些CPU验收及正式预检现均已通过。
派发前校验曾发现队列adapter读取的manifest绑定字段与真实预检格式不符，原
adapter/request保留且未派发。修正版严格校验两个蒸馏回执及inputs中的同一manifest
路径和SHA，经真实输入验收后使用独立`dispatch_v2/`单次派发；训练源码、配置及教师
均未改变。原问题、修复与验收集中于正式审计根`ops_v2/root_acceptance.json`。
正式派发模板和CPU输入验收入口归档于同一审计根的
`a32_dispatch_preparation/preparation.json`保存原准备模板；实际绑定采用正式审计根
`dispatch_v2/request.json`，实际启动和终态分别见`dispatch_v2/start.json`、`exit.json`。
公共loader、完整来源链及parent初始化验收通过后才派发；进程启动不代表训练或审计完成。

下表独立源码已固定于上述实现commit；正式配置已生成，输入验收与预检日志分别位于
审计根`input_acceptance_control/`、`formal_preflight/`，验收结果见`input_acceptance/report.json`。
正式队列回执位于`ops_v2/actual_launch.json`；以下入口的完整性与最终指标仍待完成审计，
不能把准备产物写成训练结果。真实教师指纹保存在manifest和构建回执。

| 内容 | 预定入口 |
| --- | --- |
| 运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a32_20260916_topk256/` |
| 审计与决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a32_distillation_20260916/`，其下`decision.json` |
| 固定源码 | `/data1/zyl/repos/SpecEmbedding-a32-distillation-20260916/` |
| 私有runtime | `/data1/zyl/SpecEmbedding/rt/a32/` |
| 选优、日志、资源 | 运行根`alignment42_topk256/`下的`alignment_selection.json`、`align_train.log`、`resources/` |
| fresh parent、输入、完成审计 | 运行根`baseline_validation/metrics.json`、`inputs_and_commands.json`、`optimization_audit.json` |
