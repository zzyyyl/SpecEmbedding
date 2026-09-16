# A31：完整A12权重的普通续训对照

## 当前状态与假设

状态：**已单次派发，等待GPU进行fresh parent评价，未启动正式训练，暂无最终结果**。
本项与[A32](attempt_32.md)组成一个最多两项的受控批次，集中依据及冻结机制见
[持续方法筛选记录](analysis/research_queue_20260916.md#a31a32受控批次)。

唯一主要假设：从已选中的A12完整权重重新建立优化器继续训练，本身可能改变完整
验证检索表现。必须测量这一作用，才能判断A32新增教师指导是否有独立价值。
这是必要的训练对照，不是已有证据证明“多训练必然更好”。A18已显示训练上限与
余弦周期会产生指标取舍，因此不把任何续训收益自动归因于蒸馏。

C1固定分数诊断与独立复核支持A12/A22的表示互补，但没有训练新的模型，也不证明
普通续训能够获得组合收益。外部Hinton原文§2及Menon原文§4.3/Table1仅提供蒸馏
机制依据；本控制项用于隔离该机制，原文版本、链接和差异集中于上述记录。

## Parent、初始化与固定配置

Parent及初始化均为已审计A12 epoch22完整双塔checkpoint，SHA256
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`；
selection SHA为`28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af`。
严格加载全部参数后重新建立AdamW与余弦调度器；原工件没有可恢复的optimizer状态。
这属于权重续训，不是随机初始化、谱图侧预训练或原优化器轨迹的无缝恢复。
不冻结任何塔，不触发原谱图预训练的stage1路径。

保持原512维双塔、plain GINE、谱图Transformer、双向多正例softmax、候选CE权重2、
均匀最多16个自然负身份、batch128、质量block32和原谱图/分子图增强。
AdamW lr/weight_decay均1e-4，最多100轮、余弦T_max100、patience5、全局裁剪1、seed42。
这是A31/A32相同的预算上限及停止规则，不保证实际停止轮数或耗时相同。
教师项显式禁用，不查教师分数，不引入额外采样、模型参数或模型forward。

使用MassSpecGym v1.5完整train194,119和有效val19,423，保留排除索引
`[7686,7687,7688,8464,8465,8466]`，Mass最多256自然候选、二维身份、无forcing。
不改变划分，不读取test选择设置，不增加外部训练数据或未知来源权重。

## 预登记诊断、反证与验收

初始化检查须证明全部state严格匹配parent、优化器状态为空、模型参数可训练，且两项
相同seed/config下的初始化及普通计算路径一致。完整训练计数、原采样、验证排名及
checkpoint选优规则不变；仅实现测试通过不能视为续训收益。

机制预测：若单纯重启优化过程已经改善检索，A31相对本轮fresh A12应出现收益；若
未改善或出现超容差取舍，则削弱普通续训的实用性，但不据此提前宣告A32无效。
与A32比较前先完成两项各自的同checkpoint审计，不使用中途最佳或拼接epoch指标。

完整验证Top-1优先、MRR破同分选择唯一checkpoint。沿用原晋升标准：至少一个Top-k
提高超过0.2个百分点，所有Top-1/5/10/20退步不超过0.2个百分点、MRR退步不超过
0.002；对照使用本次重新编码的A12。完整计数、原轨迹、配置/输入指纹和选优绑定
审计通过后才记录决定。A31未晋升仍保留完整权重与轨迹作为A32控制，不自动重试。

冻结验证选择与决定后，保留模型，完成官方test17,556条Mass/Formula及全部既定
测量条件分组评价；测试只报告，不反向决定设置。单seed和反复验证选模的边界保留。

## 缓存、资源与工件入口

token、规范图和自然候选构造不变，指纹一致后只读复用；新的embedding、checkpoint、
训练日志及runtime隔离。原A12和活跃固定源码不改；构造参数变化时停用旧缓存。
模型计算量不变，历史A12累计逐轮约5.28小时只作排期参考；续训早停和GPU竞争使实际
成本未知，完成后报告resources实测值，不预先承诺提速或收益。

GPU0/1各最多一个项目阶段，空闲至少10,000 MiB，利用率只记录，30秒轮询、连续
120秒及最终复查，使用已有共享占用锁。独立固定源码、配置、输出和runtime；不在CPU
做真实数据模型forward或训练，不叠加监测器、不覆盖失败工件或自动重试。

固定源码为`352822f6a60025ffae26c7892fdb3c61a3fcab76`。完整输入预检、A12全部权重
严格加载及空优化器审计通过；数据与验证候选导入已完成，当前`baseline_validation`
阶段为`waiting_gpu`。队列使用已有共享锁同时等待物理GPU0/1，每个GPU阶段重新准入。
排队与初始化审计不代表模型训练完成或检索改善。

审计根的`implementation_acceptance.json`、`input_acceptance/report.json`、
`formal_preflight/exit_code.txt`及`dispatch/request.json`保存实现、输入与派发证据；
实际状态见运行根`status.json`和审计根`dispatch/start.json`、`dispatch/exit.json`。
下列运行根、源码、输入和准备回执已建立；checkpoint、最终指标与完成决定尚未生成。

| 内容 | 工件入口 |
| --- | --- |
| 运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a31_20260916_topk256/` |
| 审计与决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a31_continuation_20260916/`，其下`decision.json` |
| 固定源码 | `/data1/zyl/repos/SpecEmbedding-a31-continuation-20260916/` |
| 私有runtime | `/data1/zyl/SpecEmbedding/rt/a31/` |
| 选优、日志、资源 | 运行根`alignment42_topk256/alignment_selection.json`、`align_train.log`、`resources/` |
| fresh parent、输入、完成审计 | 运行根`baseline_validation/metrics.json`、`inputs_and_commands.json`、`optimization_audit.json` |
