# A06：固定 Morgan 指纹与轻量分子塔

## 最佳结果与决定

状态：**已完成，未晋升**。训练共 9 轮，按原 patience5 早停；既定 Top-1 优先、MRR 次序选优选中 epoch4。完整训练及独立完成审计均通过。

以下为 MassSpecGym v1.5、Mass 自然候选、seed42、19,423 条有效验证 query 的二维身份结果。
各指标来自同一选中 checkpoint；比较值取本次运行重新编码的 A04，不混用其他运行的对照值。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮 A04 对照 | 17.1446 | 39.7982 | 53.1226 | 66.7611 | 0.286715 |
| A06 选中模型（epoch4） | 14.6064 | 29.2282 | 38.8508 | 50.9345 | 0.226722 |

检索指标均低于 A04，唯一 Pareto 候选未通过晋升标准；保留 A04。运行成本降低不足以抵消质量退步。
独立审计覆盖全轮样本、自然负例重放、保存排名、选优及权重关联；晋升沿用各 Top-k 0.2 个百分点、MRR 0.002 的原容差与整体改善规则。这是单 seed 验证结果，未运行 test，不作普遍有效性或 SOTA 结论。

## 假设与Parent

以已审计 A04 为 parent，将 GINE 替换为固定 Morgan 位向量上的轻量 MLP，
检验固定结构特征能否改善检索并减少重复构图与消息传递开销。
A05 未晋升，故没有继承 batch256。A04 四种完整验证输入对照及独立排名复核已满足启动依赖，
见[优化索引 D17](analysis/massspecgym_optimization.md)。

## 模型与固定条件

Morgan radius2、2048位、无手性；输入保持D11完整源分子索引及二维标签，不因指纹相等合并
候选。分子塔为2048→512→128，隐藏层使用LayerNorm、ReLU、dropout0.2；其后沿用原
分子投影头。质谱塔、两侧投影维度及余弦打分保持原方案，SpecEmbedding预训练结构不改。

从随机初始化训练；seed42、完整194,119条训练谱图、既定验证排除和19,423条有效验证
query保持不变。batch、学习率、温度、优化器、早停、质量分组及候选损失继承最终确认
parent，不在本轮同时增大负例数、改学习率或增加指纹BCE辅助项。A05完成审计后未晋升，
唯一parent仍为A04：batch128、学习率1e-4、原温度/质量分组及候选监督；选择记录见阶段计划。

输入改为固定指纹后，分子图的节点/边随机扰动不再适用，配置必须显式设为0；不能静默忽略
非零图增强配置。谱图增强仍走原公共实现；随机调用数量变化可能改变后续增强实现，不能
宣称与GINE方案每次随机增强完全一致。固定指纹与分子表示替换作为同一模型改动整体评价。

已完成的A04/A05均包含候选监督，沿用最多16个不同二维自然负例和原损失权重1；
负例经当前分子MLP参与反向传播，同时保留原双向in-batch监督。本轮负例预算保持16，不混入后续预算诊断或其他尝试的设置。

## 输入、验收与资源

固定指纹构建与独立位值审计见[优化索引 D11/D12](analysis/massspecgym_optimization.md)；
训练/验证输入分别覆盖5,711,753/827,600个分子。输入使用按需解包，
各 checkpoint 重新编码全部验证分子；不复用学习 embedding，不因指纹碰撞合并二维标签。
固定输入、运行缓存及新工件使用外部项目存储根，来源与完整模型配置绑定到选优和审计。

准备检查覆盖两塔及负例梯度、多进程读取、重新编码、无正例 query 分母、严格重载、
完整 query/负例重放及配置错配拒绝。正式审计通过后仍按原整体改善规则决定是否晋升。
实测整轮平均3.18分钟，本进程 PyTorch allocated 峰值约1.64 GiB；
不包含首次准备、GPU排队及独立审计，不作为与 A04 的受控加速倍数。

## 运行前修复

有效模型结果仅来自 r3。r1/r2 均在首次 GPU 阶段前停止，属于基础设施修复，不计为失败模型。
原完成检查错误地要求指纹训练与 GINE parent 使用同一验证图缓存；修复后分别校验各自合法输入，
运行配置语义保持一致。固定版本为65eecfc，开发提交为2e9ea2a。
随后按已授权的显存准入调整重新准备 r3，相关
[修复准备](/data1/zyl/SpecEmbedding/audits/optimization_a06_r2_preparation_20260910/)、
[准入变更记录](/data1/zyl/SpecEmbedding/audits/optimization_a06_resource_gate_change_20260910/)及
[r3 最终准备](/data1/zyl/SpecEmbedding/audits/optimization_a06_r3_preparation_20260910/)保留。
A04/A06 命中交集诊断见[优化索引 D21](analysis/massspecgym_optimization.md#d21a04与a06完整验证排名的交集诊断)，不据此认定融合有效。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a06_20260910_r3_topk256/`。以下相对路径均以该根为基准：

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整指标轨迹及 checkpoint 指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的 parent 指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数与自然负例重放证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 输入、阶段命令与终态 | `inputs_and_commands.json`、`status.json` |

固定训练源码：`65eecfc`。独立完成审计：
[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a06_r3_20260910/receipt.json)，另行复核见同目录 `verification.json`。

完整逐轮信息保留在上述工件中；本卡只展示选中结果。历史准备、修复与指纹清单见
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
