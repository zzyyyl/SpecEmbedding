# A07：谱图侧有符号母离子差值残差

## 最佳结果与决定

状态：**已完成，未晋升**。训练共 21 轮，按原 patience5 早停；既定 Top-1 优先、MRR 次序选优选中 epoch16。完整训练及独立完成审计均通过。

以下为 MassSpecGym v1.5、Mass 自然候选、seed42、19,423 条有效验证 query 的二维身份结果。
各指标来自同一选中 checkpoint；比较值取本次运行重新编码的 A04，不混用其他运行的对照值。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮 A04 对照 | 17.1446 | 39.7879 | 53.0762 | 66.7611 | 0.286658 |
| A07 选中模型（epoch16） | 16.4753 | 38.7685 | 51.8715 | 63.9757 | 0.278376 |

各项指标均低于 A04，全部保留候选未通过晋升标准；保留 A04，不继承本轮差值分支。
独立审计覆盖全轮样本、自然负例重放、保存排名、选优及权重关联；晋升沿用各 Top-k 0.2 个百分点、MRR 0.002 的原容差与整体改善规则。这是单 seed 验证结果，未运行 test，不作普遍有效性或 SOTA 结论。

## 假设与Parent

给峰表示增加 `precursor_mz - fragment_mz` 残差，检验显式相对 m/z 信息能否帮助结构检索；
原 Transformer、池化和双塔相似度路径保持不变。研究背景见
[研究索引 R06](analysis/massspecgym_optimization.md#r06双塔框架下借鉴glacier与近期语言模型组件)。
A06 全量审计后未晋升，因此实际 parent 为 A04，沿用 GINE；训练从随机初始化开始，
parent 权重只用于比较，未同时加入 Q/K 归一化、门控或更大负例预算。

## 模型与固定参数

新增分支为64维sin/cos Fourier特征加1维母离子角色标记，经`65 → 128 → 512`的GELU
MLP后残差相加。波长对数均匀覆盖0.01至10,000 m/z单位，末层零初始化；默认512维峰
表示下增加74,496参数，不增加Transformer层或两两峰注意力矩阵。该数值是构造结果，
不是实测GPU开销。零残差只保证同权重谱图塔初始输出一致，不保证整个双塔的初始化RNG
逐位一致，也不保证收敛更好。实现见[组件说明](docs/precursor_delta_encoder_zh.md)。

保留负差值，不取绝对值、不裁零、不删除峰；它是m/z差值，不能未经电荷/加合物换算
称为中性质量损失。token0母离子与同m/z碎片用角色标记区分，padding不进入注意力或池化。
SpecEmbedding质谱预训练共享结构不改，下游组件使用独立构造配置。

| 条件 | A07设置 |
| --- | --- |
| 核心方法 | 独立双塔映射到共享嵌入空间，对比学习，按归一化嵌入相似度排序 |
| 数据与seed | MassSpecGym v1.5，seed42，完整194,119条训练；既定排除后的19,423条验证 |
| 分子塔 | 继承已审计A04的GINE |
| 训练 | 继承parent的batch128、质量block32、学习率1e-4、weight decay1e-4、温度及调度 |
| 监督 | 保留双向in-batch对比及最多16个不同二维自然负例、候选CE权重1 |
| 谱图增强 | 继承parent；不同时改峰删除、强度扰动或tokenizer |
| 训练长度 | 原100轮上限、patience5、Top-1优先及MRR次序选优，保留Top-k Pareto候选 |
| 候选/评价 | 完整自然候选、二维身份、无forcing；每轮完整重编码；优化只用验证集 |
| 资源 | 显式cuda:0，由物理GPU0/1择一映射；现授权门槛10,000 MiB、不限利用率、连续120秒 |

本轮不同时加入QK归一化、门控注意力或更大负例预算；这些保留在[研究索引R06](analysis/massspecgym_optimization.md#r06双塔框架下借鉴glacier与近期语言模型组件)，用于后续独立尝试。

## 缓存与验收

tokenizer、谱图增强、候选身份与规范分子图不变，核验来源后复用固定输入；
学习 embedding 随当前权重重新编码。新工件经外部存储入口写入项目数据根，
不更改仍被其他任务引用的缓存。

组件检查覆盖负差值、母离子角色、padding、碎片排列、梯度和严格重载；
最终配置在 A06 完成审计后绑定 A04，真实全量输入预检及单次派发核验通过。
完成审计重算全部保存排名、全 query/负例重放、选优及权重，全部保留候选均按原容差检查。
固定训练源码36e1b0c，历史准备的条件分支不作为额外模型结果。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a07_20260910_topk256/`。以下相对路径均以该根为基准：

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整指标轨迹及 checkpoint 指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的 parent 指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数与自然负例重放证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 输入、阶段命令与终态 | `inputs_and_commands.json`、`status.json` |

固定训练源码：`36e1b0c`。独立完成审计：
[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a07_20260910/receipt.json)，另行复核见同目录 `verification.json`。

完整逐轮信息保留在上述工件中；本卡只展示选中结果。历史准备、修复与指纹清单见
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
