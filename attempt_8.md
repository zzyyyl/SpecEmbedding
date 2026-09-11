# A08：谱图注意力Q/K归一化

## 最佳结果与决定

状态：**已完成，未晋升**。训练共 27 轮，按原 patience5 早停；既定 Top-1 优先、MRR 次序选优选中 epoch22。完整训练及独立完成审计均通过。

以下为 MassSpecGym v1.5、Mass 自然候选、seed42、19,423 条有效验证 query 的二维身份结果。
各指标来自同一选中 checkpoint；比较值取本次运行重新编码的 A04，不混用其他运行的对照值。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮 A04 对照 | 17.1446 | 39.7982 | 53.1174 | 66.7611 | 0.286688 |
| A08 选中模型（epoch22） | 16.2951 | 40.9669 | 53.7867 | 65.7262 | 0.286359 |

Top-5/10 改善，但 Top-1/20 下降，MRR 差异在原容差内；全部保留候选均未达整体晋升标准，保留 A04。
独立审计覆盖全轮样本、自然负例重放、保存排名、选优及权重关联；晋升沿用各 Top-k 0.2 个百分点、MRR 0.002 的原容差与整体改善规则。这是单 seed 验证结果，未运行 test，不作普遍有效性或 SOTA 结论。

## 假设与依据

唯一改动是在谱图 Transformer 的 Q/K 投影后按每头特征维做 RMSNorm，再计算原缩放点积注意力。
约束幅值可能改善训练稳定性，但没有本地证据证明原模型存在注意力饱和，不能预设检索收益。

## 依据与实现范围

[Qwen3 Technical Report](https://arxiv.org/html/2505.09388v1)第2节描述QK-Norm用于训练稳定性；
[Transformers的Qwen3实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
对Q/K投影结果按head dimension做RMSNorm。本轮只借鉴这一局部构造，不整体复制其语言
模型结构，也不将外部语言任务收益写成质谱证据。
组件实现和兼容边界见[说明](docs/qk_norm_encoder_zh.md)；版本化原论文已下载至用户指定
论文目录，来源与SHA集中于阶段计划第10节。

本轮设置为`qk_norm: {eps: 0.000001}`，每层Q和K各有一个head_dim大小的可学习缩放
向量，同层各头共享，初值为1；保留原`1/sqrt(head_dim)`缩放。当前512维、16头、4层
增加256个参数，属于构造预算，实测资源见原始记录。不同时加入门控、RoPE、GQA、
SwiGLU、不同分子塔或新的损失。SpecEmbedding预训练源码和默认构造路径不改，仅为新
下游实例显式启用，完整模型配置进入selection和checkpoint来源校验。

实现须检查训练、eval和`inference_mode`都执行同一Q/K归一化，避免框架推理快路径跳过
自定义层；padding仍排除，保留双向注意力和碎片排列语义。新模块可与A07差值分支组合，
是否继承该分支由A07完整审计决定，不在同一尝试里同时加入两个未经晋升的改动。

## Parent、参数与缓存

A07 完成审计后未晋升，实际 parent 为 A04；训练从随机初始化开始，parent checkpoint 仅作比较。
继承 GINE、batch128、质量block32、学习率与weight decay均1e-4、原温度/调度与图谱增强、
CE16/权重1、100轮上限和patience5。固定v1.5 Mass、seed42、194,119条train和19,423条
有效val，保留既定6条排除；二维身份、无forcing、完整验证选优及Pareto规则不变。

Q/K归一化不改变固定输入，核验来源后复用token、图及候选缓存；学习embedding每轮重编码。
新工件和临时数据使用外部存储；GPU0/1择一映射显式cuda:0，准入仍为10,000 MiB、
利用率仅记录、30秒轮询及连续120秒，不把显存可用视为算力独占。

## 验收与衔接修复

组件检查覆盖独立注意力公式、训练/推理一致性、掩码与排列、两塔/归一化梯度、默认权重/RNG
兼容及严格重载；真实全量预检与最终完成审计通过。最终保留候选整体未达标，
不因部分Top-k改善而改变原晋升规则。

派发前修复了 `queue.py` 遮蔽标准库，以及CPU导入阶段没有 `command` 字段时的错误检查；
仅允许明确的CPU导入阶段保留source/output清单，其余异常仍拒绝。替换队列时旧队列尚未
派发模型，训练源码与模型配置未改变，单次锁和失败记录保留，不计新增模型尝试。
记录见[r2准备](/data1/zyl/SpecEmbedding/audits/optimization_a08_successor_queue_20260910_r2/)及
[r3替代队列](/data1/zyl/SpecEmbedding/audits/optimization_a08_successor_queue_20260910_r3/)。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a08_20260910_topk256/`。以下相对路径均以该根为基准：

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整指标轨迹及 checkpoint 指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的 parent 指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数与自然负例重放证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 输入、阶段命令与终态 | `inputs_and_commands.json`、`status.json` |

固定训练源码：`9c2839e`。独立完成审计：
[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a08_20260910/receipt.json)，另行复核见同目录 `verification.json`。

完整逐轮信息保留在上述工件中；本卡只展示选中结果。历史准备、修复与指纹清单见
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
