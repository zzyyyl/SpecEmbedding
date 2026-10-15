# 实验证据索引

本目录包含不同阶段的实验与审计。下列范围以原始命令、cache/checkpoint 和 manifest 为准；
目录名中的 full、formal、canonical 或报告生成时的“当前”不代表新版全训练集协议。

| 系列 | 协议与用途 | 来源 |
| --- | --- | --- |
| 2026-10-16 受保护单卡优化批次 | A34全量训练、独立验证审计、冻结决定、完整分组测试及配对诊断完成，未晋升；第二机制延后 | [结果与工件交付](a34_completion_20261016.md)、[A34](../attempt_34.md)、[OOM恢复边界](host_oom_recovery_20261001.md) |
| v1.5 全量迁移 | 原矩阵已按用户要求中断，已有部分全量结果；转为单 baseline 优化，论文更新暂停 | [执行计划](../docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)、[数据泄露与准确率排查报告](../docs/massspecgym_data_leakage_report_zh.md)、[身份转换修复](massspecgym_v15_inchi_fix.md) |
| v1.5 单 baseline 优化 | 全量单seed迭代中，已完成尝试和后续预登记分别记录；Top-k/MRR 的 SOTA 目标未完成 | [逐轮状态](../attempts.md)、[实验卡与决策索引](massspecgym_optimization.md) |
| 2026-09-16 持续方法筛选与 MoE | M1未通过、C1互补性通过；A31/A32验证及完整分组审计结束，均未晋升；D2/D3已复核；下一批A33小型分子Graphormer准备中、未派发 | [候选决策入口](research_queue_20260916.md)、[跨领域条件计划](cross_domain_research_20260916.md)、[MoE机制与预登记](moe_feasibility_20260916.md)、[A31](../attempt_31.md)、[A32](../attempt_32.md)、[A33](../attempt_33.md) |
| 2026-09-15 训练身份频次诊断 | 完整 train 候选损失统计及独立复核已完成；未通过本项训练筛选，未登记新模型 | [诊断、结果与决定](identity_frequency_20260915.md) |
| 2026-09-15 双塔目标与图增强批次 | A29/A30训练、验证决定和完整分组补测均已完成且未晋升；本批结束 | [竞争性假设与原文依据](pairwise_alignment_20260915.md)、[A29](../attempt_29.md)、[A30](../attempt_30.md) |
| 2026-09-12 受控优化批次 | 竞争性假设、原文检索与可证伪诊断；本批最多新增两项正式尝试 | [集中证据与决策](optimization_batch_20260912.md) |
| 2026-09-13 后续模型优化 | A23/A24验证审计、决定及固定分组补测已完成，均未晋升；A25延后；用户另授权A26条件输入，训练中 | [集中证据与决策](research_generalization_20260913.md)、[A23](../attempt_23.md)、[A24](../attempt_24.md)、[A25](../attempt_25.md)、[A26](../attempt_26.md) |
| v1.5 测量条件分组补测 | 原冻结21模型及A23/A24完整test、分组审计与原parent配对已完成；A26最终选优后的测试待执行 | [口径与交付索引](grouped_test_evaluation_v15_20260912.md) |
| Mentor 主矩阵与 relative 消融 | 36 个主运行、30 个消融；alignment 42--44，reranker 42--44；训练 cap=20,000、top-40，训练 forcing=true，val/test=false | [运行/哈希索引](../reproducibility/mentor2026_experiment_index.json)、[主矩阵](mentor2026_experiments/alignment_summary/manifest.json)、[消融](mentor2026_experiments/ablation_summary/manifest.json) |
| 无 forcing 方法 pilot | pre-overlap-clean alignment；5,000 query、3 epochs、top-256；先单 seed，再三 reranker seeds | [单 seed](transfer2026_scholargpt_method/pilot-results.md)、[第二阶段报告](transfer2026_scholargpt_review/second_stage_report.md)、[manifest](transfer2026_scholargpt_review/second_stage_manifest.json) |
| 旧 Transformer 跨 alignment | 固定旧 top-40 协议，Pointwise/Transformer 描述性对比 | [报告](transfer2026_alignment_multiseed/report.md)、[manifest](transfer2026_alignment_multiseed/analysis_manifest.json) |
| 旧 Transformer 组件消融 | alignment-42、五种组件移除，不能混作 relative 消融 | [报告](transfer2026_core_ablations/report.md)、[manifest](transfer2026_core_ablations/analysis_manifest.json) |
| top-40 身份审计 | overlap-clean alignment-42 保存 cache；exact SMILES 与二维身份的单 checkpoint 核对 | [报告](transfer2026_scholargpt_review/report.md)、[身份统计](transfer2026_scholargpt_review/identity_inventory_report.md) |
| 外部资源与新数据 | GLACIER 下载不等于推理完成；NPLIB1 数据审计不等于正式模型结果 | [GLACIER manifest](glacier_reproduction_manifest.json)、[NPLIB1 来源](../reproducibility/nplib1-data-sources.yaml) |

## 读取限制

- 2026-09-07 只读复核了 Mentor 索引的 66 条训练命令及 18 个唯一 cache：全部 top-40，
  6 个 train cache forcing=true、12 个 val/test cache=false。测试每池 17,556 query。
  全量重训已获准迁移至 v1.5，按 [执行计划](../docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md) 管理。
- 官方候选 JSON 顺序与二维身份的 full-pool 评价属于独立 pilot 的保存嵌入审计；
  不能继承给其它 alignment、top-K 或新缓存。主矩阵入口使用 local exact-target-SMILES 标签。
- manifest 冻结的报告保留原始字节，供数字与哈希追溯。旧报告称身份差异“未量化”时，是生成
  时点的边界；后续 alignment-42 top-40 审计另有报告，不据此声称其余 checkpoint 完成同样审计。
- 两种 reranker 相对各自 Base 的改善不证明 relative 的独立优势；配对方向依赖候选池、
  指标和 checkpoint。seed 汇总、query bootstrap 均按各自统计单位解释。
- 旧 Transformer 消融的六组配对是两个候选池 × 三个 reranker seeds，全部固定在 alignment-42，
  不是六次独立 alignment 重复。该说明集中于此，生成报告保持其冻结 manifest 对应的版本。
- JESTR-style cosine 是使用本地对齐嵌入的打分控制；GLMR 为 reported-only。
  cutoff 是评价截断，forward-only 测量不是部署 latency，synthetic smoke 不是科学结果。

最新执行状态与开放事项见 [项目记忆](../docs/project_memory_zh.md) 和
[投稿待办](../paper/TRANSFER_2026_PLAN.md)；本索引不复制各报告的实验表格。
