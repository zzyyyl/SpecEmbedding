# A32：固定互补教师指导单个双塔

## 结果与决定

状态：**验证审计完成，未晋升；完整分组补测与独立 CPU final review 已完成，结果仅作冻结后的描述性报告**。
按完整验证 Top-1 优先、MRR 破同分选择同一 **epoch3**；以下验证数值均来自该
checkpoint 和本轮重新编码的 fresh A12 parent，A31 为同协议普通续训控制。训练、
选优、输入绑定、完整验证审计、teacher replay 和 A31/A32 配对审计均已完成，没有
拼接其他 epoch 的指标。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| fresh A12 parent | 17.3351 | 40.7352 | 55.6557 | 67.6106 | 0.292489 |
| A32 epoch3 | 17.4638 | 40.4726 | 54.3325 | 66.9721 | 0.292043 |
| A32 − fresh A12 | +0.1287 pp | −0.2626 pp | −1.3232 pp | −0.6384 pp | −0.000446 |
| A31 selected | 16.7173 | 40.0813 | 53.4315 | 65.9527 | 0.284007 |
| A32 − A31 | +0.7465 pp | +0.3913 pp | +0.9010 pp | +1.0194 pp | +0.008036 |

相对 fresh A12 的 Top-1 增幅为 0.1287 个百分点，低于固定的 0.2 个百分点门槛；
Top-5/10/20 分别退步 0.2626/1.3232/0.6384 个百分点，超过允许退步；审计亦确认其余
保留的 Pareto 候选不满足晋升规则。A32 相对 A31 的教师实用性 gate 通过，但不能替代
相对 incumbent A12 的晋升规则。最终决定为 `do_not_promote`，保留 A12；测试不参与
选优，完整分组补测只作冻结后的报告，不能改变冻结的 validation 决定。

### 冻结后的固定 test 分组（描述性）

独立 CPU review 对已冻结 epoch3 读取完整 17,556 条 test query；未加载模型、未执行
forward、未重新选择 checkpoint。下表只保留 full、simulation_true、simulation_false，括号为相对
A12 的差值（Recall 为百分点，MRR 为绝对差值）。

| 候选/固定组 | n | Top-1（ΔA12） | Top-5（ΔA12） | Top-20（ΔA12） | MRR（ΔA12） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mass / full_test | 17,556 | 16.4844%（+0.9569 pp） | 38.9895%（+1.2247 pp） | 64.8268%（−0.3133 pp） | 0.280160（+0.008767） |
| Mass / simulation_true | 9,954 | 13.5724%（+0.6631 pp） | 35.3627%（+0.7635 pp） | 61.7641%（+0.2210 pp） | 0.248274（+0.005234） |
| Mass / simulation_false | 7,602 | 20.2973%（+1.3418 pp） | 43.7385%（+1.8285 pp） | 68.8371%（−1.0129 pp） | 0.321911（+0.013393） |
| Formula / full_test | 17,556 | 12.3491%（−0.4614 pp） | 30.0353%（+0.2506 pp） | 55.5138%（−0.1196 pp） | 0.217729（−0.002866） |
| Formula / simulation_true | 9,954 | 8.0571%（−0.3014 pp） | 26.6626%（−0.2009 pp） | 53.0340%（−0.4018 pp） | 0.179958（−0.002090） |
| Formula / simulation_false | 7,602 | 17.9690%（−0.6709 pp） | 34.4515%（+0.8419 pp） | 58.7609%（+0.2499 pp） | 0.267185（−0.003882） |

来源分组为 `full_test=17,556`、`simulation_true=9,954`、`simulation_false=7,602`，即
`17,556=9,954+7,602`。两类候选的 target source/eligible coverage 均为 100%，三组均
failed=0；Mass candidate raw/eligible coverage 分别为 99.9993%/100%、99.9989%/100%、
99.9999%/100%，Formula 三组均为 100%/100%。Mass 候选池中 31 个 source-identity-unavailable
候选被排除在 eligible pool 外。完整 Top-10、四个 CE/adduct 组、instrument 视图、逐 query
coverage/failure 与绑定审计见[独立验收 acceptance.json](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/acceptance.json)
和[独立验收 core_table_zh.md](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/core_table_zh.md)。
完整 Mass 的前列指标改善但 Top-20 回落，Formula 的 Top-1 与 MRR 退步；这些仅是冻结后的
描述性结果，不改变 validation 的 `do_not_promote` 决定。

## 假设与来源摘要

唯一主要假设是：在原有真实标签监督外，用固定 A12/A22 raw cosine 等权教师的候选
分布指导单个原 512 维双塔，可能保留两个表示的部分互补信息。教师使用
`c_teacher=(c_A12+c_A22)/2`，学生与教师在同一原始 query 的正例和至多 16 个自然
负身份上做固定温度 softmax KL；不增加推理塔、候选池或模型参数。C1 是事前分数诊断，
不是本轮结果，也不能证明单模型容量或互补性的因果来源。

蒸馏机制的来源摘要见[受控批次研究记录](analysis/research_queue_20260916.md#a31a32受控批次)：
[Hinton 等原文 §1–2、§4](https://arxiv.org/html/1503.02531v1)提供 ensemble-to-single
及 soft targets 的机制先例；[Menon 等原文 §2.3、§4.3、Table 1](https://proceedings.mlr.press/v162/menon22a/menon22a.pdf)
提供双塔 softmax 蒸馏旁证。两者任务、教师结构和候选协议均不同，本项不是其复现，
也不据此声称 SOTA 或因果收益。

## Parent、配置与数据边界

学生严格加载A12全部权重后重建AdamW与余弦调度器，不恢复旧optimizer，不冻结塔，
不走谱图预训练stage1；与A31初始化及预算一致。

- Parent 是已审计的 A12 epoch22 完整双塔：checkpoint
  `dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`，selection
  `28082f2aa9962420ea74cf9542a861449ffd7343dcc633181cd0505c465155af`。教师为 A12
  epoch22 与 A22 epoch28；A22 checkpoint 为
  `7141e5f95ff2f184f33d582d0f44d8168c9f76045c1c4a06acf932251ef2aecf`，其 selection
  为 `d1a3033fd0a0aa6157acea677b045c82974d7b8315ec99a7df95d724406403c2`。
- 保持 seed42、plain GINE、原 512 维双塔、batch128、Mass block32、候选 CE 权重2、
  均匀最多16个自然负身份、AdamW 学习率和 weight decay 均 `1e-4`、100轮上限、
  `T_max=100`、patience5、原增强与梯度裁剪1。新增蒸馏温度 `T=2`、权重 `0.5`，
  cosine温度基准0.07，目标固定为`L_inbatch + 2*L_candidate_CE + 0.5*2²*mean_query KL(softmax(c_teacher/0.14) || softmax(c_student/0.14))`；不扫描温度或权重。
- 使用 MassSpecGym v1.5 完整 train 194,119、有效 val 19,423，保留既定排除、自然
  候选、二维身份和原验证排名规则；不使用 test 标签或外部数据选择设置。完整 test
  与固定条件分组已完成，仅作为冻结后的描述性报告。

## 机制核验与限制

teacher replay 回执状态为 `complete_a32_teacher_value_replay_review`，128 个 query、
2,176 个有效 teacher slot 的正负值重算最大绝对误差均为 0；未执行模型 inference，
未读取 test。训练记录的 epoch KD 均值从 `0.200030` 降到 `0.162101`，但每轮负例采样
和增强会变化，因此这只是描述性训练记录，不是固定 held-out 拟合量或因果证据。A32
相对 A31 的配对 gate 虽通过，不能覆盖其相对 fresh A12 的深层排名退步。单 seed、
验证集重复选模的限制保留；test 分组审计已完成且不参与选优。

预登记的[D2完整验证诊断](analysis/research_queue_20260916.md#d2教师信息在完整验证候选上的传递诊断)
及逐query复核已完成：固定教师温度下，A32的完整自然池KL均值和中位数均高于本轮
fresh A12及A31，削弱了充分传递教师分布的解释；教师与parent都命中的query仍有丢失。
该结果不把KL等同检索，也不能单独定位增强、容量或校准原因，不触发新的权重/温度扫描。
后续[D3尺度/关系诊断](analysis/cross_domain_research_20260916.md#d3条件诊断预登记)亦已完成：
未出现事前要求的“关系改善而尺度失配加重”，因此未把标准化蒸馏升级为下一正式尝试。

本轮只概括三类基础设施修复，原件保留：原教师任务的 `AF_UNIX path too long` 通过
短 runtime 恢复（恢复根 `a32_teacher_candidate_refresh_20260916_r1/`）；队列 adapter
的 manifest/binding 不一致通过 `dispatch_v2` 重新绑定（见 `ops_v2/root_acceptance.json`）；
审计器改从已绑定JSON读取`weighted_kl`并独立复算，不再要求生产端未保存的NPZ标量；修复固定于completion-audit commit
`9c56c6e308b6cea7008c0f635293f7b20e8b2c60`（见 `audit_control_r1/root_verification.json`）。
这些修复回执不替代模型收益结论。

## 资源、缓存与验收

规范 token、图、候选 metadata 和 teacher manifest 在来源指纹一致时只读复用；A12/A22
教师分数与学生工件保持独立，不把教师带入推理。八轮训练部分合计85.91分钟，含验证与
checkpoint写入的epoch合计92.55分钟；正式队列107.45分钟还包含准入等待及runner审计，
不含独立教师准备和后续完成审计。峰值 CUDA allocated/reserved 为
3,932,597,248/8,153,726,976 字节；完整资源字段留在 decision 的 `actual_cost`，
不代表部署 latency 或整卡独占性能。

完整 train/val 计数、checkpoint/selection/source 绑定、初始化、空 optimizer、配置、
teacher replay、配对排名和审计 hash 链均已验收；测试不回写 validation decision，
也不据 test 重新选择 epoch。完整原始轨迹和中间工件不在本卡重复展开。

## 集中原始入口

| 内容 | 工件入口 |
| --- | --- |
| 运行根与选中模型 | [`massspecgym_v15_opt_a32_20260916_topk256`](/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a32_20260916_topk256/)，`alignment42_topk256/best_model_stage2.pth`（SHA `ef72daedea45c18e2a3bc462e8c82fd56917512ccd650a06b8e26272a1758bc7`）及同目录 `alignment_selection.json`（SHA `3cabfafa7e045ed7c438f061ecd3d514462ec3b8f069445670c1d28b2f1729b5`） |
| 训练源码与配置 | `/data1/zyl/repos/SpecEmbedding-a32-distillation-20260916/`，training commit `352822f6a60025ffae26c7892fdb3c61a3fcab76`；[`params.yaml`](/data1/zyl/SpecEmbedding/audits/optimization_a32_distillation_20260916/params.yaml) |
| fresh parent、轨迹与资源 | 运行根`baseline_validation/metrics.json`、`inputs_and_commands.json`；`alignment42_topk256/`下的`align_train.log`、`candidate_training/`、`validation_retrieval/`、`resources/` |
| 审计、决定与 freeze | [`optimization_audit.json`](/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a32_20260916_topk256/optimization_audit.json)（`complete_validation_audit`）；[`decision.json`](/data1/zyl/SpecEmbedding/audits/optimization_a32_distillation_20260916/decision.json)（SHA `21174b47d3232deacff5d04c70c9ffe41675f6d079061295bad1f518337c2e44`）；[`selection_freeze.json`](/data1/zyl/SpecEmbedding/audits/optimization_a32_distillation_20260916/selection_freeze.json) |
| 独立验收 | [`root_verification.json`](/data1/zyl/SpecEmbedding/audits/optimization_a32_distillation_20260916/audit_control_r1/root_verification.json)、[`root_acceptance.json`](/data1/zyl/SpecEmbedding/audits/optimization_a32_distillation_20260916/ops_v2/root_acceptance.json) |
| teacher replay | [`review.json`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/teacher_value_replay/review.json)（SHA `b80a79d7cd1bc9bf8f96bec2a9511a33a68bf7b85312558f0ce32d0caf93079d`） |
| A31/A32 配对 | [`summary.json`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/final_comparison/summary.json)（SHA `df33ef349db087424d543ebe38b463b90f48e41c6e7002e36d5021ea02468d9d`） |
| D2验证教师传递 | [`summary.json`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/d2_transfer/summary.json)、同目录`per_query.npz`；[`root_verification.json`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/d2_transfer_control/root_verification.json) |
| D3尺度与关系 | [`summary.json`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/d3_scale/summary.json)、同目录`per_query.npz`；[`root_verification.json`](/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/d3_scale_control/root_verification.json) |
| 冻结后的 grouped test 与独立验收 | [`grouped_a32_20260916 audit`](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/)：`request.json`、`compatibility.json`、`controller/`；[`grouped_a32_20260916 output`](/data1/zyl/SpecEmbedding/evaluations/grouped_a32_20260916/)；[`acceptance.json`](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/acceptance.json)（核心审计 SHA `5e4d278a4eea14c750d12450d474878bed8fa8ef19bca19f60bf9f25127425b6`）；[`core_table_zh.md`](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/core_table_zh.md)；[独立 review source](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review_v2_source/a32_independent_review.py)、[固定 prepare source](/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review_v2_source/a32_prepare.py)、[evaluator](/data1/zyl/repos/SpecEmbedding-a29-sigmoid-20260915/grouped_retrieval_evaluation.py)、[A12/A32 paired comparison](/data1/zyl/SpecEmbedding/evaluations/grouped_a32_20260916/a12_vs_a32_compare/paired_changes.json) |

最终决定仅针对 validation 选中的 epoch3：**未晋升，保留 A12**。当前 grouped test 与独立
CPU review 已完成，仅作为冻结后的描述性报告，不据 test 选择后续模型。
