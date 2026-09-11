# A18：让余弦退火匹配30轮训练预算

## 当前状态

**已完成训练、独立审计与最终决定，未晋升，保留A12。** 按预登记规则选中epoch27；
相对本run重新编码的A12，Top-1/5提高，但Top-10/20退步超过容差，全部Pareto候选也
未通过既定晋升标准。完整30轮达到训练上限，不能将结果单独归因于余弦周期。

## Parent与唯一主要假设

Parent为[A12](attempt_12.md)选中的epoch22，正式比较时在本轮完整验证集重新编码。
从随机初始化训练，parent checkpoint只用于比较，不从其权重续训。

唯一配置变更为`train.align.epochs_stage2: 100 → 30`。现有入口用该字段作为
`CosineAnnealingLR.T_max`，所以本轮同时将最大轮数和余弦退火周期设为30。
假设：在实际可用训练预算内充分降低学习率，可能改善检索选优；不引入新的调度器、
重启机制、warmup或其它模型组件。若实际达到30轮上限，不能把结果只归因于退火，
还须说明训练上限也改变；每一轮仍覆盖全部194,119条训练query。

## 依据、优先级与不确定性

[诊断D28](analysis/massspecgym_optimization.md#d28完整轨迹中的退火周期与早停)
按已冻结源码/配置重建并独立复核A04与A12的完整学习率日程：二者都按100轮余弦退火，
实际却分别在25/27轮早停，最后训练轮仍使用初始学习率的86.45%/84.23%。这是日程重建，
不是历史优化器状态实测；旧checkpoint未保存优化器。本地选中模型的相似度缩放约20，
没有触及100的上限，暂不将温度截断作为下一轮改动依据。

选优后的训练候选CE继续下降，而最终检索没有超过选中轮；这可能来自过拟合、随机波动
或优化过程，不能由此认定学习率就是瓶颈。30轮取自已完成同架构运行的25–27轮实际
规模附近，是一次预先固定的工程选择，不是验证过的最佳值，也不扫描多种周期。
它无需新增参数或输入，比没有本地瓶颈证据的通用结构改造更适合先验证。

[Wen等，ICLR 2025，§1/Figures 1–2](https://proceedings.iclr.cc/paper_files/paper/2025/file/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Paper-Conference.pdf)
讨论高学习率阶段之后衰减的重要性及其损失变化；其研究对象是语言模型和假设的损失地形，
不能证明本项目也具备该地形，或把预训练loss收益转移为分子检索增益。本轮仍用既有余弦
调度，不称为WSD复现。论文保存在`/data1/${USER}/papers/ICLR2025_Wen_Understanding_Warmup_Stable_Decay.pdf`，
相邻`.source.json`记录官方下载地址和SHA-256。

反证与风险：更早降学习率可能过早减缓表示学习；patience5仍可能在完成退火前停止；
训练loss改善也不等于Top-k改善。若不晋升，保留原始工件并停止本配置，不自动扫周期
或放宽早停/晋升标准。

## 固定参数与评价

- MassSpecGym v1.5、官方structure-disjoint划分、Mass自然候选、二维身份、seed42。
  全量train194,119、有效val19,423，保留既定六条验证排除，test不参与调参。
- 原谱图塔与GINE、512维共享嵌入、相似度检索，参数量9,046,985。
  不修改SpecEmbedding预训练共享结构，不新增外部预训练或数据。
- 继承A12的batch128、mass block32、均匀自然负例16、候选CE权重2、初始lr1e-4、
  AdamW/weight_decay1e-4、原增强、裁剪和patience5；仅上述轮数参数变化。
- 继续按完整验证Top-1优先、MRR破同分选checkpoint，保留Top-k/MRR Pareto候选。
  各项结果必须来自同一选中checkpoint，并与本轮fresh parent比较；候选、分母和排名口径不变。

## 缓存与资源

退火周期不改变tokenizer、规范图、候选成员或采样参数；来源指纹一致时只读复用有效
固定输入缓存。候选输入的科学内容仍为16负例/权重2，但运行配置、命令及来源回执须重新
绑定；学习embedding随新模型重新编码。构造参数或来源变化时停用旧缓存并重建。

独立源码、配置、输出、可写缓存与临时目录均须冻结和隔离，数据/工件在外部项目根
`/data1/${USER}/SpecEmbedding/`。本改动不增加单batch编码量或模型参数；总用时由实际
实际停止轮数决定，本轮达到30轮上限；不将100→30解释为必然提速70%。每卡最多一个本项目GPU阶段，等待原任务
成功释放槽位后再按显存准入；不取消A16/A17，不为抢GPU减少样本或回退CPU。

固定独立源码为 `/data1/${USER}/repos/SpecEmbedding-opt-a18-20260911`、commit `807eb76`。
A12同架构完整资源记录支持沿用10,000 MiB空闲门槛；利用率仅记录，30秒轮询、连续120秒
及派发前复查保持。这不是A18显存实测或OOM保证。队列绑定A16原入口/trainer的身份，
要求二者结束且全部阶段成功；A16仅是资源依赖，不能改变本轮A12 parent或组合模型改动。

## 验收与最终决定

准备阶段须检查：科学配置差异恰好为epochs_stage2、初始权重/RNG不变、现有PyTorch
调度实际使用30轮、全量数据/候选绑定、固定源码与可写路径隔离。实际训练每轮检查
194,119/19,423条train/val，完成后审计完整轨迹、排名、选优权重和来源。

相对本次fresh A12，至少一项Top-k超过0.2个百分点改善容差，且任一Top-k不退步超过
0.2个百分点、MRR不退步超过0.002，才进入incumbent复核；此容差不是显著性标准。
如其它分支已晋升，再补同协议当前incumbent比较。未晋升时索引加删除线；同协议SOTA
与跨seed稳定性仍按阶段计划最终验收，不预填改善幅度。

最终决定：**未晋升，保留A12**。本轮不继续扫描退火周期、放宽容差或组合其他未验证改动。
选中checkpoint及全部Pareto候选均已完成审计和规则复核；不将部分Top-k收益推广为
统一改善或同协议SOTA达标。A20仍按其预登记方案固定A12，不继承A18日程。

最终结果仅对应MassSpecGym v1.5、Mass自然候选、二维身份、seed42、完整19,423条
有效**验证集**；表内A18五项指标来自同一epoch27 checkpoint，parent在本run重新编码。

| 指标 | A18 epoch27 | 本run fresh A12 epoch22 | 差值 |
| --- | ---: | ---: | ---: |
| Top-1 | 17.5720% | 17.3351% | +0.2368个百分点 |
| Top-5 | 41.5435% | 40.7918% | +0.7517个百分点 |
| Top-10 | 54.8937% | 55.7174% | −0.8238个百分点 |
| Top-20 | 66.1793% | 67.6363% | −1.4570个百分点 |
| MRR | 0.293389 | 0.292762 | +0.000627 |

测试集未参与本轮选择或最终决定；完整轨迹及所有Pareto比较保留在原始审计和决定工件中。

## 工件位置

实际模型运行根为 `/data1/${USER}/SpecEmbedding/experiments/massspecgym_v15_opt_a18_20260911_topk256/`。
已完成的全量预检位于外部项目根下
`audits/optimization_a18_a12_20260911/`；`receipt.json`、`preflight.json`、`dataset_binding.json`
与 `schedule_check.json` 分别记录完整准备、实际入口配置、全量query绑定和CPU标量调度重放。
这些是输入与实现检查，不是模型训练或检索结果。

单次资源衔接工件位于 `audits/optimization_a18_slot_queue_20260911/`；`manifest.json`、
`launch.json`、`claim.json`、`runner_exec.json` 与 `verification.json` 记录绑定及移交。
移交后以实际运行根的 `status.json`、阶段日志和子进程为准，旧队列字段不代表模型实时状态。
独立socket为 `/tmp/specembedding-a18-slot-20260911-1010/tmux.sock`，session `slot`、pane `%0`。
私有运行缓存为 `runtime/a18_20260911/`。

独立完成审计队列位于 `audits/optimization_a18_completion_queue_20260911/`；
`manifest.json`、`launch.json`、`status.json` 与 `runtime_verification.json` 记录实际等待器及来源。
其私有缓存为 `runtime/a18_completion_20260911/`，只在原入口/trainer成功结束且全部阶段
完成后执行一次CPU审计；保留锁和原始工件，不自动重试或晋升。

以下工件均已生成；路径相对实际运行根，外部审计及决定目录另注明：

| 工件 | 路径 |
| --- | --- |
| 输入、配置、命令、阶段 | `inputs_and_commands.json`、`runtime_params.yaml`、`status.json`、`runner.log` |
| 最终选优及权重 | `alignment42_topk256/alignment_selection.json`、`alignment42_topk256/best_model_stage2.pth`，同一选中epoch27 |
| 本轮重新编码parent | `baseline_validation/metrics.json` |
| 完整训练日志 | `alignment42_topk256/align_train.log` |
| 原始分数、采样轨迹及资源 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/`、`alignment42_topk256/resources/` |
| 完成审计与最终决定 | 外部项目根下`audits/optimization_a18_20260911/receipt.json`、`verification.json`；`audits/optimization_a18_decision_20260912/decision.json`、`decide.py` |

依据工件相对外部项目根：`audits/lr_annealing_horizon_20260911/receipt.json`、同目录
`verification.json`；parent最终决定为`audits/optimization_a12_a13_decisions_20260911/decision.json`。
本卡不追加逐epoch流水账，完整轨迹保留在原始工件中。
完成审计、严格CPU重载、全部绑定工件SHA及既定比较规则已复核；最终指纹集中于
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)第11节。
