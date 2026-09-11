# A04：增加自然训练候选监督

## 最佳结果与决定

状态：**已完成并晋升**。训练共 25 轮，按原 patience5 早停；既定 Top-1 优先、MRR 次序选优选中 epoch20。完整训练及独立完成审计均通过。

以下为 MassSpecGym v1.5、Mass 自然候选、seed42、19,423 条有效验证 query 的二维身份结果。
各指标来自同一选中 checkpoint；比较值取本次运行重新编码的 A02，不混用其他运行的对照值。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮 A02 对照 | 7.5735 | 27.9308 | 40.9154 | 54.7495 | 0.181612 |
| A04 选中模型（epoch20） | 17.1446 | 39.7879 | 53.0814 | 66.7611 | 0.286664 |

全部 Top-k 与 MRR 均超过 A02 的预设改善容差，已晋升为后续比较基线。
独立审计覆盖全轮样本、自然负例重放、保存排名、选优及权重关联；晋升沿用各 Top-k 0.2 个百分点、MRR 0.002 的原容差与整体改善规则。这是单 seed 验证结果，未运行 test，不作普遍有效性或 SOTA 结论。

## Parent

Parent 为已审计 A02 epoch22；A03 完成审计后未晋升，因此没有继承关闭图增强的设置。
训练从随机初始化开始，parent checkpoint 仅用于比较；节点与边增强概率均沿用 0.1。

## 假设与唯一主要改动

现有质量邻近batch仍未直接要求模型区分每条谱图的自然检索候选；在原双向in-batch损失上
增加query内候选交叉熵，以对齐训练判别任务与完整候选检索。保留现有两塔和余弦检索方式，
不增加模型参数，不修改SpecEmbedding预训练模型结构。

每条训练query从其已审计的自然候选池中，按不同二维身份均匀、无放回抽取最多16个负例；
同一身份有多个源条目时再均匀抽取其中一个，排除所有真值二维身份别名。正例使用原配对分子
的当前塔表示，负例经当前分子塔参与反向传播。原损失和新增候选损失的权重均为1。
这是抽取候选上的监督目标，不宣称是完整256候选softmax的无偏估计。

## 固定条件与资源

- seed42，batch128，mass_blocks/block32，AdamW学习率1e-4、weight decay1e-4，最多100轮，
  patience5，按完整验证Top-1/MRR选优并保留Top-k/MRR Pareto候选。
- 全部194,119条train query每轮恰好一次；有效验证19,423条，保留既定6条排除；没有test调参、
  reranker矩阵或额外seed。自然候选无forcing，不按目标分子式过滤Mass候选。
- 谱图增强、图增强和其余训练配置沿用最终parent；自然候选负图使用相同图增强策略。
  增加负图会增加增强调用次数，不声称原正例增强的逐次随机实现与parent完全一致。
- 负例池LRU128，未增强负图缓存每worker最多10,000个，原训练workers4；负例采样用独立
  seed/epoch/raw-query RNG，新增候选负图的反向激活在本轮全部保留，不宣称已实现显存分块。
- 当前元数据覆盖所有query且均有自然正例；10条query只有11个不同二维负例，其余可取满16，
  这些query全部保留。若未来输入存在空负例池，也保留query和原in-batch监督，候选CE为零。
- 物理GPU0/1择一、UUID映射显式cuda:0，各GPU阶段执行原空闲门槛；新增图的时长、吞吐和显存见本轮资源文件，不套用A02/A03的速度。
- 完整512→1024→512测量通过预定完整性/数值/耗时门槛，最终验证分子batch设为1024，
  谱图batch128、验证workers4不变；这是单独注明的工程改动，不修改旧run的源码/配置。
- 复用已核验的完整CPU验证索引及相邻回执，逐字节复制到新run并重新检查来源/配置/完整性；
  不复用模型embedding，各checkpoint及每轮验证仍重新编码。真实全量导入核验见D08。

训练的无标签自然候选结构与部分held-out目标身份有交集（详见优化索引D06），但没有引入
held-out谱图—结构配对或正例标签；这一候选结构暴露需在后续对标时披露，不能隐去。

## 依据、验收与修复说明

完整自然候选、实际谱图/token 映射和全量采样依据见
[优化索引 D06/D07](analysis/massspecgym_optimization.md)。正式检查包含全 query 覆盖、
重复或篡改拒绝、采样重放、来源绑定及索引复制期间源变化；实现检查不能代替模型收益。

首次完成审计因旧 runtime 与新存储入口的路径配置不兼容而在导入阶段失败；
修正审计导入路径后在新 r2 目录完成，未改变 A04 模型、训练配置或原 runtime。
[失败记录](/data1/zyl/SpecEmbedding/audits/optimization_a04_20260910/failure.json)与原工件保留，
有效完成回执为下述 r2 版本，不能用中途分数核验替代全轮审计。
共享 GPU 与 CPU worker 的短时观察未量化整轮瓶颈，资源解释见优化索引 D10。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a04_20260909_topk256/`。以下相对路径均以该根为基准：

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整指标轨迹及 checkpoint 指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的 parent 指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数与自然负例重放证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 输入、阶段命令与终态 | `inputs_and_commands.json`、`status.json` |

固定训练源码：`82c20dd`。独立完成审计：
[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a04_20260910_r2/receipt.json)。
晋升后的最终 parent 绑定见 [A05 决定文件](/data1/zyl/SpecEmbedding/audits/optimization_a05_finalization_20260910/decision.json)。
完整逐轮信息保留在上述工件中；本卡只展示选中结果。历史准备、修复与指纹清单见
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
