# A05：扩大质量分组的训练 batch，并复用固定验证图

## 最佳结果与决定

状态：**已完成，未晋升**。训练共 24 轮，按原 patience5 早停；既定 Top-1 优先、MRR 次序选优选中 epoch19。完整训练及独立完成审计均通过。

以下为 MassSpecGym v1.5、Mass 自然候选、seed42、19,423 条有效验证 query 的二维身份结果。
各指标来自同一选中 checkpoint；比较值取本次运行重新编码的 A04，不混用其他运行的对照值。

| 对象 | Top-1 (%) | Top-5 (%) | Top-10 (%) | Top-20 (%) | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本轮 A04 对照 | 17.1446 | 39.7982 | 53.1226 | 66.7611 | 0.286706 |
| A05 选中模型（epoch19） | 15.6567 | 38.0786 | 51.4133 | 64.0066 | 0.270224 |

选中模型及全部保留候选均未通过改善门槛，继续保留 A04；本次结果不说明所有大 batch 均无效。
独立审计覆盖全轮样本、自然负例重放、保存排名、选优及权重关联；晋升沿用各 Top-k 0.2 个百分点、MRR 0.002 的原容差与整体改善规则。这是单 seed 验证结果，未运行 test，不作普遍有效性或 SOTA 结论。

## 假设与Parent

Parent 为已审计 A04 epoch20，训练从随机初始化开始。唯一模型优化改动是 batch128→256，
质量 block 仍为32，每 batch 由4组增至8组，检验更广的批内结构对比能否改善检索。
这是实际 batch 加倍，不是梯度累积；同时应用经过数值核验的固定验证图缓存，工程影响单列。

## 预先固定的条件

seed42，全部194,119条训练谱图每轮恰好一次，保留最后71条；每轮759个batch，旧batch128
为1517个。学习率仍1e-4，不做线性放大；weight decay1e-4，100轮上限、patience5和既定检索
选优规则不变。两塔、图/谱图增强、温度和自然候选监督配置继承A04，只改变batch大小；
最多16个不同二维自然负例、候选CE权重1。仅派发这一个方案，不运行另一条件分支或多seed矩阵。

batch加倍会改变梯度、每轮更新次数和对比目标，不能称为数学等价提速；不保证收敛更好。
每轮学习率调度保持原规则，完整样本覆盖不变。实际吞吐、各阶段耗时及显存峰值见资源文件。
现有入口的配对对比验证也共用此batch参数，因此随之变为256；其loss不直接与batch128的
数值比较。用于checkpoint选优的完整候选检索验证仍保持分子1024/谱图128和完整分母。
若OOM/NaN或完整性失败，保存工件并排查；不静默减batch、减候选、减训练数据或重试原目录。

## 单独记录的缓存工程改动

复用完整CPU验证索引，并用无损磁盘图缓存替代逐轮RDKit构图。只保存固定分子输入，节点、
边及图大小特征恢复后与现算张量完全相同；不缓存随训练变化的embedding。完整候选顺序、
图资格排除、二维正例、19,423条有效验证query及缺正例分母规则不变。

采用验证分子batch1024、谱图batch128、workers4；缓存准备使用独立CPU进程池，完整重建
所有图并逐张比较四种张量，来源/版本/字节指纹均通过后才启用。训练入口与baseline验证
使用同一缓存，逐轮snapshot、selection、预检与完成审计均绑定缓存回执。详见优化索引D09。

实际完整图缓存已审计通过，约806MiB；完整CPU图加载三组测量显示约208秒→31秒，全部
批量输入张量指纹相同。该CPU测量不包含GPU模型计算，不能作为A05整轮训练的提速结论。

缓存和batch的影响分别说明：CPU图读取测量只能说明数据准备开销；整轮训练加速必须来自
A05实测，不能把A04耗时变化全部归因于CPU，也不能把两个改动的收益混为单一因果结论。

完整训练流的LRU容量模拟见优化索引D10：负图容量增大十倍只减少约4%的未命中构图，
正图容量增大没有收益。因此保留草案中的训练图缓存容量，不附加未经测量的大内存设置；
完整训练候选磁盘图缓存属于后续待验证工程方案，未加入本次已冻结输入。

## 验收与资源说明

A04 完成审计并确定 parent 后，最终全量预检、输入来源与单次派发均通过；
新任务经外部存储入口绑定数据、运行缓存和输出，未修改 A04。
固定图输入下重新编码 parent，与既有 A04 保存分数的最大差异为4.18e-7，
指标差异均在既定容差内，见
[基线缓存核验](/data1/zyl/SpecEmbedding/audits/optimization_a05_baseline_cache_20260910/receipt.json)。

全轮样本、负例、排名、选优、权重与全部保留候选经独立完成审计及复核通过。
本次实测运行处于共享 GPU 环境；CPU 图读取对照和整轮耗时不是同一测量，
不能据此宣称 batch 加倍带来等价提速。资源竞争证据见
[现场采样回执](/data1/zyl/SpecEmbedding/audits/optimization_a05_gpu_context_20260910/receipt.json)。

## 统计文件与日志

运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a05_20260910_topk256/`。以下相对路径均以该根为基准：

| 内容 | 路径 |
| --- | --- |
| 最佳轮、完整指标轨迹及 checkpoint 指纹 | `alignment42_topk256/alignment_selection.json`（`stages.stage2`） |
| 本轮重新编码的 parent 指标 | `baseline_validation/metrics.json` |
| 原始训练日志 | `alignment42_topk256/align_train.log` |
| 逐轮耗时、显存及样本计数 | `alignment42_topk256/resources/` |
| 完整验证分数与自然负例重放证据 | `alignment42_topk256/validation_retrieval/`、`alignment42_topk256/candidate_training/` |
| 选中权重 | `alignment42_topk256/best_model_stage2.pth` |
| 输入、阶段命令与终态 | `inputs_and_commands.json`、`status.json` |

固定训练源码：`a5aeb3b`。独立完成审计：
[receipt.json](/data1/zyl/SpecEmbedding/audits/optimization_a05_20260910/receipt.json)，另行复核见同目录 `verification.json`。
最终不晋升决定见审计目录的 `incumbent_decision.json`。
完整逐轮信息保留在上述工件中；本卡只展示选中结果。历史准备、修复与指纹清单见
[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)。
