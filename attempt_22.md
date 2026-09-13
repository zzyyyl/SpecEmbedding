# A22：固定负例预算，按当前模型分数刷新自然候选混合采样

## 状态与结果

状态：**已完成训练、独立完成审计、机制诊断及最终决定；未晋升，保留A12**。
本项为[受控优化批次](analysis/optimization_batch_20260912.md)的第二项，也是本批最后一项
新增正式模型尝试；A14亦未晋升，既有A20收尾不计入新增名额。本批结束，不追加第三项。

固定seed42，完整有效验证集19,423条、Mass自然候选、二维InChIKey与既定图排除/并列
规则；按Top-1优先、MRR破同分选中**epoch28**，正常早停于33轮。下表全部来自同一
选中checkpoint，与本run重新编码的A12比较；不是test结果，也不拼接其它epoch最高值。

| 指标 | 本轮fresh A12 | A22 epoch28 | 变化 |
| --- | ---: | ---: | ---: |
| Top-1 | 17.3351% | 18.9260% | +1.5909个百分点 |
| Top-5 | 40.6992% | 38.8251% | −1.8741个百分点 |
| Top-10 | 55.6196% | 49.7040% | −5.9157个百分点 |
| Top-20 | 67.5642% | 62.6525% | −4.9117个百分点 |
| MRR | 0.292384 | 0.292857 | +0.000472 |

Top-1改善、MRR小幅提高，但Top-5/10/20退步超容差，全部五个保留Pareto候选也未通过
既定整体晋升规则。完整33轮计数、刷新池、采样、验证轨迹和选优已审计；原runner的
后置审计故障记录保留，独立恢复完成回执另存，不把原失败状态改写为正常结束。

机制判断：高分负例关注确实增强，但预登记的整体检索改善预测未成立。固定来源分数上，
混合采样的实际负例分区覆盖为26.3023%，同预算均匀为6.7491%；完整验证Top-1净增309条，
Top-20净失954条。二维目标身份等权后Top-1反而下降0.8475个百分点，提示收益与结构
频次/组成有关，尚不能证明其因果原因。详细定义和完整迁移见
[本批完成判断](analysis/optimization_batch_20260912.md#a22完成结果与本批决定)。
停止本配置的比例、预算和刷新周期扫描；不据本次失败否定所有模型分数负例方法。

## Parent、唯一假设与执行理由

固定已完成审计并晋升的[A12](attempt_12.md) epoch22作为对照。A22仍按seed42随机初始化
完整双塔，**不续训A12权重、不加载A20预训练**；parent checkpoint仅用于本run fresh比较。
模型结构、原谱图预训练结构、训练增强、候选CE权重及负例预算均不改变。

唯一主要假设H1：均匀16个自然负例常遗漏当前模型实际混淆的候选；保持预算、混入当前
模型高分身份，可提高监督的信息量并改善完整验证Top-1、兼顾MRR。刷新、身份聚合与
来源版本绑定是同一采样机制的必要配套，不另加loss校正或训练辅助任务。

- 本地D31复用完整A12验证分数：均匀16负例覆盖的负例分区约6.84%，模型混合8+8约
  25.66%，结构混合8+8约14.50%；模型与结构高分池重叠约41%。固定分数诊断仅表明
  新机制与A10不同，不证明训练会改善。A17扩大预算失败不排除固定预算的来源改动，
  A21固定分数校正未转化为训练收益提醒必须以正式检索验证。
- D32复用27轮完整保存分数；lag5旧top32覆盖当前top16约83.05%。这为有限刷新间隔
  提供可行性线索，不证明训练集同样稳定或5轮最优。前5轮保持原均匀采样，让最初
  随机分数不决定难例；之后固定每5轮刷新，属于预登记的成本折中，不扫描周期。
- D33完整train刷新实测612.61秒；CPU身份池构建50.72秒，保存/加载1.41/0.64秒，
  全query合法性核验40.91秒。该成本允许一次受控检验；没有缩减194,119条query、
  合法自然池或float32精度。全部依据、原文位置、反证及指纹集中于受控批次文档。
- 原论文[ANCE，arXiv 2007.00808v2](https://arxiv.org/pdf/2007.00808v2) §3–4与§6.2
  支持从当前模型刷新难例；[NAACL 2021 Hard Negative NCE](https://aclanthology.org/2021.naacl-main.86.pdf)
  §6.3/Table1隔离负例来源，但hard与mixed胜负因架构而异。二者是有外部文本预训练的
  全语料检索，不是本地Mass自然池/二维别名协议；本项不是其复现，也不声称梯度无偏。
  官方代码、固定版本与论文/实现差异见[原文审阅](analysis/optimization_batch_20260912.md#可核验原文及机制边界)。

优先于继续添加通用注意力、门控或指纹，是因为已有完整混淆诊断直接对应采样路径，
成本已实测且不增加推理模型。主要反证是模型可能强化自身错误/陈旧混淆，导致与A10、
A19类似的前列和深层排名取舍；不预设增幅，也不放宽整体晋升规则。

## 固定参数与计算路径

| 项目 | 预登记设置 |
| --- | --- |
| 数据与评价 | MassSpecGym v1.5原structure-disjoint划分；完整train194,119、有效val19,423；保留六条既定排除；seed42 |
| 模型 | A12原谱图Transformer＋GINE双塔；512维嵌入与原相似度；随机初始化 |
| 继承训练 | query batch128、mass block32、候选CE权重2、AdamW lr1e-4/weight_decay1e-4、上限100/T_max100、patience5、原裁剪与图/谱增强 |
| 自然候选 | 原合法Mass池最多256；二维身份排全部正例、负例身份去重；不forcing，不加池外分子 |
| warmup | epoch1–5逐query严格调用A12原均匀16采样器，不改其随机序列 |
| 后续采样 | 对每query的负例身份聚合当前分数，top32身份无放回均匀取8，再从全部未选身份均匀补至16；补集包含未选中的top32身份 |
| 别名与小池 | 身份分数为`logmeanexp(scale × float32归一化点积)`，float64稳定聚合；精确同分按canonical身份；每身份均匀选一个合法源条目。小池取min(16,N)，无负例query保留并计数 |
| 随机绑定 | `SeedSequence(seed, epoch, raw_query_index)`；不根据训练或验证子组成绩调整采样比例 |
| 刷新 | epoch6/11/16…开始前，以当前epoch5/10/15…结束后的两塔权重编码完整train；源5仅供6–10，依此类推；未进入下一轮不额外刷新 |
| 刷新输入 | 原顺序无增强谱图；5,711,753个去重合法分子字符串只读固定图缓存；分子batch1024、谱图batch128、workers4；全量float32分数 |
| 梯度路径 | 缓存分数只用于挑选负例；入选16图仍按A12原增强、由当前分子塔带梯度编码；in-batch和候选CE本身保持 |

刷新用当前模型`eval/inference_mode`，不调用optimizer；保存并在成功/异常后还原全部
module training flags与Python、NumPy、Torch CPU/CUDA随机状态。按原fit进行scheduler、
验证和checkpoint选优，不复制或改变其日程语义。每次保留源模型state、scale、完整原query
映射、分数/mask、pool及源码/输入SHA；缺失或过期pool直接失败，不静默回退均匀。
D33的A12分数和工程pool不能作为本轮训练池。当前scale只在身份聚合中应用一次。

## 预期诊断、反证与验收

1. 按[固定诊断读法](analysis/optimization_batch_20260912.md#a22机制诊断的固定读法)核对
   选中epoch实际使用的刷新来源、完整query与采样序列；在同一刷新分数上，混合采样的
   平均负例分区覆盖应高于同预算均匀对照。此项仅证明采样改变了关注对象，不等于模型收益。
2. 完成后用同一选中checkpoint和本run fresh A12的完整逐query排名，分别统计原rank1、
   rank2–20、rank>20的迁移。预期原rank2–20群体向Top-1转移增加，且总体Top-20损失
   不超过容差；若只改善前列却损害深层，H1的整体改善预测不成立。
3. 正式结果报告同一checkpoint的Top-1/5/10/20、MRR，Top-1优先、MRR破同分选优；
   保留Pareto审计。至少一项Top-k改善超过0.2个百分点，全部Top-k退步不超过0.2
   个百分点且MRR退步不超过0.002，才进入晋升复核；不因部分指标提高改变门槛。
4. 没有提升时分别检查采样干预是否落实、机制预测是否出现及排名取舍；不自动扩大
   负例预算、缩短周期或增加本批第三个尝试。单seed、反复使用验证集选优的边界保持。

不使用test调参或决定CE处理。按既定[分组评价口径](analysis/grouped_test_evaluation_v15_20260912.md)
保留选中模型，待本批选优冻结后，补测完整test及全部条件组，含未晋升模型；test不反馈本批设置。

## 缓存、成本、资源与启动条件

固定图缓存绑定完整候选metadata、字符串顺序、RDKit/构造源码，可只读复用；模型分数、
身份池与state每次刷新独立保存，不跨权重复用。构造参数或来源变化停用旧缓存并重建，
保留活跃引用与原工件。全部可写cache/runtime/输出在`/data1/zyl/SpecEmbedding/`。

本轮实际33轮累计23,473.94秒（6.52小时），含数据加载、训练、六次刷新、验证及保存；
不含排队、输入准备、fresh parent评价与独立后置审计。模型9,046,985参数，逐epoch
PyTorch峰值allocated约3.65 GiB、reserved约8.54 GiB；不是整机显存或独占资源测量。
恢复完成审计另用27.71分钟；随后独立工件重哈希与机制诊断合计10.22分钟。

启动前工程测量的刷新＋构建/保存/加载为665.38秒，每5轮摊销相对A12原完整epoch约
18.89%；这是当时的成本依据，不是本轮实际训练耗时或提速结论。
CPU工程诊断进程峰值RSS约3.75 GiB，pool载荷约735.4 MiB；
4个fork worker已对完整工程pool重放，采样结果与单进程参考逐条一致，含启停约7.38秒；
这是纯采样测量，不含图/谱增强或模型计算；真实跨轮worker接线另通过合成CPU验证。
刷新峰值reserved
约1.94 GiB，不替代训练峰值。完整资源范围与原始回执集中于受控批次文档。

正式启动前完成实现回归、原采样warmup与RNG保持检查、完整输入/源模型检查、私有参数
及独立固定源码绑定。GPU物理0/1择一，空闲至少10,000 MiB，利用率仅记录，30秒轮询、
连续120秒与最终复查；每卡最多一个本项目GPU阶段，按UUID映射到显式cuda:0。
没有资源时等待；失败保留，不自动重复派发、减batch/样本或回退CPU，不修改活跃源码。

## 集中工件入口

实际正式运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a22_20260913_topk256/`。
固定源码为`/data1/zyl/repos/SpecEmbedding-opt-a22-20260913/`，
detached commit `9f7d4fad8db694569b1ae2fd59d4e74aad49d873`。

| 内容 | 正式run内路径（外部审计/决定另列） |
| --- | --- |
| 配置与派发 | `runtime_params.yaml`、`inputs_and_commands.json`、`status.json`、`runner.log` |
| 同一选中模型 | `alignment42_topk256/best_model_stage2.pth`、同目录`alignment_selection.json` |
| fresh parent | `baseline_validation/metrics.json` |
| 完整轨迹 | `alignment42_topk256/align_train.log`、同目录`resources/`、`candidate_training/`、`validation_retrieval/` |
| 刷新来源与pool | `score_pool_refresh/source_epoch005_epochs006-010/`及后续各固定区间；源state、完整bank/分数/mask、query映射、pool与安装回执 |
| 完成审计 | 外部项目根`audits/optimization_a22_recovery_20260913/receipt.json`及`verification.json` |
| 机制诊断 | 外部项目根`audits/optimization_a22_mechanism_20260913/results/`下`partition/`与`migration/`的`summary.json`及逐query NPZ |
| 最终决定 | 外部项目根`audits/optimization_a22_decision_20260913/decision.json`；绑定上述审计、诊断、同一checkpoint与fresh parent |

已有工程证据：`audits/train_candidate_refresh_feasibility_20260912/gpu_verification.json`、
`audits/model_score_pool_cost_20260913/receipt.json`及独立读回`verification_r2.json`；均为工程诊断，
不是A22模型工件。四worker核验为`audits/model_score_pool_four_workers_r2_20260913/receipt.json`
及`verification.json`。采样器`fbd6ef9`、训练刷新核心`e6691c9`和正式接线`9f7d4fa`已提交并推送。
代码验收集中于`audits/score_pool_training_a22_acceptance_20260913/receipt.json`：包含真实
fork训练/spawn刷新四worker跨轮重放、CPU回归及静态检查；既有内部路径审计失败保留，
测试启动环境问题与复测回执均被引用，不改变模型配置。
独立源参数位于`audits/optimization_a22_preparation_20260913/params.yaml`，继承A12模型、增强、
训练和验证设置；同目录`public_preflight/manifest.json`与正式`inputs_and_commands.json`内容一致。
全train/val重新tokenization、真实spawn4谱图输入预检及根代理独立读回已完成。
命令、日志和回执集中于同目录`complete_cpu_inputs.py`、`cpu_inputs.log`、`cpu_inputs/complete.json`
及`cpu_inputs/verification.json`，覆盖194,119条train与19,423条val，来源指纹一致；
预检不是正式训练或模型收益。

准确命令、环境与原进程身份集中于准备目录的`formal_launch.py`、`formal_tmux_dispatch.json`、
`formal_launch.json`及`formal_launch_verification.json`；原进程均已退出。
`formal_exit.json`与`formal_launcher.log`保留原后置审计失败返回及完整栈。
`949b095`修复跨设备float32尺度比较，`7431e2e`增加显式只读恢复审计；修复不改变训练
设置，原训练源码、工件和失败状态均保留。独立完成审计及349项工件指纹读回均通过；
仅重放保存分数和采样，不声称重新执行模型forward。原因、验收及绑定集中于
[后置审计修复](analysis/optimization_batch_20260912.md#a22后置审计修复)。
预登记机制诊断的CPU入口（`da8ae0f`）已完成本轮执行；实现证据与结果边界集中于
[固定诊断读法](analysis/optimization_batch_20260912.md#a22机制诊断的固定读法)。
