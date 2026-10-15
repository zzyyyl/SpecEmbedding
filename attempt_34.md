# A34：谱图峰对质量差注意力偏置

## 状态与决定

**全量训练、独立验证审计和最终不晋升决定已完成；保留A12。完整测试及分组评价待完成。**
seed42、Mass自然候选、二维身份、有效验证19,423条；按既定Top-1再MRR选中epoch5，
同一`best_model_stage2.pth` SHA为`dddc9533c1befc7206657cfb6bf2bb4da10336fd1d1124fc98c985756b01b501`。
训练在epoch10按原patience5早停。下表只使用该checkpoint及正式03重新编码的fresh A12：

| 验证指标 | A34 epoch5 | fresh A12 | 差值 |
|---|---:|---:|---:|
| Top-1 | 11.321629% | 17.474129% | −6.152500个百分点 |
| Top-5 | 31.282500% | 40.869073% | −9.586573个百分点 |
| Top-10 | 45.482160% | 55.748340% | −10.266179个百分点 |
| Top-20 | 56.973691% | 67.636307% | −10.662616个百分点 |
| MRR | 0.216708140 | 0.293772785 | −0.077064644 |

独立审计为资源审计根`completion_validation_01/receipt.json`，完整训练/验证计数及四个
Pareto候选均已核验，全部未达原晋升规则。冻结决定在
`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/metadata/decision.json`，
SHA为`b09138c3a90788a5ccd91112218d4cd53c4b74bac0682842f1e485eb3fa0c51b`；
同目录`selection_freeze.json`绑定A12/A34固定权重，测试不能改变该决定。
本目标批次最多两个新增正式尝试；第二项须有新增证据，不机械恢复延后计划，A33仍因成本暂缓。

## 唯一假设、依据与反证

给每层谱图self-attention加入由有符号峰对质量差计算的可学习偏置，可能使有限数据下
的双塔更容易学习结构相关的峰关系，改善未见结构的完整验证检索。保持单谱输入，
不提供真值分子式、碎片标签、外部样本或权重，不改变分子塔、损失或候选采样。
这是显式关系归纳偏置，不是假定原Transformer无法表达质量差。

集中原文与本地依据见[既有P1研究记录](analysis/cross_domain_research_20260916.md#p1的证据与反证)。
[Pairwise Attention原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235698/)
Methods Eq.(3)–(11)定义质量差Fourier特征、共享MLP和逐层head偏置；Table2隔离Base/PA，
Table3显示大规模训练后增益缩小；[作者代码](https://github.com/statisticalbiotechnology/pairwise)
固定blob及公式已核验，版本、具体位置与差异见集中记录。全文XML已归档，来源与SHA见集中记录，不能把代码中
可选triangle模块当作必要机制。本次重新读取XML中的方法、资源和结果段落。

原论文是肽段de novo sequencing，断裂规律、解码器、训练规模及指标均不同；
不能把其precision增幅套到MassSpecGym检索，也不将本地变体失败归结为原方法无效。
本地A12固定权重的训练/验证候选差距支持研究泛化，但没有定位唯一原因，见
[固定模型诊断](analysis/research_generalization_20260913.md#固定模型训练验证候选差距cpu重建与采样回归已完成)。
A07只使用母离子—单峰差值残差，不检验峰对偏置；A08是Q/K归一化，也不检验本机制。
小分子重排、不同电荷/加合物及噪声峰可能使峰对差缺乏区分力，这是主要反证风险。
没有新增本地证据支持扩峰预算、换负例、扩大分子塔，故均不叠加。

## Parent与参数

绑定已审计并晋升的[A12 epoch22](attempt_12.md)，权重SHA为
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
正式启动前重验原selection、完成审计、晋升决定和本轮输入指纹。
从随机初始化训练，seed42；parent权重只用于本轮fresh完整验证比较，不作续训。
新分支在隔离CPU RNG中使用seed34042构造，逐层head投影权重与bias均零初始化，
保留共享层初始化与外部随机状态，不修改CUDA随机状态。官方初始化函数也将Wpw置零，
但保留A12共享初始化及隔离CPU RNG是本地适配，
使初始偏置为零，不称为原论文完整复现；初步梯度须核验head投影可以开始学习，
后续非零head权重下共享pair MLP也有有效梯度。具体设置进入严格配置与checkpoint。

继承A12：谱图4层512维/16头/FFN512、GINE4层128维、共同512维空间；
batch128、质量block32、最多16个自然二维负身份、候选CE权重2、原双向多正例目标；
AdamW lr/weight decay=1e-4、clip1、原增强及tau0.07；max100、cosine100、patience5。
train194,119条、有效val19,423条，六项既定验证排除不变。Mass自然候选、二维身份、
无forcing、完整选优不变。SpecEmbedding谱图侧预训练共享结构不修改，使用独立下游分支。

偏置形式为`softmax(QK^T/sqrt(d)+g_layer(MLP(Fourier(m_i-m_j))))`；
共享质量差MLP、逐层head投影及padding掩码是必要配套，不加入条件FiLM或额外辅助loss。
原文Eq.(10)明确两次线性变换之间只有一次SiLU；按参数定义采用
`fourier_dim→2×hidden_dim→hidden_dim`，不在输出再加激活。
原文Implementation Details已核验pair Fourier/hidden设置128/64，归档XML的SHA与集中
研究记录一致；本地固定波长范围0.001至10000，不复制其9层/8头、150峰、decoder或dropout。
质量差符号、Fourier运算及padding路径已与固定作者源码核对；本地主干与训练配方仍沿用A12。
保留原100个token预算。显式`max_tokens=100`与`max_batch_size=128`须在任何peak/pair
张量展开前检查；超限报错，不截取输入。实现不能用构造参数的静默fallback或随意删改机制。
配置字段包括fourier_dim、hidden_dim、min_wavelength、max_wavelength、init_seed、
initialization、max_tokens及max_batch_size。官方Fourier源码已解决XML排版疑点：
使用等比波长及先全部sin后全部cos；实现须通过小型数值对照后冻结。

组件、严格工厂重建及训练守卫分别已提交于`17f5d13`、`2d1c826`、`5e0ee61`。
小型对照已核验官方浮点运算顺序、零head初始学习及随后MLP梯度、padding、
公开特征入口尺寸拒绝和配置重载；定向回归通过。实现验证不等于资源验收或模型收益。
配置生成器已接入`pairwise_attention_successor_configuration`，默认`params.yaml`仅含
不生效的显式preset。对实际A12 runtime/selection的小型只读核验已确认生成配方通过
训练守卫；没有写入正式运行配置或派发。A12固定源码`e4b6ca5`对有向边独立采样，
因此生成器显式物化其未序列化的`edge_mask_mode=independent_rows`，不改变增强。
每卡显存门槛允许根据资源测量提高，GPU准入不替代主机内存保护；独立存储模板
由正式调用者绑定，不能复用A12可写runtime。资源预检模板已生成，绑定见下方
`configuration_binding.json`；正式运行配置与来源仍须资源验收后冻结。

## 资源、缓存与启动门槛

资源测量已通过，分阶段保护入口已实现并冻结；**固定R9训练被守卫主动终止，全部进程清理通过，未自动重试**。基础用户态保护及
生产CLI真实RSS止损、小型fork检查已通过，集中回执与限制见
[保护验收](docs/unprivileged_memory_protection_zh.md#已完成的基础验收)。须继续覆盖准备、全部worker/预取、
训练、完整验证及保存/重载，核验用户已接受的
[用户态组合保护](docs/unprivileged_memory_protection_zh.md)；它不等价于独立cgroup总量硬限。
先完成单卡验收；worker绑定前继承主进程限额的启动瞬态另计，不按稳态预算直接派发。
正式分阶段RAM/VRAM/时间预算集中于[单卡预算草案](docs/unprivileged_memory_protection_zh.md#a34正式单卡阶段预算草案)：
训练RSS16–32 GiB、单卡显存8–16 GiB；每完整轮约650–1,500秒，跑满100轮含核验约
19–44小时，GPU排队未知、early stopping不作保证。实际保护main DATA32 GiB/worker8 GiB、
整组RSS停止48 GiB、主机余量321 GiB；仅第一张卡，分阶段入口已通过57项定向回归和实际CPU阶段验收。
压力实测A34 allocated/reserved6.062/7.844 GiB，正例缓存容量及全库最坏batch仍有覆盖缺口，
不将张量大小、单步成本比或主进程RSS当全程保证。
CPU准备及极小CUDA兼容的先行预算集中于上述保护文档；它们不代替正式训练预算。
资源入口`288cc8e`已具备完整输入绑定、相同batch的A12/A34完整step、严格保存/重载及
完整验证资源测量；25项专项检查及配置层级修复的4项回归通过。CPU准备已完成完整输入核验：
train194,119、有效val19,423，4个worker注册及退出通过。整项采样RSS峰值13.12 GiB，
低频PSS峰值2.91 GiB（9次有效样本），总耗时93.314秒；RSS求和重复计入共享页，
不是独占RAM或完整训练峰值。UUID表示修复后极小CUDA兼容已通过，且新来源完整准备03
保留相同输入及batch指纹；均非正式训练。完整GPU step及保存重载的预算与实测见
[预检预算](docs/unprivileged_memory_protection_zh.md#完整gpu-step与保存重载的预检预算)。
当前R6完整step资源测量及严格保存重载已通过：A34/A12固定batch热步成本比1.7638，
完整验证与GPU压力资源测量已通过，正式保护入口、预算、完整CPU输入及fresh parent已验收；正式训练中断，修复验收前不重派发。相关预算见
[完整验证测量](docs/unprivileged_memory_protection_zh.md#完整验证资源测量预算)。
独立[压力与缓存测量](docs/unprivileged_memory_protection_zh.md#压力图与worker缓存增长预算)
GPU测量已通过并绑定`pressure_acceptance_01.json`；不能将资源通过当模型收益。
为利用GPU排队时间，图重建和四worker缓存窗口已作为独立CPU阶段先行测量，
不构造模型或分数；RAM14–24 GiB、VRAM0、时间1–5分钟/截止900秒，保护与并发
启动预算见[CPU压力阶段](docs/unprivileged_memory_protection_zh.md#gpu排队期间的独立cpu压力阶段)。
工具`2b4b79f`通过20项受限检查，但CPU01在加载数据前因截止时间参数重复传递失败；
原失败工件保留。修复工具`e2a6a0b`的CPU02已完成：105.720秒、整项采样RSS13.260 GiB、
低频PSS3.285 GiB（11/102次采样），四worker负例缓存均达到10,000条并正常淘汰，守卫和清理通过。
正例缓存尚未满容量；仅CPU资源验收，不替代完整验证/GPU压力/正式训练预算。

CPU形状诊断已覆盖194,119个query及25,046个target row：任意B128的字符串节点保守上界
为509,200，单次epoch1顺序中最高上界批为281,200；二者均不是实际节点峰值。
该批按负身份选最长字符串代表，未增强的2,176张压力图共有114,437节点、237,562有向边，
单图最大210节点。它是资源压力样本，不能称为正式随机采样内容或全库实际最大图。
不生成全库图或改变正式采样。实测整项RSS峰值3.345 GiB、低频PSS3.319 GiB（6次采样），
guard耗时54.173秒，守卫及清理通过；这不代替GPU峰值测量。
main AS16 GiB/DATA8 GiB、RSS停止阈值8 GiB、worker0、无预取，逐pool临时对象至多256项。
该阶段预算预留16 GiB加并行极小CUDA阶段8 GiB及系统128 GiB，内部截止900秒；无GPU分配。

后续分组评价已补齐显式worker0设置和受保护的完整test图缓存准备入口，分别通过22项、
13项synthetic检查；尚未执行本项测试推理。先行CPU准备沿用既定query manifest和分组，
只重建当前来源指纹要求的输入/静态图，不读取模型分数；预算见
[分组准备预算](docs/unprivileged_memory_protection_zh.md#完整分组测试的cpu准备预算)。
正式分组预测仍须在验证选优与决定冻结之后执行。

重新读取A12运行根的`alignment42_topk256/resources/stage2_epoch001.json`至
`stage2_epoch027.json`，同为batch128、自然16负例、完整train/val：
完整轮次609.6–752.5秒，其中训练568.6–702.1秒、contrastive验证3.75–6.53秒、
完整检索验证36.2–47.2秒。主进程lifetime峰值RSS为5.44–5.48 GiB，
明确不含worker，不能作为整项任务RAM预算；PyTorch allocated为3.26–3.67 GiB，
reserved为5.93–8.24 GiB，均不是设备实际占用或A34测量。
checkpoint阶段包含未发生保存的轮次，不能据其近零最小值估计重载/最终审计成本。
这些原始参考只用于后续外推和同输入对照，不证明新峰对张量的峰值、吞吐或并发余量。

先用受限synthetic验证公式/掩码/峰排列、关闭分支的A12等价、完整损失与梯度、
初始化与RNG、配置严格重载，再测实际logical batch128及16负例的完整训练step与验证。
与同设备、同输入A12对照CPU准备、transfer、GPU同步时间及allocated/reserved；
超过两倍计算成本且没有已测可修复瓶颈则延后，不通过截取正式数据或减负例救场。
可能的执行分块须另登记等价边界，不将移出计时窗口当提速。

固定分子图缓存在来源和构造指纹一致时只读复用；不跨优化步缓存学习embedding。
新增峰对关系随实际增强峰内容变化，不按分子ID或全局seed误复用。
所有新增配置、临时数据和工件均放外部独立runtime；不改活跃固定源码或共享环境。

## 预期现象与验收

预测：完整验证的正确目标相对最高错误候选的分数间隔与Top-1改善，
并没有超容差的深层排名/MRR损失。间隔统计对完整有效验证query使用相同候选与
原二维身份，包含目标排名失败，不按结果挑子集；它是结果解释，不另作选优标准。
若仅训练loss改善、验证无改善，则削弱本配置缓解泛化瓶颈的假设；若前列改善而
深层退步，则记录取舍，按原规则不晋升，不事后改为只看Top-1。

Top-1优先、MRR破同分选同一checkpoint；报告Top-1/5/10/20与MRR、fresh parent
及相对变化。沿用至少一项Top-k改善超过0.002、五项均不退步超过0.002的晋升规则。
完成全量计数、输入/权重/轨迹绑定和独立完成审计；单seed不称显著性或SOTA。
冻结验证选优和决定后才补全17,556条完整test的Mass/Formula及固定测量条件分组，
失败计入完整分母，不用test选择架构、频率或超参数。详细逐query路径引用原始工件。

## 工件入口（正式02追溯）

新正式运行根与formal runtime已创建，完整CPU预检、数据和验证索引导入已完成；
已核验原PID/starttime的`train_align.py --formal-fulltrain --seed 42 --device cuda:0`进程和设备日志，
来源为固定R9，独立runtime/输出不变；准入和进程启动均不等于训练成功。
旧20261014运行根仅完成CPU预检，导入前的JSON/YAML键顺序绑定失败已修复，
原根、R8源码及`formal_cpu_import_v15_guard_01/receipt.json`保留，不覆盖失败回执。
资源审计根已创建；原极小CUDA兼容派发已终止，准备记录不代表模型启动。
原GPU资源预检与准备03使用修复后的`8c891b4`，固定源码为
`/data1/zyl/repos/SpecEmbedding-opt-a34-20261014-r5/`；原失败和成功准备工件均保留。
完整验证入口的图缓存回执契约已修复并提交`e84f52c`，新固定源码为
`/data1/zyl/repos/SpecEmbedding-opt-a34-20261015-r6/`。准备04和step02已完成，
完整验证02因worker注册转换期间的限额检查被守卫终止，清理通过、输出为空；
保护器竞态已复现修复，完整验证03已通过；不改绑旧输入或覆盖原资源工件。
原CUDA兼容使用`9051708`及`/data1/zyl/repos/SpecEmbedding-opt-a34-20261014-r1/`，
原源码、pane与派发锁保留；修复须采用新来源、新阶段回执，不能复用已消费的派发。
正式来源`fee72c1`冻结于`/data1/zyl/repos/SpecEmbedding-opt-a34-formal-20261015-r9/`，
科学计算文件与已测R6逐字节一致，差异与SHA入口为`formal_source_equivalence_02.json`。
正式模板只改变外部存储路径，科学配置相同，入口`formal_configuration_binding_02.json`。
三个CPU阶段均退出0、守卫及清理通过，计数保持train194,119、raw val19,429和有效val19,423。
正式manifest绑定后不得覆盖。同一索引下fresh A12完整验证及CPU完成审计已通过；
seed42、有效val19,423、自然Mass候选/二维身份、CPU argsort既定并列口径下，
Top-1/5/10/20为17.335118%/40.724914%/55.650517%/67.569377%，MRR0.292470066。
稳定排序仅作敏感性视图，不用于改变选优或晋升。GPU验证含等待耗时181.429秒，
整项采样RSS峰值7.72 GiB；CPU审计69.233秒/RSS4.02 GiB；未使用test。
逐查询分数、权重与索引绑定以`baseline_validation/`和`cpu_leaf_receipts/audit_baseline.json`为准。

| 工件 | 计划路径或来源 |
| --- | --- |
| 正式运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a34_20261015_topk256/` |
| 选优与权重 | 运行根下`alignment42_topk256/alignment_selection.json`及`best_model_stage2.pth` |
| fresh parent | 运行根下`baseline_validation/metrics.json` |
| 日志和成本 | 运行根下`alignment42_topk256/align_train.log`及`resources/` |
| 准备/资源/完成审计与决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/` |
| 资源预检配置与输入绑定 | 资源审计根下`runtime_probe.yaml`及`configuration_binding.json`；这是资源检查模板，不是正式启动验收 |
| 原CPU准备与保护回执 | 资源审计根下`prepared_inputs_03/prepare_manifest.json`、`cpu_prepare_dispatch_03.json`及`cpu_prepare_guard_03/receipt.json`；原`prepared_inputs_02/`及01失败回执保留 |
| 修复后新来源绑定 | 资源审计根下`prepared_inputs_04/prepare_manifest.json`、`cpu_prepare_dispatch_04.json`和`cpu_prepare_guard_04/receipt.json`；完整输入准备通过，batch指纹与03一致；step02已完成，入口为`gpu_step_dispatch_02.json`、`gpu_step_launch_02.json`、`gpu_step_guard_02/receipt.json`及`prepared_inputs_04/measurement/measurement.json`，不代表正式训练或完整资源验收 |
| CPU形状诊断 | 资源审计根下`candidate_shapes_01/result.json`、`candidate_shapes_01/status.json`、`candidate_shapes_dispatch_01.json`及`candidate_shapes_guard_01/receipt.json`；固定源码`8cadeb1`、`/data1/zyl/repos/SpecEmbedding-opt-a34-20261014-r3/` |
| 分组评价输入与静态图 | `/data1/zyl/SpecEmbedding/evaluations/grouped_a34_20261014/inputs/{mass,formula}/`及`graph_cache/{mass,formula}/`；两类完整索引与图缓存均已完成全量审计，无模型预测或成绩。保护回执为资源审计根下`grouped_{mass,formula}_inputs_guard_01/receipt.json`及`grouped_{mass,formula}_graphs_guard_01/receipt.json`，图完成回执为各缓存下`preparation.json`和`audit.json` |
| 原CUDA兼容单次派发与终态 | 资源审计根下`cuda_compat_dispatch_01.json`、`cuda_compat_launch_01.json`及`cuda_compat_guard_01/receipt.json`；UUID表示校验失败，cleanup通过，未生成`cuda_compat_01/compatibility.json` |
| 当前CUDA兼容验收 | 资源审计根下`cuda_compat_dispatch_02.json`、`cuda_compat_launch_02.json`、`cuda_compat_guard_02/receipt.json`及`cuda_compat_02/compatibility.json`；显式cuda:0/物理UUID核验、守卫和清理通过 |
| 完整step资源测量 | 资源审计根下`gpu_step_dispatch_01.json`、`gpu_step_launch_01.json`、`gpu_step_monitor_01.log`、`gpu_step_guard_01/receipt.json`及`prepared_inputs_03/measurement/measurement.json`；旧tmux参数适配说明见`gpu_step_launch_adapter_01.json` |
| 完整验证资源测量 | 资源审计根下`full_validation_dispatch_01.json`、`full_validation_launch_01.json`及`full_validation_monitor_01.log`；01因资源入口误读图缓存回执字段在编码前失败，守卫及清理通过，`full_validation_guard_01/receipt.json`和`stderr.log`保留；`full_validation_01/`没有验证结果，CPU阶段汇总为`full_validation_cpu_time_01.txt`。修复及新来源验收前保持暂缓 |
| 修复后完整验证测量 | 同根`full_validation_dispatch_02.json`、`full_validation_launch_02.json`、`full_validation_monitor_02.log`、`full_validation_guard_02/receipt.json`、`full_validation_02/`及`full_validation_cpu_time_02.txt`；02因worker注册转换限额检查失败，清理通过、输出为空，不是模型退步或OOM结论 |
| 守卫修复后完整验证 | 同根`full_validation_dispatch_03.json`、`full_validation_launch_03.json`、`full_validation_monitor_03.log`、`full_validation_guard_03/receipt.json`、`full_validation_03/full_validation_resource.json`及`full_validation_acceptance_03.json`；计算核心仍R6、守卫`7010331`，两variant各完整编码827,600分子/19,423 query，已通过资源验收，无模型成绩 |
| 压力与worker缓存测量 | 资源审计根下`pressure_dispatch_01.json`、`pressure_launch_01.json`、`pressure_guard_01/receipt.json`、`pressure_01/pressure_report.json`及`pressure_acceptance_01.json`；工具`e2a6a0b`，核心R6/外层守卫`7010331`；已通过GPU压力资源验收，严格复用CPU02缓存观测，无模型成绩 |
| 独立CPU压力测量 | 资源审计根下`cpu_pressure_dispatch_01.json`、`cpu_pressure_guard_01/receipt.json`、`stderr.log`及`cpu_pressure_time_01.txt`；工具`2b4b79f`、`/data1/zyl/repos/SpecEmbedding-opt-a34-pressure-cpu-20261015/`，01在加载前失败，未生成压力报告 |
| 修复后CPU压力测量 | 同根`cpu_pressure_dispatch_02.json`、`cpu_pressure_guard_02/receipt.json`、`cpu_pressure_02/pressure_report.json`、`cpu_pressure_time_02.txt`及`cpu_pressure_acceptance_02.json`；工具`e2a6a0b`、`/data1/zyl/repos/SpecEmbedding-opt-a34-pressure-cpu02-20261015/`，已完成CPU资源验收，无模型结果 |
| runtime | `/data1/zyl/SpecEmbedding/rt/a34_pairwise_20261015_r9/` |
| 正式CPU预检与阶段回执 | 资源根下`formal_cpu_preflight_dispatch_02.json`、`formal_cpu_preflight_guard_02/receipt.json`及`formal_cpu_preflight_time_02.txt`；运行根下`cpu_leaf_receipts/`、`inputs_and_commands.json`和`runtime_params.yaml`，先行CPU阶段，不代表训练已派发 |
| fresh parent验证与完成审计 | 资源根下`formal_baseline_validation_{dispatch,launch}_02.json`、`formal_baseline_validation_guard_02/receipt.json`及`formal_cpu_audit_baseline_guard_02/receipt.json`；运行根下`baseline_validation/metrics.json`、`baseline_epoch000.pt`和`cpu_leaf_receipts/audit_baseline.json` |
| 正式训练单次派发 | 资源根下`formal_alignment42_{dispatch,launch}_02.json`、`formal_check_before_alignment_guard_02/`、`formal_alignment42_admission_02.{json,log}`及`formal_alignment42_guard_02/`；准入在受保护主进程内执行，不创建额外GPU监测器 |

必要基础设施说明：正式02训练在worker退出边界被内存守卫终止，原始终态为
`formal_alignment42_guard_02/receipt.json`，原因是同身份worker的VmData/VmRSS/VmSize字段组缺失。
清理通过，原R9和所有模型工件保留；未生成最终`alignment_selection.json`，不将已有best权重
或已完成轮次当最终结果。运行耗时2,528.422秒，整项RSS采样峰值20.055 GiB、低频PSS峰值
7.073 GiB，未达到48 GiB止损线；这不能排除采样遗漏，但当前证据不是OOM。
退出过渡竞态是待复现解释，持续存活的缺失字段仍必须失败关闭；不通过放宽限额或吞掉读数修复。
修复`9c47d15`及37项回归通过，固定R10真实生产入口32个小worker注册/退出验收通过，
回执`proc_exit_acceptance_guard_01/receipt.json`；保护等级和资源限额不变。
正式02完整轮实际耗时590–610秒，显存allocated/reserved峰值约5.85/6.80 GiB；
只作为相同配方重启的成本依据，完整轨迹仍引用旧`resources/`，不作为模型收益。
恢复采用新目录和新manifest，从随机初始化重跑同一A34，不续训部分best、不新增模型attempt，
完整输入、fresh parent及科学来源等价须重新绑定；旧工件与失败回执全部保留。

## 正式03恢复登记

完整CPU预检、两项导入及fresh parent验证/CPU审计均已完成，退出0、守卫和清理通过；
训练前受保护复查通过，固定R10正式03已完成完整train194,119/val19,423训练、既定早停及阶段完整性审计。
GPU和CPU守卫均退出0、全部worker清理通过；独立验证审计和最终决定也已完成，不用test选优。
固定来源为`/data1/zyl/repos/SpecEmbedding-memory-guard-20261015-r10/`，
commit `9c47d15`；科学计算与R9逐字节等价证明已保存。
新运行根为`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a34_20261015_r10_topk256/`，
新runtime为`/data1/zyl/SpecEmbedding/rt/a34_pairwise_20261015_r10/`。
只改变保护器和存储路径，原seed42随机初始化、全量样本、候选、损失、增强、选优与晋升不变。
准备/训练/验证/保存重载的RAM、VRAM、时间预算及321 GiB主机准入沿用已验收同配方，
实际完整轮成本依据见上段；GPU仍物理0/显式cuda:0、20,000 MiB/连续120秒，不恢复双卡。
新模板只改变save/cache及未使用的rerank输出路径，不新增rerank阶段。
CPU预检、导入、fresh parent验证/审计、训练前复查与训练依次单次派发，完成回执绑定后才继续。
计划证据位于同一资源根`formal_source_equivalence_03.json`、`formal_runtime_template_03.yaml`、
`formal_cpu_*_03`和`formal_{baseline_validation,alignment42}_*_03`；新运行根的
`inputs_and_commands.json`、`cpu_leaf_receipts/`、`baseline_validation/`和
`alignment42_topk256/{alignment_selection.json,best_model_stage2.pth,align_train.log,resources/}`
集中保存03实际工件，不借用02的中途权重、分数或完成状态。
manifest SHA为`0a34cd4ce5e3563a73f63fae9e33f1606121bb74c384edda899d97660bb4e7e8`；
原数据计数194,119/19,429/17,556，完整验证19,423及827,600分子、索引SHA与02相同。
三个CPU阶段各约71–74秒、整项采样RSS峰值约3.94–4.20 GiB，仍非模型结果。
03同一A12权重完整验证Top-1/5/10/20为17.474129%/40.869073%/55.748340%/67.636307%，
MRR0.293772785；这是GPU重新编码后的CPU排名审计，不是CPU模型推理。
03的checkpoint/index指纹与02一致，但稳定排序视图也发生变化，不能将该差异解释为新模型收益。
已复用两份分数核验：最大差3.58×10⁻⁷，27条Top-1翻转均处于同量级近并列范围，
完整CPU排名重放和前后输入指纹一致；支持数值微差放大解释，未锁定具体CUDA算子。
诊断回执为资源根`baseline_drift_guard_01/receipt.json`与`baseline_drift_diagnostic_01/report.json`。
保留03既定fresh对照和原排序/晋升规则继续同配方，不将跨次漂移当收益；最终若增益接近该量级，
补充同checkpoint重复验证解释稳健性，不据此临时放宽标准。诊断不新增模型attempt。

最终决定：正式03独立审计通过，五项验证指标整体退步，冻结不晋升并保留A12；完整test和分组评价尚未执行。
