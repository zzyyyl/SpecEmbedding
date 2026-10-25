# A35：参考MSAlign v2增加独立CE输入

## 状态与主要假设

状态：**训练及完整验证审计完成，未晋升决定已冻结；CE诊断及独立复核完成，完整配对分组测试执行中**。本项对应用户“参考MSAlign2对CE的处理”
的新增授权；已核验其arXiv v2及官方编码器。CE输入链路已实现并通过有界synthetic、
静态检查和独立代码审查；完整资源、parent真实重编码及A35验证轨迹已核验。

## 已审计的验证选优结果

seed42，完整有效验证19,423条，按Top-1优先、MRR破同分选中**同一epoch16 checkpoint**；
共21轮早停。checkpoint SHA-256为`3488b0d52a97f29e769f00a7568545df8e48b3301f86832ba5a6393535d2760a`。
下表仅为该权重与本轮fresh A12的同口径验证结果，不拼接不同epoch最高值，不是test结果。

| 指标 | Fresh A12 | A35 epoch16 | A35−A12 |
| --- | ---: | ---: | ---: |
| Top-1 | 17.3660% | 16.8666% | −0.4994个百分点 |
| Top-5 | 40.8330% | 40.7455% | −0.0875个百分点 |
| Top-10 | 55.7226% | 53.5808% | −2.1418个百分点 |
| Top-20 | 67.5745% | 65.3349% | −2.2396个百分点 |
| MRR | 0.293054 | 0.286471 | −0.006583 |

完整候选回放、全轮194,119/19,423计数、选优权重及21轮资源审计通过。
Top-1/10/20及MRR超容差退步、没有Top-k增益，按既定规则**不晋升，保留A12**，
决定已在test前冻结。CE64简单全局拼接未支持本次检索改善假设，不能由此推断CE普遍无用。
机制敏感性及其解释限制见集中研究记录；完整配对分组测试尚待完成。单seed且反复使用验证集选型，不宣称显著性、泛化或SOTA。

## 主要假设

唯一主要假设：保留A12两塔与训练配方，在谱图全局表示后增加MSAlign v2的CE编码，
能够改善完整验证检索，而不会重现A26联合条件输入的深层排名退步。
本项只检验该CE输入通路，不把CE与加合物同时加入，也不更换谱图预训练结构。

## 依据、区别与反证

[集中研究记录](analysis/ce_input_msalign_v2_20261024.md)保存版本、原文、官方代码及
竞争解释。MSAlign arXiv:2605.19752v2附录B.3明确使用64维、输入除以100的Fourier
编码及缺失向量；官方固定commit`d365d1fd7ffb2872cbaef7c7d810ad1962ff0acc`可核验。
原论文冻结外部编码器、划分和完整模型均不同，未提供这一数值缩放的独立收益证明。

A26使用raw CE128并联合adduct128，验证Top-1/MRR改善但Top-10/20超容差退步，未晋升。
本次采用新版CE-only配方，能够隔离显式CE输入相对A12的效果；不能由A26推断CE有害，
也不能将A35与A26差异解释为单独的缩放消融。不复用test分组结果作为训练选项依据。
若完整验证仍退步或仅有前列/深层取舍，削弱本配方，不追加维度、尺度或seed扫描。

## Parent、初始化与固定配置

Parent固定已完成审计且晋升的A12 epoch22：
`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a12_20260911_topk256/alignment42_topk256/best_model_stage2.pth`，
SHA-256 `dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
绑定依据为`audits/optimization_a12_a13_decisions_20260911/decision.json`中的A12最终决定；
启动时重新核验checkpoint、selection、audit及配置指纹。

seed42从头随机初始化两塔，不加载parent权重续训；parent只作本次fresh完整验证。
先按A12原顺序构造模型，再以独立CPU随机流初始化新增缺失向量（标准差0.02），
扩展谱图对齐投影64列并置零，保留原列、bias及调用方RNG，使初始函数与同seed A12一致。
独立随机流固定为3,500,042，并保存初始化回执；不扫描初始化。

路径为`normalize(spec_proj(concat(h_spectrum, encode_CE)))`。
对已知原始CE值e，第j个sin/cos对的相位为`(float32(e)/100)/10000^(j/32)`，j=0..31。
缺失由独立learned unknown64表示，不把已知零当缺失，不填补、裁剪或改变单位。
CE字段来源、raw文本/数值、known mask及实际float32输入分别保留；非有限已知值拒绝。
adduct和instrument仅作分组记录，不进入模型；A26旧配置/权重必须保持原行为。

继承A12：原Transformer谱图塔、GINE分子塔、batch128、质量block32、均匀自然负例预算16
（小池按原采样器取可用负例，不补采、不丢query）、
候选交叉熵权重2、原双向批内目标、AdamW学习率1e-4/weight decay1e-4、余弦周期100、
最大100轮、patience5及原增强/裁剪。候选交叉熵的CE缩写与collision energy是不同概念。
不引入外部训练数据、额外模型、reranker或生成路径。

MassSpecGym v1.5完整train194,119；原val19,429减既定六项后19,423；test17,556。
保持自然Mass候选、二维身份、无forcing、去重/并列规则与完整样本。
正式训练的worker数、缓存预算及预取须在启动前绑定；若改变执行随机过程，先核验
影响，不把新执行设置静默当作原A12配方。

## 缓存、隔离与资源准入

以下为**启动预算及资源实测，资源审计已通过；每个正式阶段仍重新核验准入**。新增CE不改变规范分子图或
tokenizer；只在来源和完整构造指纹一致时只读复用固定图缓存。条件缓存单独重建并
保存新版配置/源码/输入指纹；不复用A26的旧条件回执，不覆盖或删除旧运行工件。
任何构造变化使旧回执失效时重建到新目录，不能改写指纹绕过检查。
学习embedding、配置、输出、runtime、日志及临时目录独立，全部位于外部存储。

| 阶段 | RAM峰值初估 | VRAM初估 | 时间预算与依据 |
| --- | --- | --- | --- |
| 公式/保存重载synthetic检查 | 1–4 GiB，单进程 | 无GPU | 1–5分钟；小张量，不加载完整数据 |
| 全量元数据/输入准备 | CPU02已测任务RSS3.49 GiB、低频PSS3.40 GiB；官方预检RSS3.95 GiB、低频PSS2.76 GiB | 无GPU | CPU02含守卫约162秒，官方预检约59.6秒；暖缓存观测，冷启动仍留10–60分钟预算 |
| 正式运行CPU输入导入 | 已测任务RSS1.17 GiB、低频PSS0.76 GiB；AS16/DATA8 GiB、任务RSS停止16 GiB、无worker | 无GPU | 含guard约32.1秒，完整复制和复核通过；暖缓存观测，冷I/O仍有不确定性，不读取测试指标 |
| 完整训练及最大形状压力 | 正式训练任务RSS峰值21.45 GiB、低频PSS峰值7.45 GiB，并发worker最多4；启动预算16–32 GiB | 正式21轮本进程allocated峰值3.67、reserved峰值8.29 GiB；独立合成压力峰值15.35/17.30 GiB，不混同自然训练峰值 | 正式21轮合计12,620.49秒（3.51小时），含guard约3.53小时；准入等待单列，证据`completed_training_resources_01.json` |
| 完整验证/fresh parent | 03实测任务RSS峰值8.55 GiB、低频PSS峰值4.15 GiB；正式阶段仍预算8–24 GiB | 03本进程allocated峰值约0.41、reserved约1.57 GiB；A12 fresh另行核验 | 03完整827,600分子及19,423 query验证约48.5秒，含初始化/绑定的计算阶段约78秒；正式阶段保留5–20分钟保守预算 |
| 保存/重载、独立审计 | 4–16 GiB任务RSS | CPU审计无GPU；重载另测 | 保存每轮1–3分钟，已含在整轮预算；最终审计0.5–2小时 |
| 冻结后完整Mass/Formula测试与分组 | 暂估6–20 GiB任务RSS；单进程DATA24/RSS停止32 GiB，CPU审计DATA8/RSS停止16 GiB，无worker | 暂估allocated 1–8、reserved 2–12 GiB；24,000 MiB准入，必须记录实测峰值 | 四次预测及CPU阶段暂估20–90分钟，队列另计；依据A34最终worker0/batch512，当前batch1024仅作保守外推 |

训练上限100轮按首轮吞吐线性外推约18.5小时，非全程测量；预算仍保留25–75小时，
另加准备、fresh parent、审计及测试约2–7小时；
不是完成时间承诺，不依赖早停保证。排队时间未知，共享负载、worker与冷缓存影响较大。
新CE只增加小投影，但RAM估计覆盖原数据路径，不能按新增参数量替代完整资源测量。
显存预算须覆盖batch128、16负例、最大图/峰序列、完整optimizer step与全部验证编码，
同时报告allocated/reserved及设备实际占用。首个小batch不足以通过正式启动门槛。

受限验收拟使用现有用户态保护：CPU准备候选AS16 GiB/DATA8 GiB，CUDA候选
AS64 TiB/DATA32 GiB，任务RSS停止阈值48 GiB；最多4个受管子进程，每个绑定后DATA8 GiB。
CPU准备启动瞬态为main与4个子进程各8 GiB、合计40 GiB；GPU阶段瞬态按各32 GiB
计160 GiB，而非绑定后的低限额；
另留系统128 GiB和其他负载32 GiB，主机MemAvailable门槛保守沿用321 GiB。
若CPU输入导入与GPU资源阶段并行，任务RSS预算合计64 GiB，启动分配预算按
160+8 GiB计；CPU导入额外使用329 GiB主机余量门槛，并使用独立`cpu_input_import_01`
runtime。其命令、输入指纹、并发预算及完成入口集中于审计根内`cpu_input_import_plan_01.json`，
输入导入成功仍不代表正式训练或资源验收通过。
这不是整项任务cgroup硬限；须验收真实rlimit、哨兵、全部进程覆盖与身份限定清理。
依据为`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/`
内`cpu_prepare_guard_04/receipt.json`、`formal_alignment42_guard_03/receipt.json`及
`full_validation_guard_03/receipt.json`，三阶段均退出0且保护清理通过。
CPU准备RSS13.119 GiB/PSS3.266 GiB来自其snapshots；不将主进程或低频PSS当任务RSS峰值。
GPU训练A34既有任务RSS20.18 GiB只作外推，不是A35验收；不为未测CE准备直接放宽分配限额。
通用runner的A34 CPU leaf拒绝条件缓存，因此另用A35专用受保护叶子，不放宽旧scope。
若需调整worker/prefetch/pinned memory或缓存预算，在排队前回填实际值和影响。

只恢复单卡，显式cuda:N；02失败后拟将资源验收门槛提高为空闲至少24,000 MiB，
利用率仅记录，每30秒连续120秒及派发前复查。优先使用物理GPU1的显式UUID，
仅显露该UUID并使用逻辑`cuda:0`，保留科学manifest/runtime/argv的逻辑设备配置；
manifest中的`gpu=0`保留为原计划设备，实际物理索引、UUID及逻辑映射须单独绑定并审计。
相同测量与完整验证必须使用同一物理UUID，不能把两张卡容量相加。
此门槛覆盖已测391节点/420边、128×16合成压力，本轮完整验证已验收；正式各轮仍
记录实际峰值，不将资源准入称为独占或无OOM保证。
复用现有每卡claim/单次派发机制，启动前核验现有任务、队列、锁、UUID及固定源码；
不重复启动监测器，不修改活跃源码，不因OOM/超限自动重试或减少正式数据/负例。
当前决定：实现、独立代码复审、CPU准备、CUDA两阶段资源审计及fresh基线科学审计
均通过，按原配方单次派发正式训练；每阶段仍重新等待并复查GPU及主机余量。
准备与训练保持4个worker，BLAS/OpenMP等线程限制为1；CPU并行预算按主进程、
4个worker及轻量控制进程计，启动时记录逻辑核数与负载，不能把GPU空闲当CPU独占。

资源验收分为CPU全量准备、CUDA完整训练输入扫描与两步/最大形状测量、完整验证三阶段，
分别使用3600、7200、7200秒计算截止；GPU准入等待不计入计算截止。外层控制器须与
现有内存supervisor通过PID/starttime绑定，超时仅通知其自身supervisor清理原任务；
内部Python计时不能代替DataLoader挂起时的外部截止。每阶段回执须绑定实际输入、
A12固定配方与parent、同一preflight及保护终态，最终资源审计重新核验工件哈希。
这些是真实运行的待验收条件；工具检查通过不代表资源通过，也不允许自动重试。

必要实现验收说明：CE链路专项42项通过；正式配置、选优审计、adduct、v1.5入口和
检索验证回归136项通过，另1项既有两worker缓存验证在当前及未修改的固定源码上均
超时（DataLoader等数据）。不将其记为通过，也不归因为CE收益或回归；正式四worker
数据路径仍须在本轮受保护资源验收中实际通过，不通过则不派发。
专项测试只证明synthetic链路与strict roundtrip，不代表已加载真实A12/A26权重，
也不代表训练、资源、选优或分组测试完成。初始化与条件缓存的兼容边界见集中研究记录。
资源探针、截止控制与单阶段派发器修复后合并96项受限synthetic测试、Ruff及限定编译通过；其中真实
小进程覆盖原内存supervisor、storage、adapter、回执及超时清理，测试专用路径检查
替换为临时目录、预算为小型synthetic值，GPU准入仅mock；不是正式资源验收。
实现检查与源码哈希集中保存于下表的`resource_tool_checks_07/receipt.json`。
首次CPU准备因误读缓存payload的`provenance`字段失败；接口已修复，02完整准备及
guard/deadline交叉封存通过，完整train194,119和可用val19,423及CE缓存已绑定。
01失败和清理工件保留于`cpu_prepare_failure_01.json`，不记作模型失败或新增attempt。
CPU通过不代表CUDA或正式训练通过；官方runner已以`--write-preflight`生成命令，
没有执行GPU阶段。CLI封存参数分发与canonical preflight格式的接口修复单独验证，不改配方。
正式GPU单阶段派发器一并通过上述检查及独立复审；在实际导入输入上
以有界流式哈希核验manifest、数据、候选、验证索引及parent权重，不反序列化或启动GPU。
当前回执为审计根内`resource_tool_checks_07/receipt.json`；旧版回执保留，
仅证明实现与内容绑定可用，不代表资源或模型通过。
CUDA测量01在自然小候选池处失败：探针错误要求每query恰有16个负例，而A12原采样器
返回`min(16, 可用二维负例身份数)`，保留所有query。修复仅使探针按原协议计数，
不扩大/缩减负例预算、不补采、不改变训练；原始失败、保护与清理证据为
`gpu_measure_failure_01.json`。本次未完成资源扫描，不是OOM或模型失败，不自动重试。
修复后逐query重放原采样器，比较实际负例数量、候选索引及来源位置，再审计完整训练
直方图和摘要；合成压力仍为128×16。新guard使用独立`resource_workspace`保存临时
runtime、progress和trainer目录，成功phase/state仍要求独占创建，不覆盖旧失败工件。
测量02随后因CUDA OOM失败，本任务当时约9.34 GiB，同卡另一进程约14.23 GiB；
主机RAM未超限，保护清理通过。新workspace进度显示已扫描194,119 query/1,517批，
但未生成最终phase报告，不能称完整资源或采样审计通过。证据集中于
`gpu_measure_failure_02.json`；后续按更高准入门槛及显式单卡映射重新验收，
不降低batch、完整数据或负例预算，也不干预其他任务。
GPU适配实现将实际物理索引/UUID、逻辑设备及准入样本独占记录在guard的
`gpu_binding.json`，两阶段及正式派发前重新交叉核验。资源报告同时保存本进程
PyTorch allocated/reserved当前值与峰值、设备期末瞬时用量及分阶段耗时，明确设备
瞬时用量不是阶段峰值、可含其他进程。正式准入前人工复核非空阶段耗时为正、
阶段跨度不超过总耗时；两步已取数的optimizer测量不能冒充完整epoch。
GPU准入03在计算前因适配器传入双卡固定列表而被公共等待器拒绝；修正为仅传已选
UUID对应的单卡列表，不放宽公共校验，证据为`gpu_measure_failure_03.json`。
新增回归直接调用公共claim等待器和GPU池等待器，以合成快照/时钟核验真实接口，
不再仅mock等待函数；测试通过仍不代表已完成GPU资源测量。

完整验证01因multiprocessing张量共享的Unix socket路径超长而无法推进，外层7200秒
截止触发并完成身份限定清理，未生成完整验证报告；不是模型结果。launcher报告的TMPDIR
长83字节，但原helper又将有效TMPDIR改为资源根内109字节路径，加上Python的
`pymp-*/listener-*`后约141字节，超过Linux pathname socket的107字节上限。
实际任务RSS峰值5.80 GiB、低频PSS峰值1.54 GiB，未见OOM。诊断和原始证据指纹为
`gpu_full_validation_failure_01.json`，有效路径的源码更正为
`gpu_full_validation_runtime_diagnosis_addendum_01.json`。02因原helper复用失败遗留内部目录
而拒绝执行，保护完整且清理通过，证据为`gpu_full_validation_failure_02.json`。
修复改用guard独立工作区，保留并核验外部短TMPDIR、重置Python tempfile缓存，超长即拒绝。
受保护的真实helper及4-worker小张量IPC验收已通过：短路径正常收到四批，独立83字节
原始TMPDIR复现错误，双方worker注册及清理均核验；回执为
`gpu_full_validation_ipc_smoke_02/{short_path,long_path}/receipt.json`，1项opt-in测试通过，
不代表完整数据资源验收。完整验证03使用独立外部runtime
`/data1/zyl/SpecEmbedding/runtime/a35fv03`显式派发；不修改数据、模型、worker数或选优协议，
不覆盖失败工件或自动重试。03完整验证、保护清理及截止通过，所有阶段封存后
`resource_probe_02/resource_audit.json`为`passed_resource_only`且无pending；这不是模型收益。
原R2模型/loader/缓存/evaluator和资源压力计算不变，故保留measure04的已封存证据。

训练完成后的独立工具已实现并验证，完整科学审计与CE诊断独立复核均通过。完成审计从真实
CPU导入与GPU派发回执构造内存证据视图，保留原科学重放逻辑，不补造`status.json`；
CE诊断在同一最终选中权重上顺序fresh评价原始CE与一次固定train-known raw中位数替换，
未知CE及原缓存不变。修复累计worker登记计数解释后，74项相关回归、实际终态guard接口及
真实完成审计到CE诊断的CPU接口预检通过；原失败审计为`completion_audit_failure_01.json`，
原训练未重跑或改动。CPU完整审计预算AS32/DATA16/RSS停止24 GiB、无worker；CE诊断沿用CUDA阶段
AS64 TiB/DATA32/RSS停止48 GiB及4个受管worker，暂估5–20分钟、任务RSS8–24 GiB，
CUDA参考完整验证峰值allocated0.41/reserved1.57 GiB但须实测；均保留321 GiB主机余量。
后处理只在正式训练终态后执行，不与其争用GPU或扩大并发。

完整分组test通过固定R2入口逐阶段执行，避免旧batch入口固定的不兼容预测版本。
独立推理配置仅将`retrieval_validation.num_workers`由4改为0，分子batch1024、谱图batch128
及其他参数保持不变，fresh A12与A35共用；R2推理worker>0使用未受管spawn，改为单进程
以满足现有保护，不更改训练配置、划分、候选或身份规则。现有A34最终实测实际也为
worker0，但分子batch512，不冒称同配方资源验收。预登记资源、来源及阶段顺序为
`grouped_test_plan_01.json`；正式冻结checkpoint与validation决定后才启动test。

## 预登记诊断与验收

实现验收包括官方公式数值对照、known-zero/missing分离、无效输入拒绝、无adduct依赖、
两步优化后新增通路梯度、初始函数/RNG隔离、旧A26兼容和新checkpoint严格重载。
无CE的A12配置不得触发新通路，其checkpoint在新代码下须严格重载并保持原输出。
训练/evaluator须消费同一实际CE且保存变换来源，不能仅缓存字段却未送入模型。

完整验证按原Top-1优先、MRR破同分选取同一checkpoint，报告Top-1/5/10/20、MRR，
与本次fresh A12比较；Top-k绝对Recall比例容差0.002（0.2个百分点），MRR容差0.002。
沿用至少一项Top-k提高超过0.002、且五项均无超过各自容差退步的整体晋升规则。
预期现象是完整检索改善、深层排名不超容差退步；若未出现则不晋升。
选中模型可在验证已知CE组做一次训练中位数替换的固定敏感性诊断，详见研究记录；
这不改变checkpoint或参数，不把辅助loss/梯度/敏感性当作检索收益。

完整计数、全量轨迹、自然候选、选优及独立审计通过后冻结决定和权重，再做完整test。
固定核心分组保留simulation true/false、原始CE已知/缺失×H/Na、仪器缺失及仪器类型。
两类候选均报告查询数、Recall@1/5/20、MRR、目标/预测覆盖及失败原因，无法输出者
在完整分母计未命中；CE缺失本身不计失败。逐query保留实际输入及原始条件，
互斥分组须完整无重复；基线同查询、候选、身份、并列规则与evaluator配对比较。
Formula明确称为formula-conditioned retrieval。主报告使用独立官方候选顺序/二维身份
评价；cache-local exact-target-SMILES仅作敏感性视图。新缓存须单独审计，不能继承
旧缓存结论；仅核验保存候选/身份而没有fresh loader重编码或alignment重训时，
限定称为official-compatible candidate/identity audit。
不得依据测试子集选超参、CE处理或下一选中checkpoint；单seed不宣称显著性或SOTA。

## 集中工件入口

下表中明确标注“已生成”的仅为准备工件；其余位置为预登记，**不代表已有运行**。
启动时写入实际固定commit和回执。

| 内容 | 计划位置 |
| --- | --- |
| 运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a35_20261024_topk256/` |
| 科学配置与预检固定源码 | `/data1/zyl/repos/SpecEmbedding-a35-ce-v2-r2-20261024/`，detached commit `c2a4371bdc90df056b00ebbf929dba95ffe119e5`；已有源码保留不改 |
| 当前资源验收与正式派发固定源码 | `/data1/zyl/repos/SpecEmbedding-a35-ce-v2-r7-20261025/`，detached commit `28829abb6855497159cd5f4c695bbe9aad37bd8c`；科学模型、loader、缓存及evaluator不变的证据为审计根内`compute_equivalence_05.json`；正式阶段只包装原manifest中的R2命令，旧固定源码保留不改 |
| 完成审计与CE诊断固定源码 | `/data1/zyl/repos/SpecEmbedding-a35-ce-v2-post-r2-20261025/`，detached commit `fb8145f42ae3d6c821b3c4b538270435ac4caf7d`；实现检查为审计根内`postprocessing_tool_checks_02/receipt.json`，实际接口检查为`completion_contract_guard_01/receipt.json`与`ce_sensitivity_contract_guard_01/receipt.json`；旧固定后处理源码保留 |
| 资源/输入/初始化/保护验收 | `/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/` |
| 已生成的官方编码器原文/来源归档 | 上述审计根内`literature_01/official_encoders.py`、`literature_01/manifest.json`；未执行下载代码 |
| 已生成的实现检查回执 | 上述审计根内`feature_checks_01/receipt.json`；含专项、回归与既有超时的边界，不是资源通过回执 |
| 已生成的资源工具实现检查 | 上述审计根内`resource_tool_checks_07/receipt.json`；保留旧回执，不代表CUDA资源验收 |
| 当前CPU准备请求 | 上述审计根内`prepare_control_02.json`、`cpu_prepare_prelaunch_02.json`；同模型、数据和预算，固定新源码与独立输出，01回执保留 |
| CPU准备完成证据 | 上述审计根内`cpu_prepare_guard_02/receipt.json`、`deadlines/prepare_02.json`、`resource_probe_02/phases/prepare.json`与`prepare.guard_binding.json`；完成、保护及清理均通过 |
| 官方CPU预检完成证据 | 上述审计根内`runner_preflight_guard_01/receipt.json`、`snapshots.jsonl`；退出0、保护与清理通过；命令为`runner_preflight_command_03.json`，01/02仅为未执行的旧计划 |
| 已生成的独立配置 | 上述审计根内`params_r2.yaml`、`runtime_config_construction_02.json`；配置SHA-256为`f5b479480b4cd6b0b0379ffa2258c54c3fadb3be18bb07777eb8ae58bf0e4fb1`；旧`params.yaml`为未使用草案，保留追溯 |
| 实际预检接口验收 | 上述审计根内`preflight_contract_01.json`、`preflight_contract_guard_01/receipt.json`；13项绑定匹配，退出0及保护清理通过，不代表GPU验收 |
| 正式CPU输入导入完成证据 | 上述审计根内`cpu_input_import_plan_01.json`、`cpu_input_import_dispatch_01.json`、`cpu_input_import_guard_01/receipt.json`及`snapshots.jsonl`；运行根内`formal_cpu_input_import_receipt.json`和`cpu_leaf_receipts/{import_v15,import_validation}.json`，退出0、完整计数及保护清理通过，未加载权重或启动训练 |
| 当前全量资源验收根 | 上述审计根内`resource_probe_02/`，CPU准备、measure04、full-validation03均完成封存；`resource_audit.json`为passed_resource_only，`resource_audit_guard_01/receipt.json`保护清理通过；旧失败工件保留 |
| CUDA训练形状测量完成证据 | 上述审计根内`measure_control_04.json`、`gpu_measure_guard_04/receipt.json`、`deadlines/measure_04.json`、`measure_seal_guard_01/receipt.json`及资源根内`phases/measure.json`、`measure.guard_binding.json`；完整194,119条扫描、逐query自然采样、两步及最大形状压力、严格重载、保护清理和截止均通过；非正式模型结果 |
| 完整验证资源验收入口 | 上述审计根内`full_validation_control_03.json`、`gpu_full_validation_guard_03/receipt.json`、`deadlines/full_validation_03.json`、`full_validation_seal_guard_01/receipt.json`及资源根内`phases/full-validation.json`与`full-validation.guard_binding.json`；完整计数、保护及清理通过，01/02失败证据保留 |
| 正式阶段准入及fresh基线入口 | 上述审计根内`formal_gpu_admission_01.json`、`formal_baseline_guard_01/receipt.json`、`baseline_scientific_audit_guard_02/receipt.json`、`baseline_scientific_audit_02.json`与`baseline_validation_audit_receipt_01.json`；运行根内`stage_dispatch/baseline_validation.json`及`baseline_validation/{metrics.json,baseline_epoch000.pt}`；19,423条逐query分数独立重建及绑定通过；01审计调用参数错误的工件保留，02按公共接口的三字段图指纹核验，不改评价 |
| 正式训练派发入口 | 上述审计根内`formal_alignment_prelaunch_01.json`、`formal_alignment_dispatch_01.json`、`formal_alignment_guard_01/receipt.json`；运行根内`alignment42_topk256/initialization_receipt.json`、`align_train.log`与`stage_dispatch/alignment42.json`；训练正常退出，保护、清理与全量计数已审计 |
| 独立runtime | `/data1/zyl/SpecEmbedding/runtime/a35_ce_v2_20261024/` |
| 条件缓存 | 上述资源验收根内`inputs/spectrum_condition_cache/`；全量准备时新建、独立审计，后续只读绑定 |
| 选优、fresh parent、日志、资源 | 运行根内`alignment42_topk256/alignment_selection.json`、`baseline_validation/metrics.json`、`alignment42_topk256/align_train.log`、`alignment42_topk256/resources/` |
| 完成审计及决定 | 上述审计根内`completion_audit_02.json`、`completion_audit_guard_02/receipt.json`、`validation_decision_01.json`、`completed_training_resources_01.json`及`grouped_test_final/selection_freeze_01.json`；完整验证审计、不晋升决定及测试前冻结已完成，补充评价尚未完成 |
| CE敏感性及独立CPU复核 | 上述审计根内`ce_sensitivity_01/diagnostic.json`、两臂保存快照、`ce_sensitivity_cpu_audit_01/{audit.json,analysis.md}`及`ce_sensitivity_cpu_audit_terminal_01.json`；全部19,423条排名重建吻合，保护与清理通过；结果和独立编码变化限制见集中研究记录，不用于晋升 |
| 完整分组test及配对 | `/data1/zyl/SpecEmbedding/evaluations/grouped_a35_ce_v2_20261025_topk256/`；配对评价执行中，未完成整体审计；审计根内`grouped_test_final/`保存四项CPU预检、各预测请求及派发/终态/保护工件，`grouped_test_plan_01.json`及`params_grouped_workers0_01.yaml`固定协议和资源预算 |

最终验证决定：不晋升，保留A12；`validation_decision_01.json`及
`grouped_test_final/selection_freeze_01.json`已固定验证结论和测试权重清单，后续评价不更改选型。
CE诊断及独立复核完成，完整配对分组测试尚未完成，因此本尝试仍有补充评价待办。
