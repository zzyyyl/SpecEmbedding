# A33：主机OOM详细报告与硬件适配验收

状态：**资源恢复验收及stat/pidfd竞态修复已完成；r3正式训练、验证选优、机制诊断与完整分组测试均已完成并审计，A33未晋升。结果和最终工件集中于[A33实验卡](../attempt_33.md)。**
原恢复目标是提交详细OOM报告、修改参数并达到可启动标准；当前目标进一步明确为
“接受目前成本，启动A33训练，完成训练后进行评估并记录文档”。本报告保留恢复证据，
正式模型结果集中于A33实验卡及其完成审计，不将资源模型作为正式结果。
不新增模型attempt，不缩减完整数据/负例预算，不修改活跃源码或旧工件。

## 事故性质与证据边界

此前2026-10-01的主机只读核验记录表明，2026-09-18 03:46:41 +08:00发生
`constraint=CONSTRAINT_NONE`、`global_oom`。被杀Python PID2272106、UID1010，所属组为
`/user.slice/user-1010.slice/session-36730.scope`；匿名驻留内存记录为1,035,554,740 kB，
约987.6 GiB，总虚拟空间1,099,141,076 kB。详细旧核验与保护路线见
[事故恢复记录](host_oom_recovery_20261001.md)。这是主机RAM事件，不是CUDA显存报错。

**不能确认的部分：**原记录没有argv、Python分配栈、checkpoint/source绑定或完整子进程树。
A33审计根未找到该PID；后续canonical准备请求绑定的是PID2319950/starttime1516684872、
源码`93ce2e1`，时间在事故之后，不能将其当被杀任务身份。不能将Graphormer、关系缓存、
多worker或某个N×N张量写成已确定唯一根因。

本轮2026-10-19再次尝试恢复原始证据：当前dmesg缓冲已无该PID/匿名RSS匹配；
可访问journal只列出2026-09-20以后的两个boot，并提示不具备系统日志组访问范围；
`/var/log/kern.log*`读取均被文件权限拒绝。未申请sudo、未修改日志权限、未重现大内存分配。
因此上述事故数字是先前核验记录，**本轮无法独立重新读取原始事故日志**；不会伪造新原始回执。
原进程早已终止，无法事后补取其/proc堆或栈。
事故事实首次入库于`c8b7380`（2026-10-01），不把本轮报告日期当事故日志日期。

本轮只读复核当前用户共享cgroup：RAM上限700 GiB、memsw无限、层级记账开启；
当前usage约8.64 GiB、max_usage约18.68 GiB、failcnt=0、oom_kill=0。
这些是当前boot/共享组的状态，不是A33独立任务账目；不能用当前零计数否认9月18日事故，
也不能证明事故时已经存在同一700 GiB限制。没有修改该组的任何控制项。

## A33自身已有资源结果

原资源报告与独立复核分别在外部A33 runtime和审计根，工件入口见文末。
已记录的首批及两组尾部CUDA资源case均成功，无CUDA OOM；正式训练目录尚不存在。
它们与上述主机事故的因果关系没有被证实。A33暂停的直接依据是计算成本超门槛。

| 固定输入/执行方式 | A12秒/步 | A33秒/步 | 倍率 | A33峰值allocated MiB |
|---|---:|---:|---:|---:|
| 原整批canonical | 0.05859 | 0.19048 | 3.25 | 5,598 |
| 分块+重算canonical | 0.05544 | 0.61682 | 11.13 | 1,854 |
| 分块+重算tail391（增强后361原子） | 0.05802 | 0.75554 | 13.02 | 2,307 |
| 分块+重算tail350 | 0.06188 | 0.78975 | 12.76 | 2,723 |

每case保留128 query、128张正图、2,048张自然负图。计算列是两次重置优化步骤的短测均值，
包含forward/backward/clip/optimizer及Python调度/同步，**不包含CPU数据准备**，不能当整轮速度。
原准入时实际空闲显存24,203 MiB，未验证仅10,000 MiB余量；尾部只覆盖实际测到的增强视图。

静态风险与事故区别：2,048负图若全部按391原子padding，单份FP32八头bias约9.38 GiB；
scatter与连续化副本同时存在约18.76 GiB，未计其他激活。这是代码形状估算，
不是测到的主机RAM峰值，也不是发生过的CUDA OOM。

## 竞争解释与本次处置

| 解释/风险 | 支持依据 | 反证或缺口 | 可区分动作 |
|---|---|---|---|
| CPU数据副本、预取与缓存叠加造成RAM增长 | 原配置4 worker，关系LRU每worker/每dataset各256 MiB；另有图/候选缓存 | 这些容量远不能单独解释987.6 GiB，事故argv/栈缺失 | 新正式候选配置先设worker0、关系LRU64 MiB，测进程树RSS/PSS和完整阶段 |
| 原子对关系展开或临时副本导致瞬时膨胀 | 已确认大图尾部；稠密路径/偏置按形状放大 | 不知道原事故是否走了该路径；当前分块case均成功 | 构造前预算、保留实际形状/张量字节、分块限额及真实尾部预检 |
| 重算和大量小块调度造成计算退化 | 分块重算比原整批慢，源码每次forward构造块元数据 | 尚未隔离各开销，不能全部归因checkpoint | 后续可单独诊断；用户本轮要求优先RAM，该GPU速度诊断暂停 |

只读代码核验进一步确认：CandidateAlignDataset/base共享全量分类谱映射，不存在已证明的
第二份全量深拷贝；但旧准备入口同时持有legacy prepared payload与新fulltrain context。
冷/热重放构造双batch、collate输入图与packed输出同时存活、前case局部变量延后释放，
均是可消减的瞬时重叠，不能据此反推出987.6 GiB事故就是这些对象造成。
单个391节点图的主要离散关系张量约`64×N²`字节，即9.33 MiB，另有Numba/NumPy临时数组；
批关系按`sum(N_i²)`packed拼接，不等于CPU端把全部图padding到最大N。
关系LRU现有常驻上限有效，但put先clone后容量拒绝，0容量/超大项仍会额外分配一次；
本次将容量检查提前，正常命中和独立副本语义须回归验证。

用户随后明确“只有RAM OOM，没有CUDA OOM，针对A33主要优化RAM占用”。
据此本次保留4层128维/8头/FFN512/10跳和原训练配方，也保留既有CUDA分块与checkpoint设置，
暂停尚未运行的checkpoint ON/OFF、GPU profiler和向量化速度诊断。优先实测CPU数据加载副本、
关系张量构造、LRU容量与临时对象释放。RAM通过与其他启动条件分别判断；
不把主机事故写成CUDA问题，也不把RAM下降直接写成旧两倍成本门槛已通过。

## 参数适配目标与约束

| 项目 | 原设置 | 本次优先候选 | 语义/风险 |
|---|---|---|---|
| train/validation DataLoader worker | 4 | 0 | 无worker复制/预取；吞吐须实测，不能预设加速 |
| 关系LRU | 每worker/每dataset 256 MiB | 每dataset 64 MiB | 保留相同关系算法与指纹；命中率可能降低 |
| 预取 | 多worker默认队列 | worker0不设置prefetch | 不向worker0传不兼容参数 |
| Graphormer编码块 | 128图、1,048,576 padded pairs | 首次诊断保留 | 不截断大图；单图超预算失败 |
| activation checkpoint | true | 保留true | 本次优先优化RAM，不改原CUDA方案 |
| 完整验证编码batch | 512 | 首次保留512，必要时降低 | parent同设置；改变后重新测量/绑定 |
| 训练query/负例/损失 | 128/16/原目标 | 不变 | 不用普通梯度累积冒充原in-batch损失 |

worker4→0会改变增强随机数的实际进程调度轨迹，不宣称与旧配置逐样本逐位相同；
seed42、抽样规则及增强分布不变，新配置须独立核验cold/warm缓存与重建后的RNG一致。

所有数据、缓存与runtime仍在`/data1/zyl/SpecEmbedding/`；固定输入只读、来源一致才复用，
派生关系构造参数改变即停用旧缓存；不删除原工件或活跃引用，不缓存跨优化步学习embedding。
当前未跟踪`SpecEmbedding/utils/graphormer_execution_profile.py`保留，不修改、提交或执行。

## 先行诊断资源预算（执行前登记）

2026-10-19主机快照：RAM总量约1 TiB、MemAvailable约972 GiB，128逻辑CPU；
两张RTX4090各24,564 MiB，空闲24,206 MiB、利用率0%。只是快照，启动前重新复查。
本次高资源准备串行，不与其他本项目高资源任务并发；当前先行阶段不使用GPU，不将两卡容量相加。

首次只做CPU完整输入核验与有界批次数据准备/关系缓存RAM诊断，不执行模型forward、GPU或正式训练。
RAM估计8–16 GiB：参考A34同候选输入主进程准备实测与旧A33准备工件，
计入完整train/val和候选元数据反序列化、图/关系LRU、一个完整logical batch及collate临时副本；
旧payload文件大小不是RSS估计，旧A33缺进程树RAM实测仍是主要不确定性。
VRAM为0，不构建两模型/优化器；预计3–30分钟、外部截止1800秒，
包括输入核验/Numba首次编译/有界数据窗口，不将该窗口称为完整训练轮或全量图遍历。
具体批次数和实际加载对象由实现审核绑定，未绑定前不派发。

保护沿用已验收用户态等级，CPU收紧为main AS32 GiB、DATA16 GiB、任务RSS停止24 GiB，
主机MemAvailable至少321 GiB；DataLoader worker0。来源核验若需短时git子进程，
最多4个，worker DATA8 GiB，新helper继承main限额的瞬态按最多80 GiB加系统128 GiB和控制32 GiB计；
不把“无DataLoader worker”误写成整项任务无子进程。全部线程1，有限时限，失联失败关闭。
仍不等价于cgroup任务总RAM硬限，采样突增/文件缓存/部分驱动分配覆盖缺口保留。
后续若需要完整训练/验证阶段RAM验收，须独立登记GPU预算并保持原CUDA参数；
GPU显式物理0/逻辑cuda:0，按UUID绑定，空闲至少20,000 MiB、30秒轮询/连续120秒及派发前复查。

CPU synthetic实现测试仅小图/小矩阵，RAM预算≤4 GiB、VRAM0、无真实数据，
AS16 GiB/DATA4 GiB、线程1、`timeout180`、临时目录`/tmp`；不以测试替代真实资源验收。
尾部、完整数据准备、完整验证和保存/重载必须依据首项实测重新登记RAM/VRAM/时间预算，
缺项不启动，OOM/超限保留证据后排查，不自动重试。

## 达到可启动标准的完成清单

- [x] 详细事故报告核对已知事实、身份时间线、缺失证据和RAM/VRAM区分，引用可追溯工件；旧内核原始日志本轮不可重读的边界已明确。
- [x] 执行参数实际写入独立配置，代码/loader/正式校验器确实使用，并完成必要实现回归。
- [x] 固定新源码/commit、配置、输入SHA、独立输出/runtime，保留旧源码/锁/队列/工件。正式源码`e9130a8`及208个既有运行时文件等价性已核验；输入、fresh parent及正式入口绑定见A33卡。
- [x] 数据准备和缓存路径通过完整train194,119/有效val19,423输入与形状预检；不使用test调参。
- [x] canonical与真实大图尾部完整logical batch测量通过，受保护且输出/loss/梯度/RNG检查有效。新CPU冷暖重放及既有同分块CUDA重放边界分别保留，不称worker4/0逐位等价。
- [x] 实测CPU取数/关系准备、完整训练step、完整验证与保存重载成本，给出有限窗口外推及最大100epoch预算；完整训练epoch未实测的边界保留。
- [x] 原两倍成本筛选线未通过；用户在当前目标中明确接受优化后的当前成本。这是本项成本例外，不将局部提速写成通过原筛选线，不改变资源保护或模型晋升标准。
- [x] 完整资源阶段的验证编码、保存/严格重载、全部子进程保护及终态清理通过，测量阶段容量/时间预算覆盖全程。未实测完整训练epoch或100轮，不把该阶段当正式训练全程保证。
- [x] 启动命令与设备/资源复查通过，实际训练入口已运行；`root_alignment_start_verification_01.json`核验身份、argv、配置、UUID与继承claim，A33卡/attempts已按真实状态更新。不是训练完成或晋升审计。

此清单验收资源恢复与正式启动；模型收益、训练完成、最终审计及SOTA均需独立证据，
后续状态与结果以A33卡及其原始工件为准。

## 原始工件入口

共同根为`/data1/zyl/SpecEmbedding/`：

| 证据 | 实际位置 |
|---|---|
| 原A33配置与输入来源 | `audits/optimization_a33_graphormer_20260916/config/` |
| 非事故PID的准备回执 | 同审计根`cpu_probe_prepare/start.json` |
| 完整训练候选尾部 | 同审计根`train_graph_tail/receipt.json` |
| 旧整批资源报告/复核 | `rt/a33_graphormer/probe/resource_report.json`；同审计根`gpu_probe_result/root_verification.json` |
| 旧分块准备manifest及尾部 | `rt/a33_graphormer/chunk_probe/run1/probe_manifest.json`、`tail350.pt`、`tail391.pt` |
| 旧分块报告与独立复核 | `rt/a33_graphormer/chunk_probe/measure1/resource_report.json`；同审计根`chunk_probe/gpu_result1/{start.json,exit.json,root_verification.json}` |
| 既有用户态保护真实验收 | `audits/unprivileged_memory_acceptance_20261014/`；适用边界见[保护文档](../docs/unprivileged_memory_protection_zh.md) |

新诊断运行根与源码路径在实现审核后绑定，未生成前不预填成功状态或结果。

## 本次交付实现边界

代码任务由gpt-6-luna/max子代理负责：独立RAM配置生成与CPU准备诊断入口、真实生产
CandidateAlignDataset/MassBlock/DataLoader(worker0)路径、有界自然batch窗口及完整输入计数，
单case摘要后释放再重建的重放验证、单batch保存/重载后释放、关系LRU复制前拒绝及对应测试。
先行GPU profiler草稿只存档，不执行；原未跟踪profile文件继续保留。
新关系代码指纹必须进入独立配置，不继承旧source_fingerprint或删除旧缓存。
先行实现只覆盖CPU准备；完整验证及模型/优化器重叠RAM后来由独立完整阶段验收，见文末结论。
完整训练epoch/长期缓存实际增长仍未实测，正式启动绑定与成本门槛单独判断。

配置来源复核发现旧CPU资源manifest的`inputs.config`是GINE对照`probe_params.yaml`，
而A33源配置为同目录的Graphormer `params.yaml`；不能把二者的收据直接视作相等。
原`configuration_receipt.json`分别绑定两份YAML及`graphormer.json`。两份YAML逐字段差异
仅为`model.type`、新增`model.graphormer`和训练/验证两处`graphormer_relations`。
新配置生成须显式绑定该原始收据，分别核对三份工件的路径及SHA，并验证上述精确差异；
不改写旧manifest、不用其另一个`params_sha256`字段替代实际YAML指纹。
同worker0配置的冷/热重放同时检查batch哈希与Python/NumPy/Torch CPU实际后继RNG状态，
不能通过强行恢复随机状态来冒充缓存路径没有改变随机数消耗。CPU seed固定42，禁止初始化CUDA。

实现审核后46项Graphormer integration/chunk-probe/relations及新增缓存/RAM测试通过，
耗时13.97秒，有一条上游PyG弃用警告；AS16 GiB/DATA4 GiB、线程1、CUDA隐藏、
TMPDIR=/tmp、180秒限时。Ruff、compileall、`git diff --check`及CLI帮助验证通过。
测试包含三artifact双配置绑定、历史双字段receipt、实际配置loader、RNG额外消耗拒绝、
worker0生产collate及保存/严格重载，使用小型合成数据；尚不能据此判断真实数据RAM通过。

## 首次真实CPU阶段绑定与结果

固定源码`/data1/zyl/repos/SpecEmbedding-a33-recovery-20261019-r1/`，commit `077e4c6`，
配置生成与canonical复验串行，沿用上述AS32/DATA16/RSS24 GiB、主机余量321 GiB、
最多4个短时git helper（DATA8 GiB）及单线程预算；CUDA_VISIBLE_DEVICES为空。
不读取旧prepared_inputs.pt，不构造模型或执行forward。

新配置根`/data1/zyl/SpecEmbedding/graphormer_recovery/20261019-canonical-r1/`，
生成使用原`config/params.yaml`及显式`config/configuration_receipt.json`；
legacy来源仅使用`rt/a33_graphormer/probe/probe_manifest.json`的schema2元数据。
数据路径及候选输入必须与该manifest逐项匹配。canonical含一份128×16自然batch，
保存后先释放，再严格重载释放，再恢复首轮起始RNG重建，检查内容及实际后继RNG一致；
另测8个完整logical batch的有限窗口，不冒充整轮缓存增长或完整验证验收。

外部审计根`/data1/zyl/SpecEmbedding/audits/optimization_a33_recovery_20261019/`：
`config_generation_guard_01/`与`canonical_guard_01/`分别保存保护回执；
配置生成的存储runtime使用独立`config_generation_runtime_01/`，避免预先创建待生成的run根。
profile输出为新run根`runtime/recovery_ram_profile/`。单阶段墙钟上限1800秒，
正式命令及输入SHA在独立`cpu_stage_registration_01.json`启动前冻结；
失败保留回执，排查后再决定后续，不自动重试。

参数实现提交`077e4c6`已推送；配置生成已正常退出，保护与清理回执均通过，
elapsed 10.858秒、任务采样RSS峰值657,113,088字节（约0.61 GiB），仅覆盖配置生成。
新`config/params.yaml` SHA为`e2dc2198a6a5ecfed10c88728183a68558834fa90632e82674fd43f5475207a5`，
新关系实现指纹为`61660f3d57385076a5128a78c31e2091827902b1bcba23c0f66d1dc348f15463`，
训练/验证worker0、关系LRU各64 MiB及原chunk/checkpoint参数已写入并通过实际配置loader。
`cpu_stage_registration_01.json` SHA为`c32591ce89d6b4ac607952c227920f0e364707c220987a9185c251e1077cba12`。
canonical已正常退出；身份与显式socket保存在`canonical_dispatch_01.json`，
由gpt-6-luna/low只读等待后，主代理复核原始manifest和保护回执。
完整train194,119/有效val19,423计数通过；128 query/2,048负图、缓存冷暖batch哈希及
Python/NumPy/Torch CPU实际后继RNG均一致，单batch保存/严格重载通过，未初始化CUDA。
保护阶段105.718秒，内部诊断95.770秒；整项任务采样RSS峰值3,770,564,608字节
（约3.51 GiB），主进程VmHWM至少约3.61 GiB，采样RSS可能遗漏瞬间峰值。
guard正常退出0、guards/全部清理通过，未触发限额。
8batch窗口末候选图LRU达到10,000项，关系缓存67,087,680字节、上限64 MiB，
发生14,240次淘汰；正图缓存仅224项，不能据此宣称全epoch缓存已覆盖或已经降低整轮RAM。
本次无旧同配置RAM对照，不报告相对事故987.6 GiB的“节省倍率”。

### 后续CPU尾部预算与结果

canonical实际峰值低于原8–16 GiB估计，尾部保持该估计及原保护限额，不扩大预算。
tail350、tail391分别独立配置/输出、串行执行，每项一份完整128×16自然batch与8batch窗口；
大图增强视图随新worker0 RNG重建，报告实际节点数，不冒充旧测量的350/361视图。
最大输入来自既有完整训练尾部审计：原始350/391节点；估计额外临时关系/序列化开销计入16 GiB，
CPU单线程、VRAM0、每项3–30分钟/1800秒；超限保留工件，不自动扩大或重复派发。
固定源码仍`077e4c6`，run名分别`20261019-tail350-r1`与`20261019-tail391-r1`，
新guard/runtime/命令登记均在同审计根独立目录，配置生成与profile逐项串行、失败即停止后续派发。

三个CPU case现已完成并经主代理独立核验；终态汇总为同审计根
`root_cpu_verification_01.json`，完整原始轨迹仍在各guard及profile目录。

| Case | 实际负图最大节点 | 保护阶段秒 | 任务采样RSS峰值GiB | 低频PSS峰值GiB（样本数） |
|---|---:|---:|---:|---:|
| canonical | 32 | 105.718 | 3.512 | 3.242（11） |
| tail350 | 350 | 106.061 | 3.531 | 3.253（11） |
| tail391 | 361 | 104.845 | 3.323 | 3.138（10） |

三者主进程VmHWM均约3.61 GiB，完整194,119/19,423计数、输入/源码前后绑定、
冷暖batch及实际RNG、保存/严格重载、guard/身份限定清理均通过，退出0，CUDA未初始化。
候选图LRU均达到10,000项，关系缓存均在64 MiB以内且已淘汰；正图缓存仅224–262项。
这支持worker0/64 MiB关系LRU和逐batch释放方案的CPU准备可行性，不证明旧事故唯一原因，
也不替代正式模型step、完整验证编码/排名与checkpoint保存重载的RAM验收。
原2×计算成本门槛未通过。用户随后明确授权先完成完整内存验收，再按实际总耗时
决定成本是否可接受；允许资源测量不等于成本通过或正式训练启动。目标仍未标完成。

## 完整阶段的资源验收方案与执行证据

小型原始收据确认完整验证含827,600个不同候选分子、19,423条query；候选索引SHA仍为
`674de7fd04dc4ef384a9780ccbe1a538d7548a771bee7ad249ad4f4df51cf404`。
生产验证器会在CPU持有827,600×512×FP32 embedding，约1.58 GiB；
原始原子/键缓存六个映射文件合计约0.787 GiB，完整扫描可能触及其映射页。
映射文件尺寸只用于额外保守预算，不作为已测RSS。train上下文、优化器、
训练正/负图LRU、两份关系LRU、完整索引及CPU打分/排序/序列化临时张量须同时计入。

用户已授权完成此内存验收，再按实际总耗时决定成本；下一阶段仅在新增实现测试及
来源绑定通过后派发。一个独立受保护GPU资源阶段完成
完整128×16 step、完整contrastive val、全部候选/谱图重编码与排名、scratch checkpoint
保存及正式构造路径严格重载。保持训练context及已分配优化器state存活，避免单独验证
低估真实训练时重叠；不得只取一批验证候选代替完整验证。资源指标单独记录，随机模型
检索成绩不参与选优、晋升或模型收益判断，不访问test。

阶段预备RAM估计8–16 GiB，依据3.61 GiB CPU高水位，加完整embedding1.58 GiB、
映射页约0.79 GiB、索引/字符串与排序、验证batch、模型/优化器及保存临时量后留余量；
图LRU尚未覆盖的增长须有原图张量与对象开销保守上界后才派发，当前不是通过决定。
显存暂估3–9 GiB：参考旧同模型/同chunk/checkpoint三case allocated≤2,723 MiB，
另计完整验证分子batch512、谱图batch及候选embedding搬运和CUDA上下文；
旧测量不覆盖该完整阶段，reserved和设备实际占用须新测。GPU0空闲至少20,000 MiB，
利用率仅记录，连续120秒、每30秒检查及派发前复查；每卡最多一个本项目阶段。

CUDA阶段不能复用CPU的32 GiB虚拟地址限额，AS使用既有CUDA保护验收兼容的64 TiB，
它不是物理RAM预算；DATA仍16 GiB，task RSS停止24 GiB、主机余量321 GiB，
最多4个短git helper、worker DATA8 GiB、DataLoader worker0及全部CPU线程1。
仅单卡且与其他高资源准备串行；UUID、实际rlimit、子进程拓扑、看门狗及终态仍须核验。
阶段暂估20–120分钟、外部限时3小时，827,600个分子按512批约1,617批，
关系首次计算及GPU共享负载是主要不确定性；不能按短step线性视为可靠完成时间。
正式每epoch/最大100epoch与最终审计时间，待此阶段获得真实完整验证/取数成本后更新。
实现和预算闭合前不排队、不启动，失败保留工件后排查，不自动扩大额度或重试。

完整训练原图LRU的剩余增长先用独立CPU小阶段约束：读取已全审计的
`graph_cache/massspecgym_v15_train_candidates_20260912_topk256/`元数据，
仅按≤1 MiB块扫描node_ptr/edge_ptr，各45,694,032字节、5,711,753图；
不加载候选pickle、不读x/edge payload、不构造图或CUDA。
预估RSS≤0.5 GiB、AS2 GiB/DATA512 MiB、task RSS停止512 MiB，
主机余量至少160 GiB、无worker/子进程、CPU线程1，预计1–60秒、外部限时300秒。
保护需在扫描前生效；先核验完整审计收据及两个ptr的SHA/尺寸/单调性/端点，
计算每图原始张量`48*N+40*E+8`的真实最大值以及两个10,000项LRU的保守payload上界，
容器/header/allocator开销额外预留，不能把张量bytes冒充完整RSS硬界。
同一小阶段的synthetic测试使用≤1 MiB fixture及同AS/DATA限制、180秒限时，
不使用重依赖pytest插件越过预算。正式扫描路径、源码和命令在实现通过后另行冻结。

该小阶段现已完成：工具提交`a52f504`，固定源码
`/data1/zyl/repos/SpecEmbedding-a33-bounds-20261019-r1/`；9项受限stdlib测试及Ruff通过。
实际扫描原5,711,753图，最大391节点/420条有向边，逐图最大raw tensor为35,576字节，
两个10,000项LRU的raw tensor预算为711,520,000字节（约0.663 GiB）。
不包含Python对象、容器、分配器或关系缓存开销，也尚需确认正图target均被此图库覆盖。
内部6.36秒/保护7.716秒，整任务采样RSS峰值约76.05 MiB；
node/edge ptr前后完整SHA、审计绑定与guard/清理通过，无CUDA。
四个payload只做schema/尺寸/前后stat，声明SHA继承旧全量审计，不宣称fresh全tensor审计。
命令与回执集中于同新审计根`bounds_registration_01.json`、`bounds_guard_01/`、
`train_cache_bounds_01/receipt.json`；不覆盖旧图库或审计。

### 完整阶段执行绑定与预算决定

完整阶段实现`3d4ef85`已提交推送，固定源码为
`/data1/zyl/repos/SpecEmbedding-a33-phases-20261019-r1/`；合并56项受限测试通过，
18.68秒，唯一警告为上游PyG弃用提示，Ruff/compileall/diff-check及CLI帮助通过。
新增小型真实builder测试覆盖旧manifest字段、完整图cache加载、seed42验证排列与
contrastive/retrieval共用同一validation关系cache；新raw LRU预算超限反例在构造模型前拒绝。

本阶段预算判断：8–16 GiB RAM预估保持；raw正/负两个训练LRU合计预留1 GiB，
在真实target覆盖及缺失target逐图计数后强制检查该界，超出即停止，不抬限/截断数据。
另为PyG/header/容器/allocator留2 GiB，计入验证原图LRU、完整embedding1.58 GiB、
映射页约0.79 GiB、索引/排序/单batch/模型保存临时量；这是带余量估计，不是整组硬界。
正式trainer的Pareto列表只持epoch/路径/指标，权重写磁盘；best state仅保留一份模型副本，
不把100epoch当作100份常驻权重。未模拟完整epoch的对象增长仍由有界缓存与保护监测限制。
预计磁盘工件少于1 GiB，当前/data1可用约2.1 TiB；/home不存新实验数据。

配置run名`20261019-fullphase-r1`，生成保护回执`phase_config_guard_01/`、
独立生成runtime `phase_config_runtime_01/`（位于本恢复审计根）；
phase存储runtime为新run根`runtime/`，scratch输出为本审计根`full_phase_01/`，
GPU保护回执`phase_gpu_guard_01/`。每项目录均新建，不复用任何旧完成/失败目录。
配置生成沿用CPU AS32/DATA16/RSS24/host321预算；完整阶段使用前述CUDA AS64 TiB
及DATA16/RSS24/host321，helper最多4个、DATA8 GiB，CPU线程1，外部10800秒截止。
GPU0 UUID固定`GPU-3a8a9017-988b-89b5-996c-9b353bb953f8`、逻辑cuda:0，
仅显露该UUID；由payload持共享claim，复用既有显存准入及连续120秒/最终复查。
此处是实现/预算派发条件通过，完整阶段实际验收与成本决定仍未完成。

已按`full_phase_registration_01.json`及`full_phase_launcher_receipt_01.json`的固定命令
单次派发；身份/socket/source绑定存于`full_phase_dispatch_01.json`。
派发前主机MemAvailable约971.55 GiB，两GPU各空闲24,206 MiB、利用率0%，
仅计划GPU0且仍由payload完成120秒准入和最后复查，快照不代表后续独占。
gpt-6-luna/low只读等待原sequence退出并核验guard/report，不重复启动监测器。
该次sequence已失败退出：CPU配置生成完成，GPU保护阶段131.465秒、退出1，
报`PyTorch runtime GPU UUID differs from the admitted physical UUID`。
完整phase输出目录尚未创建，模型/训练/验证/检索/重载阶段没有执行；不是新OOM证据。
错误没有保存PyTorch原始UUID，故不能仅凭此日志断言真实设备不同或已确定格式原因。
guard RSS采样峰值675,659,776字节，guards/cleanup/sentinel均通过；
根代理另以只读flock探测确认GPU0共享claim在核验时未持有，未删除/改写锁。
首轮固定源码使用原始字符串直接比较，已有A34公共校验函数支持完整UUID的有/无`GPU-`前缀
并拒绝MIG、短ID或不同UUID。先核对既有证据、复用严格规范化并补回归；
修复后另行固定源码/配置/新输出并登记，不自动重试旧请求，不修改原worktree或失败工件。
原CPU/ptr扫描终态均保留，正式训练未启动，完整阶段尚无通过结论。

设备校验修复`82b0f9b`已提交推送；65项受限CPU测试通过，包含完整UUID有/无前缀、
严格ASCII bytes、不同设备/MIG/短ID拒绝、CLI真实参数传递及既有生命周期测试。
保留单可见卡和logical cuda:0断言，复用既有公共canonical helper；原始UUID、类型、
期望值及规范化证明在新阶段progress中及时保存，后续异常也保留，不跳过身份校验。
没有以synthetic测试宣称实际CUDA身份已经通过。

修复后的完整阶段重新登记于`full_phase_registration_02.json`与
`full_phase_launcher_receipt_02.json`，固定源码
`/data1/zyl/repos/SpecEmbedding-a33-phases-20261019-r2/`、commit `82b0f9b`。
独立配置run名`20261019-fullphase-r2`，输出`full_phase_02/`，保护回执
`phase_config_guard_02/`与`phase_gpu_guard_02/`；保持全部科学参数、预算、限时和
共享GPU claim不变。新登记仅授权资源验收，不执行正式训练；已单次派发，身份绑定于
`full_phase_dispatch_02.json`，主机快照见`full_phase_launch_host_snapshot_02.json`，
日志`full_phase_sequence_02.log`。派发时MemAvailable约968.35 GiB、GPU0空闲24,206 MiB，
payload仍执行持续准入和最终复查。既有gpt-6-luna/low已确认原进程退出；
配置guard完成，GPU guard运行130.909秒后退出1，guards/cleanup/sentinel均通过，
任务RSS采样峰值661,778,432字节。完整phase输出未创建，未进入训练、完整验证或重载，
不是OOM，也没有完整内存验收结论。不覆盖r1/r2、不因失败自动重试。
实际原始val为19,429，六项仅排除一次，有效val19,423。

r2错误回执已明确实际类型为`torch._C._CUuuid`，修复仅覆盖str/ASCII bytes而遗漏
本机真实接口；此前synthetic测试未覆盖它，不能把测试通过当作CUDA验收通过。
已联网核验[PyTorch v2.5.1官方绑定源码](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/csrc/cuda/Module.cpp#L868-L913)：
该类型的只读`bytes`返回16个uint8，`__str__`按这些字节顺序输出标准UUID格式。
后续先核对本机类型元数据，按官方接口补严格转换及回归；不得对任意对象盲目str、
跳过实际runtime身份比较或回退到仅信任配置。实现通过后再固定新源码和独立登记，
保持原预算。完整RAM、VRAM及实际总耗时的验收条件仍未满足，正式训练未启动。

`_CUuuid`适配已提交为`0b63f91`，70项受限CPU测试、Ruff、compileall、diff-check通过；
本机类型元数据与官方接口一致，元数据检查不初始化CUDA。仅精确的该类型可读取
16字节，验证范围、长度及bytes与字符串一致后再与准入UUID比较，保留原始hex。
测试不代替实际设备核验。独立固定源码
`/data1/zyl/repos/SpecEmbedding-a33-phases-20261019-r3/`，同等预算/科学参数重新登记于
`full_phase_registration_03.json`和`full_phase_launcher_receipt_03.json`；
新配置run名`20261019-fullphase-r3`、完整输出`full_phase_03/`、保护回执
`phase_config_guard_03/`及`phase_gpu_guard_03/`。现已单次派发，身份与主机快照见
`full_phase_dispatch_03.json`和`full_phase_launch_host_snapshot_03.json`，
日志`full_phase_sequence_03.log`。派发时MemAvailable约969.41 GiB，GPU0空闲24,206 MiB，
原claim只读flock核验未持有；不删除锁，新payload仍须获取共享claim并严格持续准入。
既有gpt-6-luna/low已核验原进程成功退出；主代理另行复核结果见下。

### 完整资源验收结论与剩余启动条件

`full_phase_sequence_completed_03.json`及两份guard均完成、exit0，guards/cleanup/sentinel
全部通过。主代理独立复核为`root_full_phase_verification_03.json`：固定源码干净且commit
匹配，输入/source前后指纹一致，所有759份GPU阶段快照中的main AS/DATA均符合登记值，
未观察到worker/待绑定子进程；原sequence已退出，共享claim只读核验已释放。

| 验收项 | 实测与边界 |
|---|---|
| 全量数据/缓存 | train194,119、有效val19,423；5,711,753候选图包含全部25,046个不同训练target SMILES；正/负图LRU raw payload上界0.663 GiB，低于1 GiB预算 |
| 三个真实训练资源batch | 每批128 query/2,048自然负图，loss及140个梯度张量均有限，参数确实更新；不是完整epoch |
| 完整contrastive验证 | 19,423 query/152 batch，17.578秒 |
| 完整候选检索验证 | 827,600分子/1,617编码batch，19,423 query，568.168秒；随机模型成绩抑制，不作选优/晋升 |
| 保存与严格重载 | 原模型/优化器/context保持存活时另构CPU模型严格重载，0.706秒，前后tensor SHA一致 |
| 主机RAM | 整任务采样RSS峰7,021,457,408字节（6.54 GiB，759份），PSS峰6,927,353,856字节（6.45 GiB，76份）；main VmHWM约6.51 GiB，最大采样VmData约5.82 GiB |
| CUDA | allocated峰2,873,819,648字节（2.68 GiB）、reserved峰3,841,982,464字节（3.58 GiB）；不是连续采样的整卡物理占用峰值 |
| 保护与设备 | DATA16 GiB、task RSS停止24 GiB、AS64 TiB实际读回通过；physical0/cuda:0与_CUuuid原始16字节和inventory严格一致；仍不等同任务cgroup硬限 |
| 本次时间 | context62.495秒，模型生命周期599.824秒，含输入预检669.541秒；GPU guard801.653秒另含120秒准入及保护开销，配置guard9.809秒 |

资源阶段落在原RAM8–16 GiB/显存3–9 GiB保守预算内，预算无需扩大。
保留对完整epoch剩余LRU增长的raw tensor0.663 GiB及Python/allocator额外2 GiB余量，
继续单卡、worker0、64 MiB关系LRU，不用6.54 GiB短阶段峰值承诺正式训练永不超限。
test文件仅可能由共享输入审计读取bytes计算hash，没有编码、打分或用于调参。
所有资源模型、随机排名和scratch checkpoint均禁止作为正式训练/晋升工件。

**成本尚未接受。**三case实测取数/关系准备2.479–2.780秒，完整step0.708–1.338秒；
按1517批顺序执行并加实际完整验证585.746秒，机械外推约90–114分钟/轮。
这三批不是随机/全epoch代表样本，含冷启动及特选尾部，不能当实际epoch计时或严格界。
考虑全量图形状/缓存命中及共享负载，启动预算建议1.5–2.5小时/轮；
最大100轮约150–250小时（6.3–10.4天），另计准备/parent重编码/最终评价审计，排队未知，
不保证提前停止。与A12历史每轮约12分钟相比成本仍明显增加，旧2×线没有被推翻。
用户现已据实测选择“先优化耗时，再复验”，未接受现有成本；不派发正式训练、不完成本目标。
后续通过成本验收时，还需绑定新的正式source/config/output及受保护的direct leaf启动命令，
分别保护CPU输入/parent重编码/训练阶段并持共享claim；不能把整个runner外包一层guard
却漏掉未注册子进程。当前资源测量命令不是正式训练启动命令。

### 实际总耗时比较的历史参照

已只读复核A12完成审计`/data1/zyl/SpecEmbedding/audits/optimization_a12_20260911/receipt.json`
中`resource_measurements.state=verified`、27轮同步总时间19,021.501秒（5.284小时）。
细分可由A12运行根`alignment42_topk256/resources/stage2_epoch001–027.json`重算：
训练平均655.878秒/轮，contrastive验证5.588秒/轮，完整候选检索42.973秒/轮；
单轮总时间中位723.806秒、范围609.613–752.467秒。分母为194,119条train、
19,423条有效val及827,600个候选分子fresh encoding。
`align_train.log`、`runner.log`及`status.json`还显示alignment派发至首轮计时约75秒，
末尾27轮完整候选重放约10分32秒；独立完成审计没有elapsed，不编造其精确成本。
全runner约5小时41分包含排队、旧A04 baseline及其他步骤，不等于纯训练时长。

A12是历史GINE/worker4、候选编码batch1024、同物理GPU0的RTX4090；A33是
Graphormer/worker0、候选编码batch512、新源码与不同时期负载，不能把这些时间直接当
A33工期或把两者差异只归因模型。本轮fresh A12也须用batch512，与本轮A33同设置比较。
A12的RSS字段仅主进程且排除worker，不用它作为整任务RAM上界。
完整phase的train step、取数、完整验证、保存/重载及冷启动已按同分母核对，
每轮与最大100轮外推及误差见上节，不把旧GPU短step作为唯一的端到端成本依据。

### 正式启动与耗时优化的只读审查

现有`runtime.resolve_device`在strict模式核验显式CUDA及索引，但未读取
`SPECEMBEDDING_EXPECTED_CUDA_UUID`；不能仅设置该环境变量就宣称正式leaf内部已复核
实际UUID。正式入口还须用薄adapter把共享claim FD设为exec-inheritable，再同PID
exec训练/parent评价leaf；现有storage/memory wrapper本身都不是GPU claim入口。
后续最小补齐为opt-in runtime UUID校验及阶段命令/收据绑定，不改训练业务或整个runner；
新source的startup-only差异须单列审核，不能冒称与资源测量源码完全相同。
当前仅补小范围opt-in身份检查及准备CPU诊断，不生成可执行的正式派发或自动重试任务。
opt-in身份检查现已提交`a68a47a`，86项受限测试通过、1项跳过，Ruff/compileall/diff-check
通过；未设置expected UUID时保留旧路径。正式leaf设置时要求strict CUDA、cuda:0、
单可见完整UUID，并在现有设备解析位置核对PyTorch实际UUID，不在admission父进程
提前构造CUDA模型。该启动代码与R3的source SHA不同，后续固定源码须记录此差异。

另发现可进一步诊断的CPU路径：`CandidateAlignDataset._graph`在10,000项LRU miss时
仍调用RDKit `smiles_to_graph`，不会自动读取已审计的全训练原图磁盘缓存。
当前全训练缓存扫描约束的是图大小和RAM预算，不等于生产训练已使用该缓存。
复用原图缓存可能省去部分重复构图，但尚无构图/增强/关系BFS分项计时，不能声称它
就是2.5秒取数的主因或承诺加速。若后续选择优化耗时，应先在有界诊断中分离这些成本，
再决定是否接入原图磁盘缓存，并重新核验图/随机状态、RAM与完整阶段预算。

### 耗时诊断启动前预算（尚未派发）

用户已选择先优化耗时。第一项只做CPU分项诊断，优先复用已有完整context与
8个连续production logical batch窗口，分离RDKit构图、增强、关系/cache及collate，
不把输入hash/context构建、保存重放或GPU时间混进窗口占比。完整输入仍为
train194,119/有效val19,423；窗口不是正式训练，也不称全epoch代表样本。
不改变增强或采样，不读取test进行建模，不扩大原图/关系缓存，不启动GPU。

RAM预估4–8 GiB：已有相同worker0/64 MiB CPU阶段峰值约3.61 GiB，另为profiler
统计表暂留0.5 GiB，并计入有界LRU额外增长余量；测量可能改变速度，不以profiled
wall time直接外推正式训练。显存为0。预计3–15分钟，外部限时1800秒，排队不涉及GPU。
保护保持CPU AS32 GiB、DATA16 GiB、task RSS停止24 GiB、MemAvailable至少321 GiB，
最多4个短helper（DATA8 GiB）、DataLoader worker0、全部CPU线程1，独立runtime与输出；
计入helper初始继承main预算的瞬态，仍只串行执行一个本项目高资源阶段。
先完成方法审查与synthetic状态一致性检查，再绑定固定源码/输入SHA/精确命令及新路径。
缺项或超限则停止并保留工件，不自行扩大额度、自动重试或派发正式训练。
方法已选为只在现有`_run_window`的8次DataLoader `next`期间累计cProfile；
原函数其余记录/哈希/快照/GC不计入profile。包装器自身作为新增固定源码绑定SHA，
临时代理在finally恢复，不修改原生产函数文件，不改变取样/RNG或额外消费batch。
窗口仍位于原case/replay之后，报告起始缓存状态；Numba内核和RDKit C++只显示外层累计，
不拼加嵌套cumtime或据此断言单一根因。完成synthetic等价检查前不派发真实CPU诊断。

诊断工具现已提交`488266e`，主代理合并运行profiling、runtime UUID与原recovery测试，
30项通过（9.26秒），Ruff/diff-check通过；实现阶段compileall与6项专属测试通过。
实际保护/来源检查复用既有helper，不修改生产数据函数。固定源码
`/data1/zyl/repos/SpecEmbedding-a33-cpu-timing-20261019-r1/`；新登记
`cpu_timing_registration_01.json`和`cpu_timing_launcher_receipt_01.json`绑定全部精确命令，
新配置run名`20261019-cpu-timing-r1`，profile输出为该run的
`runtime/recovery_cpu_profile/`，两阶段保护为本恢复审计根下
`timing_config_guard_01/`和`timing_cpu_guard_01/`。预算按上节不变。
首轮单次派发后已退出：配置生成9.826秒成功，profile在读取数据前因派发指定的
`recovery_cpu_profile`不符合配置sidecar固定`recovery_ram_profile`路径而退出1，
9.839秒；两guard的完整性/清理均通过，无OOM。原因是派发登记路径错误，不放宽入口。
身份/日志见`cpu_timing_dispatch_01.json`、`cpu_timing_sequence_01.log`，失败工件保留。
修正后新登记`cpu_timing_registration_02.json`及`cpu_timing_launcher_receipt_02.json`，
继续复用未改动的固定源码`488266e`；新run名`20261019-cpu-timing-r2`，输出严格使用
新run的`runtime/recovery_ram_profile/`，两guard改为`timing_config_guard_02/`、
`timing_cpu_guard_02/`。生成配置后先核对sidecar输出路径与登记逐字相同，再启动profile；
新登记已单次派发，`cpu_timing_dispatch_02.json`绑定原进程，主机快照为
`cpu_timing_host_snapshot_02.json`（MemAvailable约969.30 GiB），日志
`cpu_timing_sequence_02.log`。既有gpt-6-luna/low已确认成功退出；
不重试旧目录，不重建监测器或扩大预算。

### CPU分项结果及下一项受控改动

`cpu_timing_sequence_completed_02.json`及两guard均exit0，保护/清理完整。
profile guard113.272秒，原recovery总103.111秒；任务采样RSS峰约3.53 GiB，
PSS峰约3.28 GiB，仍在原预算内。主代理独立复核为
`root_cpu_timing_verification_02.json`；原进程退出、固定源码干净、实际AS/DATA正确、
输入/source指纹稳定。8批原始query与全部batch哈希还分别匹配先前未profile的
canonical CPU窗口，冷暖replay的Python/NumPy/Torch后继状态均一致。

统计位于新run的`runtime/recovery_ram_profile/cpu_profile_receipt.json`，
原始`cProfile`为同目录`scratch/fulltrain_window_8.prof`（SHA已核对）。
仅8次next的profiled wall为28.310秒，含profiling开销，不是正常吞吐。

| 分项 | 次数 | self秒 | cumulative秒 |
|---|---:|---:|---:|
| `smiles_to_graph` | 10,910 | 3.437 | 9.631 |
| `prepare_mol_graph` | 17,408 | 0.180 | 12.953 |
| `prepare_graph` | 17,408 | 0.276 | 11.467 |
| `aug_mol` | 8,716 | 1.378 | 3.321 |
| `_cache_key` | 17,408 | 0.158 | 2.245 |
| `_build_relations_numba` | 15,073 | 0.930 | 1.713 |
| `candidate_align_collate_fn` | 8 | 0.001 | 1.291 |

cumulative相互嵌套，特别是`prepare_mol_graph`包含`prepare_graph`，不能相加作占比。
8批关系cache相对窗口前总增量为hits2,335、misses15,073、evictions14,240；
不能把首批后至末批的7段差分当全部8批。单看低命中率也不能推出扩大缓存最优：
Numba内核累计1.713秒远小于整段取数，校验、key、clone与构图仍有成本。

因此优先设计一项保持模型与随机过程不变的工程改动：负例raw图LRU miss时从
已审计的训练原图磁盘缓存按candidate整数ID读取，减少重复RDKit构图；
先不改变正例路径，不增加worker、不扩大10,000项图LRU或64 MiB关系缓存。
这只是由局部成本支持的候选，尚未证明加速；必须先核对缓存顺序/图构造来源、
字段与图增强无共享写入、避免再载5,711,753份SMILES造成RAM副本，并预算映射页RSS/AS。
实现后先比对相同批次/三随机流和未profile耗时，再复验RAM及完整阶段；
不据34%左右的局部累计耗时承诺端到端提速，不改变正式数据、负例或选优协议。

只读来源审查已确认现有`MoleculeGraphCache`可按相同整数ID复用：训练缓存由同一
candidate metadata原SMILES顺序生成，绑定metadata/dataset/order/graph policy和
`graph_utils`、cache实现指纹；现有完整审计逐图比较四项张量，reader会重新流式SHA
校验全部payload与ptr。无需修改缓存核心模块或重建原始缓存，不复制SMILES list。
下一项实现采用显式可选负例cache路径，保留现有LRU和原增强流程；cache关闭时保留
原路径，开启时来源/顺序不符拒绝，不静默回退RDKit。当前只允许worker0。

**该改动的测量前预算：**原图映射总4,491,190,224字节（约4.18 GiB），并不等于RSS，
文件页缓存也不等同task RSS。CPU A/B预估4–12 GiB RAM：原3.61 GiB准备峰值，加
最多约4.18 GiB映射页及ptr/校验临时量、headers和余量；AS32 GiB仍覆盖约6–7 GiB
旧VmSize加映射及额外临时对象。保持DATA16/RSS停止24/host321/worker0/线程1，
不扩大保护额度，分别独立串行source相同的cache off/on；每项预计3–15分钟、限时1800秒。
启动I/O额外完整校验约4.18 GiB，冷磁盘与共享负载不确定；比对每batch未profile
取数时间，分开报告启动成本，不能只挑热cache结果。GPU预算暂不变，实际完整GPU
复验须在CPU等价性/资源测量通过后另行登记，不把旧R3通过继承给新方案。
实现/测试由gpt-6-luna/max完成，主代理审核后的提交为`6329f42`；相关测试共159项
通过（其中multiprocessing项在主机环境复核，CPU profiler测试单独进程执行以避免
重复设置interop线程）。Ruff与diff-check通过。缓存核心实现未修改，新增显式开关、
候选来源绑定、启动全payload校验及结束时小回执SHA/六payload stat复查；
load_seconds单独记录，不进入来源指纹。未改变增强、LRU容量和模型配方。

真实同源A/B已单次派发，固定源码
`/data1/zyl/repos/SpecEmbedding-a33-candidate-cache-20261019-r1/`；精确命令与预算为
`candidate_cache_ab_registration_01.json`，launcher绑定为
`candidate_cache_ab_launcher_receipt_01.json`，身份和日志为
`candidate_cache_ab_dispatch_01.json`、`candidate_cache_ab_sequence_01.log`。
cache关闭/开启配置与输出分别位于外部`graphormer_recovery/`下
`20261019-candidate-cache-off-r1/`和`20261019-candidate-cache-on-r1/`，均使用sidecar
固定的`runtime/recovery_ram_profile/`输出，串行执行，预算不变。
等待复用既有gpt-6-luna/low子代理。sequence已成功完成，四guard均exit0且保护、
清理及sentinel核验通过；主代理复核为`root_candidate_cache_ab_verification_01.json`。
完整分母194,119/19,423、所选批次及8批哈希、三随机流重放均一致，输入和来源稳定。
取数总18.969→13.075秒，局部减少31.1%；启动cache校验另需8.275秒，整个profile
93.740→95.258秒，因此短测总耗时没有改善。串行off→on可能受系统页缓存及共享负载
影响，不把局部结果当全epoch或端到端提速。采样RSS峰3.34→3.63 GiB，PSS约
3.24→3.61 GiB，实际AS32/DATA16均核验，worker0/线程1，未初始化CUDA或构造模型。

**开启缓存后的完整阶段复验预算：**新固定源码仍为`6329f42`，从新配置与输出开始，
三批128×16训练资源测量、完整19,423验证及827,600候选编码、保存/严格重载均须重验。
RAM预估8–16 GiB：旧完整峰6.54 GiB，加最多4.18 GiB映射页、ptr与allocator余量；
该映射大小不是实际RSS保证。GPU计算路径与batch/精度不变，沿用3–9 GiB显存估计，
设备仍需20,000 MiB空闲准入；实际峰值须重新记录。预计20–120分钟（旧完整payload
约11分钟，额外cache启动约8秒；共享负载和冷I/O不确定），外部限时10,800秒，
排队未知。CPU生成AS32，CUDA阶段AS64 TiB仅用于虚拟地址兼容，DATA16/task RSS停止24/
host321/helper4及helper DATA8不变；串行单卡、worker0/线程1、不并发其他高资源阶段。
新登记必须绑定本次CPU独立审计通过回执，再按原UUID准入及共享claim运行；
不能把CPU通过或旧GPU通过继承为新完整验收，也没有放宽原2倍成本线或启动正式训练。
本次复验已按该预算单次派发：`full_phase_registration_04.json`及
`full_phase_launcher_receipt_04.json`绑定源码、配置、输入、CPU先决审计与精确命令；
新run为`graphormer_recovery/20261019-fullphase-r4/`，报告在`full_phase_04/`，
保护回执为`phase_config_guard_04/`及`phase_gpu_guard_04/`。
身份及日志为`full_phase_dispatch_04.json`、`full_phase_sequence_04.log`，
既有gpt-6-luna/low等待器确认退出，主代理已独立核验
`full_phase_sequence_completed_04.json`及原始报告，复核为
`root_full_phase_verification_04.json`；两guard均exit0、实际限额及保护/清理完整，
固定源码干净，原进程退出且显式pane终态。完整输入计数、UUID、cache来源前后稳定。

### 开启原图缓存后的完整复验结果与成本决定边界

任务采样RSS峰7,232,217,088字节（6.74 GiB，761样本），PSS峰7,191,995,392字节
（6.70 GiB，76样本）；主进程VmHWM7,191,900,160字节。CUDA allocated/reserved
峰仍为2,873,819,648/3,841,982,464字节，不冒充设备物理峰值。三批训练步、完整
19,423条contrastive验证、827,600分子×19,423查询检索及严格保存重载均完成，
无模型测试或正式结果。三次参数更新后的state SHA逐项与关闭cache的R3完全一致；
最终保存/重载同为`6d6fac734ab287d16292948c8fdf1401e6ef12de00238a94bf74374f868e235d`。

cache启动7.346秒，context70.149秒；三批fetch分别2.007/1.770/1.663秒，
训练step分别1.368/0.859/0.818秒。完整contrastive17.576秒，retrieval563.781秒，
严格重载0.834秒。payload593.366秒、含preflight670.592秒、GPU guard803.207秒；
整体与R3相近，不能据短资源任务总耗时宣称端到端加速。该任务只有三个训练step而
验证完整，不能将验证占该任务的比例当正式epoch中的比例或直接据此排序优化优先级。

按每批fetch+step机械乘1,517并加完整验证/重载，三case外推约72–95分钟/epoch；
结合8批取数窗口仍只暂估1.2–2.0小时/epoch，配置最大100轮约120–200小时，
没有实测完整训练epoch，早停不保证，冷启动/fresh parent/最终审计与GPU排队另计。
它仍不是通过原2倍step成本线的证据，也未获用户接受该总成本，正式训练继续暂缓。
缓存优化保留为通过等价性与RAM验收的候选执行方式，不把测试通过当模型晋升。
下一项仅评估相同分块下checkpoint ON/OFF短测是否值得实施：原dense与chunk结果
同时改变两个因素，不能直接归因；关闭重计算可能加快训练但增加尾批显存，不预设收益。
该提议尚未派发，必须先给出有界预算和受控对照，不能借此重复正式训练或完整验证。

### 同分块checkpoint开关短测：派发前方案及预算

本项仅作执行方式诊断，不新增模型attempt：复用现有受保护phase入口、固定完整输入及
负例原图缓存，三case逐个生成生产128×16批次并释放；相同权重、全新AdamW初态、
Python/NumPy/Torch CPU与目标CUDA随机状态下，仅切换activation checkpoint。
每case一对warmup、两对计时，共18步；数值比较与hash不计入同步step时间。
核对真实batch内容、loss、clip后梯度、参数、AdamW slots及后继随机状态；保持
chunk128/pairs1,048,576、精度、负例与训练样本不变。不加载旧prepared payload，
不构建完整验证runtime，不评分test、不保存可用于正式实验的模型。
报告须使用独立文件及training-only终态，明确不是完整阶段验收。

准备/短步/对照快照RAM预算8–16 GiB：R4同context完整任务采样6.74 GiB，短测省去
完整验证embedding，但加入两边CPU参数/梯度/optimizer快照及allocator余量；只持有
一个case，不将三份输入、三个模型或三套优化器同时保留。worker0/全部线程1。
VRAM暂估6–18 GiB，参考旧dense canonical allocated约5.47 GiB及R4重算版本
allocated2.68/reserved3.58 GiB，增加各chunk需保留的attention、路径偏置与FFN反传
激活预算；大图尾部及reserved/设备实际占用不确定，不能把ON峰当OFF上限。
保持GPU0 UUID的20,000 MiB空闲准入、利用率仅记录、30秒/120秒及共享claim；相对
18 GiB估计约有1.5 GiB准入余量，派发前另查实际空闲。每步记录真实chunk/padding
形状、allocated/reserved起点与峰值；reserved可能沿用前一variant的allocator高水位，
不能用它单独比较算法占用。估计与保护均不是无OOM保证。

预期准备/校验约1–5分钟，18短步及hash/对照约1–10分钟，总3–20分钟，不含GPU
排队；未知共享负载可使范围失效。保护不扩大：生成配置AS32 GiB，GPU阶段AS64 TiB
仅虚拟地址兼容、DATA16/task RSS停止24/host321/helper4/helper DATA8，外部限时
10,800秒（包括准入等待）。串行执行单个高资源任务。超限、数值或来源不符即失败
保留工件，不自动重试。仅当数值等价且成本/资源有实质收益，才考虑新配置完整复验；
短测成功本身不代表正式可启动或通过原2倍成本线。实现审查与测试通过后才绑定新
固定源码、命令和独立输出。
本项工具已提交`b0a99dc`，主代理相关suite54项通过，Ruff/py_compile/diff-check通过。
新固定源码`/data1/zyl/repos/SpecEmbedding-a33-checkpoint-ab-20261020-r1/`；
`checkpoint_ab_registration_01.json`及`checkpoint_ab_launcher_receipt_01.json`绑定全部
精确命令、预算及R4完整先决审计。已单次派发，配置run为
`graphormer_recovery/20261020-checkpoint-ab-r1/`，输出`checkpoint_ab_01/`，保护回执为
`checkpoint_ab_config_guard_01/`与`checkpoint_ab_gpu_guard_01/`，身份及日志为
`checkpoint_ab_dispatch_01.json`、`checkpoint_ab_sequence_01.log`。派发前主机
MemAvailable约971 GiB、GPU0空闲24,206 MiB，仍须入口连续准入和最终复查。
既有gpt-6-luna/low等待器确认退出，两guard均exit0且保护/清理完整；主代理独立复核
为`root_checkpoint_ab_verification_01.json`，终态与来源、cache、实际限额均通过。

| 固定case | OFF计时均值秒/步 | ON计时均值秒/步 | OFF峰allocated GiB |
|---|---:|---:|---:|
| canonical | 0.392 | 0.637 | 3.98 |
| tail350 | 0.499 | 0.751 | 7.80 |
| tail391 | 0.479 | 0.671 | 6.20 |

18步（6 warmup、12计时）的9组配对均通过，loss误差0，140项clip后梯度、
140项更新参数、420项AdamW slots的SHA均精确匹配；Python/NumPy/Torch CPU及
CUDA后继随机状态精确匹配，实际batch内容前后不变，唯一变量为重算开关。
全部计时step均值ON0.686359/OFF0.456553秒，局部减少33.48%；没有完整epoch
计时，不能当整轮提速。GPU OFF最高allocated8,378,099,200字节（7.80 GiB），
reserved跨variant高水位约8.21 GiB，不据此比较独立算法用量。
任务采样RSS峰4,692,844,544字节（4.37 GiB，238样本）、PSS峰4,455,108,608字节
（4.15 GiB，24样本）；profile117.303秒含context71.376/缓存启动7.293，GPU guard
249.222秒含准入等额外开销。未执行完整验证，不能将`full_phase_ram_gate_passed=false`
表述成完整RAM复验失败；本短测根本不承担该验收。

结论仅支持把OFF作为候选执行配置继续一次完整阶段复验，未通过原2倍成本线、
没有正式模型结果。不再顺带扫描worker、chunk或AMP；本轮耗时优化以该完整复验收尾，
若仍不满足成本规则，保留证据并按原成本线延后或等待用户明确的成本决定。
新完整配置须显式登记OFF并通过生成/加载的严格绑定，不能手工改旧运行配置绕过保护。

**OFF完整复验启动前预算：**同一cache-on/worker0/64 MiB关系配置，唯一新增执行设置
为activation checkpoint=false；新配置生成器必须默认仍为true，只允许该字段的
显式变体，并在sidecar、YAML及SHA中一致绑定。复验仍覆盖三批生产训练步、完整
19,423验证、827,600候选及严格保存重载，不使用test模型推理。
RAM仍预算8–16 GiB：R4完整峰6.74 GiB，新增GPU激活不等于等量主机RAM，仍为
驱动/allocator及保存重载余量留空间；GPU预算9–14 GiB，依据短测OFF最大allocated
7.80 GiB、allocator reserved约8.21 GiB，加完整验证及设备实际占用/形状不确定性余量。
该三case不是全epoch显存保证。仍要求20,000 MiB准入，约比14 GiB预算高5.5 GiB，
记录真实allocated/reserved及进程树RAM。AS64 TiB/DATA16/RSS停止24/host321/helper4/
helper DATA8、worker0/线程1、串行单卡及30秒/120秒/UUID/共享claim不变；生成阶段
AS32 GiB。完整阶段预估20–120分钟（R4约11分钟payload），外部限时10,800秒，
排队未知，旧工件保留、不自动重试。正式整轮成本尚待复验后的外推与用户既定成本规则，
不会因为关闭重算短测更快便默认获准正式训练。
配置变体实现已提交`0d0f9f0`，主代理相关suite54项通过，Ruff/py_compile/diff-check通过；
OFF必须与sidecar完整执行字典、YAML、配置SHA及legacy科学配置一致，其余执行字段
变化仍拒绝，默认ON未改变。新固定源码
`/data1/zyl/repos/SpecEmbedding-a33-fullphase-off-20261020-r1/`，新run为
`graphormer_recovery/20261020-fullphase-off-r1/`；登记及launcher回执为
`full_phase_registration_05.json`、`full_phase_launcher_receipt_05.json`，明确绑定AB独立
审计和R4完整基线。已单次派发，输出`full_phase_05/`，两guard为
`phase_config_guard_05/`、`phase_gpu_guard_05/`，身份/日志为
`full_phase_dispatch_05.json`、`full_phase_sequence_05.log`。派发前快照为
`full_phase_host_snapshot_05.json`；session自身无限额但祖先user组实际700 GiB、
当时usage约15 GiB，主机MemAvailable约971 GiB、GPU0空闲24,206 MiB。
这些是共享组和派发前观察，不当独立任务硬限制；用户态保护仍按既定范围执行。
既有gpt-6-luna/low等待器确认本次失败退出，未正式训练。配置guard9.793秒exit0，
GPU guard208.689秒exit1，保护与清理均通过；失败位于`full_phase_05/phase_failure.json`，
原日志及工件保留，没有在原目录重试。错误明确来自
`SpecEmbedding/utils/formal_alignment.py:formal_model_type`，模型构建仍要求
`activation_checkpoint=True`；配置生成/loader已接受OFF，但遗漏了实际builder保护链。
先前OFF synthetic只验证共享loader，未覆盖真实OFF模型构建及严格重载，是测试缺口。
已完成context与验证输入绑定，尚未进入训练步、完整验证/检索或保存重载；本次
不是OOM、模型退步或完整资源通过。GPU guard采样RSS峰约3.48 GiB，PSS约3.28 GiB。
下一步仅补齐注册ON/OFF模型构建及construction_config严格重载路径，保留其余执行
字段校验、来源绑定与全部预算；新源码/新配置/新输出重新登记后才复验，不绕过旧保护。
该遗漏已由`45164ba`修复：`formal_model_type`接受严格bool ON/OFF，仍要求
enabled、chunk128/pairs1,048,576、preserve_rng_state=true，其他schema/order等校验
保持。真实ON/OFF模型构建—construction_config—保存—严格重载回归已加入；主代理
相关suite80项通过，Ruff/py_compile/diff-check通过，不再只依赖mock loader测试。
修复后新固定源码`/data1/zyl/repos/SpecEmbedding-a33-fullphase-off-20261020-r2/`、
run `graphormer_recovery/20261020-fullphase-off-r2/`，已登记并单次派发：
`full_phase_registration_06.json`、`full_phase_launcher_receipt_06.json`绑定旧05失败回执，
预算不扩大；输出`full_phase_06/`，两guard为`phase_config_guard_06/`、`phase_gpu_guard_06/`，
身份/日志为`full_phase_dispatch_06.json`、`full_phase_sequence_06.log`。
新主机快照`full_phase_host_snapshot_06.json`确认旧pane全部终态、有效共享cgroup
余量约685 GiB、主机MemAvailable约971 GiB及GPU0空闲24,206 MiB；入口仍另行准入复查。
既有gpt-6-luna/low确认成功退出，主代理独立复核为`root_full_phase_verification_06.json`，
报告SHA为`ee293f3e6677038498f93f1896e16cb47939c94ae49028aaac7b85390530550a`。
两guard均exit0、实际限额/保护/清理核验通过；输入/source/cache稳定、原进程退出且
显式pane终态。全部194,119训练分母、19,423完整验证、827,600候选编码及严格保存重载
通过；只做三步资源更新，没有正式模型结果或test编码/评分/调参。

### 本轮优化收尾及待决定事项

OFF完整复验任务采样RSS峰7,205,523,456字节（6.71 GiB，765样本），PSS峰
7,116,794,880字节（6.63 GiB，77样本）；CUDA allocated/reserved峰
8,447,548,928/9,533,652,992字节（7.87/8.88 GiB），没有冒充设备物理峰值。
全部处于原登记预算内，用户态保护不是任务总RAM硬限的边界不变。三次更新状态
逐项匹配ON完整R4，保存/重载同为`6d6fac734ab287d16292948c8fdf1401e6ef12de00238a94bf74374f868e235d`。

fetch为1.998/1.766/1.657秒，训练step1.096/0.594/0.545秒（含首步冷启动差异）；
完整contrastive17.548秒、检索567.998秒、重载0.695秒。phase596.706秒、含preflight
674.061秒、GPU guard806.664秒。仅三个训练step而验证完整，总资源任务时间与R4
接近不否定配对短测的训练步提速，也不能用该总量替代正式epoch吞吐。

两项优化分别有有限窗口支持：8批取数31.1%减少；同batch/权重/RNG配对训练步
33.48%减少，不能相加为整体提速。按三批fetch+step乘1,517并加完整验证/重载，
机械外推65–88分钟/epoch；结合8批取数及配对稳态step，暂估1.0–1.7小时/epoch，
配置最大100轮约100–170小时。完整训练轮未测，样本形状/缓存状态/共享负载可能使
范围失效；早停不保证，冷启动、fresh parent、最终审计及排队另计。这不是同协议
fresh A12端到端速度比较；旧A12成本仅作历史背景，不能宣称已满足两倍筛选线。

OOM详细报告及硬件适配、两项耗时优化和资源复验已完成，代码与工件可审查；
原成本规则仍未通过；当前目标已明确接受该估计成本，正式叶入口/配置/输出和保护
已绑定并运行，不再增加本轮worker/chunk/AMP扫描。实际运行、fresh parent指标及
独立审计位置集中于`attempt_33.md`；完整训练、评价与文档记录未完成，当前目标不能标完成。
