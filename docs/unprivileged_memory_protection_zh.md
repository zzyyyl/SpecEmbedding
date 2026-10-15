# 无管理员权限的实验内存保护方案

状态：**首个受保护单卡正式训练、独立验证审计、冻结决定及完整分组测试完成；全部保护与清理终态通过，A34未晋升。**
2026-10-13用户要求重新制定无管理员权限方案。本方案取代“等待管理员安装服务”作为
后续实现方向；原[管理员方案](admin_memory_protection_zh.md)与未部署unit保留追溯。
不改变完整数据、候选、种子、损失、模型选优或晋升规则，不新增模型attempt。

## 决定与保护边界

采用“每进程内核分配限制＋固定进程拓扑＋整项任务看门狗＋有界数据路径”。
全部以普通用户运行，无sudo、系统服务安装、cgroup写入、全局设置或新环境安装要求。
数据准备、训练、完整验证、保存/重载和评价均经同一保护入口，不能只包训练循环。

**本方案提供分配限制和主动止损，不提供cgroup等价的整组RAM硬上限。**
`RLIMIT_DATA`覆盖内核规定的数据映射；`RLIMIT_AS`覆盖单进程虚拟地址空间；
两者均不是进程树总RSS限制。子进程继承同一限额也不表示共享一份总预算。
文件缓存、共享映射、部分驱动分配和看门狗两次采样之间的突增仍有缺口。
不能将有限worker数量、RSS轮询或700 GiB共享用户限额写成任务级硬限制已生效。

用户于2026-10-13明确接受上述保护等级差异，回复“接受，验收后先恢复单卡训练”。
[AGENTS.md](../AGENTS.md#训练启动前资源检查)已同步本阶段例外；无需再次申请同一授权。
授权不代表实现或验收已完成。须先验证实际限制、完整进程覆盖、失联及清理，
补齐资源预算，验收后才恢复单卡训练；不存在无条件启动或自动扩大预算的授权。

## 当前能力与方案选择

2026-10-13在主机执行环境只读复核，UID1010，内核5.15.0-139-generic、x86_64，
systemd245.4；memory仍为v1，控制文件不可写，unified的`cgroup.controllers`为空。
共享用户RAM上限仍为700 GiB，memsw为无限值；它只作为外层已有约束，不能当实验预算。
系统Docker socket存在但当前用户不可写，无用户Docker socket；未调用daemon、安装容器
或运行镜像。沙箱内显示的只读挂载和nobody所有权不作为主机权限依据。
本次只读快照MemAvailable约965 GiB，不能继承为下一次派发时的实时余量。

| 路线 | 决定与依据 |
| --- | --- |
| 用户systemd的MemoryMax | 原真实核验已发现v1没有独立memory限制，不重复启动probe赌配置生效 |
| Rootless Docker/Podman | 本机没有已委派memory控制器；Docker官方说明rootless资源限额需要cgroup v2＋systemd，不能假设`--memory`有效 |
| RLIMIT_RSS / 单独ulimit -v | Linux的RSS项不是可用的RAM硬限；虚拟地址限额也不能直接当CUDA任务的物理内存预算 |
| 用户态组合保护 | 普通用户可降低自身rlimit；配合任务拓扑核验和总RSS/主机余量止损，作为本方案主线，保留限制性说明 |

## 执行架构

薄入口`run_with_memory_budget.py`和公共supervisor模块已实现并完成下述基础验收；
不替换现有严格cgroup入口的含义。固定源码/配置/输出/runtime仍隔离。

```text
已有单次派发入口
  → 普通用户supervisor（不导入torch/RDKit，不加载数据）
  → 新session内的限额bootstrap（先设限、读回，再导入重依赖）
  → run_with_storage.py → 数据准备 / 训练 / 完整验证 / 审计
```

1. **分配限制从入口开始。** CPU阶段同时设置有限的`RLIMIT_AS`和`RLIMIT_DATA`，
   soft＝hard，读回`/proc/PID/limits`；在加载pickle、构图或建缓存前生效。
   GPU阶段以有限`RLIMIT_DATA`限制常见堆/数据映射，并单独核验CUDA所需虚拟地址空间。
   不把VmSize当RSS，不把GPU显存计入主机RAM，也不因CUDA初始化失败静默删除限额。
   若无法找到兼容且有解释的预算，停止该阶段并记录证据。
2. **覆盖worker。** 所有worker继承入口限额，在处理样本前进一步绑定角色预算并读回；
   先检查继承的VmData/VmSize，不能把低于当前映射的限制设置成功当作已收回内存。
   保留A12既有4-worker执行方式作为兼容性检查对象；清点实际train/val及辅助进程，
   不预设“1＋4”就覆盖完整运行。未知子进程、无角色预算或超出拓扑立即停止本任务。
   不用RLIMIT_NPROC冒充每任务限制，它按真实UID计数且包括线程。
   当前接入范围是A34使用的Linux fork训练worker及GINE完整检索验证worker；
   fingerprint覆盖类和使用spawn的独立评价路径尚未接入，不据此宣称全部入口已覆盖。
3. **独立看门狗。** 每秒检查已确认身份的整项任务RSS之和、每进程VmData/VmSize、
   子进程拓扑和主机MemAvailable；RSS求和会重复计共享页，是保守报警口径，
   仍不涵盖未映射文件缓存等全部cgroup记账。较低频记录PSS作为补充，不能混用峰值口径。
   读数失败、限额消失、任务身份变化或看门狗失联均按失败关闭，不能继续无保护执行。
   另设不加载模型的有界心跳哨兵，核验原supervisor和payload身份；看门狗被挂起、
   心跳超时或身份不符时只停止绑定的payload，worker依赖已读回的父死亡信号退出。
   哨兵就绪、身份限定信号能力和控制进程本身的RSS也须纳入启动/终态验收。
4. **只结束本任务。** 用独立session/进程组和PID/starttime绑定，优先持有pidfd；
   触发后先写限额/拓扑/内存快照，再停止已核实属于本任务的进程，短时TERM后KILL，
   检查全部子进程终态。禁止按用户名、宽泛命令名或默认tmux pane清理。
   bootstrap及受管worker设置父进程死亡信号，并处理设置时的父进程退出竞态；
   禁止任务自行daemonize或把工作交给不受管的用户服务。
   任一身份不清或退出证据缺失时保留失败状态，不宣称已清理或自动重启。
5. **控制累计数据。** 图/候选缓存有明确字节预算和LRU淘汰；峰对关系按batch构造，
   不预生成全数据的密集关系；逐query记录和审计输出分块写到外部磁盘。
   只读文件映射不直接算“零内存”；校验来源/构造指纹，不复用过期缓存或学习embedding。
   限制prefetch、pinned memory和线程数，纳入峰值测量。

## 初始预算与并发

下表是**待测的准入上限草案，不是实际峰值估计或已通过配置**。
正式配置须先补齐准备/训练/完整验证/保存重载各阶段的RAM、VRAM及时间估计，
依据见[A34卡](../attempt_34.md#资源缓存与启动门槛)；A12主进程RSS不能代替worker总量。
预算不足时排查数据复制和缓存构造，不能减少正式query、负例或评价分母。

| 对象 | 初始上限草案 | 验收约束 |
| --- | --- | --- |
| supervisor | AS 256 MiB、DATA 128 MiB，固定大小状态/日志缓冲 | 标准库载荷；不加载模型/大文件 |
| 心跳哨兵 | AS 64 MiB、DATA 32 MiB | 失联停止原payload；正常结束须退出并回收，计入任务RSS |
| CPU准备/审计阶段 | AS 16 GiB、DATA 8 GiB、任务RSS停止阈值8 GiB | 优先流式/分块；超过预算即失败，不自行扩大 |
| GPU主进程 | DATA 32 GiB；AS按CUDA兼容核验单列 | 不是32 GiB RSS硬限；必须覆盖初始化、完整step、验证和重载 |
| 已绑定的4个DataLoader worker | 每个DATA至多8 GiB | 继承映射必须兼容；辅助进程另列预算，不能漏算 |
| 单GPU整项任务 | RSS停止阈值48 GiB，按至少64 GiB规划余量 | 包含全部worker/辅助进程；差额是规划余量，不保证能拦住瞬时突增 |
| 两GPU＋一个CPU阶段 | 名义预留至少144 GiB，另留系统余量至少128 GiB | 这是本机草案；实测/辅助进程要求更高时增加预留或串行 |

**启动瞬态另外计入。** worker在执行初始化钩子前继承主进程DATA限额，
以32 GiB主进程和4个worker为例，此时名义DATA上界为160 GiB；
角色限额实际读回前不能写成稳态的64 GiB。准入至少覆盖该瞬态、辅助进程及系统余量，
或在不改变训练随机过程的前提下实施并核验更早的角色绑定；不能只按稳态表派发。
DATA合计仍不是RSS总硬限，实际峰值及共享页口径须另测。当前仅推进单卡验收，
表中双GPU草案不是并发派发许可。

派发前用**当时的**MemAvailable复核所有并发任务预算和系统余量；共享负载变化时停止
新派发，必要时本项目看门狗停止自身任务。GPU仍按原UUID/显式CUDA、每卡一个阶段、
显存准入及单次派发锁运行。用户态保护验收初期只跑一个GPU任务；通过完整阶段后，
再评估双GPU＋CPU并行，不把两张卡的容量相加，也不承诺资源独占。

若4-worker预算不兼容，先诊断，不能默默改为0-worker并宣称只改变A34架构。
改变worker数、预取或缓存时，核验样本顺序、增强随机数及采样是否变化；
不能保持原执行随机过程时，以相同新执行配置重跑A12对照后再比较A34，
仍保留旧parent重编码比较并明确两者用途。此处是恢复条件，不是新训练派发授权。

### 首批验收的资源预算

以下只约束下一步验收，不构成A34正式训练的资源通过决定。源码验收前不加载完整输入。
标准库synthetic检查串行运行，载荷有有限AS/DATA及每例墙钟超时；预计总RSS低于
1 GiB，预留2 GiB、主机系统余量至少128 GiB，无GPU分配，预计1–5分钟。
分配失败、真实进程继承/退出与注入读数的守卫逻辑测试须分别标注，不能互相冒充。
生产CLI的小型正/负向核验只分配至多48 MiB；保留真实限制读回、RSS和退出回执。

A34的CPU准备会启动4个worker，**不适用上表单进程CPU阶段的8 GiB总RSS草案**。
预备预算为main AS16 GiB/DATA8 GiB、每worker DATA8 GiB、整项RSS停止阈值48 GiB，
预留64 GiB并另留系统128 GiB；启动DATA名义合计40 GiB，控制进程另计。
启动前RAM估计12–40 GiB（含共享页重复计入的RSS和全部worker），依据为完整输入反序列化、
token化和原4-worker布局；文件大小不作为RAM峰值。
只加载已有完整metadata并构造声明的资源测量batch，不重建数百万候选图。
冷启动时间暂估5–30分钟、内部墙钟上限60分钟，受I/O、全索引核验及共享负载影响；
没有GPU分配。首次成功准备的实际耗时93.314秒，整项采样RSS峰值13.12 GiB、
低频PSS峰值2.91 GiB（9次有效样本）；RSS求和会重复计共享页，PSS采样稀疏。
完整train/val计数、4个worker限额及退出、guards/cleanup均通过，回执为
`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/cpu_prepare_guard_02/receipt.json`，
完整输入manifest位于相邻`prepared_inputs_02/prepare_manifest.json`。这只覆盖全输入准备与
声明的B128资源批，不覆盖整轮缓存增长、GPU训练、完整验证或保存重载。
超限仍保留工件并诊断，不自动重试。

验收回执拟存于新独立目录
`/data1/zyl/SpecEmbedding/audits/unprivileged_memory_acceptance_20261014/`；
CPU准备和CUDA资源测量使用各自新子目录，不复用已产生终态回执的输出。
CUDA兼容性、完整训练step、完整验证及保存/重载预算须另行冻结并核验，
不能由本节CPU或synthetic估计推断通过。

极小CUDA兼容阶段的预备预算：每阶段固定物理GPU0或1、其UUID及显式`cuda:N`，tensor载荷及
PyTorch allocated增量上限32 MiB；CUDA上下文/库另计，设备实际占用暂估小于1 GiB、
主机RSS暂估1–4 GiB，均待实际核验。main AS有限值64 TiB（虚拟地址空间，不是RAM预算）、
DATA8 GiB、整项RSS停止阈值8 GiB，不允许worker；预留主机8 GiB加控制进程及系统128 GiB。
内部120秒截止在torch导入前设置，繁忙设备的排队时间另列未知。准入暂取空闲20,000 MiB、
利用率只记录、30秒轮询/连续120秒/派发前复查；此阶段不加载数据或完整模型。
兼容失败不删除限制、不回退CPU；完整batch测量仍使用另行登记的较高主进程/worker预算。

### 已完成的基础验收

2026-10-14按实际`specembedding` Python3.12核验；实现提交`53f1b3d`，
受保护资源入口为`288cc8e`。28项core/worker专项检查、Ruff和compileall通过，
覆盖分配限制、启动拒绝、身份限定清理、worker注册及supervisor退出/挂起的失联止损。
其中专项RSS触发使用注入读数，以下生产CLI检查另用真实`/proc`读数，不能混称。

生产正/负向回执集中于
`/data1/zyl/SpecEmbedding/audits/unprivileged_memory_acceptance_20261014/cli_host_03/host_acceptance.json`：
正向载荷AS128 MiB/DATA80 MiB读回一致并正常退出；尝试提高hard DATA被Python
resource接口拒绝，不据此声称观察到了内核EPERM。负向只分配48 MiB，真实聚合RSS
约104.9 MiB超过86 MiB阈值，守卫按预期失败退出，原payload与哨兵清理均核验完成。
两侧计数均包含supervisor、哨兵和main；这不是大内存压力测试或总RAM硬限证明。
`cli_host_01/02`保留验收测试自身的异常类型/快照筛选问题及原始回执，未删除或覆盖；
修正测试后在新目录显式重验，未提高预算或重试训练。

既有小型验证器的真实fork路径在主机保护下通过，回执为
`/data1/zyl/SpecEmbedding/audits/unprivileged_memory_acceptance_20261014/fork_validation_host_01/receipt.json`，
payload退出0、guards与cleanup通过，累计8个worker注册；它仅是小型CPU输入测试，
不是19,423条完整验证、真实训练峰值或GPU兼容性结果。
此前sandbox回归在DataLoader路径挂起，15项通过后被有界停止，不能写成全套通过；
已确认所属的测试及残留worker按PID/starttime清理，原回执为同根下
`stalled_synthetic_cleanup_01.json`。后续真实fork验收在主机环境执行，不以沙箱PID不可见
或工具会话中断认定任务已经退出。

后续主机六文件回归暴露了一处worker正常退出与`/proc/status`读取的竞态：
原`regression_host_01/receipt.json`记录缺失Vm字段后主动停止、cleanup通过，不能写成回归成功。
现改为最多重新核验一次原PID/starttime；仅已消失或同身份Z状态按终态处理，
仍存活但字段缺失、身份不可读或被替换时继续拒绝。31项定向检查通过；
旧固定源码与失败工件保留。修复`9051708`使用新固定worktree与
`regression_host_02/`重验，守卫与清理通过，130项回归通过；唯一剩余检查是
storage入口切换cwd导致相对`params.yaml`找不到，并非断言失败。
仅修正该检查的启动cwd后，`preset_cwd_host_01/`单独通过；没有把这两次拼称一次全套通过。
以上均为受保护小型CPU回归，不是完整数据或GPU资源验收。

配置生成的payload退出0、终态回执及清理通过，但执行工具曾返回不一致的退出码1；
原`configuration_host_02/`工件保留，不把外层状态写成通过。随后仅用标准库极小载荷核验
相同CLI退出路径，`boundary_exit_host_01/receipt.json`、相邻`.outer_exit.json`及工具均为0，
外层stderr为空；未重跑生成器，原单次矛盾原因仍未确定。配置内容与输入指纹另行核验，
该边界检查不代替完整准备、CUDA或模型资源验收。

下一步只允许按已登记预算执行受保护CUDA兼容和CPU准备/资源测量；完整训练step、
完整验证、保存重载、实际RAM/VRAM/耗时和固定输入仍须逐项核验后才正式派发。

## 完整GPU step与保存重载的预检预算

极小CUDA兼容已在物理GPU0、显式cuda:0通过，回执为A34资源审计根下
`cuda_compat_guard_02/receipt.json`及`cuda_compat_02/compatibility.json`。实际前后AS/DATA
读回一致；该小型操作的进程VmSize约12.57 GiB、VmData约0.59 GiB。它只证明这一CUDA
路径在所登记限制下兼容，不能推断完整模型显存。新来源的完整准备工件为
`prepared_inputs_03/prepare_manifest.json`，固定源码`8c891b4`，原02输入及batch指纹一致。

下一阶段仅测同一B128/N100/16负例的A12/A34完整forward、backward、clip、AdamW step，
每模型两步并严格保存重载，非正式训练。main AS64 TiB/DATA32 GiB、4个worker各DATA8 GiB、
任务RSS停止阈值48 GiB；启动瞬态按160 GiB DATA合计加控制进程规划，另留系统128 GiB，
并行分组CPU阶段再预留32 GiB。派发前主机可用量须超过321 GiB；入口及本阶段看门狗也
按321 GiB保守阈值复查，包含上述启动预算和系统余量。稳态RAM暂估16–40 GiB，依据为新来源
完整准备的13.126 GiB RSS、完整候选/4-worker复制与模型/优化器/保存副本，尚无GPU阶段实测。

单卡显存暂估8–18 GiB：参考A12完整27轮峰值、固定B128/N100的Fourier/MLP/逐层bias与
反向临时量；相对20,000 MiB门槛的理论差额约1.5 GiB以上，实际余量须测量。
该外推存在分配器、attention实现及图形状不确定性。
仍按空闲20,000 MiB、利用率只记录、30秒/连续120秒/最终复查等待，不能按极小CUDA操作
降低完整step门槛。CPU形状诊断的节点保守上界和压力批并未在GPU验证；首个batch测量
不代表全程最大显存，正式启动前仍须结合压力形状、完整验证与缓存增长核验预算。

测量总时长暂估3–15分钟，依据为完整CPU上下文约1–2分钟、四个GPU step及两次保存/重载；
共享负载和新attention开销尚未实测，内部截止60分钟，排队时间单列未知。模型按variant
依次测冷/热步，GPU同步计时，记录allocated/reserved和设备进程占用；单批比值只是成本筛选，
不是完整epoch或部署延迟。超过两倍且没有实测可修复瓶颈时延后，不削减正式数据或负例。

本阶段已完成，守卫退出0、4个worker均登记退出、清理通过；固定batch的A34/A12热步
耗时比1.6699，未触发两倍成本拒绝。A34 allocated/reserved峰值4.646/6.686 GiB，
nvidia-smi结束时进程占用7,312 MiB（不是全程采样峰值）；保存/严格重载通过。
整项采样RSS峰值13.131 GiB、低频PSS峰值3.455 GiB（9次有效样本），guard耗时88.910秒。
来源为`prepared_inputs_03/measurement/measurement.json`与`gpu_step_guard_01/receipt.json`。
派发与监测入口见A34资源审计根的`gpu_step_dispatch_01.json`、
`gpu_step_launch_01.json`和`gpu_step_monitor_01.log`。本机旧tmux不支持`new-session -e`，
创建session前即拒绝；确认未创建任务后以`env`传递同一隔离环境，回执为
`gpu_step_launch_adapter_01.json`。等待显存、SENT及资源测量完成均不代表正式训练完成。

## 完整验证资源测量预算

本GPU阶段01在编码前失败，入口误读图缓存回执的`path`字段，实际公共API字段是`directory`。
保护正常、退出1、清理通过，没有worker注册或模型验证结果；回执为
`full_validation_guard_01/receipt.json`和`stderr.log`，原输出保留，修复后须新来源/新回执验收。
失败前guard耗时27.691秒，外部time为user26.34秒/system1.98秒/wall27.79秒/CPU101%，
即约一个逻辑核的累计占用，不是整机101%或完整训练瓶颈结论。

契约修复`e84f52c`已冻结于`/data1/zyl/repos/SpecEmbedding-opt-a34-20261015-r6/`，
真实两分子build/audit/loader契约及五类错误绑定拒绝检查通过。修改仅涉及回执消费者，
不改变科学计算、CUDA兼容或采样；为保持来源保护，新建准备04、重新测step和完整验证，
不修改旧manifest或输出。准备04沿用main AS16 GiB/DATA8 GiB、4worker各DATA8 GiB、
RSS停止48 GiB；保守主机余量阈值继续321 GiB，线程1、prefetch2、不常驻worker。
RAM估计8–16 GiB，依据准备03整项RSS13.126 GiB；时间估计1–5分钟，内部截止60分钟。
准备04已完成、4个worker登记退出和清理通过，整组RSS采样峰值13.119 GiB，
低频PSS峰值3.266 GiB（9/84次采样），guard耗时86.897秒；CPU为user86.10秒/
system5.66秒/wall约87秒。完整计数及batch指纹与03一致，回执为`cpu_prepare_guard_04/receipt.json`。
新step02已完成、守卫/清理及四worker退出通过，耗时92.342秒；整组采样RSS峰值
13.128 GiB、低频PSS3.266 GiB（9/89次采样）。A34/A12热步成本比1.7638，
两份权重严格保存重载一致；A34 allocated/reserved峰值4.646/6.686 GiB，设备进程
结束快照7,312 MiB，不是连续物理峰值。CPU为user89.95秒/system7.86秒/wall92.45秒。
完整验证02沿用本节预算派发后被守卫终止；第四fork worker降至8 GiB、尚未消费其
注册消息的窗口内，supervisor仍按pending的main DATA32 GiB进行精确检查，报限额变化。
该注册转换竞态已通过真实fork回归复现并修复，不能写作OOM或完成验证；退出-15，清理通过，输出为空。
回执入口`full_validation_dispatch_02.json`、
`full_validation_launch_02.json`、`full_validation_monitor_02.log`、`full_validation_guard_02/`
及`full_validation_02/`，runtime为`/data1/zyl/SpecEmbedding/rt/a34_resource_full_validation02_20261015/`。
step通过不等于完整验证或正式训练验收。

注册竞态修复`7010331`通过29项保护回归，包括真实fork降限后暂停再登记、非法混合限额
及未登记超时拒绝。独立外层守卫冻结于`/data1/zyl/repos/SpecEmbedding-memory-guard-20261015-r7/`；
除supervisor `_current_snapshot`外模块AST及入口CLI与R6相同，worker注册/启动协议不变。
完整验证03已完成，沿用本节全部RAM/VRAM/时间预算与R6计算核心、准备04/step02绑定，
只切换外层守卫；同根工件为`full_validation_dispatch_03.json`、`full_validation_launch_03.json`、
`full_validation_monitor_03.log`、`full_validation_guard_03/`、`full_validation_03/`和
`full_validation_cpu_time_03.txt`，runtime为`/data1/zyl/SpecEmbedding/rt/a34_resource_full_validation03_20261015/`。
不改旧来源或回执，不提高任何内存限额，不延长worker登记期限。
终态completed/exit0、守卫及清理通过，两个variant各完整编码827,600个分子、
19,423条query；不保存分数/排名、丢弃返回成绩，不作选优或模型结果。守卫99.900秒，
整项采样RSS峰值9.291 GiB、低频PSS3.685 GiB（10/96次采样）；A12/A34完整验证
分别34.750/35.520秒，allocated/reserved峰值分别0.406/1.555与2.120/4.023 GiB。
GNU time user228.13/system27.61/wall100.01秒。累计8次worker注册、最多同时4个，均已退出。

当前02阶段使用固定源码`e84f52c`及准备04的已完成measurement绑定，串行重载两份
不可晋升的两步资源权重，分别fresh编码827,600个分子和19,423条验证query；检索分数及
排名不保存、不用于选优。沿用原分子/谱图batch1024/128、4个fork worker、N100和完整候选。
测量与输出独立，不能将资源权重作为parent或正式初始化。

主机RAM暂估8–32 GiB，依据为本阶段完整输入实测13.131 GiB、验证只读图缓存映射、
完整分子embedding约1.58 GiB及编码/排序/保存重载临时量；共享页与全图触达尚未实测。
main AS64 TiB/DATA32 GiB、worker DATA8 GiB、max-owned-children4、RSS停止48 GiB；
启动瞬态仍按160 GiB加并行分组CPU32 GiB、系统128 GiB及控制进程规划，
主机准入和看门狗余量阈值321 GiB。两个variant串行，累计8次worker注册不表示同时8个。
单卡显存暂估8–12 GiB：参照完整step实测、原验证batch及无反向编码；不能据此排除极端
分子图/分配器峰值，仍采用20,000 MiB、30秒/120秒/最终复查，显式cuda:0/原UUID。
总时长暂估3–12分钟，包含输入哈希/索引/缓存加载、两次完整编码和重载；依据为A12历史
单次完整检索36.2–47.2秒及当前CPU输入约1–2分钟，新的谱图偏置与共享I/O仍有不确定性。
内部截止60分钟、排队时间未知，超限保留回执，不自动重试。

此前守卫轨迹记录RAM及拓扑，没有CPU利用率历史。下一阶段额外用`/usr/bin/time -v`
保存进程及其已回收后代的user/system CPU累计时间、墙钟和平均CPU比例；这是阶段汇总，
不能代替瞬时逐核占用或以其Maximum RSS冒充整项RAM峰值。BLAS/OpenMP线程上限1、
DataLoader worker4保持不变，记录CPU计量缺口；不新增CPU忙碌率硬准入条件。

## 压力图与worker缓存增长预算

原工具`7223450`固定源码保留；当前GPU压力阶段采用已完成CPU02的工具`e2a6a0b`，
冻结于`/data1/zyl/repos/SpecEmbedding-opt-a34-pressure-cpu02-20261015/`，核心仍为R6
`e84f52c`，外层守卫为`7010331`。三部分分别绑定，不修改旧准备或形状回执。
工具21项受限检查覆盖loader目录、自然负例、来源拒绝、LRU统计、seed42重建及真实
截止时间包装契约；CPU02终态已通过，GPU阶段严格复用其指纹绑定的缓存观测，
不再执行32批缓存窗口。完整验证03已结束，资源验收索引为`full_validation_acceptance_03.json`；
GPU压力01已完成，入口`pressure_launch_01.json`、`pressure_monitor_01.log`及
`pressure_acceptance_01.json`。两variant各两次完整压力优化步及严格重载通过；CPU缓存窗口
经指纹复用、没有重跑。A34/A12热步比1.5836，A34 allocated/reserved峰值6.062/7.844 GiB，
设备进程结束快照8,498 MiB；不是连续物理峰值或全库最坏图保证。
守卫88.090秒，整项采样RSS3.709 GiB、低频PSS3.685 GiB（9/85次采样），
GNU time user86.36/system5.90/wall88.20秒。无DataLoader worker新建，CPU02四worker回执独立保留。

只重建既有R3的128-query压力集合，先核对全部dataset/raw配对、候选与源码指纹，
要求2,176图/114,437节点/237,562有向边与旧报告完全一致；图不增强，谱图anchor固定seed42。
该集合按最长字符串负身份代表构造，非正式随机采样，不用于训练或评价。最长字符串的
单图另行编码；任意B128的509,200节点上界仅报告，不按松弛理论边数分配极端图。
再用原seed42、质量sampler的至多32个连续B128批观察4个worker各自的正/负图LRU，
允许自然负例不足16，记录条数、tensor bytes、命中/未命中/淘汰及实际负例分布。
未满10,000-entry上限时只报告观察值，不无限延长、不把父进程缓存当worker缓存，
也不将tensor bytes当完整Python内存或硬字节上限。完整训练数据加载和成员检查保持不变。

RAM估计14–24 GiB，依据R6完整准备13.119 GiB RSS及R5完整step13.131 GiB，
另计压力图、32批缓存/预取、序列化及保存重载；四worker的独立增长尚无实测。
main AS64 TiB/DATA32 GiB、worker DATA8 GiB、RSS停止48 GiB、子进程上限4，
原fork注册/PDeathSIG与守卫持续有效；启动瞬态160 GiB加系统128 GiB、CPU预留32 GiB
和控制进程，主机准入/止损余量321 GiB。每个worker prefetch2，线程1，不常驻。
单卡VRAM估计8–16 GiB：从普通B128/N100的4.65/6.69 GiB allocated/reserved实测外推，
计入压力集合增加的GINE节点/边与反向激活；这不是全库最大边形状保证。
仍为物理GPU0/cuda:0，空闲20,000 MiB、利用率仅记录、30秒/连续120秒/派发前复查。

时间估计3–15分钟，内部截止900秒；依据完整上下文约1–2分钟、R3形状CPU首测54.173秒，
另计32批CPU缓存、两模型各两次完整step/保存重载与反复输入哈希。GPU排队未知。
此阶段与完整验证/训练串行，分组图CPU准备已结束；超限保留工件、不自动扩预算或重跑。
实际RAM由守卫进程组RSS/PSS记录，CPU由GNU time累计时间补充；计划回执为A34资源根下
`pressure_dispatch_01.json`、`pressure_guard_01/receipt.json`与`pressure_01/pressure_report.json`。
仅压力资源结果，不是模型训练收益、完整验证或晋升决定。

### A34正式单卡阶段预算草案

准备、普通/压力完整优化步、完整fresh验证、保存重载及负例缓存容量观测现已通过。
CPU01预检通过后，导入在复制数据前因清单JSON排序与runtime YAML插入顺序不一致失败；
语义未变，严格字节校验拦截，原R8与失败回执保留，不能覆写后重用。
修复入口`fee72c1`通过57项定向回归，冻结于
`/data1/zyl/repos/SpecEmbedding-opt-a34-formal-20261015-r9/`；新完整输入预检和两项导入已实际验收。
正式模板为资源根`formal_runtime_template_02.yaml`及`formal_configuration_binding_02.json`，
仅运行根/缓存路径与已测模板不同，科学配置完全相同；fresh parent完成后已单次派发正式GPU训练。
以单张RTX4090、B128/N100、最多16个自然负例、4个worker/prefetch2、线程1为前提；
首项完整训练验收前不恢复双卡并发，不同时启动其他高内存准备。

| 阶段 | 任务RSS估计GiB | 单卡显存估计GiB | 墙钟预算及依据 |
| --- | --- | --- | --- |
| 完整预检与已准备输入导入 | 8–16 | 0 | 3–10分钟；同输入准备实测约87秒，另计导入、哈希及阶段前复查 |
| fresh A12完整验证 | 8–16 | 3–6 | 1–5分钟；同结构资源权重完整编码34.75秒，另计加载与输入核验；不复用其分数 |
| 完整训练每轮 | 16–32 | 8–16 | 600–1,400秒；A12历史568.6–702.1秒、固定batchGPU成本比1.58–1.76，包含CPU吞吐不确定性，不能直接用GPU比值等同整轮 |
| 训练中的完整验证 | 16–32 | 8–16 | 每轮40–100秒；A34 fresh完整检索35.52秒，另计contrastive验证与保留的训练/优化器/分配器状态 |
| 保存及严格重载 | 8–24 | 8–16 | 每次1–10秒预算；资源模型实测约0.04/0.07秒，另计IO竞争及保留状态，不能用近零轮次代替 |
| 完成审计、重新加载及固定分组预测 | 8–24 | 3–6（仅预测） | 合计0.5–2小时估计；完整候选输入/图已准备，仍需fresh parent、完整轨迹核验与Mass/Formula两模型预测，尚无本项完整实测 |

合计每完整轮暂估约650–1,500秒，跑满既定100轮约18–42小时，加准备及最终核验预计
约19–44小时；实际轮数由原patience5选优规则决定，不承诺提前停止，排队时间单列未知。
这是相近实测外推，CPU/磁盘/其他用户负载可使时长超出范围，不能当完成时间保证。

训练RAM上界额外覆盖四worker正例LRU尚未填满的增长、Python对象/allocator、四乘二预取
和pinned副本，以及主进程保留的训练/验证数据、embedding和checkpoint临时量。
负例LRU到10,000条实测张量31.9–38.4 MB/worker不能替代这些总量；正例10,000条cap
未实测填满，32 GiB估计及48 GiB止损仍带不确定性。GPU8–16 GiB从压力reserved7.844 GiB
外推，包含不同图形状和残留分配器；压力集合不是全库最坏batch，无OOM保证。

每个CPU/GPU高资源阶段独立受保护：main AS64 TiB仅为CUDA虚拟地址兼容，DATA32 GiB，
worker DATA8 GiB、RSS停止48 GiB、主机余量321 GiB、最多同时4个worker。绑定前瞬态仍
按main32 GiB计，启动前保留160 GiB瞬态、系统128 GiB及控制/其他CPU32 GiB。
GPU阶段仍显式cuda:0/既定UUID，20,000 MiB/30秒/连续120秒及派发前复查；
完整pipeline不能嵌套在单个worker拓扑守卫中，各CPU预检/导入/审计与GPU阶段须分别
作为直接payload验收，缺此适配或终态保护证据时不派发正式训练。
主代理逐阶段编排，不新增常驻本地controller；CPU leaf独立执行preflight/import/audit，
派发前两个只读检查也各自受保护，原GPU stage命令直接作为各自guard的payload。
新CPU preflight完成回执为`formal_cpu_preflight_dispatch_02.json`、
`formal_cpu_preflight_guard_02/receipt.json`、`formal_cpu_preflight_time_02.txt`及
`formal_source_equivalence_02.json`；该CPU阶段沿用预算、外部截止30分钟、GPU隐藏。
新运行根为`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a34_20261015_topk256/`，
runtime为`/data1/zyl/SpecEmbedding/rt/a34_pairwise_20261015_r9/`。旧20261014运行根仅完成CPU预检，
`formal_cpu_import_v15_guard_01/receipt.json`和旧根`cpu_leaf_receipts/import_v15.json`记录失败，未训练。
运行根`cpu_leaf_receipts/`集中保存各CPU阶段绑定，首次preflight生成不可覆盖的
`inputs_and_commands.json`、`runtime_params.yaml`和`candidate_training_input.json`；
其后每阶段复核原manifest SHA与这些文件，源、输入或保护不匹配时停止，不覆盖重跑。

2026-10-15三个正式CPU阶段均完成、退出0、守卫与清理通过：preflight、import_v15和
import_validation分别耗时74.379、72.244和74.610秒，采样整项RSS峰值约3.973、4.087、
3.958 GiB。数据完整计数train194,119/val19,429/test17,556；验证索引保留19,423 query与
827,600分子，六项验证排除不变。导入回执分别为`formal_cpu_import_v15_guard_02/receipt.json`
和`formal_cpu_import_validation_guard_02/receipt.json`；相同运行根`cpu_leaf_receipts/`保存绑定。
这些是输入阶段验收，不是正式模型成绩或训练完成。

fresh parent与训练分别执行受保护的check_before_baseline/check_before_alignment，随后在
各自GPU主进程内调用既有显存准入函数，连续满足120秒并最终复查后exec清单原命令。
不另建GPU监测器；等待期间仍受内存看门狗保护，准入回执不代替模型进程或终态证据。
计划入口为资源根`formal_{baseline_validation,alignment42}_{dispatch,launch}_02.json`、
各自`_guard_02/receipt.json`、`_admission_02.json`和`_time_02.txt`；显存与内存预算沿用本节，
每项只派发一次，失败保留工件，不自动重试。

fresh A12完整验证与CPU审计均成功：分别耗时181.429秒（含120秒GPU准入等待）和
69.233秒，任务RSS峰值约7.72/4.02 GiB；指标及绑定集中于A34卡和原始回执，不读取test。
训练前CPU复查也完成并退出0；120.420秒准入后已核验同一受保护主进程exec固定R9
`train_align.py`、显式cuda:0及原正式完整训练参数。该次正式02的失败终态见下段，
第二卡继续暂缓。新增离线排名/分数间隔诊断提交`4ece476`不进入R9，
不改变活跃模型、配置或选优；其checkpoint关联解释依赖独立完成审计。

首个正式训练已中断：`formal_alignment42_guard_02/receipt.json`报告一个登记worker的
VmData/VmRSS/VmSize全部缺失，守卫失败关闭并SIGTERM停止payload，清理与哨兵终态通过。
完整输入未缩减；已有部分checkpoint不构成最终选优。资源实测及原始入口集中于A34卡。
故障前同PID/starttime字段完整、清理时该worker已消失，符合退出过渡竞态的解释，尚无
内核trace证明确切执行位置；当前回执不支持OOM结论。现有单次身份复查未覆盖该窗口。
修复只允许严格有界重读并核验原身份/终态；持续live读数缺失、部分字段缺失或身份不明
仍须失败关闭，不把缺失值当零，不提高内存预算。旧固定源码/运行根及失败回执保留；
复现、负向回归和独立小型真实fork验收通过前，不自动重试正式训练。

修复`9c47d15`仅针对Vm字段全缺，按10毫秒间隔、250毫秒重采样截止核验原身份，
恢复则继续原校验，确认Z/消失才按终态处理；持续缺失、部分缺失、格式错误或身份替换
仍拒绝。内核IO可能延长读取，截止不是绝对墙钟硬限，失联哨兵仍有效。37项受限回归通过，
包含合成竞态与32轮真实fork退出压力；后者不证明必然命中故障窗口。
机制参考上游[Linux v5.15 exit_mm/do_exit](https://github.com/torvalds/linux/blob/v5.15/kernel/exit.c)
及[proc_pid_status](https://github.com/torvalds/linux/blob/v5.15/fs/proc/array.c)：mm可先释放，
之后才进入僵尸状态；Ubuntu补丁版及本次worker的精确执行位置仍未跟踪。

下一项仅标准库生产入口验收：固定新源码`9c47d15`，32个worker分批、最多4并发，
每个显式分配最多8 MiB；预计整项RSS低于256 MiB，GPU为0，预计10–60秒、内部截止60秒、
外部截止90秒。main AS512 MiB/DATA256 MiB、worker DATA128 MiB、整项RSS停止512 MiB，
启动瞬态名义DATA合计1.25 GiB，预留2 GiB并留系统128 GiB，准入可用量至少130 GiB。
检查真实worker角色限额、父死信号读回、guard注册事件及全部waitpid回收，不主动杀死payload；
现有失联/父死转换负向验收不由该读回代替。新回执计划为资源审计根
`proc_exit_acceptance_guard_01/receipt.json`，源码固定到独立guard worktree。
失败保留回执、不扩大预算、不自动重试；完成后主代理再决定是否恢复同配方正式训练。

该独立验收已完成：固定R10/`9c47d15`，guard退出0、守卫/清理/哨兵终态均通过，
32个worker全部注册、真实限额和父死信号读回匹配、全部waitpid回收。耗时8.837秒，
采样整项RSS峰值约78.5 MiB、低频PSS约50.7 MiB，主机可用量最低约972 GiB；
完整回执为上述`proc_exit_acceptance_guard_01/receipt.json`及`stdout.log`，工具外层退出0。
这只验收退出处理和真实worker路径，不将其当作再次正式训练成功或OOM绝对防护。

正式02前三个完整轮次提供了新的实际成本依据：完整轮590–610秒，其中train541–562秒、
完整检索验证40–42秒；allocator峰值allocated约5.85 GiB/reserved约6.80 GiB，整项
RSS采样峰值20.055 GiB、低频PSS7.073 GiB。原16–32 GiB RAM/8–16 GiB VRAM及
保守总时长预算继续保留，以覆盖后续缓存和形状增长；不据此减少正式样本或负例。
逐轮成本来源是旧运行根`alignment42_topk256/resources/`，不在文档重复轨迹。
保护器已修复并验收，同配方恢复须采用新独立运行根与manifest，从头训练，不续训
未完成选优的best权重；重验输入、fresh parent与来源等价后方可单次派发，第二卡仍暂缓。

恢复03预登记见[A34恢复登记](../attempt_34.md#正式03恢复登记)。main/worker限额、
RSS止损、主机321 GiB准入与每阶段RAM/VRAM/时间预算沿用本节同配方；新源码仅guard修复
和离线诊断/文档差异，模型计算须逐字节核验。新CPU preflight仍预计8–16 GiB RAM、0 GPU、
3–10分钟，外部截止30分钟；不能先派发再补预算。新run/runtime路径与03工件独立，
成功manifest SHA只从完成preflight回执绑定，不预填、不改写旧02。

恢复03的完整CPU输入、GPU fresh parent及CPU排名审计均已完成。与02同一权重/索引相比，
fresh parent分数和稳定排序指标存在漂移，尚不能归因于CUDA数值误差；训练暂不派发。
下一项只复用已存验证分数做CPU描述性诊断，不加载权重、不重新推理、不读取test。
预计RAM4–8 GiB：完整187.8 MB索引反序列化的Python对象、两份20.1 MB分数快照及差分/排名
临时数组，参考既有完整CPU审计约4 GiB实测，不能按文件字节直接当峰值。
main AS32 GiB/DATA16 GiB、整项RSS停止16 GiB、无子进程/worker/prefetch/pinned memory，
线程1、GPU0分配；主机准入仍321 GiB，覆盖16 GiB预算和系统余量，不与高内存任务并行。
预计1–5分钟、外部截止600秒；模型/cache/正式训练配置不变。
只允许新目录`baseline_drift_diagnostic_01/`及`baseline_drift_guard_01/`写入资源审计根，
核验完整query/candidate/身份与前后SHA，保留原分数，报告误差量级、排名迁移和目标间隔，
不把固定分数诊断当模型收益或因果证明。失败保留回执，不自动重试或放宽限额。

该CPU诊断已完成：guard退出0、守卫/清理通过，耗时28.855秒；所有输入前后SHA一致，
完整排名/指标重放通过。有效分数最大差3.58×10⁻⁷，27条Top-1翻转均是同量级近并列，
不支持广泛输入变化解释；CUDA聚合仅为候选原因，未进行算子级隔离。
原03fresh parent保持绑定，不挑选较高或较低的测量；维持原排序/晋升规则恢复同配方，
接近漂移量级的最终改善另核验稳健性。诊断不修改模型、候选、数据或正式配置。

正式03训练前CPU复查退出0、守卫和清理通过；准入连续120秒后已核验固定R10真实训练
进程与完整train/val计数，仍只使用物理GPU0；正式终态见下段，后续审计保护须分别验收。
既有低推理子代理只读等待原任务并返回终态，未另建监测器。

正式03已完成：GPU守卫退出0/清理通过，耗时6,191.144秒，120个worker登记且全部退出；
任务采样RSS峰值20.18 GiB、低频PSS7.11 GiB，allocator峰值allocated/reserved约6.11/7.00 GiB。
10轮完整训练后按原规则早停；CPU阶段完整性审计也退出0/清理通过，耗时297.994秒、
RSS约3.88 GiB。独立验证审计也已完成，回执为`completion_validation_01/receipt.json`，
保护回执为`validation_audit_guard_01/receipt.json`；退出0、清理通过，实际墙钟283.358秒。
A34选中epoch5的五项指标均低于本次fresh A12；不把保护成功当模型收益。

状态汇编及独立审计两项CPU阶段已串行完成，启动前登记预算8–24 GiB RAM、0 GPU、每项3–30分钟/外部截止1800秒，
main AS64 TiB/DATA32 GiB、worker DATA8 GiB/最多4、RSS停止48 GiB、主机余量321 GiB；
状态汇编实际仅标准库小JSON，预计低于128 MiB，较高限额沿用已验收直接payload契约。
先从全部真实成功leaf与GPU守卫独占生成此前不存在的`status.json`，明确是分阶段执行记录的
终态汇编，不伪造原runner执行，不表示晋升或test完成；随后原`audit_alignment_optimization.py`
独立重验全部输入、轨迹、同一选中权重与fresh parent。汇编来源和各回执SHA集中保存于
`status.json.leaf_execution_provenance`，不绕过现有审计器的完成门槛。
实际保护回执为`completion_status_guard_01/receipt.json`与`validation_audit_guard_01/receipt.json`，
独立完成审计为`completion_validation_01/receipt.json`；均成功，原失败回执保留。

### 最终决定冻结与完整分组测试预算

只在独立验证审计成功后执行CPU元数据冻结；输出新根
`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/metadata/`下的
`decision.json`、`selection_freeze.json`和`params_workers0.yaml`，保留A12、不晋升A34。
该阶段逐块计算指纹、读取小JSON/YAML，不反序列化模型或索引、不推理；RAM预计低于
256 MiB、VRAM为0、预计1–3分钟。沿用已验收main AS64 TiB/DATA32 GiB、worker DATA8 GiB、
最多4子进程、任务RSS停止48 GiB、主机余量321 GiB；子进程仅短时git身份查询。
脚本归档及保护回执为资源审计根`grouped_freeze_04.py`与`grouped_freeze_guard_04/`。

后续对两个冻结checkpoint各执行完整mass/formula预测，单卡串行；各阶段使用独立runtime，
根为`/data1/zyl/SpecEmbedding/rt/grouped_a34_final_20261016/`，不复用旧A12评价器指纹。
固定R10的params只把evaluation workers4改0，分子batch512、谱图batch128；与正式验证的
分子batch1024不同，两模型本次测试共用512，不改变训练、候选、身份或选优规则。
单项预测RAM预算8–24 GiB、VRAM3–6 GiB，依据完整验证实测和本次512分子批最大图形状：
mass 35,519节点/76,746有向边，formula 26,565/57,862，低于已测训练压力批；
输出分子embedding约1.49/1.05 GiB，不能以此直接代替总RAM。预计单项GPU推理1–5分钟，
加输入校验、序列化和CPU统计后保守按3–30分钟预算；排队时间未知，不把该估计当完成承诺。
CPU预检/审计/汇总/比较各预算8–24 GiB、0 VRAM、3–30分钟，首次实测后更新。
全部阶段沿用上述主进程/RSS/主机余量保护；CPU直接payload无子进程，max-owned-children=0，
省略worker DATA配置；预测无DataLoader worker，但准入内git/nvidia-smi短时子进程
仍计入最多4的拓扑预算。主机启动瞬态按160 GiB加系统128 GiB和控制32 GiB预算复查。
GPU仍物理0/显式cuda:0、空闲20,000 MiB、连续120秒、派发前复查，利用率只记录。
单项GPU任务不与第二项GPU训练并发；失败保留原工件，不自动重试。测试只描述固定模型，
不能改变冻结决定或据子集成绩调整模型。脚本和逐阶段argv经审核后才派发。

决定冻结已完成，`grouped_freeze_guard_04/receipt.json`退出0、清理通过，实际耗时1.452秒；
决定SHA与模型绑定集中于A34实验卡，不重复抄录。额外的验证排名/间隔诊断只读取正式03
完整索引与fresh parent、epoch5分数，不重新推理或读取test。RAM预计4–8 GiB（参考同索引
CPU排名审计），VRAM为0、预计1–5分钟、外部截止600秒；main AS32 GiB/DATA16 GiB、
任务RSS停止16 GiB、主机余量321 GiB、无子进程/worker/预取、线程1；与其他高资源阶段串行。
新诊断根为资源审计根`paired_selected_diagnostic_01/`、保护根为`paired_selected_guard_01/`。
核验独立审计关联、输入前后SHA及完整19,423条query，保存逐query迁移，不将margin变化
冒充检索收益或因果结论；失败保留，不自动重试。

上述完整分组测试和配对验证诊断均已完成，所有阶段退出0、保护/清理及输入指纹核验通过。
15个测试守卫墙钟之和1,110.889秒，任务RSS最高3.912 GiB；A34显存allocated/reserved
最高约2.12/3.38 GiB。配对CPU诊断20.433秒、RSS约1.20 GiB，无子进程。
分阶段成本、完整分组表、逐query及全部回执统一见[本批交付](../analysis/a34_completion_20261016.md)，
这些成功阶段耗时不含早期准备、审批间隔或失败成本，不称端到端部署延迟。

### GPU排队期间的独立CPU压力阶段

将上述压力检查的图重建和worker缓存窗口提前到CPU阶段，不修改正式采样、训练数据
或固定R6计算核心。新工具`2b4b79f`通过20项受限检查并冻结于
`/data1/zyl/repos/SpecEmbedding-opt-a34-pressure-cpu-20261015/`。CPU01在加载数据前因
截止时间包装函数重复收到`max_seconds`失败；守卫及清理通过、无worker或测量报告。
原回执保留，修复后须使用新固定工具和新输出目录，不复用01；
旧`7223450`工具保留。显式隐藏CUDA，不查询设备、不构造模型、不加载权重、不产生分数；完整
上下文、R3压力集合及自然采样32批的约束沿用上节。后续GPU阶段重新构建计算输入，
仅在CPU报告、成功终态守卫、PID/starttime/session、四worker注册以及源码/输入/配置
指纹全部匹配时复用缓存观测，不将CPU完成写作GPU资源验收。

CPU阶段RAM估计14–24 GiB，依据与上节相同，VRAM预算为0；耗时估计1–5分钟，
内部截止900秒。main AS64 TiB/DATA32 GiB、worker DATA8 GiB、整项RSS停止48 GiB、
主机余量321 GiB、四fork worker/prefetch2/线程1；新worker绑定前仍按32 GiB计。
原GPU step02队列可能在此期间派发，故启动前按两个任务各160 GiB的分配瞬态、
系统128 GiB、控制及其他CPU预留32 GiB，额外要求MemAvailable至少481 GiB。
两阶段各自保留独立守卫，持续余量止损仍为321 GiB；该组合不是原子总量硬限制。
没有新增第二个GPU任务，CPU压力完成后退出全部worker，不常驻缓存。

计划工件为A34资源根下`cpu_pressure_dispatch_01.json`、
`cpu_pressure_guard_01/receipt.json`、`cpu_pressure_01/pressure_report.json`及
`cpu_pressure_time_01.txt`，runtime为`/data1/zyl/SpecEmbedding/rt/a34_cpu_pressure_20261015/`。
完整保护回执由外层wrapper在payload退出后生成，内部报告不能自行宣告该验收完成。
超限或失败保留工件并排查，不自动重跑；GPU阶段使用显式CPU报告SHA绑定。
入口契约修复为`e2a6a0b`，真实包装函数回归覆盖CPU/GPU截止时间传参；仓库与R6的
包装函数AST一致。修复工具冻结于`/data1/zyl/repos/SpecEmbedding-opt-a34-pressure-cpu02-20261015/`，
CPU02沿用上述全部资源预算，工件改为同根`cpu_pressure_dispatch_02.json`、
`cpu_pressure_guard_02/`、`cpu_pressure_02/`和`cpu_pressure_time_02.txt`，runtime改为
`/data1/zyl/SpecEmbedding/rt/a34_cpu_pressure02_20261015/`；没有复用或覆盖01。

CPU02已完成并经主代理复核，验收入口`cpu_pressure_acceptance_02.json`绑定报告SHA、
成功终态守卫和四worker注册事件。守卫耗时105.720秒；采样整项RSS峰值13.260 GiB，
低频PSS峰值3.285 GiB（11/102次采样），主机余量最低约974 GiB。GNU time累计user/system为
141.52/7.09秒、墙钟105.83秒、平均CPU140%（约1.4个逻辑核，不是整机140%）。
32批覆盖4,096个query及65,536个自然负例，缓存窗口14.802秒；四worker负例LRU均
达到10,000条并淘汰，张量payload每worker31.9–38.4 MB，不含Python对象/分配碎片。
正例LRU仅观察到213–246条，未满容量，不能将其观察值当全程上界。
压力集合实际2,176图/114,437节点/237,562有向边与R3相同；最长字符串单图为
391节点/420有向边，不是全库实际最大图证明。全部进程退出、清理通过，无CUDA测量。
CPU阶段通过不解除完整验证、GPU压力及正式训练资源预算的剩余门槛。

## 完整分组测试的CPU准备预算

这一阶段仅准备固定17,556条test的Mass/Formula输入与静态图，不加载模型、不计算分数，
不解除正式预测须选优/决定冻结之后执行的约束。复用原query manifest及全部固定分组；
旧输入构造来源与当前worker钩子源码指纹不同，须生成新独立工件，不能覆盖或静默改旧回执。
同类分组输入/图缓存准备一次只运行一个阶段，两个候选协议串行，不创建训练队列。
若并行执行A34的4-worker资源输入预检，另预留其64 GiB；与本阶段32 GiB、极小CUDA
8 GiB及系统128 GiB合计至少232 GiB，控制进程另计，各任务使用独立守卫与runtime。

RAM启动前估计4–12 GiB：参考已测完整5.71M训练候选metadata及形状诊断的3.345 GiB RSS，
另计完整原候选字典、test序列、约0.78M独立分子的身份表、索引数组、序列化副本及图缓存映射；
该路径与既有测量不同，不能称为实测峰值。main AS32 GiB/DATA16 GiB、任务RSS停止阈值
16 GiB、子进程上限0；构建器workers=1走当前进程，图chunk至多256，逐chunk处理，不累计全库图。
没有DataLoader、prefetch或pinned memory，无GPU分配。预留32 GiB、并行极小CUDA兼容8 GiB，
另留系统128 GiB及控制进程；若后续GPU完整step阶段并行，须另计其160 GiB启动DATA预算。
派发前重新核验MemAvailable和已有任务，不以共享用户cgroup当本任务硬上限。

每个协议的完整输入/身份构建预计5–30分钟，图构建加独立全量审计预计10–60分钟；
依据为已测metadata读取和逐图压力批吞吐、0.78M分子规模及串行RDKit路径的保守外推，
共享I/O/CPU负载与不同结构会影响耗时，尚无本路径实测。每个阶段外部墙钟截止2小时，
图准备同时有内部截止；GPU排队另计。超限保留工件和回执、不自动扩大预算或重跑。
完成后更新该预算的实际峰值与耗时。显式worker0的GPU分组推理还需独立资源验收，
这些CPU工件不代表测试成绩或完成审计。

Mass完整输入首测已完成：17,556条query、782,687个分子，RSS采样峰值2.125 GiB，
低频PSS峰值1.923 GiB（55次有效样本），guard耗时573.996秒；守卫及清理通过。
输入索引与固定manifest的SHA核验通过，无模型或分数工件。回执见
`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/grouped_mass_inputs_guard_01/receipt.json`，
索引见`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_20261014/inputs/mass/`。
Formula完整输入也已完成：17,556条query、549,672个分子，RSS采样峰值1.811 GiB，
低频PSS峰值1.711 GiB（38次有效样本），guard耗时398.886秒；守卫及清理通过。
回执为同一资源审计根的`grouped_formula_inputs_guard_01/receipt.json`，索引位于上述
分组根的`inputs/formula/`。两类输入准备不替代图缓存构建/完整审计或GPU分组推理的资源测量。

Mass静态图已完成构建及独立全量审计：782,687个分子的四种tensor逐一核对dtype、shape和
数值通过，guard退出0、清理通过，耗时1,125.441秒，采样RSS峰值1.880 GiB，
同点PSS1.848 GiB（PSS仅108/1,073次采样）。回执为资源审计根的
`grouped_mass_graphs_guard_01/receipt.json`，图缓存下`preparation.json`和`audit.json`；
manifest的built_pending_full_audit是构建时状态，完成审计以独立audit为准。
Formula静态图也已完成构建及独立全量tensor审计：549,672个分子全部通过，guard退出0、
清理通过，耗时732.888秒。采样RSS峰值1.576 GiB、低频PSS峰值1.539 GiB（70/698次采样）。
`grouped_formula_graphs_cpu_time_01.txt`记录user756.80秒/system12.94秒/wall733.00秒/CPU105%，
约一个逻辑核的阶段累计占用，不能推断正式训练CPU利用率或瓶颈。
回执为`grouped_formula_graphs_guard_01/receipt.json`及Formula缓存下`preparation.json`、
`audit.json`。原预计10–45分钟的依据是Mass首测和分子规模，限额未扩大。
两类图缓存均未加载模型或生成测试成绩。

## 实现与验收顺序

1. `gpt-6-luna / max`实现公共supervisor、薄入口和小型测试；保留严格cgroup工具和
   历史unit，不修改活跃固定源码/环境。主代理审核信号范围、身份竞态、内存口径和失败路径。
2. 先做标准库synthetic验证：每个测试进程AS至多64 MiB，显式小型分配总上限，
   有墙钟超时，覆盖limit继承/不能提高hard limit、超限退出、子进程清点、
   看门狗死亡、PID不匹配和自身清理。测试只证明相应机制，不能写成整组RAM硬限通过。
3. 获准采用该保护等级后，先进行单卡、限时、明确分配上界的CUDA兼容核验，
   再做既定完整logical batch/负例规模的资源测量。CUDA失败不回退CPU、不移除限制。
   CPU数据路径须先有预算再处理完整输入，计入父子总量、缓存、预取和文件缓存风险。
4. 验证完整计数、输入指纹、实际限额、所有子进程覆盖、完整验证及保存/重载；
   更新实测峰值和端到端耗时，再冻结配置并单次派发A34。任何超限保留工件、定位原因，
   不绕过旧目录保护、不删锁、不自动重试。
5. 短测/资源检查不代替正式训练、fresh parent、完成审计、晋升决定或完整分组测试。
   长任务沿用`gpt-6-luna / low`只读等待方式，不重复创建已有等待器。

回执统一写入`/data1/zyl/SpecEmbedding/audits/`下新独立目录，记录源码/配置指纹、
原PID/starttime/pidfd、每角色限制读回、实际进程树、RSS/PSS/VmData/VmSize、主机余量、
GPU UUID/显存、采样周期/遗漏风险、停止原因及全部退出状态。不向/home写数据。

## 原文依据

- [Linux man-pages：getrlimit/setrlimit](https://www.man7.org/linux/man-pages/man2/getrlimit.2.html)：
  RLIMIT_AS、DATA、RSS、NPROC及继承/线程共享规则；普通用户可降低hard limit。
- [Linux v5.15 mmap.c](https://github.com/torvalds/linux/blob/v5.15/mm/mmap.c)的`may_expand_vm`及
  [mm.h](https://github.com/torvalds/linux/blob/v5.15/include/linux/mm.h)的`is_data_mapping`：
  DATA按映射属性记账，不能泛称全部常驻物理内存。主机Ubuntu补丁版本须以实际探针再验。
- [Docker官方Rootless资源限制](https://docs.docker.com/engine/security/rootless/tips/#limiting-resources)：
  缺少v2/systemd条件时不能依赖rootless的cgroup资源参数。

这些原文支持接口语义，不证明当前CUDA/PyTorch兼容性或本方案已经保护真实训练。
