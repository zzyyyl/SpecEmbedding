# 管理员提供任务级内存保护的实施计划

状态：**已转备用；2026-10-13用户要求制定无管理员方案，当前主线见[用户态保护计划](unprivileged_memory_protection_zh.md)。**
原阶段A已获批准但安装因非交互sudo要求密码未执行；此前未安装/启用，尚无正向回执。
本页与unit保留历史追溯，不再以等待管理员安装作为唯一下一动作，不自行执行旧安装流程。
本计划解决[主机OOM事故](../analysis/host_oom_recovery_20261001.md)的运行保护缺口，
不改变训练数据、候选协议、模型选优或晋升规则，不代表A34已启动。

## 已批准范围及交付

推荐由管理员创建**系统级systemd服务**，将每个实验及其全部子进程放入独立memory组。
用户已批准第一阶段安装并单次运行下述64 MiB核验服务；不运行PyTorch、GPU、数据准备或训练。
不申请通用免密sudo、不向用户委派v1控制器、不调整现有共享用户限额。
64 MiB只是标准库入口核验预算，不能作为后续模型任务预算。

| 阶段 | 管理员操作 | 验收 | 授权范围 |
| --- | --- | --- | --- |
| A：实际边界 | 安装固定核验unit，创建专属memory组及有限RAM/memsw值，运行check-only | 真实组路径匹配，任务自身限额通过，记录退出码与journal | 已批准，待管理员执行 |
| B：继承与超限 | 在新独立unit中执行有总分配上界的标准库子进程核验 | 子进程继承同组；仅本服务超限退出且无遗留子进程；回执完整 | 载荷与模板已准备；未批准执行，A通过后审核 |
| C：资源测量 | 按实验卡审批准备、完整step、完整验证和重载的任务预算 | RAM/VRAM/时间实测、并发余量及超限处理通过 | 当前未申请执行 |
| D：正式实验 | 固定源码、配置、输出及每卡单任务，从保护入口运行 | 完整计数、选优、fresh parent及完成审计 | 保留已有实验授权，须先满足启动条件 |

管理员需提供：允许使用的unit名称/接口、每任务及并发总预算、真实controller路径、
限额设置与超限退出回执的读取方式。权限落实后，主代理先验证A/B，不直接恢复训练。
第一阶段批准不自动批准B/C，也不代表A34的资源门槛已经满足。

## 阶段A授权与安装回执

用户明确回复“批准阶段A，并安排管理员执行”。2026-10-04 23:23 +08:00核验：
已在主机执行环境尝试一次固定安装命令，`sudo -n install`返回1及
`sudo: a password is required`，未执行安装；随后`stat`确认目标unit文件不存在，
`systemctl show`显示`LoadState=not-found`、`ActiveState=inactive`、`ControlGroup=`。
未执行daemon-reload、start、check-only或任何模型任务。同一输出中的默认
`Result=success`、`ExecMainStatus=0`不是服务已运行或保护通过的证据。
此障碍来自主机sudo权限，不是自动审批拒绝；不重复请求阶段A授权，不索取sudo密码。

管理员待执行unit文件来自提交`aa89dfe`，SHA-256为
`704bbef221f3150b9553e5d97434cc3d445124d27e3306f8f4b655826dfb5a17`。
入口与guard使用`17af4fa`源码：该提交修正非自身PID的身份读取及PID字段一致检查，
不改变A的固定命令、预算或cgroup规则；管理员执行前仍须核对实际源码。
按下方A节在管理员终端核对版本、确认同名unit不存在后执行；回传入口JSON及journal、
service结果与实际限额供审核。当前未收到管理员执行回执，不能写成已安排完成或已安装。

## 本机依据与方案选择

本机读取到systemd **245.4-4ubuntu3.23**、hybrid层级；实际memory控制器为v1，
不能根据`0::`路径判断采用v2。此前`systemd-run --user`设置64 MiB后，实际memory路径
仍为共享用户manager组、任务自身无限；服务成功退出不能证明限制生效。
`sudo -n -l`要求密码，当前没有可用的非交互管理员入口。

systemd v245的[资源控制原文](https://github.com/systemd/systemd/blob/v245/man/systemd.resource-control.xml)
明确legacy v1不能安全委派控制器，用户实例资源控制禁用；本机安装手册亦一致。
该版本的`MemorySwapMax`只支持unified层级，所以本方案使用v1的
`memory.limit_in_bytes`与`memory.memsw.limit_in_bytes`实际读值。
`MemoryLimit`已弃用，但本机v245文档明确对应legacy RAM接口，本固定probe使用它，
不混用可能使legacy配置被忽略的unified选项。

Linux[当前v1控制器文档](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v1/memory.html)
说明memsw是**RAM加swap总包络**，限额设置后应读回核验。
将RAM/memsw都设为64 MiB，不等于提供独立的swap=0硬限制；不能据CLI的
`--swap-bytes 0`声称主机或任务完全不使用swap。
本方案不修改全局swap、swappiness、OOM策略、控制器挂载方式或主机启动参数。
若管理员希望迁移全机v2，那是另一项主机变更，本轮不包含。

## A：64 MiB实际边界核验

可审核unit：[specembedding-memory-probe-20261002.service](../ops/systemd/specembedding-memory-probe-20261002.service)。
它尚未安装。文件固定主载荷为仓库的`run_with_memory_limit.py --check-only`，
只导入标准库，输出执行前核验JSON，不派发任何模型命令。
预算为RAM **67,108,864 bytes**、memsw总包络同值；初始估计标准库进程约30 MiB以内，
没有worker、预取、pinned memory或GPU，超限时服务失败且不重试。
这只是小载荷估计，不保证服务必然成功。

特权只用于systemd管理及固定`ExecStartPre`：先读回新服务RAM限额，再写该服务
memsw总限额并读回。预启动命令只操作字面指定的专属路径，不接受用户路径/命令，
不运行仓库Python、不修改父组。核验Python由systemd以**zyl身份**启动；
不能为了绕过权限将模型、Python配置或用户可写脚本以root执行。

提交前离线`systemd-analyze verify`返回0；沙箱输出manager/varlink权限诊断，
无本unit语法错误，不能据此证明服务运行能力。一次非特权`sh -n -c`检查实际输出了
对不存在专属路径的读取/写入失败，不能作为可靠的只解析检查或语法通过证据；
没有创建cgroup或成功写入，未以root执行，后续不复用该检查方式。
系统Python3.8.10已实际运行入口负向check-only并按预期返回78，
确认该解释器能运行入口、拒绝当前非专属session组；仍缺系统级正向回执。

管理员执行前检查该unit尚不存在，核对仓库文件与申请版本，不能覆盖同名既有服务。
`ExecStartPre`是特权命令，unit必须由管理员审查后复制为root所有、用户不可写的文件。
不会给zyl写`/sys/fs/cgroup`、unit或特权pre命令的权限。

以下为**已批准、待管理员实际执行的固定操作**；当前安装尝试未成功，其余步骤未执行：

```bash
systemctl cat specembedding-memory-probe-20261002.service
# 上一步必须确认“未找到”，若已存在，停止并核对，不覆盖。
install -o root -g root -m 0644 \
  /home/zyl/MYPROS/SpecEmbedding/ops/systemd/specembedding-memory-probe-20261002.service \
  /etc/systemd/system/specembedding-memory-probe-20261002.service
systemd-analyze verify /etc/systemd/system/specembedding-memory-probe-20261002.service
systemctl daemon-reload
systemctl start specembedding-memory-probe-20261002.service
systemctl show specembedding-memory-probe-20261002.service \
  -p User -p Group -p ControlGroup -p MainPID -p Result -p ExecMainCode -p ExecMainStatus
journalctl -u specembedding-memory-probe-20261002.service --no-pager
```

普通聊天授权不能替代主机管理员权限；不在聊天中提供或保存sudo密码。
不添加`enable`、开机启动、自动重启或任意`systemd-run`免密规则。
若需要长期接口，管理员可以提供仅用于**已审查的root-owned固定unit**的启动/读取方式，
以后每个任务按unit内的zyl身份执行；预算与命令变更仍由管理员审查，禁止通用特权shell。

通过条件：入口退出0且JSON标记`boundary_verified`，实际memory组为
`/system.slice/specembedding-memory-probe-20261002.service`，只有入口自身PID、无旧子组，
自身RAM/memsw有限且不超64 MiB预算，`memory.use_hierarchy=1`及OOM killing开启。
每项均以实际文件/回执为准；`systemctl`属性、退出0或名称单独均不够。
失败则保存journal与错误JSON，停止，不调共享父限额、不删除锁、不自动重试。

`RemainAfterExit=yes`用于保留本probe服务状态供检查，不表示后台训练还在进行。
回执保存后管理员可仅停止本unit，再核对其cgroup没有残留进程；是否移除安装文件由
管理员决定。不要`--collect`后才试图读取已消失的证据，不能对宽泛unit名执行清理。

## B：子进程继承、局部超限与退出处理

A只证明小载荷实际边界，不能证明子进程覆盖或超限清理。
B载荷与unit模板已准备于`17af4fa`；**未批准执行，未安装、未启动**。
A通过后再审核下列固定载荷和预算，不能因模板或测试已完成就自动运行。

| 核验 | 固定unit与CLI模式 | 子进程新增分配上限 | unit SHA-256 |
| --- | --- | --- | --- |
| 正常继承 | [inheritance unit](../ops/systemd/specembedding-memory-inheritance-20261004.service)，`--mode inheritance` | 1 MiB | `246646e2442bd01a954a7760717bca0ca6cb677657dc71fc0cccddc10a17396f` |
| 有界局部超限 | [overlimit unit](../ops/systemd/specembedding-memory-overlimit-20261004.service)，`--mode overlimit` | 96 MiB | `79309a8156ae19cafd43015f26f38116b79cdaf7cffb4517a4b57280b4ad51fc` |

入口为[probe_task_memory.py](../probe_task_memory.py)，公共逻辑为
[task_memory_probe.py](../SpecEmbedding/utils/task_memory_probe.py)。CLI只有上述两个模式，
不允许更换路径、控制器、预算或分配量。每项只创建一个子进程、两条小管道，
只使用标准库，不加载模型、数据、worker或pinned memory，GPU占用为零。
父进程先核验真实专属memory组及64 MiB RAM/memsw限额，并flush实际当前/祖先限制；
再fork，子进程报告身份，父进程独立读取并比对PID/starttime及memory路径后才允许分配。
报告单条上限8 KiB，分配块1 MiB且保留至退出；不能从CLI绕过预检直接运行分配子载荷。

正常载荷记录父/子PID及starttime、各自`/proc/PID/cgroup`和实际限额，子进程使用
小型受控分配并正常退出。预启动核验时只有入口自身；子进程在核验后创建，
不从已分配大量内存的旧训练进程迁移，以免原页计量仍留在旧组。

故意超限载荷只用一个受控子进程，**应用总新增分配不超过96 MiB**，
逐页触达，并有墙钟超时；即使边界意外失效也不能继续无限增长。
只有A通过及当时主机余量足够才执行，不使用torch/RDKit或真实数据。
服务RAM/memsw仍限制64 MiB，预计超限是验收的一部分，不是失败模型attempt。
载荷内部20秒deadline含3秒清理和2秒最终记录预留，unit另设启动30秒、停止10秒上限；
这是超时配置，不保证共享负载下恰好在该秒退出。准备/正常模式暂估30–64 MiB，
未做真实峰值测量；超限模式预期触发64 MiB硬限。若内核边界意外失效，
应用新增分配仍止于96 MiB，解释器/管道/日志另计，按192 MiB暂估总预算复查余量，
该估计不是硬限制。管理员执行前须记录MemAvailable和并发余量，至少留1 GiB供
此极小核验及系统余量复核；不能把该门槛用于C/D，也不能据此保证没有其他来源OOM。
两项串行运行，正常继承通过后才运行超限项；发生非预期失败不自动重试。

不得把`memory.failcnt`增量单独当作OOM证明。v1的`oom_kill`也统计组成员被任何OOM
杀死的情况，须结合匹配本unit/原进程的内核记录与服务退出回执区分局部/全局OOM，
参见[内核原文的OOM Control节](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v1/memory.html#oom-control)。
父进程也可能被内核杀死，没有final JSON不证明成功；此时以预先flush的身份、
journal、服务退出状态及所有子进程终态补齐证据。程序在超限模式不会自行宣布
`kernel_limit_verified=true`：SIGKILL、MemoryError、超时、协议失败和完整分配后存活
都明确分开，需管理员独立审阅。程序清理只允许向仍匹配原身份及同组的自身子进程
发信号；拒绝核验不明的PID，缺失清理证据则不通过。

配置采用`KillMode=control-group`、`OOMPolicy=stop`、`Restart=no`，
参照systemd v245的[服务原文](https://github.com/systemd/systemd/blob/v245/man/systemd.service.xml)。
v1没有v2的`memory.oom.group`保证，仍须实际核验被杀的是谁、服务是否停止、
其余子进程是否清理；不能仅写上这些属性就宣称整个任务原子退出。
超限后只处理本专属service内的已确认进程，不向其他任务发信号。

2026-10-05独立复核30项纯synthetic定向测试及Ruff通过；系统Python3.8.10的
继承入口负向核验返回78，`forked=false`、`allocation_started=false`，拒绝当前session组。
unit离线verify返回0并含沙箱manager/varlink权限诊断，无本unit语法错误。
未运行真实fork/96 MiB分配，未安装或启动A/B服务；这些检查不证明内核限额生效。
继承模式须核验同组身份、1 MiB实际触达、退出0与重载后仍有限；超限模式须核验
匹配的局部OOM证据、真实限制/峰值、全部子进程终态及清理，无完整证据不恢复模型任务。

## C/D：将保护用于真实实验

每个准备、资源测量、GPU训练/评价任务须有独立unit及有限RAM/memsw预算，
包括其worker、子进程、文件缓存及临时分配。GPU0/1的服务分离，同时核验并发总量；
不因系统级服务移出原用户slice就绕过原用户总预算。管理员应提供额外的专属项目
父级总预算或明确两项任务预算之和以及留给其他用户/系统的余量。
不修改现有共享user slice；缺少总预算复核时不并行。

固定源码、配置及storage wrapper位于独立外部目录。任务主命令的顺序为
`run_with_memory_limit.py → run_with_storage.py → 实验入口`，其中内存入口以同一PID
exec后续命令，正常子进程继承cgroup。controller文件保持root所有，任务不能自改限额
或移出组；禁止在任务内再次调用不受同组约束的用户服务或远程任务。
所有正式输出、runtime和资源回执仍放`/data1/zyl/SpecEmbedding/`，不写/home数据。

初始核验64 MiB不是实验预算。A34真实任务RAM、显存和时间范围见
[实验卡](../attempt_34.md#资源缓存与启动门槛)，尚未完成；先按已知输入与相近实测
给出保守预算，再在已核验的有限边界内测量，不先无限制加载全量输入再补预算。
预算不足/OOM保留工件、排查并重新申请，不通过减正式数据或负例来规避。

## 管理员回执与恢复条件

回执集中放外部新审计根，记录管理员选择的真实路径，不覆盖旧事故工件。
至少包含：unit文件及SHA、来源commit、预算/并发余量、PID/starttime、真实controller
与祖先限额、入口JSON、子进程组身份、memory/memsw峰值及计量范围、OOM/failcnt
前后值、journal、service结果/退出码、子进程终态及最终清理记录。
memory controller计量包含被该组收费的缓存/共享页，不等于简单相加RSS，也不是
其他用户占用的替代指标；日志应说明口径和采样遗漏风险。

A/B通过后才将“真实任务保护已生效”写入事故记录，C通过后才单次派发A34。
保护降低任务失控风险，不能承诺不会发生局部OOM或主机其他来源的OOM。
