# 管理员提供任务级内存保护的实施计划

状态：**阶段A已获用户批准；安装因当前会话缺少非交互sudo权限未执行，等待管理员实际执行。未安装、未启用，尚无正向核验回执。**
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
| B：继承与超限 | 在新独立unit中执行有总分配上界的标准库子进程核验 | 子进程继承同组；仅本服务超限退出且无遗留子进程；回执完整 | A通过后另提交具体载荷与预算 |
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

管理员待执行文件来自提交`aa89dfe`，SHA-256为
`704bbef221f3150b9553e5d97434cc3d445124d27e3306f8f4b655826dfb5a17`。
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

A只证明小载荷实际边界，不能证明子进程覆盖或超限清理。B需要先给管理员提供
固定版本的标准库载荷与新unit，逐项审查，再运行一次。
正常载荷记录父/子PID及starttime、各自`/proc/PID/cgroup`和实际限额，子进程使用
小型受控分配并正常退出。预启动核验时只有入口自身；子进程在核验后创建，
不从已分配大量内存的旧训练进程迁移，以免原页计量仍留在旧组。

故意超限载荷只用一个受控子进程，**应用总新增分配不超过96 MiB**，
逐页触达，并有墙钟超时；即使边界意外失效也不能继续无限增长。
只有A通过及当时主机余量足够才执行，不使用torch/RDKit或真实数据。
服务RAM/memsw仍限制64 MiB，预计超限是验收的一部分，不是失败模型attempt。
不得把`memory.failcnt`增量单独当作OOM证明；需结合OOM记录、退出状态及所有子进程终态。

配置采用`KillMode=control-group`、`OOMPolicy=stop`、`Restart=no`，
参照systemd v245的[服务原文](https://github.com/systemd/systemd/blob/v245/man/systemd.service.xml)。
v1没有v2的`memory.oom.group`保证，仍须实际核验被杀的是谁、服务是否停止、
其余子进程是否清理；不能仅写上这些属性就宣称整个任务原子退出。
超限后只处理本专属service内的已确认进程，不向其他任务发信号。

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
