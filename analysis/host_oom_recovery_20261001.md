# 主机 OOM 排查与实验恢复

状态：**事故证据已归档、原分配路径仍缺证据；基础用户态保护验收通过，正式训练待资源验收**。
事故证据核验日期：2026-10-01；替代方案复核日期：2026-10-13。
此记录是基础设施事故排查，不是新的模型attempt或训练结果。

## 已确认事实

主机环境重新只读读取`dmesg --time-format iso`，确认2026-09-18 03:46:41 +08:00
发生`constraint=CONSTRAINT_NONE`、`global_oom`。被杀进程是PID2272106、
UID1010（本机用户zyl）的Python，所在memory cgroup为
`/user.slice/user-1010.slice/session-36730.scope`。
内核记录`anon-rss:1035554740kB`，约987.6 GiB；`total-vm:1099141076kB`。
匿名驻留内存与虚拟地址空间是不同口径；此事件是主机内存不足，不能按CUDA OOM处理。

内核摘要未包含argv、源码版本或Python栈，不能仅凭进程名将原因归到训练、
Graphormer关系缓存或某个张量。对A33审计根下JSON/log/txt的限定检索未找到该PID。
已保存的canonical CPU准备请求对应03:46之后的固定提交`93ce2e1`，
启动回执PID2319950；它不是被杀PID的派发证据。具体触发命令与分配路径仍未定位。

2026-10-01核验时主机`ps`未发现本用户处于非僵尸状态的Python进程；已结束的pane、锁与工件保留。
此前A33资源测量完成与退出码0不能证明此前主机OOM无影响，也不能替代主机RAM审计。

## 当前保护能力

本机memory控制器为cgroup v1。主机只读核验显示
`/sys/fs/cgroup/memory/user.slice/user-1010.slice`及当前session子组由root所有，
目录权限755，控制文件644；不应直接修改共享用户组或其他任务所属组。
当前用户组`memory.limit_in_bytes=751619276800`，即700 GiB，
`memory.use_hierarchy=1`。这是共享用户级上限，不是某次实验及其全部子进程的独立预算；
当前读值不能证明事故发生时已设置同一上限，也不能据此宣布恢复条件满足。

用户systemd在主机环境可连接，`is-system-running`返回`degraded`；这不证明memory
控制器已委派给用户服务。沙箱中的连接权限失败与主机能力须分开判断。
后续须核验实际任务cgroup路径与内存/交换空间限制，再考虑启用运行入口。
`RLIMIT_AS`、单进程RSS轮询和GPU显存准入均不等价于进程树总内存硬上限。

## 极小用户服务核验

只执行一次`systemd-run --user --wait --pipe --collect`临时服务，
设置`MemoryAccounting=yes`与`MemoryMax=67108864`（64 MiB）。载荷只读取
`/proc/self/cgroup`及实际memory组的限额，再sleep 1秒，没有大内存分配或模型导入。
服务名为`specembedding-memory-check-20261001.service`；退出码0、运行约1.009秒。

实际v1 memory路径为`/user.slice/user-1010.slice/user@1010.service`，
没有独立实验子组，`memory.limit_in_bytes=9223372036854771712`（无限值）。
只有name=systemd及0::路径显示临时service子目录。因此本机`systemd-run --user`
设置64 MiB属性**未产生需要的独立memory限制**，服务退出成功不能当作保护通过。
有限的700 GiB用户祖先上限仍然是共享约束，不满足独立任务预算。

原cgroup恢复路线需要管理员提供独立可用的memory cgroup或由系统级服务管理器创建受限任务；
本次未请求sudo密码、未修改用户共享限额、未重试训练。实现入口将读取真实memory
控制器路径并核验实际限额，失败时拒绝exec；不能仅验证systemd或unified显示的组名。
管理员支持方式尚未落实，不假定用户具有控制器委派权限。

2026-10-02主机环境执行只读`sudo -n -l`返回1及`sudo: a password is required`。
这表示当前不能通过非交互sudo核验/使用现有管理员授权，不证明账号完全没有sudo权限；
本次没有执行管理员写操作，也不请求用户提供密码。系统级受限服务仍需管理员落实。

本机安装的官方手册`/usr/share/man/man5/systemd.resource-control.5.gz`中
“UNIFIED AND LEGACY CONTROL GROUP HIERARCHIES”节明确：legacy cgroup v1
无法安全向非特权进程委派控制器，systemd用户实例的资源控制因此禁用。
这是本机版本的机制依据，与实际memory路径及无限值一致；不能通过调整用户服务
属性绕过。优先采用管理员创建的系统级受限服务，不建议直接向用户委派v1控制器。
当前用户祖先组的`memory.memsw.limit_in_bytes=9223372036854771712`，
也没有独立任务的RAM加swap总预算。后续入口须分别核验v1 memory/memsw或
v2 memory.max/memory.swap.max，不把0::的存在当作memory控制器采用v2。

## 恢复条件与下一动作

用户于2026-10-13要求重新制定不需要管理员权限的方案，当前方向见
[用户态内存保护计划](../docs/unprivileged_memory_protection_zh.md)。原
[管理员计划](../docs/admin_memory_protection_zh.md)与未部署unit转为备用，保留授权、
安装失败及实现测试记录。新方案的每进程分配限制/整项任务看门狗不等价于cgroup总量硬限，
用户已明确接受保护等级差异并授权验收后先恢复单卡训练，启动规则已同步。
基础CPU及生产入口验收已通过，范围与真实回执集中见上述计划的“已完成的基础验收”。
当前推进有预算、有保护的CPU准备和CUDA资源核验，正式训练尚未恢复。

1. 继续对原进程身份与历史派发证据作限定只读核验，不重新生成大型输入来复现事故。
   若原argv/栈未保存，明确证据缺口，不编造唯一根因。
2. 实现并核验新的用户态方案，记录实际每进程限制、全部子进程、采样缺口与退出处理；
   不以用户态止损工具冒充独立任务cgroup。验收或分阶段预算不满足时拒绝高资源启动。
3. 先用有界synthetic子进程测试隔离与超限，限制失效时不进行大内存压力测试。
   不改变共享用户限制，不终止其他用户任务，不将systemd属性设置成功当作生效证据。
4. 按[启动检查](../AGENTS.md#训练启动前资源检查)给准备、训练、验证、保存/重载
   分阶段估计RAM/VRAM/耗时，记录并发总预算及系统余量；经核验后才单次派发。
5. 安全恢复后优先筛选一个有机制依据的双塔优化尝试；A33继续按原成本决定暂缓。

## 入口实现与验证边界

已新增`run_with_memory_limit.py`及`SpecEmbedding/utils/task_memory_guard.py`：
只核验管理员预先创建的真实任务组，不创建或修改cgroup。当前组必须仅包含入口自身、
无已有子组，路径须与显式预期一致，RAM及v1 memsw/v2 swap限额须有限且不超过预算；
通过后以同一PID执行任务，使正常创建的子进程继承组约束。
入口不接受替换`/proc`的命令行参数，不以祖先共享上限代替任务自身限额。
回执仅代表执行前边界核验，不代表任务已启动、完成或模型审计通过。

2026-10-02独立复核10项小型synthetic测试通过，覆盖v1优先、v2根组接口、
共享组/既有子组拒绝、预算检查及失败不exec。真实`/proc`负向只读检查返回78：
当前session组与未创建的预期任务组不匹配；没有派发命令。
这些测试不证明内核限额、子进程超限退出或管理员服务已真实生效；
仍需实际受限服务的正向核验、受控子进程检查及超限/清理回执。

已在`17af4fa`准备固定有界子进程载荷与两个未部署unit，并修正读取非自身PID时
误用`/proc/self/stat`的问题。实现/测试与管理员验收细则集中见
[内存保护计划B节](../docs/admin_memory_protection_zh.md)；
纯synthetic检查不代替真实继承、局部超限和清理证据，B尚未获执行批准。

当前已有用户态分层保护的真实正向/RSS止损及小型fork回执，但没有独立任务cgroup总量硬限；
CUDA及完整阶段资源核验仍待完成，尚未恢复正式训练。原未提交的执行profiling文件
保留，不执行。此事故不改变训练样本、候选协议、模型选优或晋升标准。
