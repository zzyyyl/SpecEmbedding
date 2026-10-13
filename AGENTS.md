# SpecEmbedding 协作约定

本文件是仓库级工作规范，适用于整个仓库。若子目录新增更具体的 `AGENTS.md`，在对应范围内同时遵守其补充规则。`docs/` 记录当前项目状态，不能替代代码、配置、原始日志和可校验工件。

<!-- CODEGRAPH_START -->
## CodeGraph

In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.
<!-- CODEGRAPH_END -->

## 1. 项目结构与当前目标

本仓库是 MS/MS-to-molecule retrieval 系统：

```text
MS/MS 谱图
  -> Transformer 谱图编码器
  -> GINE 分子编码器与跨模态对齐
  -> base candidate retrieval
  -> 固定候选池内的非生成式监督 reranking
```

主要代码分工：

- `SpecEmbedding/models.py`：峰序列、m/z embedding 和谱图 Transformer；
- `SpecEmbedding/models_align.py`：GINE 分子编码器和谱图--分子双塔对齐；
- `train.py` / `eval.py`：谱图表征学习与谱图检索；
- `train_align.py` / `eval_align.py`：跨模态对齐与基础候选检索；
- `prepare_rerank_cache.py`、`train_rerank.py`、`eval_rerank.py`：候选缓存、reranker 训练和评价；
- `run_rerank_pipeline.py`：rerank 流程编排；
- `SpecEmbedding/utils/`、`SpecEmbedding/trainer/`：公共运行时、模型加载、候选、评价和训练逻辑。

当前论文主张限定为：在固定跨模态检索器已召回的候选列表内，监督式、非生成式 residual learning-to-rank 可以改善 Recall/MRR。不得把增益归因于 candidate self-attention 或 relative 模块的独立普遍收益，也不得据此声称 SOTA、统计显著性、完整端到端稳定性、部署 latency 或一般化能力。

## 2. 证据优先级与评价边界

遇到数字、路径、状态或结论冲突时，按以下顺序核对：

1. 当前代码、测试、`params.yaml` 和 checkpoint 配置；
2. 原始实验日志、运行状态和可校验工件；
3. release/validation manifest；
4. `docs/` 当前文档、论文计划和 README；
5. Git 历史中的已归档记录。

不要把文档中的预期参数、历史数字或静态代码推断写成新实验结果。引用实验结果时必须同时核对 candidate type、候选池、checkpoint、seed scope、cache 协议和日志。

当前 rerank 主线是无 rank、无正例 forcing 的 `relative` 模型：最多 256 个自然候选先做 pointwise coarse scoring，再在 coarse top-40 上做谱图条件的候选相对判别；`pointwise` 是容量匹配对照。旧的 rank-aware Transformer 和强制正例只用于显式的 legacy 复核。

数据与评价规则：

- 数据集为 MassSpecGym；官方 structure-disjoint split 不表述为 scaffold-disjoint；
- `mass` 是质量候选协议，`formula` 假设已知分子式，必须称为 formula-conditioned retrieval；
- reranker 是 closed-library 方法，只能重排输入候选，不能生成候选库外分子或救回未被 base top-$K$ 召回的真值；
- 评价必须区分 cache-local exact-target-SMILES 结果和独立的官方候选顺序/二维身份审计；没有 fresh loader 重编码或 alignment 重训时，后者只称 official-compatible candidate/identity audit，不能把其结论继承给未审计的新 cache；
- local exact-target-SMILES 只作为敏感性视图；正例 coverage、miss 和 forcing 语义必须以 cache 元数据为准；
- JESTR/GLMR 是 reported-only 外部背景，未在本仓库统一复现，不与本地结果直接排序比较；
- 静态检查、候选身份审计和 forward implementation audit 不是新实验；效率拆解也不是端到端部署 latency 结论。

## 3. 环境、配置与实现

- 首选 Conda 环境为 `specembedding`，环境定义为 `environment.yml`，开发依赖为 `requirements-dev.txt`；运行实验前确认 Python、PyTorch、PyG、RDKit 和 matchms 可用。
- 训练、评价和 rerank 超参数统一放在 `params.yaml`；缺失配置应尽早失败，不提供静默 fallback。
- 从 A05 及后续启动起，使用 `run_with_storage.py` 和显式外部存储根；本机为
  `/data1/${USER}/SpecEmbedding`。数据、缓存、下载缓存、临时数据与新训练工件不写入 `/home`。
  不修改当前 A04 的源码、环境或文件路径；仍被活跃任务引用的旧文件保留。细则见 `docs/storage_zh.md`。
- checkpoint 必须保存构建 reranker 所需的完整模型配置，包括模型类型、维度、归一化方式和特征开关。
- 公共逻辑放在 `SpecEmbedding/utils/` 或 `SpecEmbedding/trainer/`；入口脚本负责参数解析和流程编排，不从入口脚本反向导入公共业务函数。
- 正式 alignment、reranker、对照和消融必须使用完整训练划分中符合协议的全部可训练样本；不得自行限量、抽样或截取前 N 条。验证/测试不并入训练，运行前后核验实际样本数。
- 正式训练严格使用显式 `cuda:N`，启动前检查 GPU 空闲显存和利用率；繁忙或显存不足时等待，不回退到 CPU、不终止其他任务。CPU 仅用于 synthetic 测试、处理、审计和明确标注的非论文实现 smoke；中断的 CPU 训练工件隔离并排除。
  2026-09-10 用户授权当前优化队列按显存准入：空闲至少10,000 MiB，利用率仅记录、不阻挡
  派发（`max_utilization: 100`），仍30秒轮询、连续120秒及派发前复查。该门槛按batch128
  既有测量设置；改变模型或batch后重新评估，不把显存可用视为算力独占或无OOM保证。

2026-09-11用户授权资源允许时在物理GPU0/1分别运行独立尝试。每卡最多一个本项目训练
阶段；启动前核验固定worktree/commit、模块搜索路径、独立配置、输出目录、可写缓存与
临时目录，记录GPU UUID及进程PID/starttime。运行中不编辑其源码/配置或更新共享Conda
环境。固定输入仅在来源指纹一致且加载路径只读时共享；学习embedding、模型和日志独立。
新并行批次通过`run_with_storage.py --runtime-root`指定独立外部运行缓存目录，细则见
`docs/storage_zh.md`。源码隔离不代表CPU、磁盘或GPU算力无竞争。

### 训练启动前资源检查

2026-09-23用户要求：每项训练在排队或派发前，必须完成以下检查，将估计值、依据、
不确定性及通过/暂缓决定写入该次实验卡的资源部分，详细测量引用外部运行根中的工件。
本要求也覆盖可能大量占用内存的数据准备、缓存构建、诊断和资源预检；不能先无约束地
运行预检，再补资源预算。缺项或预算不满足时不启动，GPU显存准入通过不能替代这些检查。

- [ ] **主机内存估计**：分别估计准备、训练、完整验证及保存/重载阶段的峰值GiB，
  覆盖主进程、全部worker/子进程、数据副本、反序列化与构图临时对象、缓存、预取队列和
  pinned memory。记录worker数、prefetch与每进程缓存预算；主进程RSS不能冒充任务总峰值，
  文件大小或只读memmap不能直接当作实际内存占用。注明计量口径，优先使用任务cgroup
  总量或说明共享页处理的进程树统计，并计入并行CPU/GPU任务的总预算。
- [ ] **GPU显存估计**：按实际设备、精度、logical batch、负例数和最大图/序列形状，
  估计完整forward/backward/optimizer step及完整验证编码的峰值；包括参数、梯度、
  优化器状态、激活和临时张量。区分allocated、reserved与设备实际占用，记录估计范围、
  安全余量和来源；不能按参数量或首个小批次推断全程显存，两张卡的容量不能相加使用。
- [ ] **训练时间估计**：记录数据准备/缓存冷启动、每轮完整训练、完整验证、checkpoint
  保存及最终评价/审计的耗时预算，给出预计总时长范围和配置最大epoch对应的时长。
  依据相近实测或受限资源测量的吞吐、完整步数与验证规模，注明硬件、共享负载和假设；
  GPU排队时间单列为未知或条件估计，early stopping不当作保证，不能把GPU单步耗时
  直接当作端到端时长。尚无实测时明确外推依据，不能编造精确完成时间。
- [ ] **预算与超限处置**：启动前复查主机MemAvailable、任务cgroup余量及每卡空闲显存，
  明确并发总预算与留给系统/其他用户的余量；为任务及其全部子进程设置并核验主机内存
  硬上限（如独立cgroup），或采用下述用户明确授权并已验收的本阶段用户态保护，记录
  限制值、作用范围和超限退出/告警方式。仅有轮询、单进程限制或文档估计不等于整项任务
  具备总量硬限制。保护未生效或证据不足时保持暂缓；OOM/超限后保留
  工件并排查，不自动重试、不终止其他用户任务，不通过缩减正式数据或负例预算绕过检查。

2026-10-13用户明确接受[无管理员内存保护方案](docs/unprivileged_memory_protection_zh.md)，
授权用每进程分配限制、受管子进程拓扑、整项任务RSS/主机余量看门狗及有界缓存替代
本阶段的独立任务cgroup要求，并在验收后先恢复单卡训练。该组合不是整组RAM硬限，
仍存在采样间瞬时突增、文件缓存/共享映射及部分驱动分配的覆盖缺口，不得宣称等价。
执行前须核验实际rlimit、全部子进程覆盖、看门狗失联处理和身份限定的超限清理，
补齐分阶段RAM/VRAM/时间及并发预算；缺项仍不启动，不需要再为同一保护等级反复确认。
新worker在绑定角色前继承主进程预算，启动瞬态须按该较高限额计入，不能按降低后的
worker预算假定从fork起已生效。首个单卡任务完成完整阶段验收后才重新评估并发。
其他完整数据、CUDA准入、工件隔离、OOM不自动重试及模型评价约束保持不变。

模型、batch、负例数、worker/预取、缓存构造或输入形状变化后重新估计；复用旧测量必须
说明可比性与差异。估计和保护核验是启动条件，不是无OOM保证，也不等于新增自动保护
已经实现。首次安全测量取得实际峰值与耗时后更新原记录，不追加重复进度流水账。

### 代码任务分工

2026-10-02用户更新：后续代码实现和测试编写交给`gpt-6-luna`子代理，推理强度
`max`；工具提供Fast选项时使用Fast。主代理负责任务编排、代码审核、协议与证据核验、
实验派发和最终验收。子任务须明确文件所有权与边界，不编辑活跃实验的固定源码或
共享环境。代码任务的`max`设置不改变下述等待任务必须使用`low`的要求。

### 前台等待结果

需要前台等待训练、数据准备、审计或其他长任务的结果时，必须将等待工作交给子代理，
显式指定模型 `gpt-6-luna`、推理强度 `low`（轻度推理）。在子代理任务中写明已有任务的
身份、日志/状态/完成工件路径、完成与失败判据，以及需要返回的结果；等待本身只读，
不得重复启动训练或监测器、删除单次派发锁或自行重试。

主代理有独立工作时继续推进；没有其他任务时，让子代理以 `sleep` 等待已确认身份的
原进程退出，主代理挂起直到子代理返回。等待期间不反复读取训练指标或汇报未变化的
状态，也不因固定观察时限到达就返回无变化快照；单次工具等待遵守工具时限，必要时
继续睡眠等待同一原进程。进程退出后再核验退出状态与完成/失败工件并返回。
2026-10-02用户补充：目标执行期间若只需等待结果，保持前台等待子代理返回，
不以无变化快照结束回合，避免目标自动续接反复唤醒；不因此重复创建等待器。
子代理无法访问主代理的执行会话时，应通过原进程身份和工件继续核验，不能仅凭
`Unknown process id`、会话不可见或中间文件存在就认定任务结束、失败或成功。
沙箱与主机可能具有不同的PID可见范围；对主机后台任务，沙箱内`/proc/PID`不存在
不证明原进程退出。须在能看到原任务的主机执行环境中只读比对PID/starttime，并结合
退出回执或显式tmux socket核验；权限或可见性问题须与进程终态区分。
等待时同时检查`/proc/PID/stat`的进程状态；匹配原starttime但状态为`Z`的进程已退出，
不能仅因PID目录仍存在就无限等待。tmux保留已结束pane时，结合`pane_dead`与退出回执
确认终态；僵尸状态不证明成功，仍须检查退出码、子进程及完成/失败工件。
不为清理僵尸删除pane、锁或向正式任务发信号；只回收自己已确认身份的只读等待会话。
使用 `functions.exec` 包装等待工具时，必须转发完整返回对象（例如 `text(r)`），保留
`session_id`、`exit_code` 等字段，不能只输出日志文本。外层 `Script completed` 只表示
包装代码完成；工具仍返回运行中会话、空日志或没有明确退出状态时，继续等待同一
原进程，不结束子代理任务或返回未变化快照。
子代理返回后，主代理核对关键证据，再决定后续动作。已有后台等待流程继续保留，
不为遵循本条而重复创建等待器。

基础检查：

```bash
conda activate specembedding
python -m pytest -q
ruff check .
python -m compileall -q .
```

运行入口见 [中文指南](docs/README_zh.md)。统一 rerank 入口默认 train/val/test 均不 forcing；复用旧 cache 时仍须核对元数据。只有复核 legacy 训练 cache 时才显式使用 `--force-include-positive`，且该开关不能作用于验证或测试。`--limit N` 仅用于非正式调试，结果不替代正式实验；`--dry-run` 只打印命令。输出目录必须带 `_topkN`/`_limitN` 后缀，长任务使用 detached `tmux`。

## 4. 文档维护

当前 canonical 文档：

- `docs/README_zh.md`：运行入口和文档地图；
- `docs/project_memory_zh.md`：当前工程、实验和证据边界摘要；
- `docs/reranker_solution_zh.md`：当前 reranker 实现说明；
- `model_architecture.md`：谱图塔、分子塔与对齐实现；
- `analysis/README.md`：实验系列、协议和冻结证据索引；
- `docs/paper-change-plans/`：计划规则、模板、在途计划与历史追溯；
- `paper/TRANSFER_2026_PLAN.md`：唯一投稿待办；`paper/BUILDING.md` 与 `reproducibility/README.md`：发布与复现入口。

历史文档在信息迁移到当前 canonical 文档后可以删除；Git 历史保留追溯能力。不要在多个文档中复制同一组实验表、哈希或状态；详细结果应指向 `analysis/`、原始日志或 manifest。

后续每轮模型实验都须在启动前预先登记：根目录`attempts.md`用一句话记录计划改动与
当前状态，`attempt_<n>.md`写明唯一主要假设、parent及绑定条件、继承参数、缓存/存储影响、
启动依赖和验收标准；准备期间明确标为“准备中，未启动”，不得预填结果。可在当前轮训练时
准备下一轮，完成审计后再绑定parent和单次派发。启动、完成及晋升决定后更新同一条目与
实验卡；未达晋升标准的已完成尝试在`attempts.md`加删除线，保留结果和原因。中断的排队或
运行基础设施修复不冒充失败模型或新增模型attempt。

实验文档以A01–A10已精简格式为参考：`attempts.md`每次只保留一行“编号及详情链接｜
本次调整｜状态｜结果”，不写逐epoch成绩、时间戳、PID/GPU、检查数量或运行经过。
已完成条目写Top-1、MRR、是否晋升及必要的简短原因；训练、准备、等待或延后时写清
状态，结果栏统一写“暂无最终结果”。
条目使用Markdown任务列表：完成训练、审计和最终决定后标`- [x]`，延后、准备、等待或
训练中标`- [ ]`；勾选表示尝试完成，不表示晋升，未晋升的已完成条目继续保留删除线。
列表项之间不插入空行，列表前后保留必要空行；进行中状态写在状态栏，不使用非通用复选框语法。
完成卡先列既定选优规则选中的同一checkpoint、最佳epoch、Top-1/5/10/20、MRR与本轮fresh parent，
再保留假设、原文/本地依据与引用、parent及绑定条件、关键参数、缓存与资源影响、验收标准、
最终决定及集中工件入口。完成后仅保留该选中checkpoint的结果及相对parent的比较，
不拼接不同epoch的最高值，不保留训练中的旧成绩快照。未完成时明确“暂无最终结果”；
训练中至多保留一份带核验时间的当前最佳快照，并明确尚未完成最终选优与审计。
完整轨迹引用原日志，不追加流水账。
仅编辑获授权负责的文件，编辑前重新读取并检查并发修改，不能用旧副本覆盖他人更新。

训练优先级按证据与成本排序，不按编号或实现完成程度机械派发。每份`attempt_<n>.md`
必须解释计划原因、可能提升结果的本地证据（含日志/审计来源）、外部原论文版本与具体
消融位置、协议差异、反证/不确定性、资源成本及延后/恢复条件。测试通过只证明实现可用。
并行尝试可共同绑定一个已完成审计的固定baseline，各自只改变一个主要假设；不得继承
另一批的中途权重或未晋升设置，组合有效改动须另行登记与验证。

## 5. 论文重大修改与计划

修改论文前，先在 `docs/paper-change-plans/` 创建计划，再开始修改。以下情况按重大修改处理：

- 新增、删除、合并或重组章节、表格、图或附录；
- 改变贡献、方法定义、评价协议、实验结论或限制性；
- 成组修改中英文稿、相关工作或引用；
- 任何可能改变论点与证据是否一致的修改。

拼写、标点、单处措辞或不改变论点的排版小修可不建新计划；拿不准时按重大修改处理。一个工作只维护一份计划，直接更新该计划，不另建互相矛盾的版本。

计划文件必须：

1. 从 `docs/paper-change-plans/TEMPLATE.md` 复制并按 `YYYY-MM-DD-简短主题.md` 命名；
2. 在开头使用唯一状态：`未执行`、`执行中`、`已执行`、`已偏离待确认` 或 `暂停`；
3. 写明目标、证据问题、范围与不做事项、具体修改、引用核验、实验边界、步骤、风险、验证和执行记录；
4. 开始论文修改前设为 `执行中`，完成逐项验证、编译和 commit 回填后才能设为 `已执行`；
5. 若新证据改变结论、协议、范围或需要新增实验，暂停并设为 `已偏离待确认`，等待用户确认。

引用必须优先核对论文原文、出版社页面、DOI、官方文档或官方代码。不得凭记忆补写元数据，不得把预印本写成正式发表成果，不得把静态推断写成效率、显著性、泛化性或因果结论。

## 6. 论文发布与匿名化

- 英文 `paper/main.tex` 与中文 `paper/main_cn.tex` 的适用内容保持一致；论文必须区分继承的 SpecEmbedding 峰序列 Transformer 与本文第二阶段 residual learning-to-rank。
- LaTeX 中间产物放在 Git 忽略的 `paper/build/`；发布使用 `bash paper/build_release.sh`，核对 `paper/release/` 的 PDF、页数、工具链和 SHA-256 manifest。
- 论文 AI assistance disclosure 必须覆盖实际使用范围；作者需核验 AI 辅助内容并承担责任。
- 匿名补充材料使用无 `.git` 历史的独立 allowlist 归档；排除 Git 历史、数据、checkpoint、cache、日志、内部 manifest、用户名、hostname、remote/author、绝对路径、邮箱/ORCID、GPU UUID、公开托管链接和敏感文件类型。
- 构建后执行匿名扫描、解包测试、shell 语法、Ruff、compileall 和 synthetic CPU smoke；结果记录在 `reproducibility/anonymous-supplement-validation.yaml`。匿名 ZIP 是生成工件，默认位于 Git 忽略的 `dist/`。

## 7. 安全、编辑与提交

- 用户已授权：自动审批服务仅因连接中断而拒绝时，可原样重试审批请求，直到获得同意
  或明确的拒绝原因，不为同一连接故障反复征求确认。有具体风险理由的拒绝仍须按其
  原因处理；不绕过保护。重试前区分审批未执行与命令已执行，不重复派发训练或已成功的写操作。
- 修改本地文件使用 `apply_patch`；先检查工作树，保留用户已有修改，不覆盖无关文件。
- 删除或覆盖文件前确认目标明确且属于用户请求；避免以宽泛路径执行递归破坏性操作。
- 完成修改后按风险运行相关测试、静态检查、`git diff --check`，并检查没有混入无关变更。
- Git 提交使用 Conventional Commit：`type` 和 `scope` 使用简洁英文，冒号后的说明使用中文，例如 `docs(cleanup): 精简项目文档`。
- 论文计划遵循“先提交论文实质修改，再回填计划并用独立文档提交归档”的顺序，避免计划自我引用 commit。
- 最终报告应说明修改文件、计划状态、主要变更、验证结果、未完成边界和 commit。
