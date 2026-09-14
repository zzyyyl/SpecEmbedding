# A23：用最近五轮参数均值进行完整验证与选优

## 状态与结果

状态：**训练及独立验证复核已完成，末段机制诊断已恢复；最终决定尚未冻结，暂无最终结果**。
用户优先要求的[A24 simulation专项](attempt_24.md)已完成且未晋升。
本项实现经独立审核和主机CPU回归后，以`481f35d`提交并推送；真实完整输入预检已通过，
fresh A12重编码、32轮完整训练及独立CPU重放已完成；两份完整审计报告一致。
末段诊断的完整CPU预检通过，GPU阶段读取审计记录时因缺失
`source_student_state_sha256`字段退出。根因为消费者把compact audit当作完整epoch回执，
修复改读已保存的完整回执并提前校验相关字段；原日志、目录和锁保留。
修复已以`8782b0a`提交并推送，17项专项测试和4项恢复编排契约检查通过。
恢复使用独立诊断源码与r1输出，已单次派发且完整CPU预检通过，后续执行原GPU准入。
不重训，不改末五轮窗口或选优，验收与失败证据见集中入口。
CPU独立重放与启动回执的两组完整state指纹及参数名指纹一致，确认seed42从头初始化。
原控制器退出码为0，tmux保留的僵尸PID不代表训练仍在执行；各后续GPU阶段分别执行既定准入。
本项属于[2026-09-13受控批次](analysis/research_generalization_20260913.md)的预登记候选；
已重新核验A12 parent与本地依据，不继承A24的子集设置。incumbent仍为A12。

原审查要求的完整排名重放、mean state与选优快照绑定、初始化回执及孤儿工件拒绝已补齐。
共享DataLoader随机流保持原推进，CPU初始化重放不触碰CUDA，均值验证仅保护模型所用设备。
验收及两条沙箱IPC阻塞测试的退出与主机重测证据集中于下方回执；既有文档路径审计失败保留，
本次没有新增代码路径违规。初版归档继续保留于`audits/optimization_a23_deferred_20260913/`。

沿用MassSpecGym v1.5、官方structure-disjoint划分、Mass自然候选、二维InChIKey与
既定候选/并列规则，seed42；完整train194,119条，val19,429条保留六项排除后19,423条。
已选中同一均值checkpoint为epoch27（来源raw epoch23–27），训练停止于epoch32。
以下为已独立复核的完整验证指标，尚不代表末段诊断、最终决定或测试完成。

| 同一选中模型 | Top-1（%） | Top-5（%） | Top-10（%） | Top-20（%） | MRR |
| --- | --- | --- | --- | --- | --- |
| 本run fresh A12 | 17.3351 | 40.7610 | 55.6454 | 67.5024 | 0.292646 |
| A23 epoch27 | 18.4678 | 41.2295 | 54.5899 | 66.8434 | 0.300377 |
| 差值（百分点，MRR为原值） | +1.1327 | +0.4685 | −1.0554 | −0.6590 | +0.007731 |

同query Top-1新增命中1,523、丢失1,303，净增220。Top-10/20退步超过原门槛，
不满足整体晋升条件；正式决定须结合预登记末段诊断后冻结，不临时放宽标准。
实现、输入准备和诊断均不能写成模型完成或晋升；不以test或其条件组选择设置。

## Parent、主要假设与执行依据

固定已完成审计并晋升的[A12](attempt_12.md) epoch22为对照，checkpoint SHA-256为
`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`。
A23按seed42随机初始化完整双塔，**不续训parent权重**；A12仅用于本run重新编码比较。
parent审计及决定沿用A12卡的集中入口，不继承其他未晋升设置。

主要假设G1：训练轨迹末段的参数波动使单轮模型未能稳定保留排序信息；最近五轮参数
平均有机会得到更稳定、检索更好的单模型。只改变验证与保存使用的参数，训练学生
仍按A12目标更新；不同时改学习率、增强、候选采样或网络结构。

本地事前固定epoch23–27分数平均的完整验证Top-1净增13条，MRR和Top-20也提高；
相邻单轮Top-1命中有较多翻转。这是有限支持，输出平均不等于非线性模型参数平均，
也未证明随机梯度是原因。对应五轮权重没有保留，不能补做同窗口forward；不另挑窗口。
训练/验证固定候选诊断还显示区分差距，但存在结构组成混杂，不能视为过拟合因果证据。
详细数值、原分数、独立复核与竞争解释集中于上述批次文档，不作为A23结果。

原文依据包括[SWA v3](https://arxiv.org/html/1803.05407v3) Algorithm 1、§3.2/3.5，
[EMA v1](https://arxiv.org/html/2411.18704v1) Eq.(1)、§3–4同轨迹对照，及
[Model soups v3](https://arxiv.org/html/2203.05482v3) §4–5对参数/输出平均差异的分析。
这些结果主要来自分类、SGD或外部大规模预训练、多配方选择，不能直接外推本地收益。
[跨模态检索TMLR论文v3](https://arxiv.org/html/2204.13382v3) §4.2及官方代码也使用
参数平均，但窗口是每epoch末段迭代，且没有平均的独立消融；不借其整套收益证明本项。
可核验版本、官方代码、具体位置及来源指纹集中于批次文档。

本轮是**固定五epoch窗口的本地参数平均变体**，不是原SWA、EMA或上述检索模型的复现。
优先执行是因为有本地轨迹诊断、模型没有BN/buffer、无需额外训练目标或推理模型，
增量成本较低；不因模块流行或已实现就启动。主要反证为均值参数破坏非线性表示、
只平滑输出却不能提高正确排序，或再次出现前列/深层排名取舍。

## 固定参数与计算路径

| 项目 | 预登记设置 |
| --- | --- |
| 继承模型 | A12原谱图Transformer＋GINE，512维嵌入，原归一化相似度；不加载谱图预训练 |
| 继承训练 | query batch128、mass block32、均匀自然负例16、候选CE权重2、原in-batch双向目标 |
| 优化日程 | AdamW lr1e-4、weight_decay1e-4、上限100/T_max100、patience5、原裁剪及图/谱增强 |
| 自然候选 | 最多256个原合法Mass自然候选；按二维身份排除全部正例、去重负例身份；无forcing |
| 均值窗口 | epoch e结束后取max(1,e−4)..e的原学生参数等权平均；前四轮取全部已完成轮，窗口不搜索 |
| 平均计算 | 全部floating参数含冻结参数和raw logit_scale，在CPU float64求均值后cast原dtype；不平均输出分数 |
| 非参数状态 | 所有buffer及非浮点state须逐位一致后复制；不平均计数器，变化或构造不一致直接失败 |
| 训练隔离 | 独立模型加载均值用于验证；训练中不把均值写回学生，不改变其optimizer状态或随机序列 |
| 选优 | 每轮只评价均值模型，完整val Top-1优先、MRR破同分；原patience及Pareto规则保持 |
| 保存 | 每轮原学生state、均值state、来源epoch和SHA；best checkpoint及所报指标来自同一均值state |

同等优化步数下，采样、增强、学生梯度路径保持原设置；选优曲线改变可能改变早停轮数，
不声称与历史A12逐位重现。最终模型保持原9,046,985参数和单次双塔forward。
CPU构造核对的A12模型116项state均为floating参数，没有registered buffer；
实现仍须对未来出现的动态buffer拒绝平均，不能静默套用BN重估或更换模型。

## 预期现象、反证与验收

1. 工程验收：关闭功能时原路径及随机状态保持；启用后相同步数的学生更新与关闭时一致。
   窗口早期/滑动边界、参数类型、异常隔离、保存重载及完整query计数必须通过。
   独立从来源raw state复算每轮均值，选中checkpoint须与所绑定均值逐位一致。
   train/val共享的显式DataLoader generator须保留原有推进，不得回滚；真实小型
   DataLoader对照须同时核验多轮student、optimizer、全局RNG及loader generator。
   当前原路径未发现共享generator回滚问题，但须拒绝隐藏的全局随机validation调用。
2. 完成训练并冻结选优后，对**最后至多五个已完成epoch**的原学生state额外执行完整val，
   对应均值分数复用。比较相邻epoch Top-1命中翻转数，预期均值减少翻转；不搜索窗口，
   不用这些raw模型重新选优。若没有足够相邻轮，只记录无法判定，不补训练凑数。
   这检验平滑现象，减少翻转但正确率不升仍不能称为检索改善。
3. 用同一选中均值checkpoint与本run fresh A12，报告Top-1/5/10/20、MRR及逐query迁移。
   预期Top-1和MRR改善且不发生明显深层退步；若只是稳定但无收益，G1的收益预测不成立。
4. 沿用原整体晋升规则：至少一项Top-k提高超过0.2个百分点，所有Top-k退步不超过
   0.2个百分点且MRR退步不超过0.002，才进入晋升复核；不因部分改善放宽标准。
   完整计数、轨迹、来源state、同一选优、fresh parent与完成审计均需通过。

不晋升时停止本配方，不自动扫描窗口或EMA decay。若成功，也只支持本设置的单seed
验证改善，不能证明统计显著性、泛化或SOTA。反复使用验证集选模的边界保留。
选中模型及原始state均保留，选优冻结后按既定口径补测完整test和全部条件组；
分组结果不反过来选择本轮窗口、CE处理或训练范围。

## 缓存、成本与资源

构造参数未变，核验指纹后可只读复用固定token、图和自然候选输入；学习embedding
随每份均值权重重新编码。新增state、分数、日志与runtime独立存放于外部项目根；
构造来源变化时停用旧缓存，保留被活跃任务引用的版本和原回执。

A12原27轮训练/验证/保存累计约5.28小时，仅作规划参照，不是A23预计完成承诺。
本轮每epoch增加参数保存和CPU平均，验证次数仍一次；结束后机制诊断最多增加五次
完整val，另有fresh parent和审计。raw state约34.5MiB/轮，100轮约3.37GiB；CPU窗口
约173MiB，另需float64累加空间；独立均值模型GPU参数约34.5MiB，均为载荷估算，
不替代峰值显存或墙钟实测。原A12峰值allocated约3.665GiB，仍执行既定准入复查。

已固定独立源码与配置；A23仅等待物理GPU0，通过已有单卡pool只显露该GPU的UUID，使用显式
cuda:0。分组补测如恢复，可独立安排在物理GPU1；当前不为填满双卡新增模型尝试。
每卡最多一个本项目GPU阶段，10,000MiB空闲、
利用率仅记录、30秒轮询、连续120秒和派发前复查；无资源时等待，不改batch或训练量。
正式派发前须核验完整输入、parent、模块来源与环境，不能编辑活跃固定源码或共享环境。

## 集中工件入口

实际正式运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a23_20260914_topk256/`。
固定源码：`/data1/zyl/repos/SpecEmbedding-a23-weightavg-20260914/`，detached
`481f35d7dde9da2fdbff4bcfd1c46e2f8354f3d2`；独立runtime为外部项目根`rt/a23f0/`。
训练轨迹已结束，原入口`optimization_audit.json`与独立重放逐字段一致；末段诊断与最终决定尚未完成。

| 内容 | 计划位置 |
| --- | --- |
| 配置、输入与阶段状态 | 正式run内`runtime_params.yaml`、`inputs_and_commands.json`、`status.json`、`runner.log` |
| 同一选中模型 | `alignment42_topk256/best_model_stage2.pth`与`alignment_selection.json` |
| fresh parent | `baseline_validation/metrics.json` |
| 原始轨迹 | `alignment42_topk256/align_train.log`、`resources/`、`candidate_training/`、`validation_retrieval/` |
| raw/mean来源 | `alignment42_topk256/weight_averaging/stage2/`，保留逐轮原state、均值与来源回执 |
| 配置与完整输入准备 | 外部项目根`audits/optimization_a23_preparation_20260914/`，含`source_params.yaml`与预检回执 |
| 实现验收 | 外部项目根`audits/optimization_a23_acceptance_20260914/receipt.json`，绑定代码及原始测试工件 |
| 单次派发与退出 | 外部项目根`audits/optimization_a23_launch_20260914/`，保留`request.json`、`dispatch.lock`、`process.json`、`controller.log`及退出后生成的`exit.json` |
| 初始化及设备复核 | 同一launch目录`initialization_replay_review.json`，绑定原初始化回执、CPU重放指纹与训练进程身份 |
| 完成审计、机制诊断与决定 | run内`optimization_audit.json`已生成；独立复核位于外部项目根`audits/optimization_a23_20260914/`，末段诊断位于run内`terminal_diagnostic/`，其余验收前不预填完成状态 |
| 独立重放与证据口径 | 同一复核目录`independent_review.json`、`clarification.json`、`execution/`；无forcing依据为实际候选metadata与全轮采样重放，未使用的rerank配置不是证据 |
| 末段诊断编排 | 外部项目根`audits/optimization_a23_terminal_20260914/`的固定脚本、请求、验收及派发回执；run内`postprocess/terminal_diagnostic_controller_{status,exit}.json`与两阶段日志/退出回执；固定CLI同时保存summary文件与stdout，两者需一致 |
| 诊断修复及独立恢复 | 上述原目录`failure_review.json`；修复源码`/data1/zyl/repos/SpecEmbedding-a23-terminal-r1-20260914/`固定`8782b0a`；新编排根`audits/optimization_a23_terminal_20260914_r1/`含`request.json`、`root_acceptance_and_dispatch_request.json`、`tmux_dispatch_receipt.json`与`initial_identity.json`；run内`terminal_diagnostic_precheck_r1/`、`terminal_diagnostic_r1/`及`postprocess/terminal_diagnostic_r1_*`，runtime为`rt/a23trc/` |

已生成的只读审查草稿为外部项目根
`audits/optimization_a23_review_20260914/read_only_review.json`，绑定原归档与所读主线文件SHA；
其中RNG probe没有模型forward或训练，只检查随机状态语义，不代表本地模型收益。

文献与前置诊断集中于[本批证据](analysis/research_generalization_20260913.md)，不重复复制
逐轮分数或进度。当前训练不改变论文计划，论文更新保持暂停。
