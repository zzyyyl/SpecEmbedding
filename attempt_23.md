# A23：用最近五轮参数均值进行完整验证与选优

## 状态与结果

状态：**训练、验证审计、预登记末段诊断、最终决定及完整分组测试均已完成，未晋升**。
原完整训练审计与独立CPU重放一致，末段五轮的分数、排名和权重绑定也已独立复核。
最终验证决定已冻结，incumbent保留A12；本项属于[2026-09-13受控批次](analysis/research_generalization_20260913.md)。

沿用MassSpecGym v1.5、官方structure-disjoint划分、Mass自然候选、二维InChIKey与
既定候选/并列规则，seed42；完整train194,119条，val19,429条保留六项排除后19,423条。
已选中同一均值checkpoint为epoch27（来源raw epoch23–27），训练停止于epoch32。
以下为同一选中checkpoint的最终验证指标，尚不是测试结果。

| 同一选中模型 | Top-1（%） | Top-5（%） | Top-10（%） | Top-20（%） | MRR |
| --- | --- | --- | --- | --- | --- |
| 本run fresh A12 | 17.3351 | 40.7610 | 55.6454 | 67.5024 | 0.292646 |
| A23 epoch27 | 18.4678 | 41.2295 | 54.5899 | 66.8434 | 0.300377 |
| 差值（百分点，MRR为原值） | +1.1327 | +0.4685 | −1.0554 | −0.6590 | +0.007731 |

同query Top-1新增命中1,523、丢失1,303，净增220。Top-10/20退步超过原门槛，
最终分类为部分指标改善但存在取舍，**不晋升**。不因Top-1和MRR提高而放宽整体规则。

固定末段诊断观察到相邻轮Top-1翻转减少，且五轮均值模型各项指标均优于对应raw模型，
支持G1的平滑预测；相对fresh A12的深层退步仍削弱“整体改善检索”的预测。
末段窗口为epoch28–32，不能据此分离选中epoch27的因果收益。集中证据见上述批次文档。
停止本配方，不自动扫描窗口或EMA decay；保留单seed验证与反复选模的边界。
完整test及全部条件组只评价已冻结的这一checkpoint，结果不反过来改变模型选择。
完整test上，Mass与Formula的五项指标均优于同清单A12，但部分仪器组仍有退步；
这不改变测试前冻结的验证不晋升决定。完整指标、全部分组及配对变化见
[分组结果](analysis/grouped_test_evaluation_v15_20260912.md#a23同一冻结checkpoint的分组补测)。

诊断消费者曾将compact audit当作完整epoch回执，修复`8782b0a`通过专项回归后，
以独立r1源码和目录完成诊断，未重训或修改窗口/选优；原失败日志与锁保留。
初始化重放、实现验收、修复及实际退出证据集中于下方入口，不以静态检查替代模型收益。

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

本轮训练控制器实测约6.54小时，32轮日志累计约5.92小时；CUDA峰值allocated约3.63GiB。
独立完整CPU重放额外约15.40分钟，末段恢复诊断控制器约6.88分钟，其中GPU子阶段约
4.57分钟；末段独立CPU复核37.69秒。这些范围分别来自运行回执，不是部署延迟。
本轮每epoch增加参数保存和CPU平均，验证仍一次；末段额外五次完整val，不增加训练。
raw state约34.5MiB/轮、CPU窗口约173MiB为载荷估算，原始权重与诊断分数均保留。

已固定独立源码与配置；A23的GPU阶段固定物理GPU0，通过单卡pool只显露该GPU的UUID，使用显式
cuda:0。历史模型分组补测已独立安排在物理GPU1；不为填满双卡新增模型尝试。
每卡最多一个本项目GPU阶段，10,000MiB空闲、
利用率仅记录、30秒轮询、连续120秒和派发前复查；无资源时等待，不改batch或训练量。
正式派发前须核验完整输入、parent、模块来源与环境，不能编辑活跃固定源码或共享环境。

## 集中工件入口

实际正式运行根：`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a23_20260914_topk256/`。
固定源码：`/data1/zyl/repos/SpecEmbedding-a23-weightavg-20260914/`，detached
`481f35d7dde9da2fdbff4bcfd1c46e2f8354f3d2`；独立runtime为外部项目根`rt/a23f0/`。
原入口`optimization_audit.json`与独立重放逐字段一致；末段诊断与最终验证决定已完成。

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
| 完成审计、机制诊断与决定 | run内`optimization_audit.json`；独立训练复核位于外部项目根`audits/optimization_a23_20260914/`，成功末段诊断为run内`terminal_diagnostic_r1/`；最终决定及末段独立复核位于`audits/optimization_a23_decision_20260914/decision.json`及相邻文件 |
| 独立重放与证据口径 | 同一复核目录`independent_review.json`、`clarification.json`、`execution/`；无forcing依据为实际候选metadata与全轮采样重放，未使用的rerank配置不是证据 |
| 末段诊断编排 | 外部项目根`audits/optimization_a23_terminal_20260914/`的固定脚本、请求、验收及派发回执；run内`postprocess/terminal_diagnostic_controller_{status,exit}.json`与两阶段日志/退出回执；固定CLI同时保存summary文件与stdout，两者需一致 |
| 诊断修复及独立恢复 | 上述原目录`failure_review.json`；修复源码`/data1/zyl/repos/SpecEmbedding-a23-terminal-r1-20260914/`固定`8782b0a`；新编排根`audits/optimization_a23_terminal_20260914_r1/`含`request.json`、`root_acceptance_and_dispatch_request.json`、`tmux_dispatch_receipt.json`与`initial_identity.json`；run内`terminal_diagnostic_precheck_r1/`、`terminal_diagnostic_r1/`及`postprocess/terminal_diagnostic_r1_*`，runtime为`rt/a23trc/` |
| 固定分组补测 | 外部项目根`evaluations/grouped_a12_a24_20260914_topk256/metadata/a23_selection_freeze.json`；完整预测与分组报告为`a23/`，配对结果为`a12_vs_a23_compare_r1/`，复用已审计的`a12/report/` |
| 测试恢复与完成回执 | 同一评价根`a23_launch/`保留原编排失败；`a23_recovery_r1/`及外部项目根`audits/optimization_a23_grouped_recovery_20260914/`保存仅CPU配对恢复；最终`audits/optimization_a23_completion_20260914/receipt.json`及相邻独立复核绑定完整结果和原验证决定 |

已生成的只读审查草稿为外部项目根
`audits/optimization_a23_review_20260914/read_only_review.json`，绑定原归档与所读主线文件SHA；
其中RNG probe没有模型forward或训练，只检查随机状态语义，不代表本地模型收益。

文献与前置诊断集中于[本批证据](analysis/research_generalization_20260913.md)，不重复复制
逐轮分数或进度。当前训练不改变论文计划，论文更新保持暂停。
