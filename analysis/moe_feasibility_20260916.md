# MoE 对双塔分子检索的适用性与成本

状态：**M1诊断及独立复核已完成，未通过事前门槛；暂缓本版投影头MoE，未派发新模型**。
2026-09-16 用户要求继续评估 MoE，值得尝试时纳入训练计划，并授权持续检索新方法、
依据证据安排训练。本项执行一次可改变训练决定的 CPU 诊断；若支持，才登记独立的
MoE 与 dense continuation 受控批次，不把它追加为 A29/A30 的第三项。
已有队列、A12 incumbent 和测试前冻结决定保持；后续方向集中于[候选入口](research_queue_20260916.md)。

## 当前判断与本地依据

MoE 可以保持双塔、单个谱图/分子向量和余弦检索接口；可能通过条件化参数分工增加
容量，但本地尚无证据证明路由能提高未见结构检索。不能将 FFN 未扩宽、存在多种测量
条件或专家负载均衡本身当作性能瓶颈或收益证明，也不把模型分数改善归因于专家语义。

本次用 CodeGraph 核对当前模型，另确认 `models.py`、`models_align.py` 与 A30 固定
源码一致；实际 `alignment_selection.json` 的模型配置仍为 A12 结构。谱图主干为四层
512 维 Transformer，层内 FFN 为 512→512→512；分子 GINE 为四层 128→256→128
MLP；谱图对齐投影 `spec_proj` 为 Linear(512,512)、ReLU、Dropout、Linear(512,512)。
谱图主干和 `spec_proj` 是两个不同模块，不能把更改后者写成更改谱图预训练结构。

复用既有 train/val 候选诊断的原始 `result_v2.json`：固定 A12、无增强、正例加最多16个
自然负身份下，stable Top-1 为 train 91.5207%、val 56.9479%。该口径不是完整256池
成绩，也不是配对样本比较；结构及测量分布差异仍混杂。它反对直接把低验证分数解释为
“训练拟合能力不足”，但不排除条件化表示改善泛化的可能。
原始入口为 `/data1/zyl/SpecEmbedding/audits/train_val_candidate_gap_20260913/result_v2.json`，
解释边界沿用[现有诊断](research_generalization_20260913.md#固定模型训练验证候选差距cpu重建与采样回归已完成)。
不重复计算同一排名报告，不读取 test 选择 MoE 位置、路由或专家数。

## 本次实际检索与原文

| 原文与版本 | 核验位置和直接证据 | 与本地的差异及采用范围 |
| --- | --- | --- |
| [Switch Transformers，JMLR 2022](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf) | §2 的专家 FFN、Top-1 路由和 capacity factor；额外参数不需要全部对每个输入执行 | 大规模语言预训练及分布式硬件，不是本地速度或检索收益保证 |
| [LIMoE，arXiv 2206.02770v1](https://arxiv.org/html/2206.02770v1) | §2.2 与 §4 路由/辅助损失；Table 2 的检索对照与双塔置信区间重叠；附录 D.2 的 COCO 实际耗时比较未显示显著效率优势 | 图文共享一塔、数亿量级训练样本经历和较大 batch；有对比检索机制依据，但不是当前独立双塔的直接消融。不能只引用 ImageNet 分类提升 |
| [ST-MoE，arXiv 2202.08906v2](https://arxiv.org/html/2202.08906v2) | §3.3 Eq.(5)/(6)、Table 4 检验 router z-loss；§4.1 Figure 3 展示小数据微调过拟合与较大任务的不同结果 | 大规模语言预训练、32专家等设置；只用于路由稳定性和容量风险设计，不照搬数据规模阈值 |
| [Sparse Upcycling，ICLR 2023 / arXiv 2212.05055v2](https://arxiv.org/html/2212.05055v2) | §3 将原 MLP 权重复制到专家；§4.1 与继续训练原 dense 模型比较；§4.2.2、附录 B 检验路由、初始化及输出权重归一化 | T5/ViT 的 Transformer 内部专家，主要评价语言/图像任务；本地投影头变体不是其完整复现。不同任务对归一化/优化器恢复的结论不一致 |
| [MM-Spectrum，arXiv 2608.27286v1](https://arxiv.org/html/2608.27286v1) | §3 的模态路由、共享/专属/交互专家；附录 C.5/C.6 的专家设置与资源表。Table 16 中 MoE 参数更多、吞吐更低、延迟更高 | NMR/IR/MS 到 SMILES 的多模态生成，含模态标记及多项正则；不是 MS/MS 双塔检索或等参数的纯 MoE 消融。其资源表不支持直接声称比 dense 更快 |
| [Graph Mixture of Experts，arXiv 2304.02806v2](https://arxiv.org/html/2304.02806v2) | Table 3 的 GIN 分子属性比较平均改善但部分任务退步；Table 6/7 检验 hop 专家与负载平衡 | 图节点在不同跳数消息传递专家间路由，目标为图属性分类/回归；不是给 GINE 的 MLP 复制几个专家即可复现，也不提供本地共享嵌入检索保证 |

Sparse Upcycling 原文给出的官方实现入口为
[V-MoE](https://github.com/google-research/vmoe) 和
[T5X MoE](https://github.com/google-research/t5x/tree/main/t5x/contrib/moe)。本次确认作者
仓库入口。进一步直接读取V-MoE release
[`fc7b61a`的routing.py](https://github.com/google-research/vmoe/blob/fc7b61a63fe8aa8fb1676d7cad809ef669127ec8/vmoe/nn/routing.py)，
该文件7,081字节、SHA256为`833dee0ffcfc4ae689469cdd176e8b48527238dca369f8e7db33daf3841334fb`。
此版本使用softmax gate、importance及带噪声的load辅助损失；没有后来main中的gshard
项，不能混用版本。Top-K选择不可微，router经combine weights和辅助项学习。
本地无capacity/无丢query、Top-2后归一化的算子仍需单独实现审计，不能直接照搬原dispatcher。
Sparse Upcycling v2 PDF已存于`/data1/zyl/papers/2212.05055v2_Sparse_Upcycling.pdf`，
相邻`.source.json`保存版本、来源和SHA，主代理已校验。
LIMoE 的专属官方训练实现
本次未确认，不将第三方实现记为作者代码。本次未找到可直接移植为本地同协议
MassSpecGym 收益结论的 MoE 消融；这不是“此类论文不存在”的断言。
补充谱学/图模型的原文作者入口分别为
[MM-Spectrum](https://github.com/HHHTTY/MM-Spectrum) 与
[Graph-Mixture-of-Experts](https://github.com/VITA-Group/Graph-Mixture-of-Experts)；本项
未对其训练实现逐行审计，不因题目包含质谱或分子便提高正式训练优先级。

## 候选设计及区分性对照

优先研究谱图编码完成后的对齐投影头，而非同时改两塔或全部 Transformer 层。
一个可估算成本的候选是四个 512→512→512 专家、每条谱图 Top-2 路由，输出仍为
512 维，再沿用原归一化与候选相似度。路由只依赖该谱图表示，不依赖候选、其他 query
或测试标签；不同时新增 CE/adduct 输入。保留 SpecEmbedding 谱图预训练结构。
这是为本地成本和边界提出的变体，未宣称原论文已证明这种全局投影位置有效。

若后续有足够依据进入正式训练，可从已审计 A12 权重初始化，把原投影头复制到专家，
单独初始化路由；这是权重续训，不是随机初始化的旧 A12 对照。必须设置相同起点、
数据、优化器处理及续训预算的 dense continuation 对照，区分新增训练与结构改动。
该对照仍不能单独分离参数容量与学习路由的贡献；未做容量匹配或固定路由对照时，
结论只能归于整个 MoE 变体。不能拿最终 MoE 与未经同预算续训的 A12 差值作为独立
路由收益。是否推进该设计需另行预登记，不隐式追加到当前两项批次。

低成本检查只做会改变决定的项目：

1. 复用现有训练/验证表示与条件诊断，寻找可迁移的表示异质性及覆盖；条件与误差相关
   只能提供动机，不要求训练前证明收益，也不能单凭相关性启动。
2. 在 synthetic 输入验证初始化输出、路由梯度、全部专家更新、保存重载及批次顺序
   不变性。Top-1 归一化可能使选中门权恒为1，不能默认为路由仍有主损失梯度。
3. 真实数据的无更新 forward/资源检查使用独立 GPU 准入，测量路由负载、单专家塌缩、
   稀有群体覆盖、训练步所需算子成本及编码吞吐；不靠丢 token、query 或候选满足容量。
   实现通过只支持可执行性，不替代完整验证收益。

当前本地容量瓶颈和投影路由收益证据仍不足，因此保留候选，不因有空闲 GPU 而直接
启动正式训练；后续也不能把该本地变体失败解释为一般 MoE 无效。

## M1：固定四分区的候选残差诊断预登记

本项只问：**谱图投影头的输入中，是否存在跨 train/val 复现、与当前候选误差有关的
可分区结构**。有这样的结构才提高小型专家投影的优先级；它不证明不同群体需要不同
参数，也不证明 learned router 能找到这些分区。KMeans 是离线诊断，不是正式 MoE
的路由器、训练或初始化。分区结果不会自动注入模型。

| 竞争解释 | 已有支持与反证 | 本次诊断能削弱什么 | 不能据此推出什么 |
| --- | --- | --- | --- |
| 输入异质性使同一个投影映射产生稳定偏差 | 条件/身份分布不同，但 G5、A13/A26 已说明加条件不必然整体改善 | 四个固定分区的条件中心化残差若不跨 split 复现，则降低投影专家优先级 | 稳定误差群体不是多个最优映射的因果证据 |
| 主要是整体容量不足 | 四层 FFN 较小；但固定 train 候选拟合明显好于 val | 本项不将低验证分数单独当作容量证据 | profile 平坦不证明容量不足，也不否定所有 MoE |
| 增加参数主要加重拟合或分布迁移 | train/val 差距大，单纯结构改动多次未晋升 | train 分区差异若在 val 消失/反转，则停止本次头部方案 | 同方向残差不保证继续训练能泛化 |
| 所需区分信息已在投影头之前丢失 | G6 的谱间统计不能等同分子检索；没有直接信息丢失证据 | 本项只使用实际投影输入 z，避免用更早 h 的结构替它背书 | 不比较不同空间的独立聚类，就不能把差异归因于 decoder 丢信息 |

输入复用 G6 `r2/encoded/a12_selected22/{train,val}/z.npy` 和其 `encode_manifest.json`，
其中 z 是 spectrum encoder 的最终输出、`spec_proj` 的输入。绑定 A12 epoch22、
完整 train194,119/有效val19,423 的 query 顺序，使用已保存 D33 train 自然候选分数
和 A12 `validation_retrieval/stage2_epoch022.pt`。这些分数用于固定诊断，不替代模型
完成审计的 fresh 验证。原始 CE/adduct 来自同版本元数据，不使用填补 CE。

执行前固定算法，不进行 k/seed/初始化次数扫描：

1. 每行 z 作 L2 归一化，只在完整 train 上拟合一次 Lloyd KMeans：k=4、seed42、
   n_init=1、max_iter=50；CPU 线程上限4。同一组中心直接用于 val，不读取 test。
   保存中心、实际迭代次数和覆盖率；零范数、非有限值、来源或顺序不一致时拒绝执行。
2. 固定自然池按二维身份解释正负：margin 为目标身份最高分减其它有效身份最高分。
   缺目标或无负例的 query 单列为未定义，不伪造有限 margin，不静默改变总查询分母。
3. 在各 split 内，按原 CE 已知/缺失 × H/Na 四组分别减去组均值；这是描述性控制，
   没有消除分子组成、候选难度和其它混杂。分别计算 query 等权及二维身份等权视图，
   每个视图使用自己的加权组均值/标准差，不能共用未加权的中心化统计。
4. 比较四路平均中心化 margin 的 train/val Spearman，以及各 split 的 profile 极差
   除以全体中心化 margin 标准差；保存逐 query 结果。同身份重复谱路由一致性仅描述。
   常量 profile、零标准差和无定义相关性均不能算通过。

**事前优先级门槛**：完整输入契约通过；四路在 train/val 各占至少1%；query 等权和
身份等权两个视图的跨 split Spearman 均至少0.8，各自 train/val 的 profile 极差均
至少为对应总体标准差的0.1。少量无法定义 margin 的记录必须说明，不能在未核验原因
时直接宣称通过。四中心相关性样本很少，这只是固定的研究筛选规则，不是显著性检验。
若未通过，暂缓该 projection-head MoE，不换 seed/k 追求通过，也不据此否定一般 MoE。
若通过，结合原文、可执行性和成本，足以支持一次受控检验，无需预先证明收益。

诊断使用 CPU 对已保存数组做统计和离线分区，不加载模型或做真实数据模型 forward，
不更新 A12。实现/测试由 luna/max 子代理负责，主代理审核后冻结源码，在新的外部目录
执行并独立复核结果。正式模型配置、预算及派发须另登记；本次结果如下。

## M1结果与决定

固定源码`def2ebe`覆盖全部train194,119和有效val19,423，21次Lloyd迭代；每条query都有
可定义的二维身份margin，无缺目标或无负例记录。保存中心在独立重放中逐条再现全部路由，
原始候选分数重建的margin及两种加权统计一致。

| 视图 | train分区极差/总体标准差 | val分区极差/总体标准差 | train→val四分区Spearman |
| --- | ---: | ---: | ---: |
| query等权 | 0.602359 | 0.563190 | −0.8 |
| 二维身份等权 | 0.206786 | 0.681183 | −0.2 |

四路train数量为50,930 / 57,370 / 37,647 / 48,172，val为214 / 7,808 / 9,100 / 2,301。
覆盖率与极差门槛通过，两个相关性均未达到事前0.8门槛，因此**暂缓本版投影头MoE**。
这削弱了“此固定分区存在可迁移的候选残差结构”的解释；不能推断MoE普遍无效，也不能
据此证明其它架构存在容量或信息损失瓶颈。分布差异仍可能包含化学组成等混杂。
不改k、seed或门槛追求通过；新的路由设计需要新证据，当前不登记MoE正式attempt。

实际CPU诊断34.61秒、峰值RSS6.03 GiB；独立复核10.90秒、1.70 GiB。
不含预检、派发和工具审批耗时，不是训练或GPU吞吐测试。
工件根为`/data1/zyl/SpecEmbedding/audits/moe_routeability_20260916/`：
`dispatch/request.json`与`input_preflight.json`、`controller/child_exit_receipt.json`，
`result/report.json`、`receipt.json`、`centers.npy`、`per_query.npz`/`.csv`，
以及`independent_review/review.json`和同目录独立脚本。原始日志与输入/source/output
指纹保留；正式退出码0不等同门槛通过，门槛决定为false。
固定源码位于`/data1/zyl/repos/SpecEmbedding-m1-routeability-20260916/`，未改动该版本。

## 续训对照和复制初始化的必要边界

只读检查 A12 checkpoint 的归档元数据表明，它保存的是 model-only OrderedDict，
没有 optimizer/scheduler state。若进入训练，MoE 和 dense 对照均需从同一 A12 权重
重建 AdamW 与日程，称为 **optimizer-reset continuation**，不能称为恢复原训练状态。
两个尝试的学习率、预算、选优规则及初始化映射须在启动前同时冻结。

完全复制专家且 Top-2 gate 归一化时，关闭 dropout 的初始输出相同，因此主损失对
router 的一阶梯度为零；专家先发生差异后才可能获得该梯度。小随机 router 可以使
query 分配不同，但不保证防止塌缩。训练态独立 dropout 又使复制专家的输出不完全
相同，故只能承诺 eval 态初始化等价，不能声称训练随机过程与 dense 相同。
零 router、固定 Top-2 tie、未使用专家、辅助平衡与主梯度须在 synthetic 检查中区分。
本地最后还会L2归一化，因此取消combine weight归一化并不能靠公共幅度变化解决
复制初始化时的主梯度问题。必要的随机路由/负载正则与其成本应作为MoE配套一起登记。
必要路由稳定机制需核对固定版本官方代码后预登记，不以“只改一个假设”为由删掉
原机制必要部分，也不同时堆叠未经依据的路由技巧。

## 速度、参数与验收边界

以下是按现有 Linear 含 bias、router 为 Linear(512,4) 的静态计算，不是吞吐实测：
原投影头525,312参数；四专家加路由2,103,300参数；新增1,577,988参数。
基于 A30 输入验收中 A12/A30 均为9,046,985参数，候选模型约10,624,973参数。
参数数原始回执为
`/data1/zyl/SpecEmbedding/audits/optimization_a30_bond_pairs_20260915/input_acceptance/report.json`
的 `model_initialization`；不能按参数增幅等比例推断峰值显存。

Top-1/Top-2 分别执行一个/两个同尺寸专家；对应被替换 FFN 的矩阵乘法量分别约为原来的
1倍和2倍，另加路由、分组和合并开销。这不是整个模型的耗时倍数。小 batch 拆分可能降低
矩阵利用率，所有专家参数仍需存储，常规训练还增加梯度与优化器状态。

只改谱图投影时，每条 query 只执行一次 MoE，候选分子仍独立编码并缓存；若联合续训
分子塔，新的分子 embedding 仍必须重新生成，不能复用旧 A12 学习表示。相比之下，
改分子塔会影响大量候选编码，改所有峰 token 的 FFN 也有不同成本，不能混用估算。
小模型优先单卡完整容纳专家，第二张卡可运行独立实验；不预设跨卡专家并行有利。

正式验收沿用完整 train/val、Mass 自然候选、二维身份、无 forcing、seed42、同一个
选中 checkpoint 与 fresh parent、原整体晋升规则。另报告训练步/epoch墙钟、峰值显存、
谱图/分子编码和完整评价耗时，区分 GPU 并发竞争；不预承诺加速或 Top-1 提升幅度。
模型选择和路由设置只用训练/验证；冻结后才补测完整 test 与全部固定条件组。
