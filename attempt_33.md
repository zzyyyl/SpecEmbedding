# A33：小型Graphormer分子编码器

## 状态与预期决定

状态：**正式训练、完整验证审计与机制诊断已完成，未晋升；完整/分组test补测准备中，尝试尚未全部完成**。

既定Top-1优先、MRR破同分规则选中同一checkpoint：epoch29，SHA-256
`63043378631195d124a0d130f7efb0e45cf0f642c6535718870ac112cd90eb32`。
以下均为seed42、完整19,423条有效Mass验证query，本轮重新编码的fresh A12为唯一对照。

| 指标 | 选中A33 | fresh A12 | A33−A12 |
| --- | ---: | ---: | ---: |
| Top-1 | 13.3553% | 17.3815% | −4.0262 pp |
| Top-5 | 33.8053% | 40.8382% | −7.0329 pp |
| Top-10 | 45.0909% | 55.7123% | −10.6214 pp |
| Top-20 | 57.0973% | 67.6106% | −10.5133 pp |
| MRR | 0.236454 | 0.293079 | −0.056625 |

五项均超过原容差退步，冻结决定为不晋升、保留A12；没有用test作决定。
证据为当前正式审计子根`public_audit_02.json`、`root_public_audit_verification_01.json`、
`validation_decision_01.json`及`test_selection_freeze_01.json`。34轮全量训练/采样回放、完整
验证及checkpoint选择已核验；这些是验证结论，不是test或机制解释。
本次r3训练guard耗时40.53小时，每轮70.38–75.44分钟、中位71.19分钟；采样任务树RSS/PSS
峰11.40/11.37 GiB，主进程生命周期HWM11.42 GiB，CUDA allocated/reserved峰13.70/15.24 GiB。
计量范围和排队/旧失败运行/补测费用边界见`training_cost_summary_01.json`；采样不是瞬时总RAM硬限证明。
2026-10-19开始的详细OOM报告、参数候选、分阶段预算及可启动验收清单集中于
[硬件恢复报告](analysis/a33_oom_hardware_recovery_20261019.md)。旧主机RAM事故具体分配路径
没有确定，旧A33 CUDA测量成功不能替代新配置验收；原两倍成本筛选线未通过的证据保留，
用户随后授权先完成完整内存验收，再按实际总耗时决定成本。
worker0、训练/验证关系LRU各64 MiB已写入独立配置；真实CPU复验和全原图缓存预算
见同一恢复报告。原256 MiB/4-worker设置保留为历史资源预检配置，不作为新启动配置。
当前候选执行配置为负例LRU miss读取审计原图缓存、关闭activation checkpoint，
保留原分块/RNG约束。固定源码`45164ba`完成三批训练资源测量、完整验证及严格保存重载，
任务采样RAM峰约6.71 GiB，CUDA allocated/reserved峰约7.87/8.88 GiB。
缓存取数短窗减少31.1%，同分块关闭重算的配对训练步减少33.5%，批次、随机状态及
参数更新一致；这些不是完整epoch提速或模型收益。整轮机械外推65–88分钟，暂估
1.0–1.7小时/epoch、最大100轮100–170小时；启动时尚无完整轮实测，排队、fresh parent
及最终审计另计。“先优化再复验”的授权本身不代表接受该成本；随后当前目标明确为
“接受目前成本，启动A33训练，完成训练后进行评估并记录文档”，据此继续正式启动准备。
这是本项成本例外，不表示通过原两倍筛选线，不改变资源保护、选优或晋升标准。
本轮工程优化收尾，不增加worker、扩大缓存或修改batch。
完整证据、旧入口失败回执、保护范围及独立审计集中于恢复报告；不把随机资源模型当正式权重。
原整批与分块版均已退出，未产生正式模型结果；资源观察和决定集中于
[研究记录](analysis/cross_domain_research_20260916.md#本机可行性与下一步边界)。
用户明确希望评估替换分子侧，谱图侧保持A12。A31/A32受控批次已结束；本次为下一批的
第一项，先完成本项再决定是否需要第二项，不同时扫描GraphGPS、GRIT和多个模型尺寸。

## 假设、依据与反证

主要假设：在现有自然候选监督下，带度数、最短路径和路径键偏置的原子对全局注意力，
比当前4层局部GINE更容易学习未见结构的区分关系，提高完整验证检索表现。
这是整个分子编码器替换，不能把任何收益单独归因于attention、路径偏置或参数增加。

原文和替代方案集中于[Graphormer研究记录](analysis/cross_domain_research_20260916.md#graphormer分子塔与相关机制)。
[Graphormer v5](https://arxiv.org/html/2106.05234v5) §3.1–3.2定义完整机制，§4.3/Table5
对空间、度数和边编码作消融；[官方代码](https://github.com/microsoft/Graphormer)是机制
核验入口；本次只读归档于`/data1/zyl/repos/Graphormer/`，固定commit
`a04573c40705fb174db261bb746a8258d00992f5`，未安装其环境或引入权重。
[GLACIER v1 §3.1](https://arxiv.org/html/2606.29161v1#S3.SS1)
支持该编码器与分子碎裂任务的相关性，但整模型的碎片监督、谱预测及条件输入收益无法
归因于Graphormer。本项不称为GLACIER复现，不引入外部预训练、3D构象或生成模型。

本地[D26](analysis/massspecgym_optimization.md#d26完整训练目标图的局部传播覆盖)显示许多
目标图跨度超过4跳；[A12验证诊断](analysis/validation_locality_a12_20260912.md)在补充分层
及身份平衡后仍有局部覆盖与错误的关联。[A14](attempt_14.md)低覆盖组的前列改善线索
存在，但整体深层排名退步，**不能据此宣称全局交互已被证明有效**。
新增可区分机制是每对原子按路径及当前表示选择性交互；A14只把相同均值向量广播给
所有节点，没有原子对注意力或路径条件。本项不是仅将失败分支增宽。

风险包括已有GINE最终汇聚已看到全图、关联仍有候选难度与结构组成混杂、全局注意力
可能过拟合、Graphormer论文任务与本地检索不同。本地训练/验证差距也反对盲目扩容，
因此先采用与原分子塔相同层数和宽度的小型配置，不直接复制GLACIER的5层256维。

## Parent、初始化与唯一主要改动

固定已完成审计并晋升的A12 epoch22，路径与来源见[A12卡](attempt_12.md)。
parent checkpoint SHA-256为`dfa56f71d92e962c979d7d060c52505253d6a44e3a4be1641eeaa90083c73584`；
已重新核验该权重SHA、原选择文件SHA及A12完成审计—独立复核—晋升决定的绑定；
已再次绑定到本次输入清单，不能只核对文件存在。

当前20261022_r3运行fresh A12使用同一epoch22权重、seed42、完整19,423条Mass验证query
及候选编码batch512重新评价，Top-1/5/10/20分别为17.3815%/40.8382%/55.7123%/67.6106%，
MRR为0.293079。以上来自同一checkpoint的本次评价，后续比较只使用本次fresh指标，
不混用中断运行的数值；不是A33成绩或测试成绩。来源为r3运行根
`baseline_validation/metrics.json`和`baseline_epoch000.pt`，已完成CPU排名审计和训练前复查，
独立核验为r3审计子根`root_pretrain_verification_01.json`。旧评估保留于各自原始目录。

从随机初始化训练两塔，seed42；A12权重只用于本轮fresh parent完整重编码比较。
构造时先复现fresh A12的初始化顺序，在隔离随机状态中构造新分子塔，保留谱图塔、
两侧投影及温度的初始张量和外部随机状态；新塔采用独立CPU seed33042，线性权重
`N(0,0.02/sqrt(4))`、embedding权重`N(0,0.02)`，padding行置零。
完整设置存入checkpoint构造配置；不通过`torch.manual_seed`改写CUDA随机状态。
不从失败续训模型继承权重，不加载外部Graphormer/MassFormer/GLACIER权重。
唯一主要改动是分子编码器及其不可分的结构输入/读出配套；保留谱图塔、对比目标、
样本、采样、增强、优化器和调度。SpecEmbedding谱图侧预训练结构保持不变。

| 项目 | 预登记设置 |
| --- | --- |
| 分子主干 | 4层、隐藏128、8头、FFN512，pre-LN与GELU；dropout沿用0.2 |
| 图结构输入 | 继承原子/键特征；额外入/出度、最短路径空间偏置、多跳路径键偏置；路径键最多10跳，长路径的距离仍单独编码 |
| 图级读出 | 可学习graph token；保留原显式图大小特征分支，输出128维后沿用到共同512维空间的投影 |
| 离散关系编码 | 距离/入出度精确值0–128，overflow129；不可达距离130，距离padding131、degree padding130；路径长度记录实际物化hop数，自身/不可达为0 |
| 等长路径 | 原图稳定节点ID按RDKit输入节点顺序生成，删点后保留；有向BFS按稳定ID排序选择等长路径，重排测试同时携带这些ID；不同SMILES表示的等长路径选择不保证相同 |
| 实现细则 | 原子类别embedding拼接后投影；路径键类别embedding均值经逐hop的head混合矩阵后求和，除以截断后的路径长度；graph token双向及自身虚拟距离偏置；输入/注意力/残差dropout；配置缺项拒绝启动 |
| 谱图塔 | A12的4层512维、16头、FFN512、原m/z/强度编码和masked mean pooling |
| 监督 | 原双向多正例in-batch损失 + 2×自然候选CE；最多16个不同二维负身份，原均匀采样 |
| 训练 | batch128、质量block32、AdamW、lr/weight decay均1e-4、clip1、原学习scale与tau0.07 |
| 调度和选择 | max100、cosine T_max100、patience5；完整验证Top-1优先、MRR破同分，原Pareto保留规则 |
| 数据 | MassSpecGym v1.5全部194,119条train、19,423条有效val，保留六条既定验证排除；二维身份、自然Mass候选、无forcing |

这不是参数匹配的attention消融；如成功，后续才有理由另登记机制消融，不在本项追加
多种深度、宽度、pooling或超参数搜索。Formula仅为冻结后的formula-conditioned补测。

## 增强、缓存与资源

现有增强实际删除节点和有向边，不能从未增强原图读取度数/最短路径来绕过增强。
结构特征必须与该次增强后的同一`edge_index/edge_attr`绑定；保留`independent_rows`
语义，不能自动补反向边、改用A30的bond-pairs或关闭增强。孤立节点、断连图和不可达
原子对须明确处理并测试；最短路径预处理的CPU成本是启动前重点。

**增强图可以缓存**：同一原图和完整随机状态/显式每次增强种子确定后，增强结果确定。
但全局seed42不唯一确定某分子在每个epoch、query、正负例位置和worker下的增强。
本项优先不更改原随机流程：照常生成增强图、消费原Torch及必要的NumPy随机数，随后
以原图来源和实际保留节点/有向边及属性、构造版本的内容指纹查询关系缓存。
相同增强结果即使来自不同抽样位置也可复用；未改变拓扑的视图可命中同一规范关系。
缓存仅保存离散关系与路径索引，不保存依赖当前模型参数的注意力偏置值。

当前采用worker0、有界关系LRU每个训练/验证runtime各64 MiB；原四worker、每worker/
每dataset各256 MiB仅保留为历史配置。关系后端显式使用现有环境Numba，首次JIT和稳态成本分开记录；
不将编译缓存写入`/home`，环境缺失或版本不匹配立即失败。
是否增加增强关系的磁盘层由实际命中率、命中/未命中耗时和字节量决定；
不预先展开所有epoch的增强版本。必须测试缓存命中与未命中时，当前增强图、损失及
后续随机序列一致，并覆盖worker/恢复训练行为。若将来改成按(seed,epoch,query,slot,view)
派生的无状态增强种子，须另说明其与原A12抽样轨迹的区别，不能只用分子ID固定一份
增强图反复训练，也不能把改变增强分布当作纯缓存优化。

只读原子/键基础缓存可在指纹一致时复用；新增关系缓存须有独立schema与源码/RDKit/
节点顺序/距离桶/多跳预算/增强图指纹。未增强评价图可缓存紧凑关系；增强图不得误命中
canonical关系缓存。避免给全部候选持久化`N×N×hop×feature`的稠密浮点张量。
禁止缓存跨优化步的学习embedding；权重更新后重新编码。构造参数变更即停用旧派生
缓存，确认无活跃引用后清理失效数据，不删除原始工件或正在运行任务的缓存。

资源评估采用**小型128维方案**，不按GLACIER整模型的推理显存推断训练显存。
参数、矩阵运算、attention激活、全候选编码和CPU关系预处理分别核验。两张24 GB
4090允许两个隔离实验，不能视作本项自动拥有48 GB显存。
CPU仅构造计数确认：现有GINE完整分子编码器304,584参数，A33分子塔864,344参数
（其中四层Transformer块793,088），完整双塔9,046,985→9,606,745参数。
这不是实测吞吐或显存结论。batch128并非仅编码128张图：
含最多16个自然负例时，每步至多2,176次分子图编码。成本依据集中于
[研究记录](analysis/cross_domain_research_20260916.md#本机可行性与下一步边界)，不按参数比例推算时间。
完整验证候选的尺寸预检已确认存在309原子大图；资源测量覆盖真实大小分布和大图尾部。
进一步复用完整训练候选图缓存，确认存在391原子的可采样自然负例；部分超过309原子
的候选按原seed42采样在epoch1即可出现。现有首训练批次预检不覆盖该训练尾部，
原首批预检不能单独支持正式训练；现已补测两组自然采样尾部的实际增强视图，
资源输入完整，但计算成本仍未通过。未测到的其他增强视图不继承显存保证。
尺寸、采样回放和静态显存估算集中于同一研究记录，不把它们写成真实训练结果。
展开路径张量的全库持久化成本与顺序验证下LRU命中问题见同一研究记录；关系磁盘层
尚未实现，已复用的原图缓存不等同于关系缓存，也未消除每轮完整验证的CPU成本。

资源预检必须包含原逻辑batch128及16负例的完整forward/backward/optimizer step，
验证分子编码批次也单独测量；先用固定synthetic图进行实现与边界测试，再按正式CUDA
准入执行已登记的真实形状资源测量。资源smoke不是正式训练结果，不截取数据替代全量
正式训练。记录CPU预处理、GPU同步耗时、allocated/reserved及预测缓存体积。
与同设备/同批输入的A12作交错测量，报告共享负载，不能按参数倍数声称端到端倍数。

维持原logical batch与负例预算，当前恢复复验采用20,000 MiB空闲显存准入，
不沿用旧10,000 MiB门槛作保证。针对已确认的训练尾部，顺序编码分块每块最多128图，
`图数×(最大原子数+1)²≤1,048,576`；当前候选关闭activation checkpoint，
保留显式RNG契约。原非重入重算版本及同分块ON/OFF等价证据均保留于恢复报告。
拼接全部embedding后仍只计算一次完整损失、一次优化更新，不减少logical batch或负例。
实现验收须区分确定性分块等价与checkpoint重放：关闭dropout时比较整批与分块的输出/
梯度；非零dropout时比较同一分块有无重算的输出/梯度及后续RNG。分块会改变旧整批
dropout的具体轨迹，不宣称两种布局逐位一致。配置与证据边界见研究记录；当前方案
已实现并通过CPU合成损失/梯度、RNG重放及严格重载检查；同分块CUDA重放也已通过，
三个真实资源批次均无OOM，但计算成本超出门槛，不能用于解释任何模型收益。
后续实现调整须使用新的固定源码和资源请求。完整图关系输入仍由
现有trainer搬到设备；分块减少attention的padding及激活保留，不称为全部输入分块搬运。
若原协议下仍OOM、预处理成为严重瓶颈，或同步训练step超过A12两倍且无明确可修复
实现瓶颈，先延后并记录成本，不减少训练样本/负例、扩大准入范围或静默变更训练配方。
两倍仅是本项资源筛选线，不是预估速度或新的模型晋升标准。

## 实现验收、机制预测与最终判据

实现须覆盖图间隔离、padding不可见、原子重排与路径选择语义、孤立/断连/有向增强图、
度数/距离/路径键独立参考实现、非零梯度及优化器更新、参数保存和严格重载。
等长路径的索引选择可能破坏重排性质；须绑定稳定原图节点身份，或采用明确等变的
处理，不能以“Graphormer天然不变”跳过核验。关闭新模型时旧GINE路径保持可复现。
完成训练/验证/补测loader接入、全输入计数与缓存指纹预检后，冻结源码和配置再派发。

机制预测复用A14已固定的验证低四跳覆盖组与身份平衡分层方法：相对本轮fresh A12，
低覆盖组Top-1/MRR应改善，且增益高于高覆盖组；不重新选择切点或挑选有利子集。
若不出现，则削弱缓解局部传播限制的解释，即使总体改善也只承认整体模型效果。
结构偏置有梯度、训练loss降低和资源预检通过均不证明检索改善。

独立CPU入口为`diagnose_a33_mechanism.py`（实现提交`1ad079a`），只在正式完成审计和
验证决定冻结后读取本轮fresh parent与同一选中epoch的保存分数，不加载模型或读取test。
沿用A14的覆盖率0.5切点、100 Da质量分箱、四档峰数、adduct/instrument分层及完整验证
二维身份频率倒数权重；每侧至少五个身份，层权重取两侧权重之较小值。固定来源SHA
及互相绑定的query顺序、目标身份、元数据必须通过核验；不得复用旧A12排名。
输出完整五指标、两侧变化及低覆盖减高覆盖的变化差；该描述性诊断不改晋升决定。
真实诊断已通过独立复核：固定20层、8,911条query、2,130个二维身份，权重总和319.237817；
相对fresh A12，低覆盖组Top-1/MRR变化为−7.3092 pp/−0.108245，高覆盖组为
−7.0726 pp/−0.100871，低减高变化差为−0.2366 pp/−0.007374。
两组均退步，低覆盖组并未相对改善，**不支持预登记方向性预测**；削弱本项配置缓解局部
传播瓶颈的解释，不能据此证明所有全局注意力无效。结果不改变已冻结的不晋升决定。
来源为当前审计子根`mechanism_02/receipt.json`、`mechanism_guard_02/`及
`root_mechanism_verification_01.json`；11秒、采样任务RSS峰约0.82 GiB，短任务PSS采样
稀疏不作全程峰值保证。最初诊断仅因误读已固定历史A12决定schema而拒绝，修复`30f6ad9`
严格适配原SHA下的`complete_finalization/decisions.a12`，未改分层或复用旧排名。
实际执行使用独立固定源码与外部审计/runtime根，不修改生产源码或审计器。
启动前预算RAM 2–8 GiB（含完整验证index、两份分数、Torch导入、反序列化及排序临时量，
目前为保守外推、无真实诊断峰值），CPU一线程、worker0、无预取/新增缓存、VRAM为0，
预计5–30分钟，冷文件读取与输入hash可能延长，超时上限60分钟。
采用AS32 GiB/DATA16 GiB、整树RSS停止24 GiB、主机余量321 GiB、最多四个受管helper
各DATA8 GiB的既有保护，启动继承瞬态仍按每个16 GiB计；运行前重查主机/共享cgroup
余量及无并行大任务，超限保留失败工件、不自动重试。输出、保护回执及实测峰值在完成后
回填至同一资源记录；上述估计和测试不代表机制预测成立。

完整训练后对同一选中checkpoint报告Top-1/5/10/20、MRR和实际总成本，执行全量计数、
逐query排名、fresh parent、Pareto候选及完成审计。沿用至少一项Top-k改善超过0.002、
五项均不退步超过0.002的既定晋升规则；Top-1/MRR的选优次序不变。不通过则保留A12，
不扫描更大Graphormer补救，也不把部分指标改善写成整体晋升。

选优与决定冻结后，用同一evaluator补全17,556条test及既定simulation、原始CE×adduct、
仪器分组的Mass/Formula结果和逐query记录；失败计入完整分母。测试不用于选择本项
架构、增强或超参数。单seed与反复使用验证集的选择偏差边界保留。

补测先执行独立尾图资源预检`analysis/a33_grouped_test_tail_preflight.py`（`1ca8482`），
正式模型/evaluator继续绑定生产源码`7412b7d`，不修改其文件。Mass和Formula分别全序扫描
固定test图缓存的node/edge偏移，按正式512分子批次与原greedy分块计划定位最大图、
最大batch节点/边、最大chunk padding等关键批及末批；平局按固定次级资源量排序选择代表，
保留各维度全局最大和完整计划hash，不枚举所有同图数平局或宣称覆盖所有最坏内存组合。
原“最多16个不同平局形状”检查因大量正常128图chunk平局而拒绝；其回执保留，只修复
资源代表选择，不改正式模型、batch、分块预算或数据。不得把验证集尾图当test保证。
CPU scan预算RAM 2–8 GiB（Torch/PyG导入、元数据、只读偏移与有界分块计划），
AS32 GiB/DATA16 GiB、RSS停止24 GiB、主机余量321 GiB、worker0/无预取；最多四个
临时子进程沿用主进程分配限制，瞬态名义DATA合计仍按80 GiB规划。VRAM为0，
每种候选预计1–15分钟，单阶段超时30分钟；无index反序列化、模型构造或候选评分。
之后仅对扫描选出的关键批做真实选中checkpoint的CUDA eval/inference forward，
预算RAM 8–16 GiB、VRAM 8–16 GiB，每种候选5–45分钟、超时90分钟，含完整index/
缓存/模型加载和重新校验；显存预算由完整验证及训练实测保守外推，尚无test尾图实测。
该阶段AS64 TiB/DATA16 GiB，其余RAM/线程/worker约束同scan，显式物理GPU0 UUID到
`cuda:0`、至少20,000 MiB空闲、利用率仅记录、30秒/连续120秒及共享claim不变。
预检不产生排名或持久化embedding、不更新权重；如超限保留工件并排查，不降低batch/
pair预算或自动重试。固定源码、输入SHA、完整资源回执和实测耗时峰值完成后集中回填。
完整两种候选预测初步预算各RAM 8–16 GiB、VRAM 8–16 GiB、20–90分钟，最终CPU
重放/分组/配对比较各5–45分钟；上述未实测范围在尾图结果后复核，未通过不派发。
旧A12预测只有同query、候选池、正例mask、二维身份及evaluator的配对门槛全部通过
才复用；否则以当前输入和同一evaluator重新评价已冻结A12，不另选模型。

## 工件位置与当前缺项

正式启动预算（当前成本已获接受，仍须逐阶段核验）：准备/导入/CPU审计各预算RAM
8–16 GiB、单阶段1–30分钟，禁用CUDA，AS32 GiB/DATA16 GiB；fresh A12完整验证
预算RAM8–16 GiB、显存9–14 GiB、10–30分钟；正式A33训练、完整验证及保存/重载
各阶段RAM预算8–16 GiB、显存9–14 GiB，依据上述完整资源复验及分配/驱动余量。
启动时暂估每轮1.0–1.7小时、最大100轮100–170小时，启动冷缓存和fresh parent、
最终评价/审计另计；目前已有完整轮实测约71分钟，形状与共享负载仍有不确定性。最终全量及分组
评价的独立资源预算须在选优冻结后按实际checkpoint与候选规模补齐，不能沿用GPU
短step作为整项评价成本。GPU排队未知，不承诺早停或完成日期。

首次正式准备阶段已核验：配置生成及四个CPU叶阶段合计约6.5分钟，任务树采样RSS
峰4.12 GiB、PSS峰3.82 GiB，均低于上述预算。四份叶回执与五份guard的PID/starttime、
实际限额、完成/清理及manifest一致性均通过；完整train194,119/原val19,429/test17,556
保持，已导入有效val19,423与827,600个候选分子。详见正式审计根
`root_cpu_verification_01.json`和`cpu_phase_resources_01.json`；这些不是GPU或模型收益验收。

本阶段只恢复单卡串行执行，不并行启动其他模型任务；worker0、CPU线程1，无预取
队列，关系LRU每dataset64 MiB，负例图对象LRU上限10,000项（基础与负例两份容量
及对象余量已计入）。每阶段任务RSS停止线24 GiB、主机MemAvailable至少321 GiB、
受管helper最多4个且DATA8 GiB。CUDA阶段AS64 TiB/DATA16 GiB，AS仅为虚拟地址
兼容，不表示允许64 TiB RAM。实际rlimit、身份、全部子进程覆盖与失联清理由guard
回执核验；用户态保护非整项任务硬RAM限制的既有边界不变。
物理GPU0按UUID显露为逻辑cuda:0，空闲至少20,000 MiB、利用率仅记录，连续120秒、
30秒轮询及派发前复查，并持有共享GPU claim至叶进程退出。
启动前记录主机及共享cgroup余量；只读输入来源指纹不符、已有输出/派发回执、保护
未通过或资源不足均不派发，不删除锁、不覆盖工件、不自动重试失败阶段。

原整批资源预检的固定源码commit为`93ce2e101c86b719877d0bfd20331baba989196f`。
生产候选损失路径的合成测试已确认冷缓存、命中缓存和零容量
缓存的图、采样、损失、梯度及随机状态一致，并覆盖序列化后重建；这不证明真实训练
提速或检索提升。旧分组批次控制器仍绑定其原predictor，不能直接调用它补测A33；
A33补测必须另行绑定已支持新模型的固定源码。
外部审计根下已生成`config/params.yaml`、
`config/probe_params.yaml`、`config/graphormer.json`及`config/configuration_receipt.json`，
回执绑定各配置SHA与A12原运行配置。`cpu_relations/`已保存合成图关系预处理测量及
源码绑定回执。真实批次CPU准备也已完成，完整输入计数、缓存重放一致性与成本集中于
`/data1/zyl/SpecEmbedding/rt/a33_graphormer/probe/probe_manifest.json`；原命令、日志与
退出回执为审计根下`cpu_probe_prepare/`。固定输入覆盖全部194,119条训练query；
资源批次按预登记规则取128条，不能当作正式训练。结果及成本边界见研究记录。
GPU资源测量请求为审计根下`probe_launch_request.json`，控制日志为`probe_monitor.log`，
状态、完成回执及独立复核为`gpu_probe_result/`；该测量已结束，成本未通过，不能派发正式训练。
训练候选尾部CPU诊断为审计根下`train_graph_tail/receipt.json`，包含原始节点计数、
自然负例可采样性、epoch1–100首次抽样及输入/源码指纹；它不替代CUDA尾部资源测量。
分块版真实尾部CPU准备已从独立固定源码`981eb610d573eb831817d7e918b3d5b406cd10b6`
完成并独立复核；输入为runtime下`chunk_probe/run1/probe_manifest.json`及两个尾部payload，
请求、日志、退出码与复核回执集中于审计根下`chunk_probe/cpu_prepare1/`。实际增强尺寸与
分块计数见同一研究记录。CUDA测量实现提交`8520783782cd1c61826dd6f6bfee20f947e781f3`
已冻结到独立worktree，入口为`run_graphormer_chunk_probe.py`与`measure_graphormer_chunks.py`。
真实输入预检、三批测量及同分块CUDA重放均已完成；资源复核确认计算成本未通过。
新请求、预检回执、控制器日志及退出码为审计根下`chunk_probe/launch_request1.json`、
`validate1_*`、`gpu_controller1*`，测量子进程日志为`chunk_probe/gpu_logs1/`，终态及独立复核
为`chunk_probe/gpu_result1/`；原始资源报告为runtime下`chunk_probe/measure1/resource_report.json`。
上述为已结束的历史资源预检；本次正式运行根与fresh parent已生成，正式训练已启动，
最终选优权重与完成决定仍待训练及审计。
本轮验证候选编码batch固定为512（A12原运行是1024），本轮fresh parent也使用512；
这是已登记的评价资源设置，不改变候选集合、训练batch或选优规则。

| 工件 | 位置与生成状态 |
| --- | --- |
| 正式固定源码 | `/data1/zyl/repos/SpecEmbedding-a33-formal-20261022-r3/`，commit `7412b7def52e9f7887a2eba380b342e5f6ca81bd`；207个运行时文件与R6相同，guard修复另行验收 |
| 当前完整资源复验 | 源码`/data1/zyl/repos/SpecEmbedding-a33-fullphase-off-20261020-r2/`（`45164ba`）；配置及runtime `/data1/zyl/SpecEmbedding/graphormer_recovery/20261020-fullphase-off-r2/` |
| 当前资源审计 | `/data1/zyl/SpecEmbedding/audits/optimization_a33_recovery_20261019/full_phase_06/graphormer_phase_resource_manifest.json`、同审计根`root_full_phase_verification_06.json`；完整路径地图见恢复报告 |
| 正式运行根 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a33_20261022_r3_topk256/`，训练已退出、完成审计中 |
| 选优和权重 | 运行根下`alignment42_topk256/alignment_selection.json`、`best_model_stage2.pth`及原Pareto权重 |
| fresh parent | 运行根下`baseline_validation/metrics.json`、`baseline_epoch000.pt`；CPU审计与训练前复查已完成，独立核验为正式审计根`root_pretrain_verification_01.json` |
| 日志与成本 | 运行根下`alignment42_topk256/align_train.log`、`resources/` |
| 历史输入/资源预检 | `/data1/zyl/SpecEmbedding/audits/optimization_a33_graphormer_20260916/` |
| 正式预检、保护及完成决定 | `/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/`；`alignment_registration_01.json`、`alignment_guard_01/`、`completion_audit_01/`、`public_audit_02.json`、`root_public_audit_verification_01.json`、`validation_decision_01.json`及`test_selection_freeze_01.json`；CPU/fresh parent回执同根 |
| 正式配置与可写缓存 | `/data1/zyl/SpecEmbedding/graphormer_recovery/20261022-a33-formal-r3/`；CPU/runtime及GPU各阶段runtime独立绑定于正式审计子根 |
| 失败运行保留 | `/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a33_20261020_topk256/`和`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a33_20261021_r2_topk256/`；故障证据见下文，不复用或覆盖 |

当前决定：741生产版本的A33验证结果未通过原晋升标准，保留A12；补全预登记诊断与测试，不扩展模型扫描。
本次r3完整CPU输入、fresh A12和训练前复查均通过；`root_alignment_start_verification_01.json`
核验真实Stage2入口、源码argv、CUDA UUID、完整train/val计数、runtime与继承共享锁。
原中断运行全部保留，本轮原launcher/main退出、训练保护、全量选优及完成审计均已核验。正式runner已实现
可选共享GPU claim及子进程继承锁，合成子进程测试覆盖异常与互斥；用法见
[GPU入口说明](docs/gpu_tmux_monitor_zh.md)。正式启动须使用包含此实现的新固定源码并
显式启用共享锁；已退出预检的源码、锁、请求和工件保留，不复用原运行目录。
完成审计另需严格核对新增原图缓存来源与完成回执；独立审计适配已实现，缓存来源修复
为`7ef10b2`，当前入口适配为`e5b6740`，89项定向测试及Ruff通过。固定审计源码位于
`/data1/zyl/repos/SpecEmbedding-a33-completion-audit-20261022-r3/`；对252个运行时Python
文件的来源比较已通过，仅允许已列明的审计差异，不修改活跃源码或放宽采样/身份校验。
真实完成审计回执为当前审计子根`completion_audit_01/completion_audit_receipt.json`；公开验证
审计为`public_audit_02.json`。首次公开审计因手工status漏记已固定的候选输入SHA而拒绝，
输入文件、manifest、selection与训练前回执核验后仅补齐状态字段；证据为
`candidate_input_status_reconciliation_01.json`，旧失败工件保留，没有放宽审计或更改训练。
为保留公开审计的输入指纹，不事后改写其绑定的status；最终当前状态以独立root复核及冻结决定为准。

训练后CPU完成审计预登记：采用独立固定审计源码，明确区分生产commit与审计commit，
逐文件核验非审计运行时代码等价；不修改活跃源码，不绕过原入口的版本绑定。
先核验原训练进程终态、保护回执与缓存训练后回执，再完整回放训练采样和验证选优。
预算RAM 8–16 GiB、CUDA禁用、CPU线程1、无worker/预取；AS32 GiB、DATA16 GiB、
任务RSS停止线24 GiB、主机余量至少321 GiB、helper最多4个且DATA8 GiB。
完成叶与独立完整审计各暂估10–180分钟：依据既有A34约27轮完整采样回放约10.5分钟，
本项最多100轮，另计全输入SHA、排名与轨迹核验及共享负载余量；不是实测承诺。
实际终止轮数明确后复核预算，单阶段超时上限3小时，超限保留工件且不自动重试。
这些审计不与本项训练同时运行；启动前仍复查主机/共享cgroup余量及实际保护，
输入、限额或来源不符即暂缓。审计通过不直接代表晋升，冻结验证决定后再补测完整test。

中断的20261020运行的故障证据位于原审计根
`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/`：
`alignment_terminal_01.json`、`alignment_guard_01/receipt.json`、
`root_alignment_failure_verification_01.json`；原status已完整备份后更正为failed。
guard在扫描已消失PID的`/proc/PID/stat`时收到ESRCH，未按进程消失处理，导致任务终止；
清理回执另记录未及时回收payload，尚在核验，不宣称清理保护成功。原launcher与训练
主进程已核对退出，所有日志、锁和权重保留，没有自动重试。此事不是已证实的RAM或
CUDA OOM，不把监测器中断当成模型失败/不晋升结论。
运行约28.26小时，完整23轮、第24轮中断；无`alignment_selection.json`和训练后缓存回执，
不能按原完成标准审核，也不补造选择文件。原始轨迹仍引用`align_train.log`及`resources/`，
不在本卡追加epoch成绩表。流式复核全部保护快照与23份完整轮资源记录，整轮耗时
70.1–79.5分钟、中位71.8分钟，采样任务树RSS/PSS峰约11.34/11.30 GiB，主进程
生命周期RSS峰约11.32 GiB；CUDA allocated/reserved峰约13.70/15.24 GiB。
来源为原审计根`resource_cost_before_failure_01.json`，未加载权重或测试，不冒充模型完成审计。
采样峰不是瞬时硬保证；后续资源复核将显存预算提高至11–18 GiB并保留20,000 MiB准入，
而非继续沿用启动时9–14 GiB估计；修复、必要测试及新的独立启动核验完成前不派发。

ESRCH最小修复`6a67516`已通过44项保护专项测试及Ruff，正常完成与异常清理的注入测试
均通过；没有修改预算、权限错误拒绝或清理期限，不能据此宣称旧失败清理已成功。
在既有接受成本、完成训练及评价的目标内准备同一A33的独立重跑，不增加模型尝试。
原checkpoint只保存模型张量，不含优化器、调度及随机状态，不能从中途等价续训；
新运行按原seed42从头训练两塔，A12仍只作fresh parent，不以中途指标改变配方。

新生产源码为`/data1/zyl/repos/SpecEmbedding-a33-formal-20261021-r2/`，commit
`829e6aa06eb2a44d5d4d1cd8915af99b0bc13d3b`；它与原e913生产版本只差上述保护修复和测试。
预登记新运行根`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a33_20261021_r2_topk256/`，
独立审计子根`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_proc_fix_20261021/`，
配置/缓存根`/data1/zyl/SpecEmbedding/graphormer_recovery/20261021-a33-formal-r2/`；旧目录全保留。
审计子根`source_equivalence_01.json`核验207个既有运行时文件与R6相同，模型完整资源
来源所列20个文件全部覆盖；看门狗差异另由`guard_fix_source_verification_01.json`绑定，
不冒充全部运行时代码相同。

新启动预算：准备/导入与CPU审计各RAM8–16 GiB、CUDA禁用、1–30分钟，AS32 GiB/
DATA16 GiB，单阶段1800秒；fresh A12验证RAM8–16 GiB、显存9–14 GiB、10–30分钟。
训练/完整验证/保存重载各RAM8–16 GiB、显存11–18 GiB，依据上次完整轮实测及尾部余量；
暂估每轮1.1–1.5小时、最大100轮110–150小时，旧中断28.26小时为已发生成本，不隐去。
完整新周期仍未测，排队、冷启动、fresh parent及最终审计另计，早停不保证；不将
新时长范围当作优化提速。workers0、线程1、关系LRU各64 MiB、原图LRU各10,000、
batch128及16负例不变；CPU/训练阶段继续任务RSS停止线24 GiB、主机余量321 GiB、
helper最多4个且DATA8 GiB；GPU阶段AS64 TiB/DATA16 GiB，单卡0、空闲20,000 MiB、
连续120秒并持有claim。启动前重新复查主机/共享cgroup余量、原任务退出及GPU进程；
不并行新增训练，任何缺项仍不派发，不覆写/复用旧失败输出，不在脚本中自动重试。

该恢复运行的CPU五阶段已完成并由`root_cpu_verification_01.json`核对完整计数、来源与
保护回执；随后fresh A12在准入等待中遇到短命后代的pidfd获取竞态，`baseline_terminal_01.json`
为failed，`baseline_root_failure_verification_01.json`已核验原进程退出和无GPU admission。
此次清理与sentinel均通过，未生成基线metrics或启动A33重跑；状态已保存原副本后更正。
不将其视为模型失败或额外attempt，不继承旧运行fresh指标冒充这次已完成基线。
`6a67516`只修复stat读取的ESRCH，未覆盖pidfd获取前后的进程消失；后续`edb9f43`
补齐打开/probe/发送信号的原身份复核和观察/清理接线，59项保护测试及Ruff通过，包含
真实有界fork/退出压力、身份复用及权限/I/O失败拒绝。不修改预算或按PID回退杀活进程。
该r2失败阶段已停止，工件和锁保留。
独立完成审计适配`f0611dd`已通过82项定向测试；固定审计源码为
`/data1/zyl/repos/SpecEmbedding-a33-completion-audit-20261022-r2/`，模型代码与829生产版本的
来源比较已通过。这些仍是实现核验，不能审计失败的运行或替代最终模型结果。

当前隔离恢复：生产源码`/data1/zyl/repos/SpecEmbedding-a33-formal-20261022-r3/`，
commit `7412b7def52e9f7887a2eba380b342e5f6ca81bd`，相对829生产版本只增加上述pidfd保护
修复及测试；模型/采样/训练配方、所有数据及选优规则不变，仍随机seed42从头训练。
新运行根`/data1/zyl/SpecEmbedding/experiments/massspecgym_v15_opt_a33_20261022_r3_topk256/`，
审计子根`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/`，
配置/缓存根`/data1/zyl/SpecEmbedding/graphormer_recovery/20261022-a33-formal-r3/`；此前目录不复用。
该审计子根`source_equivalence_01.json`再次核验207个运行时文件及全部20个资源模型
来源文件相同，独立guard修复来源由`guard_fix_source_verification_01.json`绑定。
沿用上文准备/CPU RAM8–16 GiB、AS32/DATA16、单阶段1–30分钟/1800秒，fresh parent
RAM8–16 GiB、显存9–14 GiB、10–30分钟，训练/验证/重载RAM8–16 GiB、显存11–18 GiB、
每轮1.1–1.5小时及最多100轮110–150小时的估计；来源为同一模型23轮实测，保护修复
不改变张量形状/缓存/worker或训练工作量，无额外模型吞吐提速主张。
任务RSS24 GiB、主机余量321 GiB、helper4×8 GiB、GPU0的20,000 MiB准入、120秒
稳定及共享claim均不变；启动前重新核验余量、进程身份、源码/输入与完整CPU预检。
helper绑定前的继承瞬态沿用硬件报告的80 GiB名义DATA合计，加系统128 GiB和控制/其他
CPU32 GiB规划；321 GiB准入更保守，仍非总RAM硬限制。实际主机和共享cgroup余量见
`host_before_alignment_01.json`，不能把worker8 GiB角色限额当作fork起即生效。
独立审计适配准备可并行进行，任何正式阶段未验收不接续，不把已有两次失败写成完成。
该运行CPU五阶段已由`root_cpu_verification_01.json`独立核验；fresh parent及训练前检查
由`root_pretrain_verification_01.json`核验通过。实际模型入口的身份、argv、CUDA和claim
核验见`root_alignment_start_verification_01.json`；训练终态见`alignment_terminal_01.json`与
`alignment_guard_01/receipt.json`，完成审计及不晋升决定见本卡开头的集中工件入口。
等待复用既有只读子代理，不重复监测或派发。新匹配审计源码为
`/data1/zyl/repos/SpecEmbedding-a33-completion-audit-20261022-r3/`，commit `e5b6740`，
89项审计定向测试及252个运行时文件的生产/审计来源比较已通过，真实完成审计亦已通过。
