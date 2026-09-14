# 2026-09-13：训练波动与未见结构检索的机制筛选

状态：**执行中；A23/A24的训练、验证审计、最终验证决定及固定分组测试已完成，均未晋升；A25延后；用户另授权A26条件输入，准备中**。
已关闭的[A14/A22批次](optimization_batch_20260912.md)不扩容，incumbent仍为A12。
本次研究复用完整训练/验证工件后登记[A23](../attempt_23.md)；用户随后明确先执行
[A24](../attempt_24.md)：A12配方随机初始化，在官方simulation训练/验证交集上实验。
A23已完成训练、独立验证复核、固定末段诊断及不晋升决定，证据见实验卡；
原分组大队列的GPU1续接已单次派发、尚无最终汇总，实际边界见[分组评价索引](grouped_test_evaluation_v15_20260912.md)。
[A25初始化候选](../attempt_25.md)按用户要求
列入后续计划，先诊断再决定，不自动扩展训练数量。test成绩不进入模型选择依据。

## 不变的对照边界

MassSpecGym v1.5、官方structure-disjoint划分、Mass自然候选、二维InChIKey、无forcing、
seed42；完整train194,119条，val19,429条保留六项排除后19,423条。模型仍为双塔与嵌入
相似度。完整验证、同一选中checkpoint、fresh parent及原整体晋升规则保持；不把
验证loss或多个epoch的最高值拼成检索结果。单seed反复使用验证集进行选择仍有选择偏差，
不能据此宣称显著性、泛化或SOTA。本节是A23等完整协议研究的边界；用户明确授权的
A24受限协议及其固定分母由A24卡单独规定。实现和输入准备不等于训练已派发。

## 竞争性解释与改变决策的检查

| 假设 | 解释的观察 | 矛盾或竞争解释 | 若成立还应看到 | 低成本反证 | 支持一次正式训练的条件 |
| --- | --- | --- | --- | --- | --- |
| G1：末段参数波动妨碍单checkpoint保留可用排序信息 | A12后五轮单模型波动，固定均分改善前列及较深排名；训练/验证存在候选loss差距 | 分数集成可能靠非线性互补，权重平均不一定保留；差距也可能来自未见结构分布 | 同轨迹均值参数的单模型能保留部分收益，且排名翻转减少 | 固定23–27分数均值已完成；对应权重缺失，不能追加同窗口forward，也不另挑窗口 | 已有输出诊断、原文依据和无buffer模型降低实现风险，足以支持一次固定窗口受控训练；不要求预先证明晋升 |
| G2：小负例目标中的正负耦合削弱了有效梯度 | H2中许多训练query的负例概率质量很低；分子→谱图多正例存在概率分配差异 | 小梯度可能正好抑制已学会样本；完整train比val容易，去耦可能加重记忆 | 去耦有意义的方向应有尚未学会的有效区分，而非只放大简单重复测量 | 复用H2原始logits计算耦合与多正例梯度；比较固定模型train/val候选区分能力 | 有不等于整体增权的针对性证据，反证风险可接受；仅数学梯度变大不足以启动 |
| G3：对同结构异质测量平均分配正例概率不合适 | H2的M2S正例分数不等、部分正例有排斥分量；S2M重复正例基本同分 | 均分保留困难测量的学习信号；边缘化可能只照顾容易测量，外部检索已有前列/深层取舍 | 特定困难测量的损失与改进/退步应能区分均分约束与输入不可辨识 | 复用H2分数和已有身份/测量迁移，不新增同类分组报告 | 有新增证据支持具体方向；不能只因Jensen gap非零就正式训练 |
| G4：候选出现机会和表示中心性造成不合适的检索偏好 | 早期常量谱视图仍有命中，A22频次敏感性提示需控制结构组成 | 质量候选池本来不均匀，目标测量次数也不同；现有观察并未证明有害hub | 按合法候选出现机会与二维身份控制后，仍存在稳定的错误吸引项 | 若进一步检查，只复用train/val排名并按候选机会归一化；不能按val频次反推训练权重 | 先有可定位的本地偏好，再选择不引入伪正例/新候选的机制；目前延后 |
| G5：未显式区分测量条件妨碍谱图映射到结构 | 完整数据含CE缺失及不同加合物/仪器；双塔未联合建模这些输入 | A13加合物FiLM整体退步；谱图可能已隐含条件，组差还受结构组成影响 | 控制身份与候选机会后，仍有条件相关错误或同结构不同CE的排序变化 | 复用A12完整val与A13/fresh A04分数，先检查已有报告，再按原始条件及可匹配重复测量诊断 | 必须有超出A13已失败配方的本地依据与不同机制，不能仅因元数据存在就启动；诊断已完成，结合原文依据支持受控A26 |

这些解释可同时成立。H2的固定参数梯度观察已削弱“两个目标有稳定方向冲突”，不启动
PCGrad，也不因某些局部层负cosine就删除M2S项。详见[梯度证据](research_gradient_alignment_20260912.md)。

## 复用工件得到的诊断

### 固定末段分数平均：已独立复核

在计算前固定A12最后五个已完成epoch23–27，逐元素等权平均原始float32余弦分数，
使用float64累加；没有新forward、权重融合、训练、窗口搜索或test读取。原始候选顺序、
二维标签、有效位置及完整19,423条query均沿用已审计index。以下只称**分数诊断**，
不写入attempts的模型结果、不晋升A12、不计作SWA/EMA已实现或已训练。

| 固定视图 | Top-1 | Top-5 | Top-10 | Top-20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| A12选中epoch22原分数 | 17.3351% | 40.7301% | 55.6557% | 67.5900% | 0.292534 |
| 固定epoch23–27分数均值 | 17.4020% | 41.4509% | 55.6763% | 68.3674% | 0.296048 |
| 变化（Top-k为百分点） | +0.0669 | +0.7208 | +0.0206 | +0.7774 | +0.003514 |

Top-1新增命中945条、丢失932条，净增仅13条，不能把MRR/Top-20改善说成显著Top-1提升。
固定支持条件为Top-1与MRR均增加且Top-20不退，现已满足；该条件只是决定是否值得
进一步诊断，不替代正式晋升标准。原五轮相邻Top-1翻转为2,018–2,248条，表示输出有
波动，不证明随机梯度是唯一原因。

原预登记误将NumPy稳定排序描述为raw排名oracle；最终计算保留原生产raw排序，
NumPy只独立核验stable视图，raw另由torch.sort交叉检查。没有为消除并列差异而改变
评价协议；此实施修正须与原预登记并存记录。主代理另由五份原矩阵重建均值，核对全部
4,956,206个有效分数及19,423条raw/stable排名。分数均值是float64，不能忽略其数值路径
与新单模型float32forward的区别。

工件根：`/data1/zyl/SpecEmbedding/audits/a12_terminal_score_smoothing_20260913/`。
集中读取`prereg.json`、`diagnosis_summary.json`、`terminal_mean_scores.pt`、
`per_query_rank_migration.npz`及`receipt.json`；原始轨迹由其中六份score SHA和index绑定。
`formal_report_eligible`字段只说明该诊断可引用，不意味着正式模型审计、晋升或test完成。
原始/格式化脚本、synthetic回归、`review_addendum.json`与`literature_provenance.json`
集中于同目录。A12没有保留epoch23–27权重，分数无法反推参数，因此不做事后窗口替换。

### 固定模型训练/验证候选差距：CPU重建与采样回归已完成

D33原forward保留完整train分数、预测mask、query/target-row绑定和分子embedding，
无需重新GPU编码。原始分数是`candidate_scores.float32.bin`，不能拿派生负例池中的
score指纹替代。当前CPU重建固定A12 epoch22、seed42、最多16个自然二维负例；
使用本checkpoint实际scale，关闭增强的train候选CE为0.259109，val为1.336442。
在线增强训练均值0.421351单独记录，不能与固定权重离线值混用。

同一正例加最多16个负例的stable Top-1为train91.5207%、val56.9479%，Top-5为99.6564%、
92.0558%；这是抽取候选的诊断口径，不是完整256池检索成绩。Top-20在至多17项中恒为1，
没有区分力。固定正scale在精确数学中不改变排序，故差距不只是温度校准现象；浮点并列
仍沿用实际计算路径。这是不同query集合在同模型、同离线口径下的比较，**不是配对
样本比较**，更不是证明过拟合原因的干预；结构组成和分布差异仍是竞争解释。
补验核对含源位置空洞、二维别名和小池的synthetic采样、数值loss，以及原epoch22前八个
batch共1,024条与生产采样器逐项一致。主代理重跑以上三项，均通过。
原`oracle.json`只是检查清单，保留原件并由可执行v2回归补充。
工件根：`/data1/zyl/SpecEmbedding/audits/train_val_candidate_gap_20260913/`，
入口为`artifact_inventory.json`、`result_v2.json`、`acceptance_v2.json`、
`reproduce_gap_v2.py`、`test_reproduce_gap_v2.py`；原v1结果与回执保留。

### 正负耦合：数学现象不等于训练收益

复用H2同一1,024条训练query原logits；令`q=1−P(positive)`。当前平均正例log-prob目标的
正例梯度为`p_j−1/m`，负例为`p_j`；删去分母正例后分别为`−1/m`和`p_j/q`。
**只有负例坐标普遍按1/q缩放**，多个不等分数正例时不能把整个行梯度写成统一倍数。
S2M/M2S全部行q均值约0.302/0.294；M2S多正例行有概率排斥，S2M相应质量接近数值零。
这支持区别对待两方向的分析，却没有证明均分有害或去耦有益。
原数据和有限差分oracle位于`/data1/zyl/SpecEmbedding/audits/h2_loss_coupling_20260913/`，
主代理已核对原分数指纹及两方向全部行公式；原脚本已逐字节归档，formatted v2的
Ruff与四项有限差分oracle通过，验收见同目录`acceptance_addendum.json`。

### simulation子集与条件建模：仅固定元数据和验证诊断范围

用户提出子集训练或测量条件建模后，子代理和主代理各自遍历官方v1.5原TSV核验。
来源：`/data1/zyl/SpecEmbedding/raw/MassSpecGym/v1.5/MassSpecGym1.5.tsv`，SHA-256
`50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a`。
原始231,104条中，`simulation_challenge=True`全部且仅对应原CE已知、Orbitrap/QTOF、
`[M+H]+`，等价关系无例外；字段不是GLACIER填补CE标记。

| 官方划分 | 全部 | simulation=True | simulation=False |
| --- | ---: | ---: | ---: |
| train | 194,119 | 99,341 | 94,778 |
| val | 19,429 | 9,734 | 9,695 |
| test（仅元数据数量） | 17,556 | 9,954 | 7,602 |

既定六条val排除均在True组，有效val为19,423条，其中True9,728条。HF页面的外层
dataset split不能替代每条记录的官方fold；版本和字段入口见
[官方数据说明](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/blob/main/README.md)。

仅用simulation训练会舍去近一半训练谱，并同时改变分子组成、CE完整性和仪器分布，
不能视为只改变加合物。A24已按用户显式授权登记独立子集协议，原完整协议保持；
不能由GLACIER测试分组得分证明子集训练的收益。条件建模也不直接启动：先复用
train/val原始记录、A12分数及A13对本run fresh A04的分组变化；若做同身份条件分析，
要求同候选集合并明确重复测量覆盖不足和混杂。缺失CE不剔除或自动计失败，原始值、
实际输入值及来源分开；任何条件策略只用train/val决定。A23保持原预登记设置。

**A12同一checkpoint的验证分组复核。**复用A12 seed42、已选中epoch22的完整Mass验证
分数，以原raw query ID投影到A24的9,728条simulation有效val；其余9,695条构成互斥补集。
候选索引、原候选位置、正例mask和完整分子轴逐项一致，两组目标覆盖率均为100%。
以下均为固定A12的验证结果，不是A24训练结果或测试集成绩。

| A12验证分组 | 查询数 | Top-1（%） | Top-5（%） | Top-10（%） | Top-20（%） | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| simulation=True | 9,728 | 13.8877 | 34.5806 | 46.9058 | 61.2767 | 0.246321 |
| simulation=False | 9,695 | 20.7942 | 46.9005 | 64.4353 | 73.9247 | 0.338904 |
| 完整有效val | 19,423 | 17.3351 | 40.7301 | 55.6557 | 67.5900 | 0.292534 |

历史分数投影与本轮fresh A12的各项Top-k完全一致；MRR相差`1.813e-7`，3条query的
近并列rank有变化，全部分数最大绝对差`2.980e-7`。这支持投影和fresh编码路径的一致性，
不把精确rank称为逐位相同，也不改变原选优或晋升容差。主代理独立复算保存rank的组内
Top-k/MRR并核对全部8项输入SHA，与诊断一致。

该观察削弱“simulation条件更齐全，因此本模型上自然更容易”的解释；A12在这个群体的
各项指标反而更低。它不能区分分子组成、候选难度、仪器或CE的贡献，也不能否定专门化
训练可能改善该群体。随后完成的A24预登记对照在同query五项验证指标上均退步，
子集专门训练改善检索的预测未出现；同一checkpoint结果与决定见[A24卡](../attempt_24.md)。
这一结果削弱继续该具体受限配方的理由，不能区分训练量、分子覆盖、组成及更新数的
作用，也不能判定条件建模无效。A25不自动继承该子集配方，恢复前另需train/val证据；
不能把其他模型的test分组差异当成本模型收益保证。

证据集中于外部项目根`audits/optimization_a24_baseline_projection_20260913/`：
`result.json`、`receipt.json`和`project_projection.py`包含准确指标、三个rank差异、原始工件
路径、输入SHA与运行命令。本次只重用验证分数作CPU统计，未新增forward或读取test预测。

### G5条件诊断：已完成CPU执行与独立分组复核

2026-09-14完成现有工件盘点后，固定以下CPU诊断；本节先于新分组数值计算提交。
D14已有A04条件分组，D30已有A12身份平衡描述，D29已有train重复身份可行性；
它们均未给出A13相对本run fresh A04的条件迁移，或val同身份、同候选的重复测量比较。
仅填补这两个缺口，不重复生成原报告，也不新增正式attempt。

首次执行因原TSV InChIKey注释与既定SMILES推导身份不同而拒绝；失败工件保留于
外部项目根`audits/validation_condition_g5_execution_20260914/`。固定源码`f307abe`
按既定图身份恢复，保留全部7条注释差异及来源，不删除query或改变二维身份协议。
新目录r1执行正常退出，耗时103.72秒；独立复算核对完整分母、条件组及匹配群体，
主代理另核对原始条件字段与全部匹配差值。排名至命中/MRR和分组计算已独立核验，
不把它表述为新增的独立score-to-rank oracle。专项18项通过；此前未完成的两worker
验证集成检查及其终止记录保留，不能写成全仓回归通过。

输入固定为A13选中epoch16与该run `baseline_validation/baseline_epoch000.pt`、
A12选中epoch22的完整验证分数，以及各自候选index和官方v1.5原始TSV的train/val记录。
A13分数SHA为`bd47fb88f8087a1a20d29f4532772dbe692eb8c3ba389269eb48a4f9b91206fa`，
fresh A04为`42f80904d169f879ba60a179b381022d690f41bc6d266c8c2148a00b8cae6d8d`；
A12分数与D30输入相同。执行前绑定输入SHA、raw query、二维身份、候选顺序、正例及
有效mask，确认完整19,423条与六项排除。A12独立核对index，不假定不同run逐位相同。
不重新forward，不读test预测，不修改CE处理、训练参数、选优或晋升标准。

1. 完整query分母报告A13、fresh A04及其Top-1/5/10/20、MRR差值和命中gain/loss。
   按原CE已知/缺失×adduct（H、Na、其余）给出互斥分组，仪器原始类别另列；缺失CE
   保留评价。identity等权仅为敏感性视图，不替换主分母。
2. 重复测量先按同一二维目标身份、完全相同候选index行及有效/正例mask匹配，报告
   匹配query数、身份数与完整分母覆盖。簇内先求条件均值，再按身份等权汇总，避免
   枚举全部测量对或由高频身份支配。A12与A13/fresh A04分别计算，不跨run拼接对照。
3. 只比较三种事先固定关系：同adduct/仪器下CE已知对缺失；同adduct/CE可用性下
   Orbitrap对QTOF；同仪器/CE可用性下H对Na。各项均要求簇内两侧存在；保留空组及
   不足覆盖。每项不足20个身份或两侧并集不足100条query标为描述不足，这是可行性约定而非统计
   显著性阈值。CE可用性匹配不等于CE数值匹配，剩余条件与采集来源混杂须明确保留。

预登记判断是：严格匹配后若覆盖不足或原组差收缩，降低G5优先级；若仍有可定位差异，
仅支持研究缺失的条件信息，不能证明加入输入有效。实际完整val19,423条的A13
Top-1为16.2333%、MRR为0.277676，本run fresh A04为17.1446%、0.286681，五项均退步。
按原CE与adduct分组，A13的Top-1变化分别为已知H组+0.2878个百分点、已知Na组
+6.2241个百分点、缺失H组−2.8035个百分点、缺失Na组−1.8016个百分点；已知Na仅241条，
不能用该小组的改善替代完整结果。完整分组五项指标与gain/loss保留在原始summary。

以下固定比较在同二维身份、同候选index行及正例/有效mask内匹配，并控制事先规定
的其他条件；差值为A12同一epoch22在条件A减条件B的身份等权结果，不是新模型收益。

| 条件A−条件B | 匹配身份 | 匹配query并集（覆盖率） | ΔTop-1（百分点） | ΔMRR |
| --- | ---: | ---: | ---: | ---: |
| CE已知−缺失 | 98 | 1,392（7.17%） | +1.5614 | −0.005611 |
| Orbitrap−QTOF | 132 | 2,240（11.53%） | +3.2085 | +0.019608 |
| H−Na | 469 | 7,921（40.78%） | +6.8479 | +0.087730 |

三组均达到预登记的描述覆盖门槛。加合物相关差异在控制身份和候选后仍存在，削弱了
“组差完全来自目标及候选组成”的解释；但CE已知组的Top-5/10、MRR仍较低，不能称作
条件完整就整体更容易。CE匹配仅覆盖7.17%，其数值、采集来源等仍可混杂。
A13在匹配H/Na两侧相对fresh A04的Top-1均下降，未展示稳定的条件消歧收益。
因此保留A13失败的反证，同时结合MSAlign直接消融，支持用户另授权的[A26](../attempt_26.md)
检验不同的全局adduct/CE通路；不调整其配方、缺失处理、晋升门槛或已结束的A23/A24批次。

工件集中于外部项目根`audits/validation_condition_g5_20260914_r1/`的`summary.json`、
`manifest.json`、`per_query.csv`；命令、退出及专项测试见
`audits/validation_condition_g5_r1_execution_20260914/`，独立脚本、复算和主代理补验见
`audits/validation_condition_g5_r1_review_20260914/receipt.json`及`root_addendum.json`。
原summary的说明曾误写“每侧100条”，实际逻辑与预登记均为两侧并集；三个群体两侧
也均超过100条，不影响数字或分类。原件保留，当前脚本已更正说明，不为文字重跑分析。

## 本次实际检索与原文证据

搜索范围覆盖MassSpecGym、谱图—分子对齐、自然候选目标、训练泛化、权重平均和对比
梯度。沿DCL检索到其在句子相似度上的反证；沿检索权重平均追踪SWA、EMA和Model soups；
沿跨模态检索偏好核对QB-Norm与NeighborRetr。已知MSAlign的外部预训练/划分差异、
A04/A12候选监督依据和已失败改动沿用[上一批原文索引](optimization_batch_20260912.md)，
不重复列作新发现。没有执行外部代码或加载外部权重。

1. **Decoupled Contrastive Learning**，[arXiv 2110.06848v3](https://arxiv.org/html/2110.06848v3)，
   2022-07-30，另有ECCV 2022版本。实际读取§3 Proposition 1/2、Eq.(7)–(10)、§4 Table 1。
   去除分母正例的独立消融支持小batch图像SSL；Table 1中ImageNet batch128的线性评价
   60.6→64.3。不能混用DCLW/更强增强的结果。其同模态单正例、固定温度、SGD及外部
   线性分类评价不同于本地双塔多正例、学习scale、自然候选检索。
   [作者主页](https://danielchyeh.github.io/DCL/)指向[Lightly实现](https://github.com/lightly-ai/lightly)；
   正式实现前仍须固定并审核准确代码版本。当前只用原公式验证本地logit梯度。

2. **On the Inadequacy of Optimizing Alignment and Uniformity in Contrastive Learning of
   Sentence Representations**，[ICLR 2023会议PDF](https://openreview.net/references/pdf?id=F--ejkAGn)。
   实际读取§2.2 Eq.(5)、§2.3 Table 1、§3.1 Figure 1及§3.2：同SimCSE设置下DCL的
   BERT-base STS平均Spearman为71.13，InfoNCE为76.04，而分类迁移的变化不同；
   作者将梯度衰减与避免过拟合联系起来。它提供针对“去耦必然更好”的直接反证，
   不证明本地一定退步。预训练语言模型、单正例和语义相关性标签仍不同。
   PDF列出的[官方代码](https://github.com/BDBC-KG-NLP/ICLR2023-Gradient-Dissipation)本次
   网页抓取未成功，未把代码或尚未读到的其它消融写成已核验。

3. **Exponential Moving Average of Weights in Deep Learning: Dynamics and Benefits**，
   实际绑定[arXiv 2411.18704v1](https://arxiv.org/html/2411.18704v1)（2024-11-27；另有TMLR记录）。
   Eq.(1)、§3.1–3.4、§4.1及Table 1隔离训练轨迹外的EMA；均值副本不回写学生。
   同轨迹和早停/多decay选择同时存在，不能把整套最优结果归给任意单个decay。
   SGD-Nesterov、图像分类、五个EMA及BN统计重估不同于本地Adam类优化器、检索与单配方；
   特别需核对本地BN/buffer，不能机械平均计数器。正文和检索尚未提供可核验官方代码。
   若执行，本地只增加独立参数均值及明确的评价/保存路径，不引入teacher loss或外部数据。

4. **Model soups: averaging weights of multiple fine-tuned models improves accuracy without
   increasing inference time**，[arXiv 2203.05482v3](https://arxiv.org/html/2203.05482v3)。
   实际读取§4 Eq.(1)及§5：权重平均与logit集成的近似依赖沿参数路径的局部线性/曲率，
   不是等价关系；较远权重的近似会变差。主要数据为外部大规模预训练后的分类微调和
   超参扫描，不能外推为本地检索增益。官方[model-soups](https://github.com/mlfoundations/model-soups)
   仅作来源入口，下一步不做跨尝试混权或greedy验证搜索。

   原SWA **Averaging Weights Leads to Wider Optima and Better Generalization**，
   [arXiv 1803.05407v3](https://arxiv.org/html/1803.05407v3)（2019-02-25），Algorithm 1、
   §3.2/3.5区分参数均值与预测均值；常数/周期学习率、SGD与本地AdamW余弦设置不同。
   [官方代码](https://github.com/timgaripov/swa)是来源入口，不声称本地是原SWA复现。
   跨模态检索的**Reducing Predictive Feature Suppression in Contrastive Learning**，
   [arXiv 2204.13382v3](https://arxiv.org/html/2204.13382v3)（2023-06-07），§4.2也使用
   参数平均，但取的是**每epoch最后10%迭代中的五个checkpoint**，不是末五个epoch；
   论文没有隔离SWA消融，其LTD还包含外部SentenceBERT目标，不能把整套收益归给平均。
   [官方代码固定版本](https://github.com/MauritsBleeker/reducing-predictive-feature-suppression/tree/63d07ec68860a0904cdf5f027bfcd6274226ad3a)
   的`src/train.py:178–205,264–275`及`src/configs/coco/coco_tmlr.yaml:50–54`已核对，
   详细代码SHA与原文对应位置见上述`literature_provenance.json`。

5. **NeighborRetr: Balancing Hub Centrality in Cross-Modal Retrieval**，
   [arXiv 2503.10526v1](https://arxiv.org/html/2503.10526v1)，另有CVPR 2025版本。
   §4 Eq.(1)–(4)、§5.3 Tables 5–7区分中心性权重、均匀正则与邻居调整；Table 5的
   完整组合R@1最好但平均排名不最好，并非各项普遍改善。CLIP、视频/文本、多级匹配、
   10,240记忆库及语义近邻伪正例均与本地不同。[官方代码](https://github.com/zzezze/NeighborRetr)
   已打开README，未做实现审计。不把不同分子当作二维身份正例；没有本地候选机会
   控制后的hub证据，故不启动删减版本。QB-Norm的train querybank虽可避免其他test
   query，但其全局图库归一化不等同于每条query不同的Mass候选池，暂不接入。

6. 针对用户提出的条件建模，本次重新读取**MSAlign**
   [arXiv 2605.19752v1附录B](https://arxiv.org/html/2605.19752v1#A2)。Table 8在另设
   formula split上比较无元数据与同时拼接adduct/CE编码，R@1为51.67/53.83；
   adduct单项52.38、CE单项52.44，不把联合增益归给单项。DreaMS/ChemBERTa外部
   预训练、冻结表示及该划分不同于本地；这不是本项目官方候选协议上的收益承诺。
   §B.2/Table 9的加合物专家比较是在**Spectraverse**，全量预训练再微调总体好于
   各加合物从头训练；不能误记为MassSpecGym simulation子集消融。模型在仅`[M+H]+`
   预训练后对其他加合物泛化较差，也有分组例外；它没有证明删去缺CE数据会提高本地检索。
   2026-09-14再次检索并读取同一arXiv原文，官方GitHub入口仍返回404；新检索到的
   OpenReview版本受浏览器验证阻挡，未核验全文或将其作为新增消融证据。
   官方代码入口及原研究背景沿用上一批索引，尚未新增联合条件实现审计。

## 候选决策表

| 候选机制 | 本地瓶颈证据 | 原论文直接证据 | 协议差异 | 与既有尝试的区别 | 可证伪诊断 | 训练/实现成本 | 决定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 轨迹权重平均 | 固定末五轮输出均值改善，且单轮排序有波动；原末五轮权重缺失 | SWA/EMA轨迹对照；Model soups明确参数/输出平均的条件差异；检索论文的平均未隔离 | 图像分类、SGD/外部预训练、多decay；本地不改LR、用固定五epoch窗口 | A18改变LR周期；本方向保留梯度目标，以均值副本验证和选优 | 固定末五轮raw/mean诊断已完成并复核 | 正式成本及范围见A23卡；无BN | **A23未晋升**；平滑预测出现，Top-1/MRR改善但Top-10/20退步超容差，停止本配方 |
| M2S去耦 | H2多正例分配差异及小q，但没有方向冲突 | DCL单正例正证；ICLR 2023语义相似度有直接反证 | 多正例梯度不再是统一倍数；本地重复结构和学习温度 | 不是A12整体增权，也不是A21候选分母校正 | 已有logit公式+train/val差距诊断 | 损失代码小，科学不确定性较高，需完整训练 | **延后**，不能用辅助梯度放大代替检索收益 |
| M2S正例集合边缘化 | Jensen gap集中M2S | 多正例文本检索原文有前列改善/深层退步，见梯度备忘录 | 文本相关性/LLM标签不等于同分子测量 | 不同于A20谱图预训练；只改正例聚合 | 复用同一H2 logits；困难测量被忽略是主要反证 | 损失代码小，可能再次出现排名取舍 | **延后**，当前证据不优于权重平均方向 |
| 中心性/候选偏好正则 | 尚无按候选机会控制后的本地hub测量 | NeighborRetr组件消融，也有平均排名取舍 | 全局图库/伪正例/CLIP，不可原样套Mass池 | A10/A22改变负例来源，本方向改变表示/排序偏好 | 机会归一化后无稳定错误吸引则停止 | 新记忆库及目标中等成本 | **延后**，不根据频次相关性机械改训练权重 |
| 联合测量条件表示 | 元数据可用性已核验，当前尚缺控制组成后的本地支持 | MSAlign Table8联合adduct/CE有隔离消融；Table9的子集专家结论来自另一数据集 | 外部冻结基础模型、formula split；不是GLACIER复现 | A13只试过峰层adduct FiLM，不包含CE或仪器；不能直接重复失败配置 | A13/fresh A04分组迁移、A12同身份同候选重复测量 | 预期轻量输入层，但缓存绑定和缺失策略需新预检；未实测 | **先做CPU验证诊断**，不占用第二项正式名额、不改A23 |

当前谱图编码器已有正弦m/z通路；“加Fourier特征”不是未尝试的新机制。A07残差差值
和通用注意力改造未晋升，也不据此排除化学信息的全部方向；只有新增可定位信息缺口
才恢复此类尝试。SpecEmbedding质谱侧预训练结构不改。

## A23预登记依据与恢复边界

权重缺失使固定末段参数诊断不可执行。继续扫描别的窗口会降低证据价值；既有输出
诊断、原文机制依据、实际无BN/buffer的A12模型和可接受增量成本，足以支持一次
可证伪的正式训练，但不构成收益保证。A23从seed42随机初始化，保留A12训练设置，
每个epoch只用最近至多五轮原参数的均值进行完整验证和原规则选优；均值不回写学生。
窗口5、早期1..e的语义事前固定，不搜索EMA decay、窗口或学习率。原始参数全程保留。
模型结构未变，最终是同一均值参数checkpoint的单次forward，不是分数ensemble。
这是一项本地参数平均变体，不宣称复现原SWA/EMA或TMLR的完整方法。
优先执行的A24已完成；A23训练、独立验证审计、预登记末段诊断及最终决定也已完成。
两项均未晋升。A23选中epoch27的固定分组测试及配对已完成，不以测试结果改变验证决定。

## 本批验证结论与下一步

A23相对本run fresh A12改善Top-1/5与MRR，但Top-10/20退步超过原容差，最终不晋升。
同一选中checkpoint的五项指标、完整计数、实际成本和最终决定集中在[A23卡](../attempt_23.md)。
预登记末段epoch28–32相邻Top-1命中翻转总数由raw的7,846降至mean的2,160，减少72.47%；
各末段mean的五项指标均高于对应raw。主代理由NPZ独立复算指标和翻转，独立CPU复核
另核对十份完整分数、query/index、权重绑定和相同选优文件，均一致。逐轮轨迹只引用
run内`terminal_diagnostic_r1/summary.json`、`terminal_rank_comparison.npz`与`raw_validation/`；
复核及冻结决定位于外部项目根`audits/optimization_a23_decision_20260914/`。

这支持G1的末段平滑预测，但不足以解释选中epoch27的因果收益；末段28–32与选中权重
来源23–27不是同一窗口。更稳定也没有消除相对parent的排名取舍，故削弱“该配方能整体
改善检索”的预测，停止本配方，不扫描窗口或EMA decay。一次本地变体不能判定SWA/EMA
原方法普遍有效或无效。A24的子集专门训练也未改善同query验证，不能推出条件建模无效。

本批两项正式模型名额已用完；A12仍为完整协议incumbent。G5已复用train/val工件完成
A13/fresh A04条件迁移及同身份、同候选的重复测量诊断；结果与剩余混杂见上节。
它与原文机制依据共同支持另授权的A26，不重开本批名额。
A25也继续延后，不能因已有实现或测试子集得分启动。当前固定测试用于描述全部群体，
不参与这些诊断方向的超参数和模型选择；反复使用验证集及单seed边界保留。

2026-09-14用户在条件输入讨论后明确另授权一次[A26](../attempt_26.md)：以A12完整
配方为对照，在全局谱图表示处联合adduct与CE编码。该新增授权不重开A23/A24批次或
解锁其他候选；正式训练前仍须完成字段语义、缺失规则、初始化与全部输入路径的预检。
其依据是MSAlign同类双塔的直接元数据消融和本地明确的输入缺口；A13失败及来源/划分
差异仍为反证，不能把未使用字段视为收益证明。G5诊断用于解释与反证，不以test选择
融合或CE处理方式；A26的实际运行状态、初始化回执与工件集中维护于实验卡。

每项正式尝试仍须先写attempts对应行和实验卡，明确从随机初始化还是续训、唯一主要
改动、均值/原始参数各自用途、同一选中checkpoint、预期现象与反证、完整计数、成本
及fresh parent。数据/cache/权重/日志留在外部项目根；遵守GPU池与每卡项目任务上限。
完整模型结论必须来自正式训练与完成审计；测试仅在配置和模型选择冻结后进行。
论文PDF及来源SHA保存在`/data1/zyl/papers/`，本次下载清单为
`h2_loss_coupling_primary_sources_20260913.source.json`，不把下载完成当作代码复现。

## 谱图预训练的后续诊断计划

2026-09-15用户提出将谱图预训练纳入后续计划，并指出旧权重可能需要重训。
状态为**G6完整CPU输入已完成，恢复队列正自动等待GPU；未派发新的正式模型尝试**。A12及A26采用随机初始化；
当前A26的实际`initialization_receipt.json`记录未加载parent或谱图预训练权重。

已有证据分成两类：

- 历史权重的[D23来源审查](massspecgym_optimization.md#d23现存预训练权重与gnps缓存的来源审查)
  发现裸参数可以严格加载原谱图结构，但缺少完整训练来源与构建指纹。当前GNPS缓存
  与MassSpecGym验证/测试身份有交集，不能原样引入；这不证明历史checkpoint实际用过
  这些交集样本。恢复旧权重必须先补齐来源，单凭参数形状匹配不够。
- [A20](../attempt_20.md)已经在完整194,119条当前训练谱上，以不变的SpecEmbedding
  谱图结构完成50轮监督对比预训练，再用A12配方训练双塔；最终五项验证指标均退步，
  未晋升。预训练`model.pth`仍保留，本次重新计算SHA与其训练完成回执、预训练审计、
  下游`alignment_selection.json`一致；完成审计、决定与下游选中checkpoint的绑定也一致。
  具体结果和原始路径只维护于A20卡，不把“当前最佳不用预训练”写成“从未做过预训练”。

下一步先区分两个尚未证实的解释：同结构谱图对比目标未提供可迁移的检索特征；或
已有特征在A12直接全塔联合优化的迁移过程中未被有效利用。A20只改变初始化，未启用
legacy冻结stage1或谱图学习率除10；这一事实允许研究迁移过程，但不能证明冻结或
降低学习率会更好，也不能把最终退步直接归因于遗忘、过拟合或抹去CE信息。

低成本检查优先复用A20的预训练权重、原始训练轨迹、已保存下游权重及D29配对索引，
先清点可用中间工件，缺失时记录缺口，不为补齐诊断重新训练。固定训练/验证query及
测量条件分组后，检查预训练表示是否存在明显退化，以及同结构跨测量相似性和
不同结构区分度能否迁移到验证；这些表征统计只作机制诊断，不能代替分子检索结果。
只有存在绑定可靠的前后权重时才检查迁移期间的表示变化；权重距离或loss下降也不单独
证明遗忘或收益。不得用已经完成的test分组成绩挑选预训练目标、轮数或迁移策略。

若诊断和重新核验的直接相关原论文支持一个区别于A20的新假设，再预登记单一受控
尝试，写清随机对照、固定已审计parent、迁移方式、反证条件、完整计数及成本。
仅改变迁移方式时优先复用来源已审计的A20预训练权重；改变预训练目标或输入构造时
重新预训练并建立独立指纹，不复用失效缓存。正式谱图预训练结构和现有划分保持不变；
外部训练数据或来源不明权重不在本计划内。尚无新机制的收益证据，因此不重复A20配方、
扫描超参数或新增训练队列；当前A26与其完成后的固定分组评价继续按原计划推进。

### G6：固定权重的谱图表示与投影头诊断

工件清点已完成，原回执归档于
`/data1/zyl/SpecEmbedding/audits/spectrum_transfer_20260915/inventory/archive.json`。
预训练仅保留最终epoch50，没有epoch1–49权重；下游保留部分历史候选，但文件存在、
本次新算SHA并不等于已绑定原完成审计。首次诊断固定三个可靠终点：A20预训练epoch50、
A20下游选中epoch16、A12选中epoch22。预训练权重同时是A20下游的初始化状态。
不为凑齐时间点换用较晚候选，不据这三个终点推断早期遗忘发生的时刻。

代码路径中，原谱图Transformer的masked mean为`h`，经过原`_decoder`及输出激活得到
`z`，双塔随后才经过`spec_proj`与归一化。G6用只读hook在同一次前向中保存`h/z`，
保留预训练结构与全部权重，不拟合probe、不更新参数。分别使用完整train194,119与
既定排除后的val19,423，无增强、无test；同一token序列、原始query顺序与元数据用于
三个模型。统计范数、零范数、特征方差和协方差有效秩；固定同split下一条同二维身份
谱为正配对，同加合物、不同身份且母离子m/z最近的谱为负配对，并列取原始query顺序。
单例仍计入全量表示统计，不能配对的数量单列；按原始CE已知/缺失与加合物交叉报告。
这是谱图重复测量区分诊断，与Mass分子候选检索的分母和任务不同。

机制依据来自[SimCLR v3](https://arxiv.org/abs/2002.05709v3) §4.2、Figure8/Table3：
其视觉实验中投影前表示的下游任务表现优于投影后表示；这不能证明当前谱图头有害。
[SimCLRv2](https://proceedings.neurips.cc/paper/2020/hash/fcbc95ccdd551da181207c0c1400c655-Abstract.html)
§3、Figure5显示保留部分投影头有时更好，反对一律丢弃投影头；
[官方代码](https://github.com/google-research/simclr/tree/383d4143fd8cf7879ae10f1046a9baeb753ff438)
的`ft_proj_selector`明确控制迁移位置。本地原文PDF和代码来源清单分别存于
`/data1/zyl/papers/2002.05709v3_SimCLR.pdf`、`SimCLRv2_NeurIPS2020.pdf`及
`simclr_projection_source_20260915.json`；这些工作采用视觉数据、预训练与分类微调，
没有隔离证明MassSpecGym双塔检索收益。

预登记判别：若预训练`h/z`在验证上都缺少同结构区分度，单纯保护旧特征的依据减弱；
若`h`有区分度而`z`明显较弱，才进一步评估投影头迁移假设；若初始化有区分度而
下游终点下降，只支持进一步区分目标错配与迁移变化，不直接判定灾难性遗忘。
有效秩高低、谱间margin和固定权重差异均不能代替正式检索收益。

实现与实际CPU严格加载核验完成；GPU准入已实际派发，编码入口的CUDA统计初始化
顺序错误已修复，r2恢复流程运行中，尚无完整表示诊断或新增正式训练。新输出、runtime和
固定源码独立；GPU编码接入现有显存准入（10,000 MiB、利用率仅记录、30秒/120秒及
最终复查），先使用物理GPU1以保持A26占用GPU0时每卡一个项目阶段。每个后续GPU
阶段重新准入；失败保留工件并停止，不自动覆盖重试。全量`h/z`三状态约2.6 GB，
实际GPU时间、显存和CPU成本随执行回执记录，不作提速或检索收益承诺。

当前固定源码为`/data1/zyl/repos/SpecEmbedding-g6-transfer-r2-20260915/`，commit `a01615f`；
相关测试58通过、1项可选tmux集成跳过，Ruff、compileall与diff检查通过；编排的顺序、
逐GPU阶段准入、失败停止和永久单次锁经独立合成验证。只读CPU加载还核验三个模型
与实际数据/tokenizer绑定且未初始化CUDA；实现核验不代表诊断或实验完成。

实际工件根为`/data1/zyl/SpecEmbedding/audits/spectrum_transfer_20260915/`：
`dispatch_r2/request.json`保存当前精确命令、配置与输入SHA，`dispatch_r2/recovery_plan.json`
和`preflight.json`记录恢复理由与核验，`submission.json`仅记录tmux提交；真实阶段/退出码查看
`controller_r2/controller_status.json`、`controller_r2/stages/`与`controller_r2/logs/`，
GPU等待日志为`controller_r2/controller.log`。原`inputs/prepare_manifest.json`记录完整
194,119/19,423条输入与8个文件的哈希，已独立复核。准备manifest严格绑定源码路径与SHA，
因此r2在新源码下重新准备完整输入到`r2/inputs/`，不修改旧manifest或绕过绑定。
后续`r2/encoded/`与`r2/summary/`保存三模型表示和诊断
统计；尚未生成的工件不是完成证据。当前独立socket为
`/data1/zyl/SpecEmbedding/rt/g6_r2.sock`，runtime位于同级`g6_r2/`。
两次基础设施失败均保留：初次`queue.py`命名遮蔽标准库；r1自动准入后，在模型移至CUDA前
重置allocator统计失败，未生成编码结果。对应原进程均已核验退出，旧源码、目录、日志和锁
不删除。r2继续使用同一控制器字节及`g6_runner.py`命名，仅以新源码修正CUDA初始化顺序；
原因与验证集中于原`recovery_plan.json`和当前`dispatch_r2/recovery_plan.json`，不记为模型失败。
流程直接复用`gpu_pool.wait_for_any_gpu`，不叠加外部tmux派发监测器；后续任务需先确认
本流程GPU阶段/进程终态，不能因显存仍有余量就与其占用同一卡。
