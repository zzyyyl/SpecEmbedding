# A11：下游谱图塔的可学习注意力汇聚

## 状态与决定

状态：**延后，未训练；暂无最终结果**。缺少均值汇聚导致检索错误的本地证据，保持延后。
独立组件与正式接入已准备，旧CPU接续队列已停止；锁、状态与原始工件保留，未创建模型运行。
输入或实现检查不算失败模型，也不作为恢复训练的收益证据。

## 假设

将谱图Transformer输出的等权均值改为可学习加权均值，可能更好地汇聚有判别力的峰表示。
已有self-attention能传播峰信息，不能据均值汇聚断言瓶颈；不预设提升幅度。

## 依据与固定定义

保持延后的理由：集合汇聚文献证明方法可行，D17输入敏感性未定位到均值汇聚
造成检索错误；当前Transformer已经交换峰信息。512个参数只说明组件小，正式尝试仍需
完整训练及逐轮验证，不能因实现就绪消耗一整轮预算。恢复条件是获得汇聚与错误关联的
本地诊断或相近协议的隔离消融证据，并重新绑定已审计parent；以下旧链式依赖为历史方案。

当前`SiameseModel.forward`在屏蔽padding后，对有效token取均值，再执行原decoder。
[Set Transformer原文](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf)讨论用学习查询
汇聚集合表示，其[补充材料Lemma 1](https://proceedings.mlr.press/v97/lee19d/lee19d-supp.pdf)
说明零查询的点积softmax注意力可表示均值；[Attention-based MIL](https://proceedings.mlr.press/v80/ilse18a.html)
也研究可学习加权聚合。这里只借鉴集合汇聚思路，不复现完整PMA、多头网络或MIL分类器，
不把其它任务的成绩作为质谱检索证据。D17的输入敏感性结果支持继续研究谱图表示，不能
证明汇聚方式有因果收益；A07未晋升也不证明所有谱图改动无效。

固定Transformer后的有效token表示为h_i，维度D；仅新增一个D维可学习向量u：

`score_i = dot(u, LayerNorm(h_i; affine=False, eps=1e-5)) / sqrt(D)`；
对有效token做softmax得到a_i，`pooled = sum_i(a_i * h_i)`，随后保持原decoder、activation
和投影头。LayerNorm只用于计算权重，汇聚的value仍是原h_i。padding权重严格为零；
保留既有母离子token及角色，不额外增加真值分子式、元数据、位置编码或查询—候选交互。

u初始化为全零，不新增随机初始化操作；数学上的起点为原等权均值。浮点求和顺序可带来
舍入差异，须比较初始权重、RNG与数值容差，不能声称逐位等价。D=512时仅新增512个
参数，不增加token数量、Transformer层数或候选编码预算；实际显存及整轮耗时另行测量。
本轮不扫描多个查询头、池化温度、隐层宽度或归一化参数。

## Parent与继承范围

历史预案拟以A10链完成后唯一保留的incumbent为parent，A04条件预检未选定最终parent。
本轮仍延后；恢复时须重新绑定已审计parent和最终配置，不部署旧链或叠加未晋升设置。
从随机初始化训练，parent权重仅用于fresh完整验证比较；继承已晋升的GINE/指纹残差、
Q/K归一化、均匀或结构相似采样等设置，只增加上述下游谱图汇聚组件。

保持seed42、batch128、质量block32、学习率1e-4、CE16、100轮上限/patience5、原增强、
优化器、调度和余弦检索。MassSpecGym v1.5完整train194,119、有效val19,423，既定六条
排除与自然候选/二维正例协议保持；不用test选择设置，不提前扩seed矩阵。
SpecEmbedding预训练共享类及其结构保持原样，下游变体独立定义、显式构造并保存配置；
现存来源不足的旧预训练权重继续不准入。

## 缓存、实现与验收

tokenizer、图、Morgan与候选抽样构造均继承parent；来源指纹有效的固定输入缓存可复用。
若继承A10采样，必须保留其相似度缓存和独立重放绑定；若未晋升则不启用该采样。
学习表示随新权重重编码，不复用旧embedding。数据、缓存、临时文件和模型工件均放在
外部项目存储根；固定构造变化时失效重建对应缓存，不删除现有活跃任务引用的文件。

先核验组件初始均值、mask/峰排列不变性、有效峰与padding的梯度、训练/eval路径、两塔
原权重/RNG及严格保存重载；未知/不完整配置必须被正式入口拒绝。完成正式训练、baseline
重编码及独立完成审计接入后，执行真实全量输入条件预检，再绑定最终parent与新固定源码。
原A08/A09/A10源码、队列与派发锁不修改；正式运行继续显式CUDA、GPU0/1择一和逐阶段等待。

完整训练后重算全部验证排名、Top-1/5/10/20和MRR，核验样本数、选优/早停、权重关联及
资源成本。按原整体晋升标准决定保留，未晋升则在attempts.md加删除线；注意力权重至多
作为诊断，不能解释为独立的化学贡献或模型收益。SOTA同协议审计和最终稳定性仍单独完成。

## 统计文件与日志

外部项目根：`/data1/zyl/SpecEmbedding/`。未产生正式训练RUN、`alignment_selection.json`、
`baseline_validation/metrics.json`、`align_train.log`、`resources/`或模型完成审计/晋升决定。

| 内容 | 路径或状态 |
| --- | --- |
| A04条件全量CPU预检 | `audits/optimization_a11_conditional_a04_20260911/`；固定源码commit `54b00e8`，未绑定最终parent |
| 最终绑定与单次衔接组件 | `audits/optimization_a11_finalization_preparation_20260911/`、`audits/optimization_a11_successor_preparation_20260911/` |
| 旧队列与延后决定 | `audits/optimization_a11_successor_queue_20260911/priority_deferral_20260911.json`；原队列、锁及日志保留 |

实现检查覆盖初始均值、mask/梯度、排列、两塔RNG、合成更新与严格重载；历史检查环境及
夹具修正没有改变模型协议，原日志及回执由[阶段计划](docs/paper-change-plans/2026-09-07-MassSpecGym全量重训.md)集中索引。
不复述组件开发、每次检查数量、派发时间或进程经过。
