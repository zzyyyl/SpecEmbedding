# SpecEmbedding 增量组会汇报 · 2026-10-28

> 相对上次汇报 `5f2de01`；科学记录快照 `a61fa36`。13页主报告＋2页附录。

## 01 SpecEmbedding：新机制验证与优化收敛

本次仅汇报5f2de01（2026-09-16）之后新增或新完成的证据。此前的数据泄露修复、A01–A32训练经过、A12形成过程、simulation专项和评价框架不重复展开。状态核验日期2026-10-28；科学记录基准a61fa36。

- 上次汇报：`git:5f2de01:docs/meetings/2026-09-16/content.md`
- a33_final：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/final_completion_audit_01.json`
- a35_final：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/grouped_final_evidence_manifest_01.json`

## 02 三项新机制均未晋升，新增证据缩小了搜索范围

“4组”表示A32/A33/A34/A35四个模型的补测任务组，并非只有4次预测。每组报告Mass与Formula-conditioned完整test，并使用同批/已核验同evaluator的A12对照。三项新模型指A33-A35，均以全量194119训练和19423有效验证为主协议。

- a32_acceptance：`/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/acceptance.json`
- a33_final：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/final_completion_audit_01.json`
- a34_decision：`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/metadata/decision.json`
- a35_final：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/grouped_final_evidence_manifest_01.json`

## 03 D2：A32 没有更接近完整验证池的教师分布

新增完成D2，非重复报告上次A32训练成绩。均值A12=.052991、A31=.092049、A32=.099079；中位数分别.047634/.081501/.085515。A32相对fresh A12 Top-1获得1043、丢失1018，仅净增25；教师与A12均命中的2780条中学生仍丢672。A12占教师一半，采样/增强视图不同，不能把固定全池KL与逐轮采样训练KD直接比较，也不能确定原因是容量、校准或增强。该证据削弱充分传递教师分布的解释；不据此自动增加KD权重或宽度。CPU8.34秒，无新模型推理。

- d2：`/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/d2_transfer/summary.json`

## 04 D3：没有出现“关系更好、尺度更差”的预登记现象

E=mean((z_student-z_teacher)^2)/2=1-rho；尺度误差=abs(log(sigma_student/sigma_teacher))。这里均为全19423条均值，非检索指标；中位数在原工件。预登记要求：关系改善而尺度失配加重才支持优先S1；实际均值差E−.000229、尺度−.028835，中位数也均下降，因此未触发。相对A12，A32关系更差而尺度更近。不能由此否定原论文，也不能把二阶描述量替代Top1/MRR。不扫描温度。

- d3：`/data1/zyl/SpecEmbedding/audits/a31_a32_20260916/d3_scale/summary.json`

## 05 A32 新增补测：Mass 前列改善，Formula 与深层仍有取舍

此前汇报只含A32验证结果，明确补测尚未完成。本页仅新增补测：Mass完整R1 16.4844%、R5 38.9895%、R20 64.8268%、MRR .280160；Formula R1 12.3491%、R5 30.0353%、R20 55.5138%、MRR .217729。Mass simulation组与补集R1均提高，Formula两组R1均下降。两类失败0、目标/可编码候选覆盖100%，Mass源候选有31个query加权图资格排除条目。不用test重新晋升或选参数。

- a32_test：`/data1/zyl/SpecEmbedding/evaluations/grouped_a32_20260916/report/metrics.json`
- a32_pair：`/data1/zyl/SpecEmbedding/evaluations/grouped_a32_20260916/a12_vs_a32_compare/paired_changes.json`
- a32_acceptance：`/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/acceptance.json`

## 06 A33：换成小型 Graphormer，未缓解本次检索瓶颈

A33 epoch29/34轮，selectedTop1=.133553，freshA12=.173815，MRR .236454 vs .293079；五项均退步。低覆盖组Top1/MRR delta−7.3092pp/−.108245，高覆盖−7.0726pp/−.100871，低减高−.2366pp/−.007374。20层覆盖8911query，2130身份；不是任意test挑组。分子塔参数304584→864344，完整模型9046985→9606745，非参数匹配消融。Graphormer原文/GLACIER只提供机制参考，碎片预测与本地双塔不同；退步不能解释为所有全局注意力无效。正式训练分块保留逻辑batch、负例和完整损失，分块会改变dropout轨迹。

- a33_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/validation_decision_01.json`
- a33_mechanism：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/mechanism_02/receipt.json`
- a33_final：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/final_completion_audit_01.json`

## 07 A34：显式峰对质量差偏置，目标区分间隔反而下降

A34 epoch5/10轮；Top1 11.321629% vs freshA12 17.474129%，MRR .216708 vs .293773，五指标全退步。固定raw cosine尺度下目标相对最强错误候选margin变化均值−.01444058、中位数−.00762165；未出现预登记margin和parent命中保留改善。参考Pairwise Attention JPR2025 Eq3–11，原任务为肽段de novo，与小分子结构/标签/规模不同。本地适配失败不等于原论文机制普遍无效。固定token100、原输入/训练与双塔边界，不同时叠加其他模块。

- a34_audit：`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/completion_validation_01/receipt.json`
- a34_diag：`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/paired_selected_diagnostic_01/summary.json`
- a34_decision：`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/metadata/decision.json`

## 08 A35：独立 CE 输入已落地，但未改善整体检索

仅CE输入，无adduct/instrument特征，A12无CE。借鉴MSAlign arXiv2605.19752v2附录B.3与固定官方编码器，论文含冻结外部编码器、adduct及其他协议，不能把整套成绩归因CE64。known-zero不同missing。新增projection列零初始化、独立随机流，保持起始A12函数；从头训练seed42非parent续训。固定权重中位数30替换已知CE后，known组R1−.0903pp、MRR−.001386；但两臂fresh编码导致未知组69rank变化（最大score差3.58e-7），不能把全部差异归因为CE。完整公式与来源见集中研究记录，非完整MSAlign复现。

- a35_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/validation_decision_01.json`
- a35_ce_audit：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/ce_sensitivity_cpu_audit_01/audit.json`

## 09 三项新机制相对各自 fresh A12 均未通过整体规则

完整选中Top1/5/10/20/MRR在附录14，三个freshA12有细微推理数值差异，不能用某一次baseline替代全部。原晋升规则未改：至少一Topk增益>.002，且各Topk和MRR均无>.002退步。A33/A34五指标退步，A35的Top1/10/20/MRR超容差退步。训练轮数分别34/10/21；所有正式query每轮194119，完整val19423。单seed、不主张显著性或SOTA。

- a33_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/validation_decision_01.json`
- a34_audit：`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/completion_validation_01/receipt.json`
- a35_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/validation_decision_01.json`

## 10 A35 完整 test：Top-5 的局部收益未转化为 Top-1 / MRR

完整test预测四项、四独立CPU审计、两summary及配对比较完成。A35 MassR1 delta−.450pp、R5 +1.003pp、R20−.336pp、MRR−.001194；FormulaR1−.484pp、R5−.188pp、R20−1.333pp、MRR−.005476。所有query保留且缺失CE不自动失败；target100%、eligible候选预测100%，Mass源候选4,457,058中31不可图构造，源覆盖99.999304%，Formula 2,909,859全部可编码。测试只报告，不改变验证决定。

- a35_test：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/summary_A35_02/metrics.json`
- a35_base_test：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/summary_A12_02/metrics.json`
- a35_pair：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/compare_A12_to_A35_02/paired_changes.json`
- a35_final：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/grouped_final_evidence_manifest_01.json`

## 11 A35 的条件组收益与退步并存，不能只看小组增益

互斥CE×adduct四组9957+205+4109+3285=17556，无重复遗漏。simTrue9954/False7602均保留。simFalse MassR1−1.381pp、MRR+.001454；FormulaR1−.303pp、MRR−.003635。已知Na组仅205，描述性改善不能说明普遍收益。instrumentmissing409、Orbitrap14723、QTOF2424均在完整源表中，没因为不利而删组。原始CE vs实际输入分别记录，无GLACIER填补。分组混杂分子组成/仪器/候选，不作CE/adduct因果；不从test挑下一CE策略。

- a35_pair：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/compare_A12_to_A35_02/paired_changes.json`
- a35_test：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/summary_A35_02/metrics.json`
- a35_base_test：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/summary_A12_02/metrics.json`

## 12 OOM 后已能受保护完成训练，但 Graphormer 成本仍高

不是按每轮或同训练轮数的速度排行榜。A33最终r3 40.53h包括完整验证/保存和guard阶段，另有此前中断28.26h不混入；A34和A35guard约1.72/3.53h，准备、独立审计、test另计，三者阶段统计并非部署latency。RSS保守进程树求和可能重复共享页，PSS低频不是瞬时峰值，CUDA为本进程allocator不是整卡。A33 RAM适配为worker0、按图数/节点对预算分块、磁盘有界关系缓存，不删训练query或负例。无管理员保护覆盖受管进程、PID身份、失联和终态清理，仍有采样突增/共享映射/文件缓存/驱动覆盖缺口。当前按已验收单卡规则，不声称已恢复双卡并发。

- a33_cost：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/training_cost_summary_01.json`
- a34_guard：`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/formal_alignment42_guard_03/receipt.json`
- a35_cost：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/completed_training_resources_01.json`
- 内存保护方案：`/home/zyl/MYPROS/SpecEmbedding/docs/unprivileged_memory_protection_zh.md`
- A34实际成本：`/home/zyl/MYPROS/SpecEmbedding/attempt_34.md`

## 13 下一步先补足训练 / 验证证据，再决定是否新增尝试

这是建议而非声称新实验已经计划完成或启动。本次未运行任何训练或test调参。D2/D3不支持直接加大KL或优先标准化；A33不支持原配置更大Graphormer，A34不支持无新证据的峰对参数扫描，A35不追加CE尺度/维度扫描。不由test小组增益来设计设置。若新方向需不同训练范围、外部数据/权重、reranker或生成路径，应另行讨论研究边界。

- 研究队列：`/home/zyl/MYPROS/SpecEmbedding/analysis/research_queue_20260916.md`
- 跨领域机制筛选：`/home/zyl/MYPROS/SpecEmbedding/analysis/cross_domain_research_20260916.md`
- a33_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/validation_decision_01.json`
- a35_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/validation_decision_01.json`

## 14 附录：各次 fresh parent 与同一选中权重的完整验证指标

原始selected_checkpoint SHA与选优epoch、完整轨迹见evidence.json。A33 epoch29、A34 epoch5、A35 epoch16；各行来自同一checkpoint，不拼不同epoch最好值。差异按当次parent计算，不能借旧A12指标挑有利变化。

- a33_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/validation_decision_01.json`
- a34_audit：`/data1/zyl/SpecEmbedding/audits/optimization_a34_pairwise_attention_20261014/completion_validation_01/receipt.json`
- a35_decision：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/validation_decision_01.json`

## 15 附录：四组补测均完成，完整表与逐查询工件可追溯

各次evaluator/推理批量存在差异，这些是同次模型—parent配对变化，不将模型绝对分数跨run排序。A34/A33对应parenttest Mass15.5275%、Formula12.8161%，A35 fresh Formula12.8389%，A32自己的parent见原比较。目标覆盖和合格候选预测覆盖均100%；Mass31个图资格排除条目单列源覆盖。原始CE缺失7394、仪器缺失409，均保留不自动失败。完整表及原始证据路径见README和evidence.json；15页备注逐页绑定来源。

- a32_acceptance：`/data1/zyl/SpecEmbedding/audits/grouped_a32_20260916/independent_review/acceptance.json`
- a32_pair：`/data1/zyl/SpecEmbedding/evaluations/grouped_a32_20260916/a12_vs_a32_compare/paired_changes.json`
- a33_final：`/data1/zyl/SpecEmbedding/audits/optimization_a33_formal_20261020/restart_after_pidfd_fix_20261022/final_completion_audit_01.json`
- a34_decision：`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/metadata/decision.json`
- a34_test：`/data1/zyl/SpecEmbedding/evaluations/grouped_a34_final_20261016/summaries/A34/metrics.json`
- a35_final：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/grouped_final_evidence_manifest_01.json`
- a35_pair：`/data1/zyl/SpecEmbedding/audits/optimization_a35_ce_v2_20261024/grouped_test_final/compare_A12_to_A35_02/paired_changes.json`
