# SpecEmbedding 组会汇报（2026-09-16）

- [可编辑 PowerPoint](specembedding_meeting_2026-09-16.pptx)
- [PDF 阅读版](specembedding_meeting_2026-09-16.pdf)
- [详细内容与证据提纲](content.md)
- [生成脚本](build_deck.py)
- [生成验收回执](validation.json)

26 页，含 A01–A32 尝试附录；建议主报告约 20 分钟，附录用于讨论。
文本、表格单元格、柱形和流程节点均为原生可编辑对象，不是整页截图。

## 报告范围

从 2026 年 7 月的输入重叠审计与 overlap-clean 修复开始，分别说明
9 月的旧候选表示捷径、v1.5 数据与图编码修复，以及历史 GNPS 预训练缓存的身份重叠风险。
随后汇报自然候选监督、模型结构与负例等受控尝试、simulation 专项、条件分组测试和 A32 蒸馏。

实验状态采用 **2026-09-16 22:30（北京时间）核验快照**；科学记录基准为 `54db762`。
A12 是既定整体晋升规则下保留的模型，不代表所有尝试中的最高 Top-1。
A32 已完成验证审计并决定不晋升；该快照尚无其完整分组测试汇总。
报告不会随后台任务进展自动更新。

除明确标注外，优化指标为 seed42、完整有效验证集 19,423 条的 Mass 检索；
A24 为 9,728 条 simulation 验证；分组测试保留全部官方 test 17,556 条。
旧缓存 exact-target-SMILES、当前二维身份评价、外部方法执行协议不能直接混排。
候选交叉熵与碰撞能量均常缩写为 CE，报告按上下文分别注明；A12 不输入碰撞能量。
单 seed 与反复使用验证集选模的限制保留，不宣称 SOTA 或统计显著性。

## 证据入口

正文采用结论与图表，细节保存在 PPT 备注、内容提纲及以下原始入口。
外部实验根为 `/data1/zyl/SpecEmbedding/`。

- 7 月输入重叠：Git `9681055^`、`9681055` 的 `docs/project_memory_zh.md`；
  仓库下 `checkpoints_rerank/d4c1f70_massspecgym_nopretrain_topk40_input_overlap_sensitivity/`
  与 `checkpoints_rerank/a2280d2_massspecgym_nopretrain_valoverlapclean_topk40_multiseed/`。
- [分子表示捷径报告](../../massspecgym_data_leakage_report_zh.md)；
  外部 `audits/v15_regression_20260909/`。
- [InChI 修复](../../../analysis/massspecgym_v15_inchi_fix.md)；
  外部 `audits/massspecgym_v15_inchi_fix_20260907_topk256/data/dataset_manifest.json`。
- [全部尝试](../../../attempts.md)及各实验卡；
  [GNPS 来源审计 D23](../../../analysis/massspecgym_optimization.md#d23现存预训练权重与gnps缓存的来源审查)。
- A12：外部 `audits/optimization_a12_a13_decisions_20260911/decision.json`。
- [分组评价汇总](../../../analysis/grouped_test_evaluation_v15_20260912.md)；
  外部 `evaluations/grouped_a12_a26_20260915/a12/report/metrics.json`。
- C1：外部 `audits/c1_complementarity_20260916/result/report.json`。
- A32：外部 `audits/optimization_a32_distillation_20260916/decision.json`。
- [下一步研究登记](../../../analysis/research_queue_20260916.md)。

## 构建与验证

依赖 Python 3、LibreOffice、Poppler（`pdfinfo`、`pdftoppm`）及 Noto Sans CJK SC 字体。
不需要安装 python-pptx，也不修改训练 Conda 环境。
在本目录执行：

```bash
python build_deck.py --content content.md --out-dir . --min-slides 24 --max-slides 26
```

脚本同时读取仓库的尝试索引构建附录；复现本次快照应使用本次提交的完整仓库版本，
不能用后来变化的 `attempts.md` 混合重建旧报告。
LibreOffice 使用独立临时 profile；若沙箱禁止其运行时访问，需在允许的主机环境转换，
不应修改共享桌面或实验配置。

验收包含 PPTX ZIP/XML 完整性、幻灯片关系顺序、PDF 页数及文本布局估计；
另进行 PDF 实际渲染、逐页缩略图检查和关键图表/附录放大复核。
布局估计只是辅助检查，不能代替渲染检查。
生成器通过目标 Ruff 和 Python 编译检查，提交前执行 `git diff --check`。
本次仅制作内部汇报，不修改模型、训练配置、实验队列或论文。
