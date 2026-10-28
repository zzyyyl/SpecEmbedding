# SpecEmbedding 增量组会汇报（2026-10-28）

- [可编辑 PowerPoint](specembedding_meeting_2026-10-28.pptx)
- [PDF 阅读版](specembedding_meeting_2026-10-28.pdf)
- [全页缩略图](preview/contact-sheet.png)
- [逐页讲稿及证据入口](content.md)
- [固定内容数据](content.json)
- [原始证据指纹及页码映射](evidence.json)
- [生成验收](validation.json)与[主代理复核](root_review.json)

15 页：13 页主报告＋2 页数据附录，建议汇报约 15 分钟。
文本、表格、流程节点及柱形为原生 PowerPoint 对象，可以编辑。

## 相对上次汇报新增了什么

上次为提交 `5f2de01` 的 2026-09-16 汇报。本次科学记录快照为 `a61fa36`，
内容及原始工件于 2026-10-28 只读核验，不代表实时任务监控。

本次仅汇报新增或此前尚未完成的证据：

- A32 的完整验证教师传递诊断 D2、尺度/关系诊断 D3，以及冻结后的完整分组测试。
- A33 小型 Graphormer 分子塔、A34 峰对质量差偏置、A35 独立 CE 输入的正式结果与审计。
- OOM 后的无管理员内存保护、完整阶段资源验收及最终实际成本。
- 新证据对下一步训练优先级的影响；建议不等同于已登记或启动的新实验。

不重复上次已经报告的数据泄露修复、A01–A32 训练经过、A12 形成过程、simulation
专项及 C1 固定集成结果。A12 数值仅作新尝试必需的配对对照。

## 科学口径

除明确标注外，模型优化为 MassSpecGym v1.5、seed42、完整训练 194,119 条、有效验证
19,423 条的 Mass 检索。各次使用当次重新编码的 fresh A12，不将不同运行中的微小
数值差异当作模型提升，不用不同 evaluator 的绝对分数混排榜单。

每项验证指标均来自既定规则选中的同一 checkpoint。测试先冻结选择，再报告完整
17,556 条及全部固定条件组，不据测试子集选择模型、CE 策略或参数。
Formula 是已知分子式条件检索；碰撞能量 CE 与候选交叉熵不是同一概念。
单 seed、反复验证选模、测量条件分组的混杂均保留；不宣称显著性或 SOTA。

本次三项新模型均未晋升，保留 A12。部分 Top-k 或条件组改善不替代整体晋升规则。
无管理员资源保护不等价于 cgroup 整组 RAM 硬上限；RSS、PSS、显存 allocator 与整卡
占用的口径不同。正式成功运行与早期失败、排队及最终审计成本不混算。

## 构建

使用系统 Python 3、Pillow、LibreOffice、Poppler 和 Noto Sans CJK SC；无需安装
python-pptx，不修改训练环境。生成器只复用上次汇报的固定 OOXML helper，校验其
SHA-256，不调用会追加旧尝试附录的 normaliser。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python docs/meetings/2026-10-28/build_deck.py
```

验收包括 PPTX ZIP/XML、关系与页序、PPT/PDF 均为 15 页、文本布局估计、PDF 实际
文字边界，以及全部页面渲染与主代理视觉复核。`evidence.json` 固定原始工件 SHA-256；
完整原始排名和轨迹保留在外部实验目录，本次不运行模型、重编码或新测试探索。
