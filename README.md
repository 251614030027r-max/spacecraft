# ECC–RWG 论文审查资料

本分支是独立的 R4 审查快照。审阅定稿时，以作者提供的最新 PDF 和对应的 LaTeX 源码包为准。仓库内的 [LaTeX 源文件](docs/paper/latex/main.tex) 来自目前的 Git 稿件，可用于定位结构、符号和图表。正式结果以 R4 事实稿和证据为准。

| 用途 | 入口 |
| --- | --- |
| 核对论文方法、公式、参数、结果 | [事实稿 00–08](docs/paper/facts/README.md) · [R4 实验结果事实稿](docs/paper/facts/08_实验结果.md) |
| 核对主表、配对比较和真实训练曲线 | [正式交付](evidence/R4_FINAL/RESULT.md) · [主表](evidence/R4_FINAL/MAIN_TABLE.csv) · [配对统计](evidence/R4_FINAL/PAIRED.csv) · [训练曲线](evidence/R4_FINAL/TRAINING_CURVES_SUMMARY.csv) |
| 核对候选替换和飞行过程 | [候选记录](evidence/R4_FINAL/CANDIDATE_CASE.json) · [细轨迹](evidence/R4_FINAL/traj) |
| 核对已运行的配置及统计口径 | [解析后的正式配置](evidence/R4_FINAL/REGISTRY_RESOLVED.json) · [逐回合终点数据](evidence/R4_FINAL/EPISODES_LONG.csv) · [完整性检查](evidence/R4_FINAL/CHECK.json) |
| 核对实现 | [执行环境](env) · [控制与动力学](controllers) · [训练代码](train) · [实验入口](experiments/final.py) · [R4 读出](experiments/r4_readout.py) |

来源为科学代码 `f6db5d56`、R4 正式证据 `514c3640`、事实稿 `0441b2cd`。学术参考文献的 PDF 由作者另行提供。LaTeX 引用索引保留在 [refs.bib](docs/paper/latex/refs.bib)。
