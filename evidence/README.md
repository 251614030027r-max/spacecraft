# 证据目录索引

本目录只放已执行实验的事实证据（读出、判定、清单、汇总）。模型 ZIP 与大量原始回合文件不入库，只登记 SHA-256。工作树只保留当前论文与工程核验需要的目录；其余都从历史提交原样取回（下表）。

## 当前（工作树中）

| 目录 | 内容 | 用途 |
|---|---|---|
| `R3_FORMAL/` | 第三轮正式实验：读出、配对、学习曲线、转速曲线、鲁棒性、逐 0.1 s 案例轨迹、训练日志 | 论文第 V 节（`docs/paper/facts/08`） |
| `R2_EQUIV/` | 第二轮协调与第一稿 ECC_LE 执行逐位一致的核验 | 工程核验 |
| `CLEANUP_EQUIV/` | 2026-11-12 工程收尾的逐位等价核验 | 工程核验（`CLAUDE.md` 指定的等价检验平台） |
| `SPEEDUP_20261113/` | 不改结果的提速改动的逐位核验 | 工程核验 |


## 已移出工作树（按需取回）

| 日期 | 内容 | 取回 | 清单 |
|---|---|---|---|
| 2026-11-30 | 第二轮正式实验与补充资产（`R2_FORMAL`、`R2_ASSETS`；论文已切换到第三轮） | `git checkout 078389b7 -- <路径>` | `docs/archive/PATH_MAP_20261129.csv` |
| 2026-11-29 | 第一稿 / 第一轮证据（`FORMAL`、`PAPER_READOUT`、`PAPER_FIGS`、`final_pretest` 等 11 个目录与 `experiments/paper_readout.py`）；第三轮开发证据（`R3_DEV`、`R3_DEV_A`、`R3_DIAG`–`R3_DIAG4`，判定都在 `docs/final_method/ROUND3.md`） | `git checkout d2b021ce -- <路径>` | `docs/archive/PATH_MAP_20261129.csv` |
| 2026-11-19 | 开发期证据 27 个目录（调节器、ECC_DEV、U2 / U2C、T2.7–T2.19） | `git checkout c15ece12 -- <路径>` | `docs/archive/PATH_MAP_20261119.csv` |
| 2026-11-12 | 早期 T2、T1、F01 / V3 线与开题图 | `git checkout fcd8d2ee -- <路径>` | `docs/archive/PATH_MAP_20261112.csv` |

第一稿的代码与模型只在科学 `72a8d41` 上可用；第一稿结果的事实稿在 `docs/archive/facts/`。
