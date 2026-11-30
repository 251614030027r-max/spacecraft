# 项目状态（上层维护；2026-11-19）

开发期（至 11-11）的完整状态表与执行书记录：[archive/PROJECT_STATE_20261111.md](archive/PROJECT_STATE_20261111.md)。

## 1. 当前状态（2026-11-19，第二轮）

| 项 | 状态 |
|---|---|
| 第一稿 | 完成：ECC_LE 251/288，论文数据 `evidence/PAPER_READOUT/`，代码 = 科学 `72a8d41` |
| 第二轮方向（用户 2026-11-19） | 正式组：ECC、无反馈（SAC–MPC）、无核心（关修正，附加归因）、TD3–MPC、MPC；副机制指 RWG（重定时评估开关、固定意图配对，学习闭环内消融可选；远场入口属于协调，不单独消融）；6000 步、3 种子、只用限时任务；最终模型只评估 6000 步；学习曲线用 TensorBoard；泛化蒙特卡洛最后再定 |
| 规格 | 科学 `docs/final_method/ROUND2.md`（清理、方法收敛、机会可达性势函数、开发检查判据），先于实现入库；实现与证据在科学 `3a8fc970` |
| 协作流程 | 快速通道（[WORKFLOW.md](WORKFLOW.md)）：开跑 `preflight`、交付 `pack`（本地与云端合并），不自制核验文件，执行书开跑前原地修改 |
| 清理 | 已完成：删去评价器输入 z（DEAD_ENDS D46）与经济任务；17 项观测；第一轮专用脚本删除；27 个开发期证据目录移出工作树（`c15ece12` 可取回） |
| 方法收敛 | 已完成：协调写成一个机会集加一条规则，与第一稿 ECC_LE 执行逐位一致（`evidence/R2_EQUIV/`，12/12 回合） |
| 奖励 | 已实现并直接采用：机会可达性势函数（引理 1 窗口 + 命题 1 经过时机 + 制动包络 + 期限）；不单独做开发验证（用户 2026-11-20） |
| 反馈机制 | 开发轮已交付并判定（2026-11-21，科学 `32128666`）：`ECC_FB` 472/576 对 `ECC` 472/576；同一模型改回最近规则 469，翻转 8 : 5；P、M 均未通过 → 正式 ECC 保持 `ECC`（DEAD_ENDS D47） |
| 正式实验 | 已交付并核查（科学 `36d443fb` 交付，上层核查 `3ad2dbd6`，`FORMAL.md` 第 9 节）：ECC 492/576 对 SAC–MPC 425/576，+11.6 [8.3, 15.1]；无核心 505/576（ECC 对无核心 −2.3 [−4.2, −0.3]）；RWG 重定时 +2.1、旋转引导 +20.3 |
| 下一步 | 论文初稿（写作窗口按审查 R1 上层核实版改稿）；补充资产 [RUN_R2_ASSETS](upper/run_orders/RUN_R2_ASSETS.md)（只评估：转速 / 期限 / 章动泛化、案例逐 0.1 s 重放、终端误差；规格 `FORMAL.md` 第 10 节，科学 `9cde45f1`，沙箱 178 passed）；初稿整理完后针对无核心做一轮修复实验（另写规格） |
| 运行中 | RUN_R2_ASSETS（用户 2026-11-24 授权） |

## 第三轮（拔高实验）用户诉求（2026-11-24 / 11-25，用户口述，上层整理）

**定位：** 第二轮论文一稿是底；第三轮是最后一次论文交付实验，跑完直接替换论文数据。可以开放改方法（含精简臃肿部分），开发可以多轮，正式只跑一次。

**必须解决：**
1. **反馈核心：** "去掉关键窗口修正"不能再优于完整方法。办法只有两条：修正改到真正有用，或去掉修正分支、简化方法（该基线随之消失）。不允许只删组。
2. **反馈增益到位：** ECC 对 SAC–MPC 的领先要足；开发轮设事先写定的判据，不达标不进正式。

**要拔高：**
3. **第三个创新点：** 重定时 / 鲁棒性合成"转速自适应的入口执行"方向；第二轮重定时只有 +2.1。高自旋的瓶颈在入口之后（入口丢失 44 → 128），以此为指标。
4. **高低自旋都要：** 方法生效但不能大量失败；评估用转速曲线，范围按物理意义定。
5. **总体捕获率：** 从方法层面提升（协调规则、训练 10k 步等）。

**约束：**
- 任务不改：初始距离、转速范围、期限、预算、推力、真值物理、安全判定。
- 执行层保守：改动所有方法共用，增益主要来自 ECC 自己的协调 / 反馈部分。
- 正式实验不做复杂归因：主线是方法对 SAC–MPC，外加 TD3–MPC、MPC 参照与必要检验。
- 容易被攻击的失败点（短期限、终端误差统计等）不进论文，也不必在正式轮评估；但不写超出证据的泛化表述。
- 训练 10k 步可接受，分几天跑。

**顺序：** 诊断（只评估、开发块初始条件、现有模型）→ 第三轮规格（用户确认）→ 开发轮（可多轮）→ 正式轮（新种子、新测试段）→ 读出沿用第二轮的表名与字段。

## 2. 执行书（方法线，按时间倒序）

| 状态 | 执行书 |
|---|---|
| 等开场指令 | [RUN_R3_FORMAL](upper/run_orders/RUN_R3_FORMAL.md)：第三轮正式实验（论文最终数据；`ROUND3.md` 第 5 节；科学 `3e1d3aa2`） |
| 等开场指令 | [RUN_LOCAL_ASSETS](upper/run_orders/RUN_LOCAL_ASSETS.md)：本机与云端资产整理（科学分支已整理，`fe611154`） |
| 已交付（`e1d9a59b`；判定 `ROUND3.md` 4.4：ECC = ECC_V4F） | [RUN_R3_DEV_C](upper/run_orders/RUN_R3_DEV_C.md)：第三轮开发轮 C（最后一轮：统一规则 + 固定重定时；`ROUND3.md` 第 4 节） |
| 已交付（D3 `a4808636`；判定 `ROUND3.md` 3.4：V4、窗口重定时不采用；高自旋 V3B +26.0） | [RUN_R3_DEV_B](upper/run_orders/RUN_R3_DEV_B.md)：第三轮开发轮 B（方法 v4：窗口整合；`ROUND3.md` 第 3 节；本机） |
| 已交付（科学 `f549c73f`；判定 `ROUND3.md` 2.4：采用 V3B） | [RUN_R3_DEV_A](upper/run_orders/RUN_R3_DEV_A.md)：第三轮开发轮 A（v3 候选训练，3000 步 × 3 种子）+ 诊断 D2（`ROUND3.md` 第 2 节） |
| 已交付（科学 `86e71869`） | [RUN_R3_D1](upper/run_orders/RUN_R3_D1.md)：第三轮诊断（只评估，不训练；`ROUND3.md` 第 1 节） |
| 已授权，运行中（2026-11-24） | [RUN_R2_ASSETS](upper/run_orders/RUN_R2_ASSETS.md)：论文补充资产（只评估） |
| 已交付并核查（`36d443fb` / `3ad2dbd6`） | [RUN_R2_FORMAL](upper/run_orders/RUN_R2_FORMAL.md)：第二轮正式实验 |
| 已交付（本机 `f211789a`、云端 `1568df1e`；上层判定 `32128666`） | [RUN_R2_FB2](upper/run_orders/RUN_R2_FB2.md)：反馈机制开发轮，P、M 未通过，正式 ECC 保持 `ECC` |
| 撤回 | [RUN_R2_FB3](upper/run_orders/RUN_R2_FB3.md)（并入 FB2 追加） |
| 作废，未执行 | [RUN_R2_FB](upper/run_orders/RUN_R2_FB.md) |
| 撤销，未执行（用户 2026-11-20） | [RUN_R2_DEV](upper/run_orders/RUN_R2_DEV.md)：势函数开发检查 |
| 已交付（collab `fa7506d4`，科学 `6d3d6baa`；上层复核通过） | [RUN_CLEANUP](upper/run_orders/RUN_CLEANUP.md)：归档标签、Windows 逐位核验、本机资产整理 |
| 已交付（科学 `af61a48b`） | [RUN_PAPER_FIGS](upper/run_orders/RUN_PAPER_FIGS.md)：论文两张案例图的重放导出 |
| 已交付（ECC_LE `b803b0eb`、SAC_LE `e8b9af0a`；采用 ECC_LE） | [RUN_ECC_LE](upper/run_orders/RUN_ECC_LE.md)：远场入口（检验 + 训练） |
| 已结束（四个训练组；TD3_C 后由云端补跑） | [RUN_FORMAL](upper/run_orders/RUN_FORMAL.md)：冻结科学 `e8474e21`（下层检出、全量 pytest 160 passed、打标签 `archive/formal-code-20261114`）；队列排程 + 训练完即评估，按场次运行（每场一个实验组 × 三个种子，由用户下达开场指令，场次之间挂起），约 9–12 场；前提已满足——RUN_CLEANUP 已交付并复核通过（collab `fa7506d4`，科学证据 `6d3d6baa`）；Windows pytest 158 passed、逐位等价；本机只保留最近四轮，正式目录不存在，磁盘充足。由用户单独授权 |
| 已交付（科学 `e47a1165`，collab `5496cb51`；上层复核通过） | [RUN_FORMAL_PREP](upper/run_orders/RUN_FORMAL_PREP.md)：正式实验准备 WP1–WP8 |
| 已交付（科学 `d738839e`） | [RUN_GOV_B](upper/run_orders/RUN_GOV_B.md)：在环 ECC 选型（B 步） |
| 已交付 | [RUN_GOV_A](upper/run_orders/RUN_GOV_A.md)：执行机会调节器（否决，D45） |
| 已交付（科学 `cc1a0954`） | [RUN_ECC](upper/run_orders/RUN_ECC.md)：ECC 开发轮 |
| 已交付 | [RUN_U2C](upper/run_orders/RUN_U2C.md)、[RUN_U2](upper/run_orders/RUN_U2.md)：决策时认证、探询作 critic 输入 |
| 已交付 | [RUN_PRETEST](upper/run_orders/RUN_PRETEST.md)：EACH 预实验 |

更早的执行书（T1、F01、T2.2–T2.19 等 58 份）在 [archive/run_orders/](archive/run_orders/)。

## 3. 未完成

| 项 | 前提 |
|---|---|
| ~~RUN_CLEANUP 交付~~ | 已完成（2026-11-13） |
| 正式实验 | 用户单独授权 RUN_FORMAL |
| 作图补项（F4 逐对分布、RWG 图离散点与箭头） | 写作阶段，只读已存数据 |
| `main` 合并 | 正式实验结束后 |
| 论文写作 | 写作窗口（用户组织）：只读 Git 资产与参考文献，输出给用户；取材指南见科学分支 `docs/paper/README.md`；正式数字待 `evidence/FORMAL/` |
