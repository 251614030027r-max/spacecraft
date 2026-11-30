# 执行书：RUN_R3_FORMAL（第三轮正式实验，论文最终数据）

**状态：** 等用户开场指令。一次性完成，结果直接替换论文数据。

**依据：** 科学分支 `docs/final_method/ROUND3.md` 第 5 节（组、预算与理由、检验、鲁棒性、案例规则、预登记的报告量）。交付方式同 [WORKFLOW.md](../../WORKFLOW.md)。

## 0. 固定设置

| 项 | 值 |
|---|---|
| 科学提交 | `3e1d3aa2`。所有机器检出同一提交；不同提交的结果打包时会被拒绝 |
| 阶段 | `formal3` |
| 种子 | 50、51、52 |
| 训练 | 6000 次高层决策，从零开始，每个运行 2 个采集进程 |
| 测试初始条件 | 302000–302191（192 个） |
| 评估 | 只评估最终模型，确定性策略 |

**全部工作量：**

| 类别 | 内容 | 数量 |
|---|---|---|
| 训练 | `ECC_V4F`、`SAC_MPC`、`TD3_MPC` × 种子 50、51、52 | 9 个运行 |
| 评估 | 9 个模型各 192 个初始条件（无开关） | 1728 回合 |
| 重定时检验 | `ECC_V4F` 的 3 个模型加 `rigid_entry` | 576 回合 |
| 鲁棒性 | `ECC_V4F`、`SAC_MPC` 的 6 个模型 × `gen_spin_low`、`gen_spin_high`、`gen_nutation` | 3456 回合 |
| 非学习 | `pure`、`c_10_0`、`b_10` 各 192 个初始条件 | 576 回合 |
| 案例重放 | 种子 50 的 `ECC_V4F` 与 `SAC_MPC`，各 2 个初始条件，逐 0.1 s | 4 条 |

## 1. 开跑前（每台机器一次）

1. 确认没有遗留的 Python 进程；检出 `3e1d3aa2`。
2. `python -B -m experiments.final preflight --root <ROOT>`，退出码为 0 才继续（沙箱 195 passed）。`<ROOT>` 是这台机器上新建的空目录，例如 `过程文件\R3_FORMAL`。

## 2. 训练

```
python -B -m experiments.final train --stage formal3 --config <CFG> --seed <S> --output <ROOT>\B\TRAIN_<CFG>_s<S>
```

分配由用户与下层商定，只需遵守三条：
- 每个运行约占 2.3 个核；
- 训练优先，空闲核用于评估；
- 同一个运行的训练、评估、案例重放在同一台机器上完成。

## 3. 评估（每个模型训练完立即在同一台机器上进行）

```
python -B -m experiments.final eval --stage formal3 --run <ROOT>\B\TRAIN_<CFG>_s<S> --output <ROOT> --workers W
```

`ECC_V4F` 的模型再加 4 个开关，`SAC_MPC` 的模型再加 3 个开关（PowerShell）：

```
foreach ($sw in 'rigid_entry','gen_spin_low','gen_spin_high','gen_nutation') {      # ECC_V4F
  python -B -m experiments.final eval --stage formal3 --run <ROOT>\B\TRAIN_ECC_V4F_s<S> --switch $sw --output <ROOT> --workers W
}
foreach ($sw in 'gen_spin_low','gen_spin_high','gen_nutation') {                    # SAC_MPC
  python -B -m experiments.final eval --stage formal3 --run <ROOT>\B\TRAIN_SAC_MPC_s<S> --switch $sw --output <ROOT> --workers W
}
```

`TD3_MPC` 只跑无开关的一条。

**非学习策略**（不需要模型，开跑即可开始，放在任一台机器上）：

```
python -B -m experiments.final screen --stage formal3 --policy pure   --output <ROOT> --workers W
python -B -m experiments.final screen --stage formal3 --policy c_10_0 --output <ROOT> --workers W
python -B -m experiments.final screen --stage formal3 --policy b_10   --output <ROOT> --workers W
```

评估逐回合确定，并行数不影响结果；中断后用同一命令续跑。

## 4. 合并、案例重放与提交

1. **汇总到一台机器：** 其他机器上的这些内容带过来，每台机器一个 `<ROOT2>`：
   - 每个 `B\TRAIN_*` 目录里的 `manifest.json`、`finished.json`、`episodes.json`、`tb\`；
   - 模型 `final.zip`，或一行哈希的 `final.zip.sha256`；
   - `C\`、`S\` 下的全部结果；
   - 各自的 `PREFLIGHT.json`。
2. **打包：**

   ```
   python -B -m experiments.final pack --stage formal3 --root <ROOT> [--root <ROOT2> ...] --output evidence\R3_FORMAL
   ```

   失败就看 `evidence\R3_FORMAL\CHECK.json`，用第 2、3 节的同一命令补跑缺项，再 pack。
3. **案例重放：** 运行 `evidence\R3_FORMAL\CASE_COMMANDS.txt` 里的命令（已带 `--fine`），每条在该模型所在的机器上跑。生成的 `traj\*.json` 放进 `evidence\R3_FORMAL\traj\`，再 pack 一次。
4. **提交：**
   - `git add -f evidence/R3_FORMAL`，提交并推送科学分支；
   - 把 `RESULT.md` 复制到协作分支 `docs/collaboration/lower/handoffs/r3_formal/RESULT.md`，推送；
   - 打归档标签 `archive/r3-formal-code` 指向 `3e1d3aa2`。

只有出现异常（缺项、报错、中断、重复进程）时，才在 `RESULT.md` 末尾写一两句。

**不做：** 自制额外核验文件；重算旧证据哈希；跨机器比较比特。

## 5. 参考耗时

- 一个 6000 步的训练约 17–20 小时；9 个运行按机器分批，例如 9 个一次并行需要约 21 个核。
- 评估约 6300 回合，约 100 核·小时；打包与重放约 1 小时。
