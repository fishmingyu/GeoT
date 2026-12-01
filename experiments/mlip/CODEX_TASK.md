# 任务：MACE 力训练步探针（go / no-go）

交给 Codex 执行。写于 2026-11-30，分支 `mlip-paper`。

## 1. 背景

MACE 整模型推理 kernel 这个方向已经停了，原因见 `experiments/mlip/RESULTS.md` 最后两节：

- 和理想捕获的 cuEquivariance 相比，只在 1000 原子以下的输入上更快。
- JET-MLIPs（arXiv:2611.31865）已经覆盖了剩下的优化空间。

新意检查之后，唯一还有空间的方向是一个跨领域的 "edge program" 编译器：

- 流程是收集发送方特征 → 每条边上计算 → 按接收方分段归约，整个融合成一个 kernel。
- 它的核心卖点是：自动生成融合、结果确定的二阶反向，也就是原子间势用力做训练时，对力再求一次导。

这个方向要投入几个月，动手之前先用本探针回答一个问题：**MACE 用力做训练时，一整步的时间花在哪里，二阶反向有没有足够的优化空间？**

## 2. 判定标准（结果出来之前定好，不要事后修改）

先计算以下指标：

- **内在 FLOP 估计。**
  - F = `fwd_dense_gflop + fwd_equivariant_gflop`，取自 `results/mlip/flops_mace.csv`（同样的数据也在 `paper_mlip/evidence/flops.csv`）。
  - 训练步的 FLOP 估计为 9F：前向 1F，力的反向 2F，前向对权重的反向 2F，二阶反向 4F。
  - 这只是粗略估计，写结果时必须标明"估计"。
  - e3nn 后端由 PyTorch 统计的 `train_gflop_counted` 另外列出，作为上界参考。
- **达到的算力** = 9F ÷ 最快后端的 `train_busy_ms`。和 H100 PCIe 的 FP32 峰值 51 TFLOP/s 比较；写进论文之前要对照 NVIDIA 官方规格再确认一次。
- **二阶反向占比** = (`train_busy_ms` − `fcg_busy_ms`) ÷ `train_busy_ms`，取最快的后端。

**继续的条件：** 在 aspirin_x32（672 原子）、aspirin_x128（2,688 原子）、water_3000（3,000 原子）这三个训练常用规模上，以下两条都成立。

1. 最快后端达到的算力不超过 FP32 峰值的 25%，也就是至少还有 3 倍空间。
2. 二阶反向占比不低于 50%。

任意一条不成立就停，把负结果如实写进 RESULTS.md。

## 3. 现状

- **分支 `mlip-paper`：** 只在本地，没有推送，由用户自己推送。最近三个提交：
  - `6c5d97c`：论文初稿（已作废）。
  - `27cd8eb`：理想捕获 cuEquivariance 的对比。
  - `06d9270`：停掉 megakernel 方向的决定。
- **探针脚本：** `experiments/mlip/force_training_probe.py`，已经在 aspirin_x8 上对四个后端做过冒烟测试，全部能跑，梯度检查都通过。
  - 每个（后端，输入）组合都在新进程里跑。
  - 每组记录三个阶段：`inf`（推理：能量 + 力）、`fcg`（能量 + 力，保留计算图）、`train`（整步：前向 + 力 + loss.backward）。
  - 每个阶段记录三个时间：eager 中位数、profiler 统计的纯 kernel 时间（busy，约等于理想 CUDA graph 捕获后的时间）、kernel 数。
  - 另外记录训练步的 kernel 类别占比、耗时最多的 kernel、峰值显存、e3nn 的 FLOP 计数，以及沿梯度方向做中心差分的梯度检查。
- **工作区里有两个与本任务无关的未提交改动，不要动：**
  - `experiments/mlip/megakernel/md_nve.py`：周期边界 MD，没有测试过。
  - `experiments/mlip/megakernel/stage_breakdown.py`：没有测试过。
- **`data/models/MACE-OFF23_medium.model`：** 从网上下载的 pickle 文件。用 `torch.load` 加载会执行文件里的代码，**用户没有批准之前不要加载**。本任务也用不到它。

## 4. 环境

依赖已经复制到仓库里不纳入版本控制的目录 `.deps/mlip_env/`（已加入 `.git/info/exclude`）：

- **`mlip/`：** mace-torch 0.3.17、e3nn 0.6.0、cuequivariance / cuequivariance-torch / cuequivariance-ops-torch-cu12 0.14.0，以及它们的依赖。
- **`pylib/`：** setuptools 79。
- **`oeq7/`：** openequivariance 0.7.0（0.8 需要 PyTorch 2.10）。

系统环境是 PyTorch 2.9.0、CUDA 12.8、一张 H100 PCIe。

```bash
cd /home/zhongming/GeoT
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
D=/home/zhongming/GeoT/.deps/mlip_env
export PY_BASE=$D/mlip:$D/pylib        # e3nn / cueq / cueq_fused
export PY_OEQ=$D/oeq7:$D/mlip:$D/pylib # oeq_fused
RMD17=data/traces/graph_shift/sources
```

**GPU 是和另一位用户共用的（用户 weston，常有一个长时间运行的评测任务）。**

- 计时之前必须等到 GPU 独占。脚本会调用 `wait_for_exclusive`，最长等 4 小时，并在每一行记录 `contended`。
- `contended=true` 的行不能用于结论，要在 GPU 空闲时重跑。
- 不要杀别人的进程。

## 5. 步骤

1. **冒烟测试**（约 5 分钟）：
   ```bash
   PYTHONPATH=$PY_BASE python3 experiments/mlip/force_training_probe.py --rmd17 $RMD17 --out /tmp/ftp_smoke --worker cueq_fused aspirin_x8
   ```
   应该输出一行 JSON，`grad_check_rel_err` 小于 1e-3。
2. **完整探针**：7 个输入 × 4 个后端，在后台运行，耗时取决于 GPU 什么时候空出来。
   ```bash
   PYTHONPATH=$PY_BASE python3 -u experiments/mlip/force_training_probe.py --rmd17 $RMD17 \
       --backends e3nn cueq cueq_fused --out results/mlip/force_training_probe > results/mlip_ftp.log 2>&1
   PYTHONPATH=$PY_OEQ python3 -u experiments/mlip/force_training_probe.py --rmd17 $RMD17 \
       --backends oeq_fused --out results/mlip/force_training_probe_oeq >> results/mlip_ftp.log 2>&1
   ```
   每行结果实时追加到 `<out>/rows.jsonl`，结束时写出 `<out>/probe.csv`。
3. **重跑 `contended=true` 的行**：用 `--backends X --inputs Y` 单独重跑，只保留 GPU 独占时测到的数字。
4. **算第 2 节的指标**：写一个小脚本 `experiments/mlip/force_training_summary.py`，从 rows.jsonl 和 flops_mace.csv 计算以下内容，每个输入一行：
   - 每个后端的 `train_busy_ms`、`train_ms`（eager）、kernel 数；
   - 最快后端的名字和达到的 TFLOP/s（基于 9F 的估计）；
   - 二阶反向占比；
   - 最快后端训练步的 kernel 类别占比；
   - 峰值显存；
   - 梯度检查误差。
5. **写结论**：在 `experiments/mlip/RESULTS.md` 末尾新增一节 "Force-training probe"。
   - 内容包括：表格、按第 2 节标准得出的 go / no-go 结论、理由。
   - 写明所有限制：随机权重、MACE-OFF23-medium 的模型结构、FP32、只有一种 GPU、时钟没有锁定、FLOP 是估计值。
6. **提交**：提交探针脚本的修改（如果有）、summary 脚本和 RESULTS.md。不要提交 `results/` 目录（已在 gitignore 里），也不要提交 `.deps/`。

## 6. 必须遵守的约束

- **提交署名：** 只用用户自己的 git 身份，也就是当前仓库的 `git config` 身份。提交信息里不要加 `Co-Authored-By`、"Generated with ..." 之类的任何署名行。
- **不要推送，** 由用户推送。
- **不要编造或修饰数字。** 每个写进 RESULTS.md 的数字都必须能从 `results/` 下的文件复现。负结果要照实写。
- **基线要公平。** 每个后端都用 MACE 官方的配置方式（`profile_mace.build`）。不要为了让结论好看去削弱某个后端。
- **不要加载 `data/models/` 下的模型。**

## 7. 已知的坑

- **不能用 `torch.utils.flop_counter.FlopCounterMode`。** 它挂的模块钩子和 MACE 前向里的 `autograd.grad` 冲突，会报 "A leaf node was passed to _will_engine_execute_node"。脚本里改用了自己写的 `OpFlops`。
- **不能在 `torch.no_grad()` 里调用模型。** MACE 计算力需要 autograd，所以梯度检查只把更新权重那一步放在 no_grad 里。
- **cuEquivariance 0.14 不能被 CUDA graph 捕获。** 原因见 `experiments/mlip/cueq_capture_diag.py`（它的扩展让 legacy 默认 stream 等待捕获中的事件，CUDA 错误 906）。所以对比用 busy 时间作为"理想捕获"的时间：能捕获的后端，graph 回放时间和 busy 时间相差不到 0.23 µs 每个 kernel。
- **不同后端的 `loss` 数值不一样。** 各后端的随机初始化结果不同，不要跨后端比较 loss，梯度正确性只看各自的 `grad_check_rel_err`。
- **大输入可能显存不足**（e3nn 在 water_3000、si_4096 上做二阶反向）。脚本会把 OOM 记成 `train_error`，照实报告即可。
- **profiler 的类别是按 kernel 名关键字粗分的**（见 `profile_mace.CATS`），"other" 主要是逐元素和归约类的小 kernel。

## 8. 冒烟测试结果（GPU 被占用时测的，只作参考，不能写进结论）

aspirin_x8，168 原子，2,422 条边：

| 后端 | 推理 busy (ms) | 训练 eager (ms) | 训练 busy (ms) | 训练 kernel 数 | 峰值显存 (GiB) | 梯度检查相对误差 |
| --- | --- | --- | --- | --- | --- | --- |
| e3nn | 5.33 | 67.2 | 15.38 | 2,562 | 0.58 | 1e-4 |
| cueq | 1.72 | 68.4 | 4.84 | 1,722 | 0.25 | <1e-4 |
| cueq_fused | 1.48 | 70.6 | 4.35 | 1,676 | 0.15 | <1e-4 |
| oeq_fused | 3.62 | 47.4 | 9.98 | 1,919 | 0.44 | <1e-4 |

- **cueq_fused 训练步纯 kernel 时间的构成：** other 62%、GEMM 31%，cuEquivariance 自己的 kernel 只占 6.5%。fcg 的 busy 是 1.56 ms，所以二阶反向约占 64%。
- **e3nn 训练步：** PyTorch 统计到 44.4 GFLOP。

## 9. 完成后要交回的内容

1. 第 5 步第 4 项那张表。
2. go / no-go 结论，以及它对照第 2 节哪一条得出。
3. 提交的哈希。
4. 任何异常：OOM、梯度检查失败、一直没能独占 GPU 的行。
