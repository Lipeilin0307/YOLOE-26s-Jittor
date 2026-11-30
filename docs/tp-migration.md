# 26s 和 11s 文本提示检测迁移验证

从仓库根目录运行。设 `PT` 为 PyTorch / Ultralytics 8.4.216 的 Python，`JT` 为独立 Jittor 环境的 Python。两个框架分别在本地 CPU 子进程中运行。准备一次以下输入。

- **COCO**　使用仓库的 smoke 清单。运行 `"$JT" prepare.py --profile smoke --coco-root "$COCO" --out data/smoke200` 准备 200 张训练图和另 200 张验证图。
- **26s**　运行 `"$JT" fetch_weights.py TP` 下载检测初始化和发布版 COCO 20k TP 权重。以下命令让两个框架加载这份 TP 权重。省略 `--weights26` 可改用两边共同的检测初始化。
- **11s**　下载官方 `yoloe-11s-seg.pt`、`mobileclip_blt.ts` 到 `assets/yoloe11`，用参考环境将检测参数和类别嵌入导出到 `runs/yoloe11/init`。PyTorch 读取原始检查点，Jittor 读取导出参数。[下载和导出命令](../yoloe11/README.md#一次性转换与参考输出)

```bash
"$PT" -m audits.tp_migration --models 26s 11s --jittor-python "$JT" \
  --data data/smoke200 --weights26 weights/tp-coco20k.npz \
  --assets11 assets/yoloe11 --init11 runs/yoloe11/init \
  --steps 3 --probe-max-det 1 --optimizer-control --out runs/tp-audit/local.json
```

已有冻结输入时可把 `--data data/smoke200` 换成 `--replay /path/to/training-replay`，目录内应有 `replay.json` 和原始 `train-*.npz`、`val-*.npz`。每次运行指定一个新的输出文件。默认两线程，`--models 11s` 或 `--models 26s` 可单独检查一个型号。

## 工具比较什么

1. **初始状态和输入**。核对实际载入的检测参数与缓冲区、缓存的文本嵌入和可训练张量数。完整检查冻结输入的摘要。每步为两边核对实际使用的 RGB 像素、类别提示顺序、目标框等数组。两边独立地从第 1 步训练到指定步数。
2. **每次训练更新**。先比较分类 logits、框回归输出和各项损失，再逐张量比较裁剪前的梯度和优化器实际写入的增量。26s 同时比较 one-to-many 和 one-to-one 检测头，使用 MuSGD、学习率 0.00125。11s 比较单分支检测头，沿用既有低学习率试验的 SGD、学习率 0.00005。两边都以 10 裁剪梯度范数。每批 4 张、分辨率 320。
3. **训练后的 AP**。用更新后的模型及其 BN 统计量，在完整的 200 张验证图上分别推理。26s 用端到端 top-k，11s 用逐类多标签 NMS（IoU 0.7）。两组预测送进同一 NumPy 框评测器，置信度门槛 0.001，每图最多 300 框。报告中的 AP 为 0–100 的 COCO 类别平均框 AP50–95，同时记录 AP50、图像数和框数。
4. **单参数故障对照**。`--probe-max-det 1` 让同一份 Jittor 检测结果在打分前只保留每图第一框。检查器比较两份实际评测配置，核对进入打分前的预测摘要，检查保留框数和 AP 的变化。JSON 分别给出 Jittor 自身对照中新增差异的位置，以及与 PyTorch 对比时最早出现的差异。省略该选项只跑基线。

每个张量按 `RMS(Jittor − PyTorch) ≤ 绝对容差 + 相对容差 × RMS(PyTorch)` 判定。输出使用 `(1e-4, 1e-3)`，损失使用 `(1e-5, 1e-3)`，梯度使用 `(1e-6, 1e-2)`，参数增量使用 `(1e-7, 1e-2)`。AP 和 AP50 的容差各为 0.10 点。这些是本工具的工程判据。报告保存每步各阶段整体相对 L2、超限张量和最严重的一项。最早差异指按上述观测顺序首次越过容差的位置。检验范围从缓存文本嵌入开始，包含可训练的提示投影。3 步的观测不能推出完整训练的精度或某个底层算子的因果责任。

`--strict` 使基线超限也返回非零退出码。默认模式保留已发现的基线偏差供诊断。如果请求的故障对照未检测到配置差异、框数减少和 AP 或 AP50 超限，程序也会返回非零。完整张量仅保留在临时目录中，JSON 保留数值摘要和输入、权重、预测的 SHA-256。

## 当前 CPU 验收

在本地 x86 CPU 的干净检出上，从同一份 26s TP 权重出发，两个框架各用自己的梯度连续更新三步，再对原来的 200 张验证图推理。26s 的每步检测输出、损失和 394 组裁剪前梯度均通过原容差。框 AP50–95 为 PyTorch **40.414679**、Jittor **40.414675**。首次超限发生在第 1 步的参数更新，按容差倍数排序首位为 `model.23.cv3.2.2.weight`。11s 同次复验的三步全部通过，框 AP 为 **35.110180 / 35.110540**。两种模型均检出人为更改的 `max_det`。[双框架报告](../verification/tp-cpu-optimizer-controls.json)

26s 的修复针对两个可独立检验的计算。

- **分类损失。** CPU 文本提示分支以 FP32 计算每项 BCE，将结果用较宽的累加器求和，反向使用 sigmoid 减软标签。冻结官方 one-to-one 分支全部 logits 和软标签后，分类损失从修复前的 1.387165 变为 1.38558483，PyTorch 为 1.38558495。用两端各自的前向与样本分配，Jittor 为 1.38558960。[分类损失对照](../verification/tp26-cpu-loss-controls.json)
- **梯度裁剪。** 此处参照 PyTorch 2.7.1 本机 CPU 的两级 FP32 范数归约。先对每个梯度按八路累加，再对各张量的范数求总范数。相同的首批梯度下，两个框架各自算出 298.55560302734375 和裁剪系数 0.03349459916353226。两个检测头的裁剪后梯度、动量及进入 Muon 的矩阵逐值一致，五轮正交化均通过原容差。两层实际参数增量的相对 L2 分别从 1.5765%、1.8202% 降至 **0.3497%、0.7446%**。[修复前](../verification/tp26-muon-head-inputs.json) · [修复后逐矩阵报告](../verification/tp26-muon-heads-repaired.json) · [参考 CPU 归约源码](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cpu/ReduceOpsKernel.cpp#L203-L235)

`--optimizer-control` 在 26s 上保存两个框架每步的真实裁剪前梯度，将两份梯度序列分别交给两个优化器。每个组合独立从相同初值开始，跨步保留参数与动量，按原路径执行裁剪和更新。两端重放各自的梯度时，都逐值重现了原训练中的参数增量。下表每格为 **394 个参数张量中超出原更新容差的个数**。[交叉对照代码](../audits/tp_optimizer_replay.py) · [报告中的 optimizer_control](../verification/tp-cpu-optimizer-controls.json)

| 比较条件 | 第 1 步 | 第 2 步 | 第 3 步 |
| --- | ---: | ---: | ---: |
| PyTorch 与 Jittor 各自前向、反向、更新 | 13 | 30 | 33 |
| 两个优化器均用 PyTorch 梯度序列 | 0 | 0 | 0 |
| 两个优化器均用 Jittor 梯度序列 | 0 | 0 | 0 |
| 只用 PyTorch 优化器，分别输入两份梯度序列 | 13 | 30 | 32 |
| PyTorch 独立训练两次，CPU 线程数分别为 2 和 1 | 4 | 25 | 33 |

同一个官方优化器就能重现大部分自由训练的更新差异。官方线程数对照也在头一步出现更新超限，三步后 AP 为 40.414679 / 40.414536。固定梯度的结果支持这次 CPU 优化器迁移；独立训练的严格逐张量检查仍报告超限。`--strict` 保留这一失败状态。另行请求的优化器对照在自身重放无法逐值重现，或两端固定梯度更新超限时，也会返回非零退出码。

### 从检测初始化完成一轮训练

![PyTorch 和 Jittor 的单轮逐批每图总损失；下图显示两者的逐批差值。](figures/tp26-cpu-epoch200-loss.png)

图中每一步对应相同的 4 张训练图。两个框架的逐批损失和重载验证输出均保留在仓库内。[单轮原始日志](../verification/tp26-cpu-epoch200-logs/)

这项实验从两端相同的 `init/det.npz` 开始，用冻结清单里的全部 200 张训练图完成 50 次更新，保存 EMA，在新进程中重载，用另外 200 张图验证。上面的三步实验则从已经在 COCO 20k 上训练过的 TP 权重开始。下面的 AP 均按 0–100 计。[单轮配置、平均损失与权重摘要](../verification/tp26-cpu-epoch200.json)

| 指标 | PyTorch | Jittor | Jittor − PyTorch | 对照三步工具的 0.10 点容差 |
| --- | ---: | ---: | ---: | --- |
| 框 AP50–95 | 0.688149 | 0.603522 | −0.084626 | 通过 |
| 框 AP50 | 0.912585 | 0.811400 | −0.101185 | 超出 0.001185 点 |

再将两份 EMA 各送进两个框架推理。固定 PyTorch 权重时，两个框架的 AP50–95 相同；固定 Jittor 权重时，相差 0.00000042 点。两行的 AP50 均在换框架后保持一致。这把此次单轮 AP 的差异定位到训练所得权重。[四组重载结果及权重 SHA-256](../verification/tp26-cpu-epoch200-reload.json)

```bash
for engine in pytorch jittor; do
  py="$PT"
  if [ "$engine" = jittor ]; then py="$JT"; fi
  for action in train validate; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$py" check_tp_epoch.py "$engine" "$action" \
      --init init --replay runs/tp-replay --out runs/tp-epoch
  done
done
"$PT" check_tp_epoch.py pair compare --out runs/tp-epoch --report runs/tp-epoch/pair.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PT" -m audits.tp_epoch_reload \
  --epoch-dir runs/tp-epoch --init init --replay runs/tp-replay --jittor-python "$JT" \
  --report runs/tp-epoch/reload.json
```

## 本地验收（CPU 范数修复前，提交 `4d9b979`）

固定种子 20261121，每个框架连续更新 3 批（12 张训练图），随后独立推理同一组 200 张验证图。用已有冻结输入和从 smoke200 重新生成输入各跑一次，完整训练与验证输入的摘要相同，各模型在各框架下的预测摘要也分别重现。[完整验收 JSON](../verification/tp-migration-cpu.json)

| 型号 | PyTorch AP | Jittor AP | 首次超限 | Jittor 改为每图 1 框后的 AP |
| --- | ---: | ---: | --- | ---: |
| 26s | 40.414679 | 40.414606 | 第 1 步，分类损失 | 17.411397 |
| 11s | 35.110180 | 35.110540 | 三步均在容差内 | 16.656135 |

26s 第 1 步前向输出和全部 394 个参数的裁剪前梯度均在容差内。分类损失从 PyTorch 的 1.385585 到 Jittor 的 1.387170，绝对差 0.001585 超出该项容差 0.001396。同一步有 20 个参数的实际增量超限，整体增量相对 L2 差为 1.502%，按容差倍数排序，差异最大的是文本提示投影 `model.23.reprta.m.w12.weight`。11s 的 271 个可训练参数在三步内均通过梯度及更新检查。

保持两边的训练轨迹以及每个型号的原始 Jittor 预测固定，只把 Jittor 侧评测的 `max_det` 从 300 改成 1。两个型号都在 `eval.config` 首次报告这项新增差异。26s 的保留框数从 25,859 降到 200，AP 下降 23.0032 点。11s 的保留框数从 36,927 降到 200，AP 下降 18.4544 点。26s 与 PyTorch 对比时仍保留原先第 1 步的分类损失告警。

## 26s 第 1 步的受控对照

以下命令复用首批 4 张图、发布的 TP 权重和全零的优化器初始状态。从准备好的 smoke200 生成冻结输入后，在独立的 CPU 环境中执行。若已有对应的 replay，可以直接执行第二条命令。PyTorch 和 Jittor 读取相同的图像、标签和提示顺序。完整数组暂存在临时目录。[实验脚本](../audits/tp_first_step.py) · [数值、输入摘要和各张量误差](../verification/tp26-first-step-controls.json)

```bash
"$JT" -m yoloe11.training_replay --data data/smoke200 --out runs/tp-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PT" -m audits.tp_first_step --init init --weights weights/tp-coco20k.npz --replay runs/tp-replay --jittor-python "$JT" --report runs/tp-audit/first-step.json
```

首个告警来自 one-to-one 分支的分类损失。冻结官方实际使用的 672,000 个 logits 和全部软标签后，PyTorch 得到 1.385585，Jittor 得到 1.387165，保留了原始差值的 99.7%。这些固定输入的稳定 FP64 参考值为 1.389237。PyTorch 的逐项 FP32 BCE 把 529,347 个低分负项舍入为零；用 FP32 减法形式重算后，归一化损失与 PyTorch 相差小于 0.0000001。Jittor 保留原逐项计算、只将两处求和改用 FP64，得到 1.389237。由此可以区分两种数值来源：PyTorch 的逐项舍入和 Jittor 的累加精度。

参数更新对照使用全部 394 个可训练张量。每行均从相同权重重新执行一次真实的优化器更新。相对 L2 为两边参数增量之差的范数除以 PyTorch 增量的范数。

| Jittor 更新使用的输入 | 增量相对 L2 | 超出逐张量容差 |
| --- | ---: | ---: |
| 各自的梯度 | 1.502207% | 20 / 394 |
| 相同的 PyTorch 裁剪前梯度 | 1.257772% | 3 / 394 |
| 上一行，再统一 128 个 Muon 张量进入正交化前的矩阵 | 1.073812% | 1 / 394 |
| 固定 PyTorch 梯度，并直接使用官方正交化输出方向 | 0.001003% | 0 / 394 |

两处告警具有可分离的数值来源。即使统一正交化输入，`model.23.reprta.m.w12.weight` 的更新仍超限；统一正交化输出方向后，全部更新通过。该对照把剩余的主要更新偏差定位到 Muon 正交化计算在两端的数值实现。结论适用于这批 CPU 数据和这一步，长期训练及 GPU 上的影响需要各自验证。

### 26s CPU 范数修复与复验

对首批 4 张图冻结官方优化器交给文本提示投影层 `model.23.reprta.m.w12.weight` 的 2048 × 512 矩阵。对照脚本校验 PyTorch 逐轮重放得到的方向与官方实际返回值逐值相同，同时校验 Jittor 跟踪得到的方向与普通训练算子逐值相同。逐矩阵判据沿用参数更新的 RMS 绝对容差 1e-7 和相对容差 1%。[矩阵与真实权重更新的逐项结果](../verification/tp26-muon-layer-trace.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PT" -m audits.muon_trace --init init --weights weights/tp-coco20k.npz --replay runs/tp-replay --jittor-python "$JT" --report runs/tp-audit/muon-trace.json
```

输入转 BF16 后完全相同。该矩阵的高精度范数为 0.0007349647513，原 CPU 实现用 FP32 累加平方和，得到的 BF16 分母为 0.000732421875；官方分母为相邻的 0.000736236572。分母是首个出现数值差异的位置，第 1 轮 Gram 矩阵是首个超出容差的位置。修复只改变 CPU 平方和的累加精度，归一化和五轮 Newton–Schulz 更新保留原有 BF16 舍入。下表用相对 L2 百分比展示误差。

| 与 PyTorch 比较的矩阵 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 归一化后的输入 | 0.5631% | 0 |
| 第 1 轮 Gram 矩阵 | 1.0618% | 0.0014% |
| 第 1 轮末 | 0.7620% | 0.0050% |
| 第 2 轮末 | 1.3360% | 0.0178% |
| 第 3 轮末 | 4.2420% | 0.0881% |
| 第 4 轮末 | 10.5216% | 0.2459% |
| 第 5 轮末 | 28.0049% | 0.6818% |

固定正交化输入后，修复版所有观测点都在容差内。使用各自真实梯度训练时，该层实际参数增量的相对 L2 从 28.0675% 降至 3.5629%，RMS 从 5.0162e-7 降至 6.3676e-8，低于该张量的混合容差 1.1787e-7。全模型首步仍有 19/394 个更新超限，首个告警仍为分类损失。对整网统一正交化输入后，超限更新从 1/394 降至 0/394。[修复版固定梯度对照](../verification/tp26-muon-repaired-step.json)

在相同权重和冻结输入上，用各自的真实梯度训练首批后，在原 200 张图上测得 PyTorch / Jittor 框 AP50–95 为 41.358568 / 41.358824。按原协议连续更新三批后为 40.414679 / 40.414660，修复前为 40.414679 / 40.414606。自由训练的第 3 步整网更新相对误差从 1.505% 增至 1.930%；单层受控结果不能推出整个训练轨迹更一致。[首步后 200 张验证](../verification/tp26-muon-one-step-200.json) · [三步后 200 张验证](../verification/tp26-muon-repaired-cpu.json)

### 固定梯度后两个检测头的首步偏差

使用同一份 TP 权重、首批 4 张图和逐张量核对过的 394 组 PyTorch 裁剪前梯度。两个优化器都从零动量开始。脚本追踪实际的裁剪、动量、Nesterov 输入及官方批处理中的对应矩阵，核对中间矩阵重放结果和实际 Muon 输出，并检查插桩前后的真实 Jittor 参数增量逐值相同。[首步对照数据](../verification/tp26-muon-head-inputs.json)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$PT" -m audits.muon_head_inputs --init init --weights weights/tp-coco20k.npz --replay runs/tp-replay --jittor-python "$JT" --report runs/tp-audit/head-inputs.json
```

最早的数值差异出现在全局梯度范数，PyTorch 为 298.555603，Jittor 为 298.556549。相应裁剪系数分别为 0.0334945992 和 0.0334944911。裁剪后的梯度、动量及送入 Muon 的矩阵都通过原容差。两个矩阵各有 65,536 个元素，转为 BF16 后分别有 28 和 37 个元素不同，归一化分母仍逐值相同。两层都在第 5 轮 Newton–Schulz 迭代输出首次越过容差。

| 权重 | 各自裁剪时的实际参数增量相对误差 | 只共享裁剪系数后的误差 |
| --- | ---: | ---: |
| `model.23.cv3.2.2.weight` | 1.5765% | 0.3497% |
| `model.23.one2one_cv3.1.2.weight` | 1.8202% | 0.7446% |

只替换裁剪系数，两层的裁剪后梯度、动量和 Muon 输入都变成逐值相同，所有观测点通过工程容差。该对照检验的是这批 CPU 数据和首步更新，共享系数仅用于诊断。
