# YOLOE-26s in Jittor

YOLOE 开放词汇检测与实例分割的 Jittor 实现。基于 YOLOE-26s，在固定的 COCO 20,000 张训练图上完成文本提示（TP）、视觉提示（VP）、无提示检测（PF）和实例分割（SEG）四阶段训练。模型、文本编码器、梯度更新与推理使用 Jittor，数据处理和指标使用 NumPy/OpenCV。小规模的 YOLOE-11s 文本提示适配另有[使用说明](yoloe11/README.md)。

## 结果

从已有基线权重或从头训练开始，可以在本地生成双框架预测、交叉验证 COCO 掩码，并复算 LVIS 各稀有类的贡献。[权重和预测准备、200 张验收及全量复算命令](docs/reproduce-audits.md)

26s 和 11s 共用一个文本提示迁移验证命令，逐步比较检测输出、损失、梯度、权重更新和 200 张 COCO 图像上的框 AP。26s 的 CPU 优化器在相同梯度下连续三步通过全部 394 个参数张量的更新检查；各自计算梯度时，三步分别有 13、30、33 个参数更新超限。11s 三步全部通过。报告也给出两端保存权重后的交叉重载结果。[本地命令、容差和逐项结果](docs/tp-migration.md#当前-cpu-验收)

### LVIS 零样本文本提示检测

![LVIS 文本提示检测。原论文 v8s 和 11s 分别为 27.9、27.5 AP，26s 端到端报告值为 29.9。同一官方权重在两框架均为 30.221；COCO 20k 自训后 PyTorch 为 13.273，Jittor 为 12.913。](docs/figures/lvis-text-prompt.png)

原始 YOLOE 论文报告的是 v8s 和 11s 的非端到端结果。与本仓库型号和检测头对应的文献参照来自后续 YOLO26 技术报告：26s 在开放词汇训练配方下达到 **29.9 AP**。[YOLOE 原论文表 1](https://arxiv.org/html/2503.07465v1#S4.T1) · [YOLO26 技术报告表 12](https://arxiv.org/html/2606.03748v1#S4.T12)

在 LVIS minival 的 4,809 张图、1,203 个类别上，同一份官方权重经 PyTorch 和 Jittor 推理，bbox Fixed AP 分别为 **30.220828** 和 **30.220837**。在 COCO 20k 上分别训练 TP 后，PyTorch 为 **13.273**，Jittor 为 **12.913**。因此在本次实验中，Jittor 自训权重距同配置 PyTorch **0.360 AP**，距技术报告的大规模训练结果 **16.987 AP**。[同权重复测](verification/yoloe26-official-lvis.json) · [COCO 20k 自训对照](verification/lvis-coco20k-release.json)

在 minival 有标注、可计分的 70 个稀有类上，PyTorch 的 APr 为 **11.282**，Jittor 为 **9.041**，相差 **−2.241 点**。13 类下降，9 类上升，48 类持平。稀有类合计贡献了总 AP 差值中的 −0.195 点，约占 54%。下列三类各只有一个标注实例，合计贡献 −2.286 个 APr 点，其余 67 类合计回补 0.045 点。

| 稀有类 | PyTorch 类别 AP | Jittor 类别 AP | 正确检测在本类预测中的置信度排名 |
| --- | ---: | ---: | --- |
| clementine（小柑橘） | 100.000 | 33.333 | 各 IoU 阈值均从第 1 降至第 3 |
| martini（马提尼） | 100.000 | 50.000 | 各 IoU 阈值均从第 1 降至第 2 |
| piggy_bank（存钱罐） | 60.000 | 16.667 | IoU 0.50 时从第 1 降至第 3，IoU 0.75 时仅 PyTorch 命中 |

小样本使单次排序或定位变化对 APr 的影响较大。也有类别在 Jittor 上得分更高，例如 cargo_ship 的类别 AP 增加 30.000 点，vinegar 增加 26.667 点。[70 类完整明细](verification/lvis-rare-classes.csv) · [逐阈值排名与图像 ID](verification/lvis-rare-minival.json) · [各类对 APr 的贡献图](docs/figures/lvis-rare-contributions.png)

### COCO 四阶段训练与最佳权重

![PyTorch 与 Jittor 的 COCO 逐轮验证 AP。TP 记录 30 轮，VP、PF、SEG 各记录 10 轮；PF 为单类框 AP，SEG 为掩码 AP。](docs/figures/coco-training.png)

折线来自正式训练日志。两边均用 20,000 张图训练、5,000 张图验证，每个点为该轮结束时的 AP50–95。各子图使用各自标出的纵轴范围，PF 放大了 45 AP 附近的变化。VP、PF、SEG 各自从本框架的 TP 最佳权重开始训练；Jittor 的 PF 将步长 32 的单类输出偏置预热起始学习率调至 0.01。[逐轮数据](verification/coco20k-epoch-ap.csv) · [绘图脚本](docs/figures/plot_results.py)

下表给出最佳权重重载后独立验证的 AP50–95。训练期间的逐轮验证按长宽比分批，独立验证使用单独的评测流程，两者的数值可略有不同。差值按原始精度计算，正值表示 Jittor 较高。[四阶段原始指标与哈希](verification/coco20k-release.json) · [PyTorch 基线代码](reference/pytorch/README.md)

| 任务 | PyTorch | Jittor | Jittor − PyTorch（AP 点） |
| --- | ---: | ---: | ---: |
| TP 文本提示检测 | 41.214 | 41.138 | −0.076 |
| VP 视觉提示检测 | 32.774 | 32.662 | −0.112 |
| PF 单类检测 | 45.248 | 45.046 | −0.202 |
| PF 80 类检索 | 41.195 | 41.117 | −0.078 |
| SEG 实例分割（独立实例掩码） | 30.557 | 30.655 | +0.097 |

SEG 主表使用独立实例掩码，交叠像素可同时属于多个实例（`overlap_mask=False`，`mask_ratio=4`）。旧记录 **29.410 / 30.650（+1.240）** 中，PyTorch 独立验证器漏读了训练时的掩码设置。固定 PyTorch 预测，只改变交叠处理，5,000 张上的 mask AP 从 29.417 升至 30.557，变化 **1.140 点**。两边统一使用 COCO 原始标注和原图分辨率，再用 pycocotools 独立评分，得到 **30.621 / 30.695（+0.074）**。[5,000 张交叉矩阵与 COCO API 复核](verification/seg-mask-audit.json)

正式入口另用两份 COCO 20k 最佳权重，在原 200 张验证图上重新推理。输入为 640、batch 为 2，统一使用全量交叉评测的 OpenCV 5.0.0 时，PyTorch / Jittor 分别为 **38.984 / 38.577**，各自重现交叉评测结果。统一使用 OpenCV 4.10.0 时为 **38.986 / 38.574**，版本差异会改变边界像素的掩码匹配。[200 张重载记录、权重与清单哈希](verification/seg-mask-audit.json)

Jittor 的复测命令为 `python evaluate.py --stage SEG --data data/smoke200 --imgsz 640 --batch 2 --device cpu`。PyTorch 使用同一数据目录和该框架的 SEG 最佳权重。[PyTorch 重载命令](reference/pytorch/README.md#运行)

### 训练损失、用时与原始日志

![COCO 20k 四阶段损失。TP、VP、PF 对比分类损失，SEG 对比掩码损失，横轴为训练轮次。](docs/figures/coco20k-loss.png)

图中展示每轮的平均训练损失。文本提示阶段最后一轮的分类损失为 PyTorch **1.2241**、Jittor **1.2289**。实例分割最后一轮的掩码损失分别为 **2.6825** 和 **2.6818**。其他损失项、逐轮验证 AP 和计时均可从下表的日志读取。

| 阶段 | 轮数 | PyTorch 用时（分钟） | Jittor 用时（分钟） | PyTorch 日志 | Jittor 日志 |
| --- | ---: | ---: | ---: | --- | --- |
| TP 文本提示 | 30 | 108.8 | 649.4 | [CSV](verification/coco20k-logs/pytorch-TP.csv) | [JSON](verification/coco20k-logs/jittor-TP.json) |
| VP 视觉提示 | 10 | 57.6 | 120.8 | [CSV](verification/coco20k-logs/pytorch-VP.csv) | [JSON](verification/coco20k-logs/jittor-VP.json) |
| PF 无提示 | 10 | 16.8 | 68.2 | [CSV](verification/coco20k-logs/pytorch-PF.csv) | [JSON](verification/coco20k-logs/jittor-PF.json) |
| SEG 实例分割 | 10 | 31.6 | 125.5 | [CSV](verification/coco20k-logs/pytorch-SEG.csv) | [JSON](verification/coco20k-logs/jittor-SEG.json) |

用时取自单卡 A800 正式运行，包含逐轮验证。PyTorch 使用该阶段末行的累计 `time`，Jittor 将各轮的 `seconds` 相加，再换算成分钟。两个训练入口各自计时，包含的数据处理、编译与权重保存开销可能不同。

另有一组 **200 张训练图、200 张验证图**的本地 CPU 实验。两端从同一检测初始化出发，按相同顺序各更新 50 次，每图总损失的全轮均值为 PyTorch **5.4980**、Jittor **5.4940**。权重保存后重新加载，框 AP50–95 相差 0.0846 点，AP50 相差 0.1012 点，后者略超 0.10 点验收容差。[逐批损失与差值图](docs/figures/tp26-cpu-epoch200-loss.png) · [PyTorch 训练日志](verification/tp26-cpu-epoch200-logs/pytorch-train.json) · [Jittor 训练日志](verification/tp26-cpu-epoch200-logs/jittor-train.json) · [重载指标](verification/tp26-cpu-epoch200.json)

在装有 Matplotlib 和 Noto Sans CJK SC 的环境中，运行 `python docs/figures/plot_results.py --loss-only` 可从仓库日志重绘两张损失图。也可用 `--font /path/to/font.ttc` 指定中文字体。

## 快速开始：在一张图上尝试文本提示

从仓库根目录执行。Linux / WSL2 测试环境为 Python 3.10、Jittor 1.3.11.0 和可用的 C++ 编译器。CUDA 训练实测使用 A800 80 GB、CUDA Toolkit 11.8 和 cuDNN 8。已有 Jittor 环境可以直接从下载权重开始。

```bash
git clone https://github.com/Lipeilin0307/YOLOE-26s-Jittor.git
cd YOLOE-26s-Jittor
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_weights.py demo
mkdir -p data/example
curl -fL --retry 3 https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/coco_sample.png -o data/example/cats.png
python predict.py --device cpu --init init --weights weights/tp-coco20k.npz \
  --text-model mobileclip2_b.ts --image data/example/cats.png --classes cat --conf 0.15
```

输出 JSON 包含类别、置信度和原图上的像素坐标 `[x1,y1,x2,y2]`。本机 CPU 在这张图上检出了两只猫，置信度为 0.943 和 0.916。也可换用自己的图像和提示词。Jittor 首次运行会编译算子。

## 下载权重

[下载 v1.0.0](https://github.com/Lipeilin0307/YOLOE-26s-Jittor/releases/tag/v1.0.0) 提供四份 Jittor 最佳权重、检测与分割的两个原生初始化文件和校验和。各阶段使用的架构文件及冻结的 COCO 类别嵌入在 `init/` 中。下载脚本从官方上游获取独立的 MobileCLIP2-B 文本编码器。所有下载逐文件核对 SHA-256。[文件清单](weights/manifest.json)

| 命令 | 用途 |
| --- | --- |
| `python fetch_weights.py demo` | 单图新类别推理，含文本编码器 |
| `python fetch_weights.py train` | 从实验初始参数训练四阶段 |
| `python fetch_weights.py VP` | 只下载复测该阶段所需的文件；也支持 TP、PF、SEG |
| `python fetch_weights.py all` | 下载全部文件；加 `--check` 仅核对已下载文件 |

## 复测或训练

准备原始 COCO 2017 的 `train2017/`、`val2017/` 和 `annotations/instances_{train,val}2017.json`。四份图像清单随仓库提供。小规模验证使用 200 张训练图和另外 200 张验证图，正式实验使用 20,000 张训练图和 5,000 张验证图。[COCO 下载页](https://cocodataset.org/#download) · [图像划分](splits/)

```bash
export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=2
COCO=/path/to/coco2017
python prepare.py --profile full --coco-root "$COCO" --out data/coco20k
python fetch_weights.py all
for stage in TP VP PF SEG; do
  python evaluate.py --stage "$stage" --data data/coco20k --device cuda
done
```

评测命令直接读取发布的检查点，输出指标范围为 0–1。PF 同时报告单类检测和 80 类检索，VP 仅从训练划分提取视觉提示。原始训练使用 640 输入、batch 8、FP32，TP 训练 30 轮，其余三个阶段各 10 轮。以下命令从相同初始化训练并重载各自的最佳权重。

```bash
python fetch_weights.py train
python train.py --init init --data data/coco20k --out runs/coco20k \
  --device cuda --imgsz 640 --batch 8 --workers 2 --pf-p5-bias-warmup-lr 0.01
python train.py --init init --data data/coco20k --out runs/coco20k \
  --device cuda --imgsz 640 --batch 8 --workers 2 --pf-p5-bias-warmup-lr 0.01 --verify-only
```

快速检查四阶段代码时，将数据准备改为 `--profile smoke --out data/smoke200`，训练时使用 `--data data/smoke200 --out runs/smoke200` 并省略 `--imgsz`。该配置使用 320 输入，每阶段训练一轮；可用 `--device cpu`。训练目录保存最佳和末轮权重、EMA、优化器断点和复验结果。数据准备需要新的输出目录，训练重启则复用对应的运行目录。

## PF 为什么回退

修订版 TP 使用原 PF 配方时，单类 AP 为 41.385。固定 48 张图逐批跟踪发现，新旧 TP 的 P5 正样本位置从第 325 批起持续分歧；第 364 批起，新 TP 原配方连续 25 批给参考位置左邻更高的中位分数。只将 P5 单类输出偏置的预热起始学习率从 0.1 降至 0.01，完整 10 轮后的 AP 回到 45.046。这个结果来自本次划分和种子。[逐批曲线](verification/pf-epoch1-diagnostics.png) · [单轮消融](verification/yoloe26-pf-epoch1.json) · [十轮复验](verification/yoloe26-pf-slow-bias-coco20k.json)

四份发布权重也在干净检出的代码中逐个重载，使用 CPU、320 输入和相同的 200 张验证图完成评测。[发布版 200 张验证记录](verification/release-smoke200.json)。LVIS 评测、同义提示实验和历史验证数据见[实验说明](docs/experiments.md)。

## 来源与许可

代码采用 [AGPL-3.0](LICENSE)，几何变换沿用 Ultralytics 8.4.216。CLIP 分词器和词表源自 OpenAI，保留 [MIT 许可](LICENSE-CLIP)。检测初始参数源自 Ultralytics 的 Objects365 预训练 YOLO26s，分割新增分支来自配对实验初始化；导出方式见 `export.py`。预训练模型、MobileCLIP2 和 COCO 图像与标注各自沿用上游使用条款。[Ultralytics 模型发布](https://github.com/ultralytics/assets/releases/tag/v8.4.0) · [Apple MobileCLIP](https://github.com/apple/ml-mobileclip) · [COCO 使用条款](https://cocodataset.org/#termsofuse)

原论文为 Ao Wang 等人的 *YOLOE: Real-Time Seeing Anything*（ICCV 2025）；26s 采用后续 YOLO26 技术报告的模型。本仓库为独立复现。[YOLOE 论文](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_YOLOE_Real-Time_Seeing_Anything_ICCV_2025_paper.html) · [YOLOE 官方实现](https://github.com/THU-MIG/yoloe) · [Jittor](https://github.com/Jittor/jittor)
