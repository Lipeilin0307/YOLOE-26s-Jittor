# 复算 SEG 交叉评测和 LVIS 稀有类分析

以下 Bash 命令从仓库根目录运行。用 `JT`、`PT`、`SCORE` 分别指定独立 Jittor 环境、PyTorch 参考环境和 LVIS 评分环境的 Python 可执行文件。Jittor 环境使用仓库的 `requirements.txt`，PyTorch 环境按参考工程安装 Ultralytics 8.4.216，并安装 `pycocotools==2.0.11` 以复核原图掩码。LVIS 评分环境使用 NumPy 1.23.5、lvis 0.5.3 和 pycocotools 2.0.11。[PyTorch 安装说明](../reference/pytorch/README.md#环境与权重)

```bash
export JT=/path/to/jittor/bin/python PT=/path/to/pytorch/bin/python SCORE=/path/to/lvis/bin/python
export COCO=/path/to/coco2017
export RUN="$PWD/runs/audit" ASSETS="$PWD/assets"
mkdir -p "$RUN" "$ASSETS"
"$JT" fetch_weights.py SEG
"$JT" fetch_weights.py demo
```

### 准备 PyTorch 基线

两项实验分别读取在 COCO 20k 上自训的 **SEG** 与 **TP** 最佳检查点。v1.0.0 Release 提供四个阶段的 Jittor 权重。PyTorch 基线检查点和两份全量 LVIS 预测由实验生成，仓库记录了原件的 SHA-256，可用已有备份，或按下面步骤重新训练、推理。重训得到的文件有自己的哈希和实测成绩。[Jittor 权重清单](../weights/manifest.json) · [SEG 权重校验值](../verification/seg-mask-audit.json) · [TP 权重校验值](../verification/lvis-coco20k-release.json)

| 输入 | 训练输出路径 | 归档 SHA-256 |
| --- | --- | --- |
| PyTorch SEG，用于 COCO 掩码 | `SEG/weights/best.pt` | `19424226052d3032daccf2a3230991c21bbca233276d6f2550173af42248824b` |
| PyTorch TP，用于 LVIS 检测 | `TP/weights/best.pt` | `c5ed64cb9fc371436c90a95ba607f0971e40519cee28d72b74f4653a467f0bdc` |

已有这两份文件时，可直接设置 `PT_SEG` 和 `PT_TP` 并进入相应评测。重新训练时准备 COCO 2017 的 `train2017/`、`val2017/` 和两个 `annotations/instances_*2017.json`。下例先训练 TP 30 轮，再由 TP 最佳权重训练 SEG 10 轮。数据准备和训练各使用新的输出目录。

```bash
curl -fL --retry 3 -o "$ASSETS/yolo26s-objv1-150.pt" \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-objv1-150.pt
cp mobileclip2_b.ts "$ASSETS/"
"$PT" prepare.py --profile full --coco-root "$COCO" --out data/coco20k
"$PT" reference/pytorch/train.py --stages TP SEG --data data/coco20k \
  --assets "$ASSETS" --out runs/pytorch20k --device 0 --imgsz 640 --batch 8
export PT_SEG="$PWD/runs/pytorch20k/SEG/weights/best.pt"
export PT_TP="$PWD/runs/pytorch20k/TP/weights/best.pt"
```

### SEG：同一份预测交叉评分

用 `smoke` 准备固定的 200 张验证图。训练子集仅在数据准备时使用。验证使用 640 × 640、FP32、batch 2、每图最多 300 个端到端候选。两边分别重新加载各自的权重，将逐图框、类别、分数、掩码系数和原型保存为无损 NPZ。选一个新缓存目录，每个模型的已完成缓存有独立清单、权重和预测流哈希。200 张的两份缓存合计约 1.3 GB，5,000 张约 33 GB。

```bash
"$PT" prepare.py --profile smoke --coco-root "$COCO" --out data/smoke200
DATA="$PWD/data/smoke200"
CACHE="$RUN/seg200/predictions"
"$PT" -m audits.seg_predict --engine pytorch --device cuda --weights "$PT_SEG" \
  --data "$DATA" --cache "$CACHE" --text-model mobileclip2_b.ts
"$JT" -m audits.seg_predict --engine jittor --device cpu --weights weights/seg-coco20k.npz \
  --data "$DATA" --cache "$CACHE"
"$PT" -m audits.seg_cross --data "$DATA" --cache "$CACHE" --out "$RUN/seg200" --device cuda \
  --coco-annotation "$COCO/annotations/instances_val2017.json"
```

`seg-cross.json` 中的 `mask_ap_points` 给出 0–100 的 mask AP。四行分别是原生独立掩码、参考评测器单归属掩码、参考评测器独立掩码、同一参考评测器直接读入原生真值。每行同时列出两份权重及差值。程序另核对逐图输入、类别、框、独立掩码和预测流哈希。传入 `--coco-annotation` 时，`cocoapi` 还会给出原图分辨率及 COCO crowd 规则下的 AP、AP50、AP75。推理和评分均可用 `--device cpu`。

正式权重在 200 张上使用 OpenCV 5.0.0 评分、保留独立掩码时，PyTorch / Jittor 分别为 **38.984 / 38.577**。OpenCV 4.10.0 下复载为 **38.986 / 38.574**。比较时记录同一 OpenCV 版本。要复用同样的流程验证全部 5,000 张，将 `DATA` 设为 `data/coco20k`，缓存目录和输出换为 `$RUN/seg5000` 下的新路径。[完整矩阵与归档哈希](../verification/seg-mask-audit.json)

### LVIS：准备两份 TP 预测

已有成对的全量 `pytorch.npz` 和 `jittor.npz` 时，只需准备作者图像清单和对应标注，即可跳到下一节复算。生成预测还需原始 val2017 JPEG、LVIS 词表及上述两个框架各自的 TP 权重。三个基准文件的字节校验值在 `lvis_tp.py` 的 `ASSETS` 中。

```bash
LVIS="$RUN/lvis-inputs"
mkdir -p "$LVIS"
curl -fL --retry 3 -o "$LVIS/minival.txt" https://raw.githubusercontent.com/THU-MIG/yoloe/main/tools/lvis/minival.txt
curl -fL --retry 3 -o "$LVIS/lvis.yaml" https://raw.githubusercontent.com/THU-MIG/yoloe/main/ultralytics/cfg/datasets/lvis.yaml
curl -fL --retry 3 -o "$LVIS/minival.json" https://huggingface.co/GLIPModel/GLIP/resolve/main/lvis_v1_minival_inserted_image_name.json

common=(--assets-dir "$LVIS" --manifest "$LVIS/manifest.json" --images-dir "$COCO/val2017" --output "$RUN/lvis")
"$PT" lvis_tp.py prepare "${common[@]}" --native-text
"$JT" text_encoder.py --device cpu --names "$LVIS/manifest.json" --weights mobileclip2_b.ts --out "$LVIS/jittor-text.npy"
"$PT" lvis_tp.py infer "${common[@]}" --engine pytorch --weights "$PT_TP" --device cuda:0 \
  --native-text --text-encoder "$PWD/mobileclip2_b.ts"
"$JT" lvis_tp.py infer "${common[@]}" --engine jittor --weights weights/tp-coco20k.npz --init-dir init \
  --text-cache "$LVIS/jittor-text.npy" --device cpu --workers 3
```

两个模型按作者清单和词表的首名称预测。输出在 `$RUN/lvis/full/{pytorch,jittor}.npz`，旁边的 `*-inference.json` 记录实际权重、提示词来源和预测文件哈希。每份 NPZ 有 `ids`（4,809 个图像 ID）、`counts`（逐图候选数）和 `rows`（按图连续排列的原图像素 x、y、宽、高、分数、从 0 开始的类别）。`--smoke` 的 12 张预测仅供检查推理链路。归档文件的哈希见[稀有类分析记录](../verification/lvis-rare-minival.json)。

### LVIS：稀有类与命中排名

```bash
"$SCORE" -m audits.lvis_rare --assets-dir "$LVIS" \
  --pytorch "$RUN/lvis/full/pytorch.npz" --jittor "$RUN/lvis/full/jittor.npz" --out "$RUN/rare"
"$PT" -m audits.plot_rare --csv "$RUN/rare/lvis-rare-classes.csv" --out "$RUN/rare/contributions.png"
```

若使用原始归档预测，可在第一条命令加 `--check-release`，同时校验两份预测哈希和两边的 AP、AP50、AP75、APr、APc、APf。重新生成的预测使用常规命令，运行会记录其实际哈希。脚本沿用仓库的 LVIS Fixed AP 评分，每类保留最多 10,000 个候选，按 LVIS 的标注范围和忽略规则计分。CSV 列出所有可计分稀有类、实例数、图像数、两边 AP 和对 APr 的贡献；JSON 另含频率分组与所选类别逐 IoU 阈值的首个真阳性排名。原始归档复算覆盖 70 个稀有类，APr 为 **11.282 / 9.041**。[完整逐类 CSV](../verification/lvis-rare-classes.csv)
