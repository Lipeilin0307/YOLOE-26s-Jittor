"""Rebuild the COCO, LVIS and training-loss figures with Matplotlib and a Chinese font.

Run python docs/figures/plot_results.py --font /path/to/a/CJK-font.ttc
or omit --font on a system with Noto Sans CJK SC installed.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "verification"
INK, MUTED, GRID = "#182F45", "#4B6172", "#DCE4EA"
TORCH, JITTOR, PAPER = "#AD4E20", "#216AA4", "#728394"


def heading(fig, title, subtitle):
    fig.text(.055, .965, title, va="top", size=23, weight="bold", color=INK)
    fig.text(.055, .895, subtitle, va="top", size=12, color=MUTED)


def loss_lines(ax, steps, pytorch, jittor):
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.plot(steps, jittor, label="Jittor", color=JITTOR, linewidth=2.2)
    ax.plot(steps, pytorch, label="PyTorch", color=TORCH, linewidth=1.8, linestyle="--")
    ax.set_xlim(1, steps[-1])


def formal_loss():
    logs = DATA / "coco20k-logs"
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3))
    fig.subplots_adjust(left=.085, right=.965, bottom=.13, top=.75, wspace=.23, hspace=.57)
    heading(fig, "四阶段训练损失", "COCO 20k  /  每个点为一个训练轮次的均值")
    panels = [("TP", "文本提示", "cls", "train/cls_loss"),
              ("VP", "视觉提示", "cls", "train/cls"),
              ("PF", "无提示检测", "cls", "train/cls_loss"),
              ("SEG", "实例分割", "seg", "train/seg_loss")]
    for ax, (stage, title, term, column) in zip(axes.flat, panels):
        with (logs / f"pytorch-{stage}.csv").open(encoding="utf-8", newline="") as f:
            official = list(csv.DictReader(f))
        native = json.loads((logs / f"jittor-{stage}.json").read_bytes())
        epochs = list(range(1, 31 if stage == "TP" else 11))
        if [int(r["epoch"]) for r in official] != epochs or [r["epoch"] for r in native] != epochs:
            raise ValueError(f"Incomplete epoch sequence for {stage}")
        loss_lines(ax, epochs, [float(r[column]) for r in official], [r["train"][term] for r in native])
        ax.set_title(f"{stage}  {title} · " + ("掩码损失" if term == "seg" else "分类损失"),
                     loc="left", fontsize=13, color=INK)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30] if stage == "TP" else [1, 2, 4, 6, 8, 10])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.975, .87), ncol=2, frameon=False)
    fig.text(.52, .035, "训练轮次（epoch）", color=MUTED, ha="center", fontsize=12)
    fig.savefig(OUT / "coco20k-loss.png", dpi=170)
    plt.close(fig)


def smoke_loss():
    summary = json.loads((DATA / "tp26-cpu-epoch200.json").read_bytes())
    losses = {}
    for engine in ("pytorch", "jittor"):
        log = json.loads((DATA / "tp26-cpu-epoch200-logs" / f"{engine}-train.json").read_bytes())
        series = [row["dual_loss_per_image"] for row in log["trace"]]
        if (log["framework"] != engine or log["replay"] != summary["config"]["replay"]
                or log["checkpoint_sha256"] != summary["checkpoints"][engine]
                or len(series) != summary["config"]["optimizer_steps"]
                or not math.isclose(sum(series) / len(series), summary["mean_loss"]["dual_loss_per_image"][engine])):
            raise ValueError(f"{engine} loss log does not match the paired epoch report")
        losses[engine] = series
    steps = list(range(1, len(losses["pytorch"]) + 1))
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 6),
                                      gridspec_kw={"height_ratios": [2.2, 1]})
    fig.subplots_adjust(left=.10, right=.95, bottom=.12, top=.76, hspace=.22)
    heading(fig, "文本提示检测的逐批训练损失", "本地 CPU  /  COCO 200 张  /  batch 4  /  1 轮")
    loss_lines(top, steps, losses["pytorch"], losses["jittor"])
    top.set_ylabel("每图总损失")
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.975, .87), ncol=2, frameon=False)
    delta = [j - p for j, p in zip(losses["jittor"], losses["pytorch"])]
    bottom.axhline(0, color=MUTED, linewidth=.9)
    bottom.plot(steps, delta, color=JITTOR, linewidth=1.5)
    bottom.set_ylabel("差值\nJittor − PyTorch")
    bottom.set_xlabel("训练批次")
    bottom.set_xticks([1, 10, 20, 30, 40, 50])
    fig.savefig(OUT / "tp26-cpu-epoch200-loss.png", dpi=170)
    plt.close(fig)


def epoch_curves():
    with (DATA / "coco20k-epoch-ap.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3))
    fig.subplots_adjust(left=.085, right=.965, bottom=.13, top=.755, wspace=.22, hspace=.54)
    heading(fig, "四阶段训练的验证 AP", "COCO 20k 训练  /  val2017 逐轮验证  /  AP50–95（点）")
    panels = [
        ("TP", "TP  文本提示检测", [10, 20, 30, 40], (10, 44)),
        ("VP", "VP  视觉提示检测", [10, 20, 30], (5, 35)),
        ("PF", "PF  单类检测", [44.5, 45.0, 45.5], (44.4, 45.6)),
        ("SEG", "SEG  实例分割（掩码）", [20, 24, 28, 32], (20, 32)),
    ]
    for ax, (stage, title, yticks, ylim) in zip(axes.flat, panels):
        points = [r for r in rows if r["stage"] == stage]
        epochs = [int(r["epoch"]) for r in points]
        expected = 30 if stage == "TP" else 10
        if epochs != list(range(1, expected + 1)):
            raise ValueError(f"Incomplete epoch series for {stage}")
        ax.set_title(title, loc="left", pad=8, fontsize=14, color=INK, fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.8)
        for key, color, marker, style in [
            ("jittor", JITTOR, "o", "-"), ("pytorch", TORCH, "s", "--")
        ]:
            ax.plot(epochs, [float(r[key + "_ap50_95"]) for r in points],
                    label="Jittor" if key == "jittor" else "PyTorch",
                    color=color, linestyle=style, linewidth=2.1, marker=marker,
                    markersize=4, markerfacecolor="white", markeredgewidth=1.2,
                    markevery=3 if stage == "TP" else 1)
        ax.set_xlim(.65, expected + .35)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30] if stage == "TP" else [1, 2, 4, 6, 8, 10])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.97, .875),
               ncol=2, frameon=False, handlelength=2.4, columnspacing=1.3)
    fig.text(.52, .035, "训练轮次（epoch）", color=MUTED, ha="center", fontsize=12)
    fig.savefig(OUT / "coco-training.png", dpi=170)
    plt.close(fig)


def lvis_benchmarks():
    official = json.loads((DATA / "yoloe26-official-lvis.json").read_text(encoding="utf-8"))
    trained = json.loads((DATA / "lvis-coco20k-release.json").read_text(encoding="utf-8"))
    ap = official["metrics"]["AP"]
    # Historical non-E2E values from YOLOE Table 1, text-prompt column:
    # https://arxiv.org/html/2503.07465v1#S4.T1
    groups = [
        ("YOLOE 原论文  ·  非端到端", [
            ("YOLOE-v8s", 27.9, PAPER, 1), ("YOLOE-11s", 27.5, PAPER, 1)]),
        ("YOLOE-26s  ·  端到端", [
            ("技术报告", official["paper_e2e_ap"], PAPER, 1),
            ("官方权重  /  PyTorch", ap["pytorch"], TORCH, 3),
            ("官方权重  /  Jittor", ap["jittor"], JITTOR, 3)]),
        ("YOLOE-26s  ·  COCO 20k 自训，端到端", [
            ("自训权重  /  PyTorch", trained["original_pytorch"]["lvis"]["AP"], TORCH, 3),
            ("自训权重  /  Jittor", trained["repaired_native_jittor"]["lvis"]["AP"], JITTOR, 3)]),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.65))
    fig.subplots_adjust(left=.285, right=.945, bottom=.14, top=.815)
    heading(fig, "LVIS 文本提示检测", "LVIS minival  /  1,203 个类别  /  bbox Fixed AP（点）")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 36)
    ax.set_xticks(range(0, 36, 5))
    ax.set_xlabel("bbox Fixed AP", labelpad=6, color=MUTED)
    y = 0
    for title, values in groups:
        ax.text(-.35, y, title, transform=ax.get_yaxis_transform(), va="center",
                fontweight="bold", fontsize=13, color=INK)
        for label, value, color, decimals in values:
            y += 1
            ax.text(-.025, y, label, va="center", ha="right",
                    transform=ax.get_yaxis_transform(), fontsize=11, color=MUTED)
            ax.barh(y, value, height=.53, color=color)
            ax.text(value + .4, y, f"{value:.{decimals}f}", va="center", color=INK, fontsize=12)
        y += 1.45
    ax.set_ylim(y - .8, -.55)
    ax.set_yticks([])
    fig.savefig(OUT / "lvis-text-prompt.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="CJK .ttf, .otf or .ttc file")
    parser.add_argument("--loss-only", action="store_true", help="Rebuild just the two loss figures")
    args = parser.parse_args()
    family = "Noto Sans CJK SC"
    if args.font:
        font_manager.fontManager.addfont(args.font)
        family = font_manager.FontProperties(fname=args.font).get_name()
    font_manager.findfont(family, fallback_to_default=False)
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    if not args.loss_only:
        epoch_curves()
        lvis_benchmarks()
    formal_loss()
    smoke_loss()
