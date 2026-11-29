"""Plot signed contributions to LVIS rare-class AP from the measured CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    with source.open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["contribution_to_APr"]))
    selected = rows[:5] + rows[-5:]
    values = [float(r["contribution_to_APr"]) for r in selected]
    labels = [r["category"].replace("_", " ") + f"  ({r['gt_instances']} GT)" for r in selected]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    ax.barh(labels, values, color=["#A64938" if x < 0 else "#246775" for x in values], height=.64)
    for i, x in enumerate(values):
        ax.text(x + (.017 if x > 0 else -.017), i, f"{x:+.3f}",
                ha="left" if x > 0 else "right", va="center", fontsize=10)
    ax.invert_yaxis()
    ax.axvline(0, color="#353D42", linewidth=.9)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DDE2E3", linewidth=.65)
    ax.margins(x=.2)
    ax.set_xlabel("Contribution to APr (Jittor minus PyTorch, AP points)")
    ax.set_title("LVIS minival  |  Five largest decreases and increases", loc="left", fontsize=14)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(args.csv, args.out)
