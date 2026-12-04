from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import extract_features, make_preprocessor
from prepare import CLASSES, DATA, ROOT


def main():
    train = json.loads((DATA / "split/train.json").read_text(encoding="utf-8"))
    counts = Counter(row["label"] for row in train)
    paths = [DATA / row["path"] for row in train]
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    bars = ax.bar(CLASSES, [counts[label] for label in CLASSES], color=["#356e8a", "#c05b36"])
    ax.bar_label(bars, padding=3)
    ax.set(ylim=(0, max(counts.values()) * 1.2), ylabel="Photos", title="Road damage labels (Train)")
    fig.savefig(output / "01_train_classes.png", dpi=160)
    plt.close(fig)

    edges = extract_features(paths)[:, 64:].mean(axis=1)
    values = [[score for row, score in zip(train, edges) if row["label"] == label] for label in CLASSES]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    ax.boxplot(values, tick_labels=CLASSES)
    ax.set(ylabel="Mean adjacent pixel difference (0–1)", title="Edge strength by label (Train)")
    fig.savefig(output / "02_train_edges.png", dpi=160)
    plt.close(fig)
    print("윤곽 강도 중앙값:", dict(zip(CLASSES, [round(float(np.median(v)), 4) for v in values])))
    print("Train 전처리:", make_preprocessor().fit_transform(paths).shape)


if __name__ == "__main__":
    main()
