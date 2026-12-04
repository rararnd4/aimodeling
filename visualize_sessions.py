"""1~3차시의 프로젝트 흐름, Train 탐색, Valid 모델 비교를 그림으로 저장한다."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image, ImageOps

from features import extract_features, read_gray


ROOT = Path(__file__).resolve().parent
TEAL = "#087b71"
BLUE = "#355e9d"
INK = "#182a32"
MUTED = "#496169"
DAMAGE = {"crack": "균열", "pothole": "포트홀"}
MODELS = {"logistic": "로지스틱 회귀", "human_rule": "윤곽 규칙(AI 제안)",
          "boosting": "부스팅", "svm": "SVM", "forest": "랜덤 포레스트",
          "majority": "항상 균열"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, out, name):
    target = out / name
    fig.savefig(target, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"저장: {target}")


def plot_problem(out):
    """1차시: 사진을 신고로 연결하는 절차."""
    fig, ax = plt.subplots(figsize=(12, 3.3), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.025, .92, "1차시  ·  통학길 도로 파손 신고 도우미", fontsize=24, weight="bold", color=INK)
    ax.text(.025, .77, "사진을 찍은 시민이 위치와 파손 유형을 정리해 신고하도록 돕는다.", color=MUTED)
    steps = [("파손 사진", "도로 표면을 촬영"), ("유형 후보", "균열 또는 포트홀"),
             ("사용자 확인", "위치와 유형 확인"), ("신고 초안", "문구 복사와 사진 첨부")]
    centers = [.13, .375, .62, .865]
    for i, (x, (title, detail)) in enumerate(zip(centers, steps), start=1):
        ax.text(x, .51, f"{i:02}", ha="center", va="center", color=TEAL, fontsize=14, weight="bold")
        ax.text(x, .37, title, ha="center", va="center", color=INK, fontsize=18, weight="bold")
        ax.text(x, .22, detail, ha="center", va="center", color=MUTED, fontsize=12)
        if i < len(steps):
            ax.annotate("", xy=(x + .179, .37), xytext=(x + .078, .37),
                        arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 1.7})
    save(fig, out, "session01_problem_flow.png")


def plot_train(rows, out):
    """2차시: Train 라벨 분포와 평균 윤곽의 분포를 확인한다."""
    counts = Counter(row["label"] for row in rows)
    classes = list(DAMAGE)
    paths = [ROOT / "data" / row["path"] for row in rows]
    # 첫 64열은 밝기다. 남은 좌우·상하 윤곽 128열을 사진마다 평균 낸다.
    edges = extract_features(paths)[:, 64:].mean(axis=1)
    by_class = [[edge for row, edge in zip(rows, edges) if row["label"] == key]
                for key in classes]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.8), layout="constrained")
    fig.suptitle(f"2차시  ·  Train 데이터 탐색 ({len(rows):,}장)", fontsize=21, weight="bold", color=INK)
    bars = ax1.bar([DAMAGE[key] for key in classes], [counts[key] for key in classes],
                   color=[TEAL, BLUE], width=.58)
    ax1.bar_label(bars, labels=[f"{counts[key]:,}장 ({counts[key]/len(rows):.1%})"
                               for key in classes], padding=5)
    ax1.set(title="유형별 사진 수", ylabel="사진 수(장)", ylim=(0, max(counts.values()) * 1.2))
    ax2.boxplot(by_class, tick_labels=[DAMAGE[key] for key in classes],
                medianprops={"color": "#ab4f2d", "linewidth": 2})
    ax2.set(title="평균 윤곽 강도 분포", ylabel="사진당 평균 밝기 차이 (0~1)")
    save(fig, out, "session02_train_exploration.png")
    quartiles = [np.quantile(values, (.25, .75)) for values in by_class]
    summary = {
        "counts": dict(counts),
        "medians": {key: float(np.median(values)) for key, values in zip(classes, by_class)},
        "iqr_overlap": bool(max(q[0] for q in quartiles) <= min(q[1] for q in quartiles)),
    }
    (out / "train_summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")


def plot_preprocessing(rows, out):
    """2차시: Train 사례에 실제 전처리 함수를 적용한 예시."""
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .04, 1, .96))
    fig.suptitle("2차시  ·  원본 사진에서 구역별 특징까지", fontsize=21, weight="bold", color=INK)
    fig.text(.025, .016, "원본 사진: Arya 외, RDD2020 (CC BY-NC 3.0) · https://doi.org/10.17632/5ty2wb6gvg.1",
             color=MUTED, fontsize=9)
    for label, panels in zip(DAMAGE, axes):
        sample = next(row for row in rows if row["label"] == label)
        path = ROOT / "data" / sample["path"]
        with Image.open(path) as photo:
            panels[0].imshow(ImageOps.exif_transpose(photo).convert("RGB"))
        panels[0].set_title(f"{DAMAGE[label]} 원본")
        panels[1].imshow(read_gray(path), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        panels[1].set_title("64×64 회색조")
        features = extract_features([path])[0]
        # 그래프에는 192개 중 첫 64개인 구역별 평균 밝기만 예시로 표시한다.
        panels[2].imshow(features[:64].reshape(8, 8), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        panels[2].set_title("8×8 구역의 평균 밝기")
        for panel in panels:
            panel.set_axis_off()
    save(fig, out, "session02_preprocessing.png")


def plot_comparison(out):
    """3차시: 기준선과 모델의 기본 임계값 Valid 순위표."""
    rows = read_json(ROOT / "results" / "validation.json")["ranking"]
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    ypos = np.arange(len(rows))
    for metric, shift, color, label in (("recall", -.17, TEAL, "재현율"),
                                        ("precision", .17, BLUE, "정밀도")):
        values = [row[metric] for row in rows]
        bars = ax.barh(ypos + shift, values, height=.28, color=color, label=label)
        # 재현율과 정밀도가 모두 0인 기준선은 숫자 하나만 표시한다.
        ax.bar_label(bars, labels=[f"{value:.1%}" if value or metric == "recall" else ""
                                  for value in values], padding=5, fontsize=11)
    ax.set_yticks(ypos, [MODELS[row["model"]] for row in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.09), xlabel="Valid 점수 · 모델 기본 임계값 0.5",
           title="3차시  ·  기준선 2개와 분류 모델 4개 비교")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=.25)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    save(fig, out, "session03_model_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    korean_font = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
    if korean_font.is_file():
        font_manager.fontManager.addfont(korean_font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=korean_font).get_name()
    plt.rcParams.update({"font.size": 13, "axes.unicode_minus": False})
    train = read_json(ROOT / "data" / "split" / "train.json")
    plot_problem(args.output_dir)
    plot_train(train, args.output_dir)
    plot_preprocessing(train, args.output_dir)
    plot_comparison(args.output_dir)


if __name__ == "__main__":
    main()
