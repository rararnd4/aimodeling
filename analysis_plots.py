"""results/valid_analysis.json으로 4차시 보조 분석 그림을 그린다. Test는 읽지 않는다."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageOps

from features import read_gray

ROOT = Path(__file__).resolve().parent
INK, MUTED = "#182a32", "#496169"
COLORS = {"forest": "#087b71", "svm": "#d9772b", "boosting": "#355e9d", "logistic": "#9a9a9a"}
NAMES = {"forest": "랜덤 포레스트", "svm": "SVM", "boosting": "부스팅", "logistic": "로지스틱 회귀"}
KIND = {"FN": "실제 포트홀 → 균열로 예측(놓침)", "FP": "실제 균열 → 포트홀로 예측(오탐)"}


def use_korean_font():
    font = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.size": 12, "axes.unicode_minus": False})


def plot_pr_curves(analysis, out):
    """같은 재현율에서 모델의 정밀도를 비교하는 정밀도-재현율 곡선."""
    use_korean_font()
    target = analysis["target_recall"]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, row in analysis["models"].items():
        curve = row["curve"]
        ax.plot(curve["recall"], curve["precision"], color=COLORS[name], lw=2.4 if name == "forest" else 1.4,
                drawstyle="steps-post", label=f"{NAMES[name]} (PR-AUC {row['ap']:.3f})")
        ax.scatter(row["default"]["recall"], row["default"]["precision"], color=COLORS[name], s=45, zorder=3)
        ax.scatter(row["tuned"]["recall"], row["tuned"]["precision"], color=COLORS[name], marker="*",
                   s=170, edgecolor=INK, zorder=4)
    ax.axvline(target, color=INK, ls=":", lw=1)
    ax.text(target + .008, .96, f"재현율 {target:.2f}", fontsize=10, color=MUTED)
    ax.scatter([], [], color="gray", s=45, label="임계값 0.5")
    ax.scatter([], [], color="gray", marker="*", s=150, edgecolor=INK, label="조정한 임계값(F2 최대)")
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Valid 포트홀 재현율", ylabel="Valid 정밀도",
           title="4차시 · 같은 재현율에서 본 모델별 정밀도 (Valid)")
    ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.grid(alpha=.25)
    fig.savefig(out / "06_pr_curves.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_depth_ap(analysis, out):
    """임계값과 무관한 PR-AUC로 본 깊이별 성능과 Train 교차검증 재현율."""
    use_korean_font()
    rows = analysis["depth"]
    labels = [str(row["depth"]) if row["depth"] != "unlimited" else "제한 없음" for row in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    values = [row["valid_ap"] for row in rows]
    ax1.plot(labels, values, marker="o", color=COLORS["forest"], lw=2)
    for i, v in enumerate(values):
        ax1.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=10)
    ax1.set(ylim=(0, .65), xlabel="랜덤 포레스트 최대 깊이", ylabel="Valid PR-AUC",
            title="임계값과 무관한 비교 (PR-AUC)")
    for key, label, style in (("train_fit", "Train(학습한 사진 그대로)", "--"),
                              ("train_cv", "Train 교차검증", "-"),
                              ("valid_tuned", "Valid(조정한 임계값)", "-")):
        ax2.plot(labels, [row[key]["recall"] for row in rows], marker="o", ls=style, label=label)
    ax2.set(ylim=(0, 1.05), xlabel="랜덤 포레스트 최대 깊이", ylabel="포트홀 재현율",
            title="임계값을 조정한 뒤의 Train·Valid 재현율")
    ax2.legend(fontsize=9, frameon=False)
    for ax in (ax1, ax2):
        ax.grid(alpha=.25)
    fig.suptitle("4차시 · 나무 깊이 다시 보기", fontsize=16, weight="bold", color=INK)
    fig.savefig(out / "07_depth_ap.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_mistakes(analysis, out):
    """선택한 모델이 Valid에서 틀린 사진 2장과 모델별 점수."""
    use_korean_font()
    cases = analysis["mistakes"]
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.6 * len(cases)), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1, 1.25]})
    for panels, case in zip(axes, cases):
        path = ROOT / "data" / case["photo"]
        with Image.open(path) as photo:
            panels[0].imshow(ImageOps.exif_transpose(photo).convert("RGB"))
        panels[0].set_title(f"{Path(case['photo']).name}\n{KIND[case['kind']]}", fontsize=11)
        panels[1].imshow(read_gray(path), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        panels[1].set_title("모델이 보는 64×64 회색조", fontsize=11)
        for panel in panels[:2]:
            panel.set_axis_off()
        names = list(case["scores"])
        scores = [case["scores"][n] for n in names]
        thresholds = [case["thresholds"][n] for n in names]
        y = range(len(names))
        panels[2].barh(y, scores, color=[COLORS[n] for n in names], height=.55)
        panels[2].scatter(thresholds, y, marker="|", s=420, color=INK, zorder=3)
        panels[2].set_yticks(list(y), [NAMES[n] for n in names])
        panels[2].invert_yaxis()
        panels[2].set(xlim=(0, max(max(scores), max(thresholds)) * 1.35 + .02), xlabel="포트홀 점수")
        panels[2].set_title("점수가 임계값(검은 선)을 넘으면 포트홀", fontsize=11)
    fig.suptitle("4차시 · 랜덤 포레스트가 Valid에서 틀린 사례", fontsize=16, weight="bold", color=INK)
    fig.text(.01, .002, "원본 사진: Arya 외, RDD2020 (CC BY-NC 3.0)", fontsize=8, color=MUTED)
    fig.savefig(out / "08_mistakes.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_all(analysis, out):
    out.mkdir(parents=True, exist_ok=True)
    plot_pr_curves(analysis, out)
    plot_depth_ap(analysis, out)
    plot_mistakes(analysis, out)
