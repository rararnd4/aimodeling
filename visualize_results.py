"""저장된 Valid 결과로 모델 비교 그래프와 혼동행렬을 그린다."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter


project = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=project / "figures" / "valid_results.png",
                    help="저장할 PNG 파일 경로")
output = parser.parse_args().output

# 이미 계산한 Valid 지표만 읽는다. 모델 학습이나 Test 평가는 하지 않는다.
review = json.loads((project / "results/threshold_review.json").read_text(encoding="utf-8"))
selected = json.loads((project / "results/selection.json").read_text(encoding="utf-8"))
font_path = Path("/System/Library/Fonts/AppleSDGothicNeo.ttc")
if font_path.is_file():
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams.update({"font.size": 13, "axes.unicode_minus": False})

ink = "#182a32"
muted = "#52656d"
teal = "#087b71"
blue = "#355e9d"
labels = {"forest": "랜덤 포레스트", "boosting": "부스팅", "svm": "SVM", "logistic": "로지스틱 회귀"}
fig = plt.figure(figsize=(12, 5.3), facecolor="white")
gs = fig.add_gridspec(1, 2, left=.16, right=.955, top=.70, bottom=.175,
                      width_ratios=[1.38, 1], wspace=.56)
fig.text(.055, .938, "도로 파손 분류 결과", fontsize=25, weight="bold", color=ink, va="top")
matrix = selected["valid_selected"]["confusion"]
cracks, potholes = (sum(row) for row in matrix)
selected_name = labels.get(selected["model"], selected["model"])
fig.text(.055, .855, f"Valid {cracks+potholes:,}장 · 실제 포트홀 {potholes:,}장 / 균열 {cracks:,}장",
         color=muted, fontsize=14, va="top")

ax = fig.add_subplot(gs[0])
ax.set_title("모델별 재현율과 정밀도", loc="left", color=ink, weight="bold", pad=10)
positions = list(range(len(review)))
# 각 모델마다 재현율과 정밀도 막대를 같은 축에 그린다.
for metric, color, offset, name in (
    ("recall", teal, -.17, "재현율"),
    ("precision", blue, .17, "정밀도"),
):
    values = [r["valid"][metric] for r in review]
    bars = ax.barh([i + offset for i in positions], values, height=.28, color=color, label=name)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4, color=ink, fontsize=11)
ax.set_yticks(positions, [labels[r["model"]] for r in review], color=ink)
ax.invert_yaxis()
ax.set_xlim(0, 1.1)
ax.set_xticks([0, .2, .4, .6, .8, 1])
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.tick_params(axis="both", length=0, labelcolor=muted)
ax.grid(axis="x", color="#dce4e5", linewidth=.7)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(0, -.12), ncol=2, frameon=False, borderaxespad=0)

# 혼동행렬의 행은 실제 유형, 열은 모델이 예측한 유형이다.
ax = fig.add_subplot(gs[1])
ax.set_title(f"{selected_name} 혼동행렬", loc="left", color=ink, weight="bold", pad=16)
ax.set_xlim(-.5, 1.5)
ax.set_ylim(1.5, -.5)
ax.set_xticks([0, 1], ["균열", "포트홀"])
ax.set_yticks([0, 1], ["균열", "포트홀"])
ax.set_xlabel("예측 유형", color=muted, labelpad=7)
ax.set_ylabel("실제 유형", color=muted, labelpad=7)
ax.tick_params(axis="both", length=0, labelcolor=ink)
ax.spines[:].set_visible(False)
mesh_labels = [["정확히 분류", "포트홀 오탐"], ["포트홀 놓침", "포트홀 발견"]]
for y, row in enumerate(matrix):
    for x, value in enumerate(row):
        hit = x == y
        ax.add_patch(Rectangle((x - .475, y - .475), .95, .95,
                               color="#d7eeea" if hit else "#f7e6dc", linewidth=0))
        ax.text(x, y - .09, str(value), ha="center", va="center", color=ink, fontsize=24, weight="bold")
        ax.text(x, y + .20, mesh_labels[y][x], ha="center", va="center", color=muted, fontsize=11)

fig.text(.055, .033, f"모델별 Valid 임계값 조정 후 비교 · {selected_name} 임계값 {selected['threshold']:.4f}",
         color=muted, fontsize=11)
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180)
plt.close(fig)
print(f"그래프 저장: {output.resolve()}")
