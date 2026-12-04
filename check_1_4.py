"""1~4차시 산출물을 점검하고 저장된 Valid 결과로 발표용 요점을 출력한다."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "보고서.md"
TOPIC = ROOT / "topic_card.md"
BLANK = "____________________"
READY = {
    1: ("topic_card.md", "CLAUDE.md", "보고서.md", "figures/session01_problem_flow.png"),
    2: ("data_card.md", "prepare.py", "features.py", "data/split/train.json",
        "data/split/valid.json", "figures/01_train_classes.png", "figures/02_train_edges.png"),
    3: ("experiments.py", "ai_log.md", "scoreboard.csv", "results/validation.json",
        "figures/session03_model_comparison.png"),
    4: ("results/selection.json", "results/threshold_review.json", "results/valid_analysis.json",
        "figures/04_overfitting.png", "figures/07_depth_ap.png", "figures/valid_threshold.png",
        "figures/06_pr_curves.png", "figures/valid_results.png", "figures/08_mistakes.png"),
}
STUDENT_FIELDS = (
    ("내 통학길에서 도로 파손이 누구에게 어떤 위험이나 불편을 주는가",
     "내가 본 문제 상황과 실제 사용자", "통학길에서 본 상황과 실제 사용자"),
    ("사진당 후보 하나를 선택한 이유", "사진당 후보 하나를 고르는 이유", "K=1을 정한 이유"),
    ("더 비용이 크다고 생각하는 실수와 이유", "내가 더 비싸다고 판단한 실수와 그 이유",
     "FN·FP 중 더 비용이 크다고 생각하는 실수와 이유"),
    ("사람 규칙과 그 이유(직접)", None, "평가에 쓴 AI 규칙 후보에 대한 네 판단과 근거"),
    ("예상과 결과가 가장 달랐던 모델과 내 설명(직접)", None,
     "결과 확인 뒤의 해석(사전 예상 미기록이면 AI 예상과 결과를 비교)"),
)


def read_json(path):
    return (json.loads((ROOT / path).read_text(encoding="utf-8")))


def pending(lines, marker):
    return next((i for i, line in enumerate(lines) if marker in line and BLANK in line), None)


def fill_student():
    report = REPORT.read_text(encoding="utf-8").splitlines(keepends=True)
    topic = TOPIC.read_text(encoding="utf-8").splitlines(keepends=True)
    print("네가 실제로 관찰하거나 판단한 것을 적어 주세요. 빈 Enter는 건너뜁니다.")
    print("사람 규칙 후보는 평균 윤곽 강도가 0.031236 이하이면 포트홀입니다.")
    print("실험 전에 기록하지 않은 모델별 예상 순위는 그대로 미기록으로 남습니다.")
    updated = False
    topic_updated = False
    for marker, topic_marker, prompt in STUDENT_FIELDS:
        index = pending(report, marker)
        if index is None:
            continue
        answer = input(f"{prompt}: ").strip()
        if not answer:
            continue
        report[index] = report[index].replace(BLANK, answer, 1)
        updated = True
        if topic_marker is not None:
            index = pending(topic, topic_marker)
            if index is not None:
                topic[index] = topic[index].replace(BLANK, answer, 1)
                topic_updated = True
    if updated:
        REPORT.write_text("".join(report), encoding="utf-8")
    if topic_updated:
        TOPIC.write_text("".join(topic), encoding="utf-8")


def check_files():
    print("=== 1~4차시 산출물 ===")
    complete = True
    for session, paths in READY.items():
        missing = [name for name in paths if not (ROOT / name).is_file()]
        print(f"{session}차시: " + ("파일 확인" if not missing else "누락 · " + ", ".join(missing)))
        complete &= not missing
    return complete


def verify_metrics():
    train = read_json("data/split/train.json")
    valid = read_json("data/split/valid.json")
    train_groups = {(row["country"], row["group"]) for row in train}
    valid_groups = {(row["country"], row["group"]) for row in valid}
    if train_groups & valid_groups:
        raise ValueError("Train과 Valid에 같은 사진 번호 그룹이 있습니다.")
    counts = Counter(row["label"] for row in train)
    result = read_json("results/validation.json")
    selection = read_json("results/selection.json")
    with (ROOT / "scoreboard.csv").open(encoding="utf-8", newline="") as file:
        scoreboard = list(csv.DictReader(file))
    if len(scoreboard) != 6 or [row["model"] for row in scoreboard] != [
            row["model"] for row in result["ranking"]]:
        raise ValueError("순위표와 저장한 Valid 결과가 일치하지 않습니다.")
    scores = selection["valid_selected"]
    (tn, fp), (fn, tp) = scores["confusion"]
    if (tn + fp + fn + tp != len(valid)
            or not math.isclose(scores["recall"], tp / (tp + fn))
            or not math.isclose(scores["precision"], tp / (tp + fp))):
        raise ValueError("Valid 혼동행렬과 재현율·정밀도가 일치하지 않습니다.")
    print(f"Train {len(train):,}장(균열 {counts['crack']:,}, 포트홀 {counts['pothole']:,}), "
          f"Valid {len(valid):,}장. 같은 나라·번호 그룹의 중복 0개.")
    return result, selection, (tn, fp, fn, tp)


def show_results(result, selection, confusion):
    print("\n=== 3차시 · 순위표와 모델 비교 그래프 ===")
    print("그림: figures/session03_model_comparison.png")
    print("기본 임계값 0.5에서 같은 Valid로 비교한 결과입니다.")
    for rank, row in enumerate(result["ranking"], 1):
        print(f"{rank}. {row['model']:<11} 재현율 {row['recall']:6.1%}  정밀도 {row['precision']:6.1%}")
    print("\n=== 4차시 · 과적합 그래프와 선택 이유 3줄 ===")
    print("그림: figures/04_overfitting.png (Train·Valid 재현율과 F2)")
    for depth in result["overfitting"]:
        print(f"깊이 {str(depth['depth']):<9} Train 재현율 {depth['train_recall']:6.1%}  "
              f"Valid 재현율 {depth['valid_recall']:6.1%}")
    _, fp, fn, tp = confusion
    m = selection["valid_selected"]
    from result_history import analysis_is_current
    if not analysis_is_current(ROOT):
        print("주의: 보조 분석이 최신 Train·Valid 결과와 다릅니다. run_project.py를 실행하면 자동으로 다시 계산됩니다.")
    analysis = read_json("results/valid_analysis.json")
    same = {name: row["same_recall"][f"{analysis['target_recall']:.2f}"]
            for name, row in analysis["models"].items()}
    svm = next(row for row in result["ranking"] if row["model"] == "svm")
    boot = next(row for row in analysis["bootstrap"] if row["pair"][1] == "svm")
    print("그림: figures/07_depth_ap.png (임계값과 무관한 PR-AUC: 깊이 "
          + " → ".join(f"{row['valid_ap']:.3f}" for row in analysis["depth"]) + ")")
    print(f"0.5에서는 SVM(정밀도 {svm['precision']:.1%}, 재현율 {svm['recall']:.1%})이 더 좋아 보인다. "
          "그림: figures/06_pr_curves.png")
    print("1. 포트홀이 드물어 실제 포트홀을 찾아낸 비율인 재현율을 우선했다.")
    print(f"2. 같은 재현율 {analysis['target_recall']:.2f} 이상에서 정밀도는 랜덤 포레스트 "
          f"{same['forest']['precision']:.1%}, SVM {same['svm']['precision']:.1%}, "
          f"부스팅 {same['boosting']['precision']:.1%}이다.")
    print(f"3. 랜덤 포레스트의 정밀도와 PR-AUC({analysis['models']['forest']['ap']:.3f})가 가장 높아 선택했다. "
          f"단 SVM과의 재현율 차이 95% 구간은 {boot['recall_diff_ci'][0]:+.3f}~{boot['recall_diff_ci'][1]:+.3f}이다.")
    print(f"보조 그림: figures/valid_results.png, figures/08_mistakes.png (포트홀 {tp + fn}장 중 {tp}장 발견, "
          f"{fn}장 놓침, 오탐 {fp}장)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fill-student", action="store_true", help="본인 답을 받아 보고서와 주제 카드의 빈칸을 채운다")
    args = parser.parse_args()
    if not check_files():
        parser.exit(1, "누락 파일을 확인하세요.\n")
    if args.fill_student:
        fill_student()
    try:
        show_results(*verify_metrics())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"검증 오류: {error}\n")
    remaining = [prompt for marker, _, prompt in STUDENT_FIELDS
                 if pending(REPORT.read_text(encoding="utf-8").splitlines(), marker) is not None]
    print("\n=== 학생/교사 확인 ===")
    for item in remaining:
        print(f"- 직접 작성: {item}")
    print("- 모델별 사전 예상 미기록은 사후 기록으로 바꾸지 않습니다.")
    print("- 2차시 전처리 확인과 교사 확인은 학생이 직접 기록합니다.")
    print("- 이 코드는 Test 파일을 열지 않습니다.")


if __name__ == "__main__":
    main()
