"""저장된 1~4차시 그림과 Valid 결과를 로컬 브라우저에서 표시한다."""

from html import escape
from itertools import count
import json
import math
import subprocess
import sys
import webbrowser

from result_history import archive_result, versions

LABELS = {"forest": "랜덤 포레스트", "boosting": "부스팅", "svm": "SVM",
          "logistic": "로지스틱 회귀", "majority": "최빈 기준선", "human_rule": "윤곽 규칙"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


COUNTRIES = {"Czech": "체코", "Japan": "일본"}


def josa(word, pair):
    """받침에 맞는 조사. pair 예: ("이", "가"), ("과", "와"), ("은", "는")."""
    last = word.rstrip()[-1]
    if "가" <= last <= "힣":
        final = (ord(last) - ord("가")) % 28 != 0
    else:  # 영문 약어는 읽는 소리로 판단한다(엘·엠·엔·알로 끝나면 받침).
        final = last.upper() in "LMNR"
    return word + (pair[0] if final else pair[1])


def depth_name(row):
    return "제한 없음" if row["depth"] == "unlimited" else str(row["depth"])


def pct(value):
    return f"{value:.1%}"


def verdict(archive, selection):
    """저장된 수치로 결론 문장을 만든다. 결과가 바뀌면 문장도 함께 바뀐다."""
    validation = read_json(archive / "validation.json")
    analysis = read_json(archive / "valid_analysis.json")
    chosen = selection["model"]
    name = LABELS.get(chosen, chosen)
    ranking = {row["model"]: row for row in validation["ranking"]}
    models = analysis["models"]
    target = f"{analysis['target_recall']:.2f}"
    base = ranking[chosen]
    dominators = [m for m in models if m != chosen
                  and ranking[m]["precision"] >= base["precision"] and ranking[m]["recall"] >= base["recall"]
                  and (ranking[m]["precision"], ranking[m]["recall"]) != (base["precision"], base["recall"])]

    def best_at(key):
        values = {m: row["same_recall"][key] for m, row in models.items() if row["same_recall"][key]}
        return max(values, key=lambda m: values[m]["precision"]) if values else None

    winner = best_at(target)
    ap_winner = max(models, key=lambda m: models[m]["ap"])
    other_targets = [(k, best_at(k)) for k in models[chosen]["same_recall"] if k != target]
    flip_by = {}
    for k, w in other_targets:
        if w and w != winner:
            flip_by.setdefault(w, []).append(f"{float(k):.2f}")
    flips = [f"재현율 {'·'.join(ks)} 이상에서는 {josa(LABELS[w], ('이', '가'))}" for w, ks in flip_by.items()]
    tuned_tp = {m: row["tuned"]["tp"] for m, row in models.items()}
    rivals = [row for row in analysis["bootstrap"]]
    close = [row for row in rivals if row["recall_diff_ci"][0] <= 0 <= row["recall_diff_ci"][1]]
    gap = max((abs(tuned_tp[chosen] - tuned_tp[row["pair"][1]]) for row in rivals), default=0)
    keep = winner == chosen and ap_winner == chosen
    if keep:
        decision = (f"같은 재현율 {target} 이상에서 {name}의 정밀도"
                    + (f"와 PR-AUC가 가장 높아" if ap_winner == chosen else "가 가장 높아")
                    + " 선택을 유지한다.")
    else:
        decision = (f"같은 재현율 {target} 이상에서는 {LABELS.get(winner, winner)}, PR-AUC는 "
                    f"{josa(LABELS.get(ap_winner, ap_winner), ('이', '가'))} 가장 높다. "
                    f"선택한 {josa(name, ('을', '를'))} 다시 검토해야 한다.")
    if close:
        caution = (f"다만 {josa(', '.join(LABELS[r['pair'][1]] for r in close), ('과', '와'))}의 재현율 차이는 부트스트랩 95% 구간이 "
                   f"0을 포함하는 우연 범위다(조정 임계값에서 찾은 포트홀 차이 최대 {gap}장).")
    else:
        caution = "부트스트랩 95% 구간이 모두 0을 포함하지 않아 차이가 우연만은 아니다."
    if flips:
        caution += " " + ", ".join(flips) + " 앞서므로 목표 재현율에 따라 순위가 바뀐다."
    if dominators:
        at_half = (f"임계값 0.5에서는 {josa(', '.join(LABELS[m] for m in dominators), ('이', '가'))} {name}보다 정밀도와 재현율이 "
                   "모두 높아 보이지만, 0.5는 모델마다 의미가 달라 공정한 비교가 아니다.")
    else:
        at_half = f"임계값 0.5에서 {name}보다 정밀도와 재현율이 모두 높은 모델은 없다."
    return {"chosen": chosen, "name": name, "dominators": dominators, "winner": winner,
            "ap_winner": ap_winner, "keep": keep, "decision": decision, "caution": caution,
            "at_half": at_half, "target": target}


def captions(archive, selection):
    """그림마다 무엇을 그렸나 · 읽는 법 · 결과 · 그래서 를 실측값으로 만든다."""
    train = read_json(archive / "figures" / "train_summary.json")
    validation = read_json(archive / "validation.json")
    review = {row["model"]: row for row in read_json(archive / "threshold_review.json")}
    analysis = read_json(archive / "valid_analysis.json")
    judge = verdict(archive, selection)
    crack, hole = (train["counts"][name] for name in ("crack", "pothole"))
    medians = train["medians"]
    ranking = {row["model"]: row for row in validation["ranking"]}
    top = max(validation["ranking"], key=lambda row: (row["recall"], row["precision"]))
    depths = validation["overfitting"]
    first, last = depths[0], depths[-1]
    best_f2 = max(depths, key=lambda row: row["valid"])
    before, after = selection["valid_default"], selection["valid_selected"]
    (true_crack, false_alarm), (missed, found) = after["confusion"]
    chosen, name, target = judge["chosen"], judge["name"], judge["target"]
    models = analysis["models"]
    order = [chosen] + [m for m in ("svm", "boosting", "logistic", "forest") if m != chosen and m in models]
    same = {model: models[model]["same_recall"][target] for model in order}
    rows = analysis["depth"]
    best_ap = max(rows, key=lambda row: row["valid_ap"])
    increasing = all(b["valid_ap"] >= a["valid_ap"] for a, b in zip(rows, rows[1:]))
    final_depth = rows[-1]
    cv_gap = abs(final_depth["train_cv"]["recall"] - final_depth["valid_tuned"]["recall"])
    countries = review[chosen]["countries"]
    weak = [(c, v) for c, v in countries.items() if v["recall"] < .2]
    country_text = ", ".join(f"{COUNTRIES.get(c, c)} {v['confusion'][1][1]}/{sum(v['confusion'][1])}장"
                             for c, v in countries.items())
    cases = {case["kind"]: case for case in analysis["mistakes"]}
    shared = 0

    def case_text(kind):
        nonlocal shared
        case = cases.get(kind)
        if case is None:
            return "해당 사례가 없다."
        scores = case["scores"]
        wrong = [LABELS[m] for m in scores if m != chosen
                 and (scores[m] >= case["thresholds"][m]) != (kind == "FN")]
        shared += len(wrong)
        return (f"{case['photo'].split('/')[-1]}: {name} 점수 {scores[chosen]:.3f} "
                f"(임계값 {case['thresholds'][chosen]:.3f}). 같은 사진을 함께 틀린 다른 모델: "
                f"{', '.join(wrong) if wrong else '없음'}.")

    mistake_result = "놓친 사례 — " + case_text("FN") + " 오탐 사례 — " + case_text("FP")
    half_f2_note = ("0.5만 보면 얕은 나무가 낫다." if best_f2["depth"] != last["depth"]
                    else "0.5에서도 깊이 제한 없는 나무가 가장 낫다.")
    depth_meaning = (
        (f"PR-AUC가 깊이 {depth_name(best_ap)}에서 가장 높다. " if not increasing else
         "깊을수록 PR-AUC가 높다. ")
        + ("0.5에서 보인 Train·Valid 차이는 대부분 학습한 사진을 다시 본 효과다. "
           if cv_gap < .15 else "임계값을 조정해도 교차검증과 Valid 차이가 커서 과적합을 의심해야 한다. ")
        + ("깊이 제한 없는 모델을 최종으로 쓰는 근거가 된다." if best_ap is final_depth
           else f"깊이 {depth_name(best_ap)}로 바꾸는 것도 검토할 만하다."))

    return (
        ("문제 정의", ((
            "session01_problem_flow.png", "사진 촬영부터 신고 초안까지",
            {"무엇을 그렸나": "이 도구를 쓰는 순서다. 사진 → 모델의 유형 후보 → 사용자 확인 → 신고 문구.",
             "읽는 법": "왼쪽에서 오른쪽으로 진행한다. 모델이 하는 일은 두 번째 칸(유형 후보 1개, K=1)뿐이다.",
             "결과": "위치와 최종 유형은 사용자가 확인하고, 사진 첨부와 제출도 사용자가 안전신문고에서 직접 한다.",
             "그래서": "모델이 틀려도 사용자가 고칠 수 있는 구조다. 그래서 포트홀을 놓치는 실수(FN)를 "
                      "잘못 표시하는 실수(FP)보다 더 비싸게 보고 재현율을 1순위 지표로 정했다."}),)),
        ("데이터와 전처리", (
            ("session02_train_exploration.png", "Train 사진 수와 윤곽 강도 분포",
             {"무엇을 그렸나": "왼쪽은 Train의 유형별 사진 수, 오른쪽은 사진마다 계산한 평균 윤곽 강도"
                             "(이웃 픽셀 밝기 차이의 평균)의 상자그림이다.",
              "읽는 법": "상자는 가운데 50% 사진의 범위, 상자 안 선은 중앙값이다. 두 상자가 많이 겹칠수록 "
                       "그 값 하나로는 두 유형을 나누기 어렵다.",
              "결과": f"균열 {crack:,}장, 포트홀 {hole:,}장({hole/(crack+hole):.2%})이다. 윤곽 중앙값은 "
                     f"균열 {medians['crack']:.4f}, 포트홀 {medians['pothole']:.4f}다. "
                     + ("두 상자가 겹친다." if train["iqr_overlap"] else "두 상자는 겹치지 않는다."),
              "그래서": f"'항상 균열'만 답해도 Train 정확도가 {crack/(crack+hole):.1%}다. 그래서 정확도 대신 "
                       "재현율을 본다. "
                       + ("평균 윤곽 하나로는 부족해서 구역별 특징 192개를 만들었다." if train["iqr_overlap"]
                          else "평균 윤곽만으로도 어느 정도 나뉘지만, 위치 정보를 더하려고 구역별 특징 192개를 만들었다.")}),
            ("session02_preprocessing.png", "원본 사진을 회색조와 구역별 밝기로 바꾼 예시",
             {"무엇을 그렸나": "윗줄은 균열, 아랫줄은 포트홀 Train 사진 하나씩이다. 원본 → 가운데를 자른 "
                             "64×64 회색조 → 8×8 구역 평균 밝기 순서다.",
              "읽는 법": "오른쪽 칸 하나하나가 모델 입력 숫자 하나다. 여기에 보이는 밝기 64개에 가로 윤곽 64개, "
                       "세로 윤곽 64개를 더해 사진 한 장이 숫자 192개가 된다.",
              "결과": "64×64로 줄이면 멀리 있는 작은 파손은 몇 픽셀만 남는다. 도로 밖 장면(하늘, 나무, "
                     "차량 보닛 등)도 그대로 입력에 들어간다.",
              "그래서": "모델은 파손만 보는 것이 아니라 장면 전체의 밝기 배치를 본다. 4차시 오분류 사례와 "
                       "함께 확인한다."}),
        )),
        ("기준선과 모델 비교", ((
            "session03_model_comparison.png", "기본 임계값 0.5에서 비교한 Valid 점수",
            {"무엇을 그렸나": "기준선 2개(항상 균열, 평균 윤곽 규칙)와 모델 4개를 같은 Valid "
                            f"{after['total']:,}장에서 비교했다. 초록은 재현율, 파랑은 정밀도다.",
             "읽는 법": "재현율은 실제 포트홀 중 찾은 비율, 정밀도는 포트홀이라고 한 것 중 맞은 비율이다. "
                      "모든 모델이 점수 0.5 이상이면 포트홀이라는 같은 규칙을 쓴다.",
             "결과": f"재현율 1위는 {LABELS.get(top['model'], top['model'])}({pct(top['recall'])}, 정밀도 "
                    f"{pct(top['precision'])})다. {name}는 정밀도 {pct(ranking[chosen]['precision'])}, "
                    f"재현율 {pct(ranking[chosen]['recall'])}다. " + judge["at_half"],
             "그래서": "랜덤 포레스트 점수는 나무들 중 포트홀에 투표한 비율이라 0.5를 넘기 어렵다. 이 그림은 "
                      "'0.5에서는 이랬다'는 출발점이고, 최종 비교는 4차시에서 임계값을 맞춘 뒤 한다."}),)),
        ("과적합과 최종 모델 선택", (
            ("04_overfitting.png", "나무 깊이에 따른 Train·Valid 점수 (임계값 0.5)",
             {"무엇을 그렸나": "랜덤 포레스트의 최대 깊이 하나만 2, 4, 8, 16, 제한 없음으로 바꾸며 "
                             "Train과 Valid의 재현율·F2를 그렸다.",
              "읽는 법": "두 선의 간격이 벌어질수록 Train 사진을 외웠다는 뜻(과적합)이다.",
              "결과": f"깊이 {depth_name(first)} → {depth_name(last)}에서 Train 재현율은 "
                     f"{pct(first['train_recall'])} → {pct(last['train_recall'])}, Valid는 "
                     f"{pct(first['valid_recall'])} → {pct(last['valid_recall'])}이다. "
                     f"0.5 기준 Valid F2는 깊이 {depth_name(best_f2)}에서 가장 높았다.",
              "그래서": half_f2_note + " 하지만 이 그림은 0.5에 묶여 있으므로 다음 그림에서 "
                       "임계값과 무관하게 다시 확인한다."}),
            ("07_depth_ap.png", "나무 깊이 다시 보기: PR-AUC와 조정 후 재현율",
             {"무엇을 그렸나": "왼쪽은 깊이별 Valid PR-AUC(모든 임계값을 통틀어 포트홀을 위쪽에 잘 "
                             "줄 세우는지), 오른쪽은 임계값을 조정한 뒤의 재현율이다.",
              "읽는 법": "점선(Train 그대로)은 외운 사진을 다시 본 점수라 믿지 않는다. Train을 5조각으로 "
                       "나눠 안 본 조각에서 잰 '교차검증' 선과 Valid 선을 비교한다.",
              "결과": f"PR-AUC는 깊이 {depth_name(rows[0])}에서 {rows[0]['valid_ap']:.3f}, 제한 없음에서 "
                     f"{final_depth['valid_ap']:.3f}이고 최고는 깊이 {depth_name(best_ap)}"
                     f"({best_ap['valid_ap']:.3f})다. 제한 없음의 Train 교차검증 재현율 "
                     f"{pct(final_depth['train_cv']['recall'])}, Valid {pct(final_depth['valid_tuned']['recall'])}다.",
              "그래서": depth_meaning}),
            ("valid_threshold.png", f"{name}의 임계값에 따른 정밀도·재현율",
             {"무엇을 그렸나": "임계값을 0에서 1까지 바꿀 때 Valid의 정밀도, 재현율, F2다. 점선이 고른 임계값이다.",
              "읽는 법": "임계값을 낮추면 포트홀이라고 하는 사진이 늘어 재현율은 오르고 정밀도는 내려간다. "
                       "F2는 재현율을 정밀도보다 2배 중요하게 본 점수로, 가장 높은 지점을 골랐다.",
              "결과": f"0.5 → {selection['threshold']:.4f}로 바꾸면 재현율 {pct(before['recall'])} → "
                     f"{pct(after['recall'])}, 정밀도 {pct(before['precision'])} → {pct(after['precision'])}다. "
                     f"찾은 포트홀은 {before['confusion'][1][1]}장 → {found}장, 오탐은 "
                     f"{before['confusion'][0][1]}장 → {false_alarm}장이다.",
              "그래서": (f"임계값 {selection['threshold']:.4f}은 나무 120그루 중 "
                       f"{round(selection['threshold'] * 120)}그루 이상이 포트홀에 투표하면 포트홀이라는 뜻이다. "
                       if chosen == "forest" else "")
                       + "오탐은 사용자가 사진을 보고 고칠 수 있으므로 이 교환을 받아들였다."}),
            ("06_pr_curves.png", "같은 재현율에서 본 모델별 정밀도",
             {"무엇을 그렸나": "모델 4개의 정밀도-재현율 곡선이다. 동그라미는 임계값 0.5, 별은 각자 조정한 임계값이다.",
              "읽는 법": f"같은 세로선(재현율 {target}) 위에서 더 높은 곡선이 같은 수의 포트홀을 찾으면서 "
                       "오탐이 더 적은 모델이다. 괄호 안 PR-AUC는 곡선 아래 넓이다.",
              "결과": f"재현율 {target} 이상에서 정밀도는 "
                     + ", ".join(f"{LABELS[m]} {pct(v['precision'])}" for m, v in same.items() if v)
                     + f"이다. PR-AUC 최고는 {LABELS[judge['ap_winner']]}"
                     f"({models[judge['ap_winner']]['ap']:.3f})다. " + judge["at_half"],
              "그래서": judge["decision"] + " " + judge["caution"]}),
            ("valid_results.png", f"임계값 조정 후 비교와 {name}의 Valid 혼동행렬",
             {"무엇을 그렸나": "왼쪽은 모델마다 조정한 임계값에서의 재현율·정밀도, 오른쪽은 최종 모델의 혼동행렬이다.",
              "읽는 법": "혼동행렬의 행은 실제 유형, 열은 예측 유형이다. 초록 칸이 맞힌 것, 주황 칸이 틀린 것이다.",
              "결과": f"실제 포트홀 {found+missed}장 중 {found}장 발견, {missed}장 놓침. 실제 균열 "
                     f"{true_crack+false_alarm}장 중 {false_alarm}장을 포트홀로 잘못 표시했다. "
                     f"나라별 발견: {country_text}.",
              "그래서": f"'포트홀' 후보가 맞을 확률은 약 {pct(after['precision'])}라서 사용자가 반드시 사진을 "
                       "보고 확인해야 한다."
                       + ("".join(f" {COUNTRIES.get(c, c)} 사진의 재현율은 {pct(v['recall'])}로 거의 작동하지 않는다."
                                  for c, v in weak))}),
            ("08_mistakes.png", f"{name}가 Valid에서 틀린 사례 2장",
             {"무엇을 그렸나": "최종 모델이 틀린 Valid 사진 2장의 원본, 모델이 실제로 보는 64×64 회색조, "
                             "그리고 네 모델의 포트홀 점수(막대)와 각자의 임계값(검은 선)이다.",
              "읽는 법": "막대가 검은 선보다 길면 그 모델은 포트홀로 예측한 것이다. 원본과 회색조를 비교해 "
                       "도로와 파손이 화면에서 얼마나 차지하는지 본다.",
              "결과": mistake_result,
              "그래서": ("여러 모델이 같은 사진을 함께 틀렸으므로 모델 선택보다 전처리(가운데 자르기, 64×64 "
                       "축소)의 한계일 가능성이 크다." if shared >= 2 else
                       f"다른 모델은 대부분 맞혔으므로 {name}의 판단 방식에서 온 오류일 가능성이 크다.")
                       + " 도로 밖 장면이 화면을 많이 차지하는지, 파손이 몇 픽셀로 줄어드는지 확인한다."}),
        )),
    )


def figures_html(root, url, figures, numbers):
    blocks = []
    for filename, title, explanation in figures:
        number = next(numbers)
        image = root / "figures" / filename
        details = "".join(f"<dt>{escape(key)}</dt><dd>{escape(value)}</dd>"
                          for key, value in explanation.items())
        if image.is_file():
            blocks.append(f'<figure><img src="{escape(url + filename)}" alt="{escape(title)}">'
                          f'<figcaption><strong>그림 {number}. {escape(title)}</strong>'
                          f'<dl>{details}</dl></figcaption></figure>')
        else:
            blocks.append(f'<p class="missing">그림 {number} 없음: {escape(title)} ({escape(filename)})</p>')
    return "".join(blocks)


def selection_html(data, judge):
    results = data["valid_selected"]
    _, (missed, found) = results["confusion"]
    name = escape(LABELS.get(data["model"], data["model"]))
    return (
        f'<div class="summary"><strong>{name} · Valid 결과</strong>'
        f'<p>포트홀 {found + missed}장 중 {found}장 발견 · 재현율 {results["recall"]:.1%}'
        f' · 정밀도 {results["precision"]:.1%} · 임계값 {data["threshold"]:.4f}</p>'
        f'<p>{escape(judge["at_half"])} {escape(judge["decision"])} {escape(judge["caution"])}</p></div>'
    )


def analysis_html(archive, selection):
    """4차시 보조 분석 표: 같은 재현율 비교, 우연 범위, Train 교차검증 임계값."""
    analysis = read_json(archive / "valid_analysis.json")
    judge = verdict(archive, selection)
    models = analysis["models"]
    order = [selection["model"]] + [m for m in ("svm", "boosting", "logistic") if m != selection["model"]]
    head = "".join(f"<th>{escape(LABELS[m])}</th>" for m in order)
    body = []
    for target in analysis["models"][order[0]]["same_recall"]:
        cells = []
        values = {m: models[m]["same_recall"][target] for m in order}
        best = max((v["precision"] for v in values.values() if v), default=None)
        for m in order:
            v = values[m]
            text = "–" if v is None else f"{v['precision']:.3f} ({v['tp']}장/오탐 {v['fp']})"
            cells.append(f'<td class="{"best" if v and v["precision"] == best else ""}">{text}</td>')
        body.append(f"<tr><th>재현율 ≥ {float(target):.2f}</th>{''.join(cells)}</tr>")
    body.append("<tr><th>PR-AUC</th>" + "".join(f"<td>{models[m]['ap']:.3f}</td>" for m in order) + "</tr>")
    cv = "".join(f"<tr><th>{escape(LABELS[m])}</th><td>{models[m]['cv_threshold']['threshold']:.3f}</td>"
                 f"<td>{pct(models[m]['cv_threshold']['valid']['recall'])}</td>"
                 f"<td>{pct(models[m]['cv_threshold']['valid']['precision'])}</td>"
                 f"<td>{pct(models[m]['tuned']['recall'])}</td></tr>" for m in order)
    boots = "".join(
        f"<li>{escape(LABELS[a])} − {escape(LABELS[b])}: 재현율 차이 95% 구간 "
        f"{row['recall_diff_ci'][0]:+.3f} ~ {row['recall_diff_ci'][1]:+.3f} "
        f"(앞선 비율 {row['recall_first_better']:.0%}), 정밀도 차이 "
        f"{row['precision_diff_ci'][0]:+.3f} ~ {row['precision_diff_ci'][1]:+.3f} "
        f"(앞선 비율 {row['precision_first_better']:.0%})</li>"
        for row in analysis["bootstrap"] for a, b in [row["pair"]])
    return f"""<div class="tables">
<h3>표 1. 같은 재현율에서 정밀도 비교 (Valid)</h3>
<p>각 칸은 '재현율이 그 값 이상인 임계값 중 가장 높은 정밀도'다. 괄호는 찾은 포트홀 수와 오탐 수.
진한 칸이 그 줄의 최고값이다.</p>
<table><tr><th></th>{head}</tr>{''.join(body)}</table>
<h3>표 2. 차이가 우연 범위인가 (Valid 부트스트랩 {analysis['bootstrap'][0]['repeats']:,}회, 시드 42)</h3>
<p>Valid 사진을 복원 추출로 다시 뽑아 같은 비교를 반복했다. 구간이 0을 포함하면 우열을 단정할 수 없다.</p>
<ul>{boots}</ul>
<h3>표 3. 임계값을 Valid가 아니라 Train 교차검증으로 정했다면</h3>
<p>Valid로 임계값을 정하고 같은 Valid로 채점하면 점수가 낙관적이다. Test에서 예상되는 하락 폭을 가늠하는 표다.</p>
<table><tr><th>모델</th><th>Train-CV 임계값</th><th>Valid 재현율</th><th>Valid 정밀도</th><th>참고: Valid 조정 재현율</th></tr>{cv}</table>
<p class="note">결론: {escape(judge["decision"])} {escape(judge["caution"])}</p>
</div>"""


def reference_html(archive, selection):
    """참고: 점수 산출 방식, 임계값 조정, 임계값과 무관한 비교. 수치는 저장된 결과에서 채운다."""
    analysis = read_json(archive / "valid_analysis.json")
    review = read_json(archive / "threshold_review.json")
    trees = analysis.get("forest_trees", 120)
    counts = analysis.get("valid_counts") or {
        "total": selection["valid_selected"]["total"],
        "pothole": sum(selection["valid_selected"]["confusion"][1])}
    chosen = selection["model"]
    forest_threshold = next(row["threshold"] for row in review if row["model"] == "forest")
    votes = math.ceil(forest_threshold * trees - 1e-9)
    threshold_rows = "".join(
        f'<tr class="{"best" if row["model"] == chosen else ""}"><th>{escape(LABELS[row["model"]])}'
        f'{" (최종)" if row["model"] == chosen else ""}</th><td>0.5</td><td>{row["threshold"]:.4f}</td>'
        f'<td>{pct(row["valid"]["recall"])}</td><td>{pct(row["valid"]["precision"])}</td>'
        f'<td>{analysis["models"][row["model"]]["cv_threshold"]["threshold"]:.4f}</td></tr>'
        for row in review)
    ap_rows = "".join(
        f'<tr><th>{escape(LABELS[m])}</th><td>{row["ap"]:.3f}</td></tr>'
        for m, row in sorted(analysis["models"].items(), key=lambda item: -item[1]["ap"]))
    base_rate = counts["pothole"] / counts["total"]
    return f"""<section id="reference"><h2>참고 · 점수와 임계값</h2>
<h3>1. 점수는 어떻게 매기나</h3>
<p>사진을 64×64 회색조로 바꾸고, 8×8 구역별 밝기·가로 윤곽·세로 윤곽을 계산해 숫자 192개로 만든다.
모델은 Train에서만 이 숫자와 정답의 관계를 배우고, Valid 사진의 숫자 192개를 넣으면 0~1 사이의
'포트홀 점수'를 낸다. 포트홀이 드물어 학습할 때 포트홀 사진에 더 큰 가중치를 준다(class_weight="balanced").</p>
<table><tr><th>모델</th><th>점수를 만드는 방식</th></tr>
<tr><th>랜덤 포레스트</th><td>나무 {trees}그루가 각자 포트홀/균열을 판정하고, 포트홀에 투표한 나무의 비율이 점수다.
예: {votes}그루가 포트홀이라고 하면 {votes}/{trees} = {votes / trees:.3f}.</td></tr>
<tr><th>로지스틱 회귀</th><td>숫자 192개에 각각 가중치를 곱해 더한 뒤 0~1로 눌러 준다.</td></tr>
<tr><th>SVM</th><td>포트홀과 균열을 가르는 경계에서 어느 쪽으로 얼마나 떨어져 있는지 재고, 그 거리를 0~1 확률로 바꾼다.</td></tr>
<tr><th>부스팅</th><td>작은 나무를 차례로 만들며 앞 나무의 실수를 보완하고, 결과를 합쳐 0~1로 바꾼다.</td></tr></table>
<h3>2. 임계값은 어떻게 정했나</h3>
<p>임계값은 '점수가 몇 이상이면 포트홀로 볼지' 정하는 선이다. 낮추면 포트홀이라고 하는 사진이 늘어
재현율은 오르고 정밀도는 내려간다. 모델마다 Valid에서 F2(재현율을 정밀도보다 2배 중요하게 보는 점수)가
가장 높은 지점을 골랐다. 재현율만 보면 임계값 0, 즉 '전부 포트홀'이 1등이 되므로 F2로 정했다.
최종 임계값은 <code>selection.json</code>에 고정하고 Test에도 그대로 쓴다.</p>
<table><tr><th>모델</th><th>기본</th><th>조정한 임계값</th><th>Valid 재현율</th><th>Valid 정밀도</th>
<th>참고: Train 교차검증 임계값</th></tr>{threshold_rows}</table>
<p>랜덤 포레스트의 {forest_threshold:.4f}은 나무 {trees}그루 중 {votes}그루 이상이 포트홀에 투표하면
포트홀로 본다는 뜻이다. 마지막 열은 Valid 대신 Train 교차검증으로 정했을 때의 임계값으로, 비교용이다(4차시 표 3).</p>
<h3>3. 임계값과 무관한 비교(PR-AUC)는 어떻게 하나</h3>
<p>임계값으로 자르지 않고 점수의 <strong>순서</strong>만 본다. Valid {counts['total']:,}장을 점수가 높은 순서로 줄 세운 뒤,
정답 라벨로 실제 포트홀 {counts['pothole']}장이 위쪽에 몰려 있는지 확인한다. 위에서부터 내려가며 실제 포트홀을
만날 때마다 그때의 정밀도를 적고 평균을 낸 값이 PR-AUC다. 줄을 한 장씩 내려가는 것은 임계값을 1에서 0까지
낮춰 보는 것과 같아서, 모든 임계값을 한꺼번에 평가하는 셈이다. 점수 크기가 아니라 순서만 쓰므로 점수 분포가
다른 모델끼리도 공정하게 비교된다.</p>
<table><tr><th>모델</th><th>Valid PR-AUC</th></tr>{ap_rows}
<tr><th>참고: 완벽한 모델 / 무작위 순서</th><td>1.000 / 약 {base_rate:.3f}</td></tr></table>
<p>모델을 고를 때는 PR-AUC와 같은 재현율 비교처럼 임계값에 흔들리지 않는 방법을 쓰고,
실제로 사용할 때는 선이 하나 필요하므로 조정한 임계값으로 고정한다.</p>
</section>"""


def render_page(archive, output, figure_url, version, archive_links):
    selection = read_json(archive / "selection.json")
    groups = captions(archive, selection)
    nav = "".join(f'<a href="#session-{i}">{i}차시</a>' for i in range(1, len(groups) + 1))
    nav += '<a href="#reference">참고: 점수·임계값</a>'
    history = "".join(f'<li><a href="{escape(url)}">{escape(name)}</a></li>'
                      for url, name in archive_links)
    numbers = count(1)
    sections = "".join(
        f'<section id="session-{i}"><h2>{i}차시 · {escape(title)}</h2>'
        f'{figures_html(archive, figure_url, figures, numbers)}'
        f'{analysis_html(archive, selection) if i == len(groups) else ""}</section>'
        for i, (title, figures) in enumerate(groups, 1)
    )
    output.write_text(f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>도로 파손 분류 프로젝트 결과</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #f2f6f6; color: #182a32; font: 16px/1.55 system-ui, sans-serif; }}
main {{ max-width: 1060px; margin: auto; padding: 30px 18px 52px; }}
h1 {{ font-size: clamp(1.6rem, 4vw, 2.4rem); margin: 0 0 12px; }}
nav {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0; }}
nav a {{ color: #065c56; border: 1px solid #a9c9c5; padding: 5px 13px; border-radius: 5px; }}
.summary {{ background: #e1f2ef; border-left: 4px solid #087b71; padding: 14px 18px; }}
.summary p {{ margin: 4px 0 0; }}
section {{ background: white; border: 1px solid #dae3e3; margin-top: 22px; padding: 18px; border-radius: 8px; }}
h2 {{ font-size: 1.35rem; margin: 0 0 12px; }}
figure {{ margin: 0 0 20px; }}
figure:last-child {{ margin-bottom: 0; }}
img {{ display: block; width: 100%; height: auto; }}
figcaption, .missing {{ color: #405861; }}
#reference p {{ color: #405861; }}
code {{ background: #eef3f3; padding: 1px 4px; border-radius: 3px; }}
tr.best th, tr.best td {{ background: #d7eeea; font-weight: 600; }}
figcaption {{ margin-top: 8px; padding: 10px 14px; background: #f1f6f6; border-left: 3px solid #087b71; }}
figcaption strong {{ color: #182a32; }}
figcaption p {{ margin: 4px 0 0; }}
dl {{ display: grid; grid-template-columns: 7.5em 1fr; gap: 6px 12px; margin: 10px 0 0; }}
dt {{ font-weight: 600; color: #087b71; }}
dd {{ margin: 0; }}
@media (max-width: 560px) {{ dl {{ grid-template-columns: 1fr; }} dd {{ margin-bottom: 6px; }} }}
.tables {{ margin-top: 10px; }}
h3 {{ font-size: 1.1rem; margin: 22px 0 6px; }}
.tables p {{ margin: 4px 0 8px; color: #405861; }}
.tables {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: .92rem; }}
th, td {{ border: 1px solid #dae3e3; padding: 6px 8px; text-align: left; }}
td.best {{ background: #d7eeea; font-weight: 600; }}
.note {{ background: #e1f2ef; border-left: 4px solid #087b71; padding: 10px 14px; color: #182a32 !important; }}
</style>
</head>
<body><main>
<h1>통학길 도로 파손 분류 프로젝트</h1>
{selection_html(selection, verdict(archive, selection))}
<p>표시 중인 실험 버전: {escape(version)}</p>
<nav aria-label="차시 이동">{nav}</nav>
{sections}
{reference_html(archive, selection)}
<section><h2>저장한 실험 버전</h2><ul>{history}</ul></section>
</main></body></html>
""", encoding="utf-8")


def render_archive(stage, name):
    render_page(stage, stage / "index.html", "figures/", name, [("../../preview.html", "현재 결과 화면")])


def show(root, open_browser=True):
    archive, created = archive_result(root, render_archive)
    history = versions(archive.parent)
    output = root / "results" / "preview.html"
    render_page(archive, output, f"versions/{archive.name}/figures/", archive.name,
                [(f"versions/{path.name}/index.html", path.name) for path in history])
    print(f"{'결과 버전 저장' if created else '기존 버전 재사용'}: {archive.name}")
    print(f"1~4차시 결과 화면: {output}")
    if open_browser:
        if sys.platform == "darwin":
            subprocess.run(["/usr/bin/open", str(output)], check=True)
        elif not webbrowser.open(output.as_uri(), new=2):
            print("위 경로를 브라우저에서 열어 주세요.")
