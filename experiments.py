"""3~5차시 모델 비교, 후보 확정, 최종 평가와 사진 시연."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from draft_report import TYPES, build_draft
from features import extract_features
from prepare import DATA, ROOT


OUT = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 42
MODELS = ("logistic", "forest", "svm", "boosting")
RULE_FEATURES = ("brightness", "mean_edge", "horizontal_edge", "vertical_edge")
METRICS = ("precision", "recall", "f1", "auc", "f2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_plan(path):
    plan = read_json(path)
    rule, prediction = plan["human_rule"], plan["prediction"]
    if rule["feature"] not in RULE_FEATURES or rule["operator"] not in (">=", "<="):
        raise ValueError("사람 규칙 후보의 특징과 비교 방향을 먼저 입력해 주세요.")
    threshold = rule["threshold"]
    if threshold is not None and (type(threshold) not in (int, float) or not 0 <= threshold <= 1):
        raise ValueError("규칙의 기준값은 0~1 사이의 숫자 또는 Train에서 계산한다는 뜻의 null이어야 합니다.")
    if sorted(prediction["model_order"]) != sorted(MODELS):
        raise ValueError("네 모델의 예상 순위를 먼저 입력해 주세요.")
    for entry in (rule["reason"], prediction["model_reason"], prediction["overfit"], prediction["ablation"]):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("규칙의 이유와 사전 예상을 먼저 작성하고 작성자를 표시해 주세요.")
    return plan


def log_record(request, prediction, result):
    def cell(value):
        return str(value).replace("|", "／").replace("\n", " ").strip()

    time = datetime.now().astimezone().isoformat(timespec="minutes")
    with (ROOT / "ai_log.md").open("a", encoding="utf-8") as log:
        log.write("| " + " | ".join(map(cell, (time, request, prediction, result, "학생 확인란"))) + " |\n")


def read_split(name):
    rows = read_json(DATA / f"split/{name}.json")
    paths = [DATA / row["path"] for row in rows]
    labels = np.array([row["label"] == "pothole" for row in rows], dtype=int)
    return rows, extract_features(paths), labels


def classifier(name, depth=None):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced",
                                                                   max_iter=1500, random_state=SEED))
    if name == "forest":
        return RandomForestClassifier(n_estimators=120, max_depth=depth, class_weight="balanced",
                                      random_state=SEED, n_jobs=2)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced",
                                                    random_state=SEED))
    if name == "boosting":
        return HistGradientBoostingClassifier(max_iter=100, class_weight="balanced",
                                              random_state=SEED)
    raise ValueError(f"알 수 없는 모델: {name}")


def score(model, features):
    return model.predict_proba(features)[:, 1]


def metrics(labels, scores, threshold=.5):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    accuracy = float((labels == predicted).mean())
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        "f2": float(fbeta_score(labels, predicted, beta=2, zero_division=0)),
        "top1_correct": int(tp + tn),
        "total": len(labels),
        "accuracy": accuracy,
        "lift_vs_random": 2 * accuracy,
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def feature_value(features, name):
    columns = {"brightness": slice(0, 64), "mean_edge": slice(64, 192),
               "horizontal_edge": slice(64, 128), "vertical_edge": slice(128, 192)}
    return features[:, columns[name]].mean(axis=1)


def human_score(features, rule):
    values = feature_value(features, rule["feature"])
    cutoff = rule["threshold"]
    return (values >= cutoff if rule["operator"] == ">=" else values <= cutoff).astype(float)


def save_scoreboard(rows):
    fields = ("rank", "model", "predicted_rank", *METRICS)
    with (ROOT / "scoreboard.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, result in enumerate(rows, 1):
            writer.writerow({**{key: result.get(key) for key in fields}, "rank": rank})


def rank_by_recall(rows):
    return sorted(rows, key=lambda row: (-row["recall"], -row["precision"]))


def depth_sweep(train_x, train_y, val_x, val_y):
    results = []
    for depth in (2, 4, 8, 16, None):
        forest = classifier("forest", depth).fit(train_x, train_y)
        train = metrics(train_y, score(forest, train_x))
        valid = metrics(val_y, score(forest, val_x))
        results.append({"depth": depth if depth else "unlimited",
                        "train": train["f2"], "valid": valid["f2"],
                        "train_recall": train["recall"], "valid_recall": valid["recall"]})
    return results


def plot_scores(rows, depth_results):
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bars = ax.barh([row["model"] for row in rows], [row["recall"] for row in rows], color="#356e8a")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.12), xlabel="Valid pothole recall", title="Model comparison (threshold 0.5)")
    fig.savefig(FIGURES / "03_scoreboard.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    depths = [str(row["depth"]) for row in depth_results]
    for ax, (metric, suffix) in zip(axes, (("Pothole recall", "_recall"), ("F2", ""))):
        for split in ("train", "valid"):
            ax.plot(depths, [row[split + suffix] for row in depth_results],
                    marker="o", label=split.capitalize())
        ax.set(ylim=(0, 1.04), xlabel="Random Forest max_depth", title=metric)
    axes[0].legend()
    fig.suptitle("Overfitting check (threshold 0.5)")
    fig.savefig(FIGURES / "04_overfitting.png", dpi=160)
    plt.close(fig)


def compare(plan_path):
    plan = validate_plan(plan_path)
    if (OUT / "selection.json").exists() or (OUT / "test_started.lock").exists():
        raise ValueError("이미 최종 후보를 확정한 결과 폴더입니다.")
    OUT.mkdir(exist_ok=True)
    prediction, rule = plan["prediction"], plan["human_rule"]
    log_record("기준선 2개, 모델 4개, 깊이 및 특징 비교",
               f"{prediction['model_order']} · {prediction['model_reason']} · {prediction['overfit']} · "
               f"{prediction['ablation']} · 사람 규칙: {rule}", "실행 전")
    _, train_x, train_y = read_split("train")
    val_rows, val_x, val_y = read_split("valid")
    if rule["threshold"] is None:
        train_values = feature_value(train_x, rule["feature"])
        sign = 1 if rule["operator"] == ">=" else -1
        rule = {**rule, "threshold": sign * choose_threshold(train_y, sign * train_values)}
    majority = int(Counter(train_y).most_common(1)[0][0])
    rows = [
        {"model": "majority", **metrics(val_y, np.full(len(val_y), majority))},
        {"model": "human_rule", **metrics(val_y, human_score(val_x, rule))},
    ]
    countries = {}
    for name in MODELS:
        model = classifier(name).fit(train_x, train_y)
        scores = score(model, val_x)
        rank = prediction["model_order"].index(name) + 1
        rows.append({"model": name, "predicted_rank": rank, **metrics(val_y, scores)})
        countries[name] = {}
        for country in sorted({row["country"] for row in val_rows}):
            subset = np.array([row["country"] == country for row in val_rows])
            countries[name][country] = metrics(val_y[subset], scores[subset])
        joblib.dump(model, OUT / f"{name}.joblib")

    depths = depth_sweep(train_x, train_y, val_x, val_y)

    mean_x = feature_value(train_x, "mean_edge").reshape(-1, 1)
    mean_val = feature_value(val_x, "mean_edge").reshape(-1, 1)
    mean_model = classifier("logistic").fit(mean_x, train_y)
    ablation = {
        "mean_edge_only": metrics(val_y, score(mean_model, mean_val)),
        "all_192_features": next(row for row in rows if row["model"] == "logistic"),
    }
    rows = rank_by_recall(rows)
    save_scoreboard(rows)
    plot_scores(rows, depths)
    save_json(OUT / "validation.json", {"ranking": rows, "primary_metric": "recall", "countries": countries,
                                       "overfitting": depths, "ablation": ablation, "plan": plan,
                                       "applied_human_rule": rule})
    log_record("Valid 실험 결과", "실행 전 기록 참조",
               " · ".join(f"{row['model']} Recall={row['recall']:.3f}" for row in rows))
    for row in rows:
        print(f"{row['model']:12} F2={row['f2']:.4f}  Recall={row['recall']:.4f}  "
              f"Precision={row['precision']:.4f}")


def choose_threshold(labels, scores):
    precision, recall, cuts = precision_recall_curve(labels, scores)
    p, r = precision[:-1], recall[:-1]
    f2 = np.divide(5*p*r, 4*p+r, out=np.zeros_like(p), where=(4*p+r) > 0)
    index = max(range(len(cuts)), key=lambda i: (f2[i], p[i], cuts[i]))
    return float(cuts[index])


def review_thresholds():
    rows, x, y = read_split("valid")
    review = []
    regions = {country: np.array([row["country"] == country for row in rows])
               for country in sorted({row["country"] for row in rows})}
    for name in MODELS:
        model = joblib.load(OUT / f"{name}.joblib")
        values = score(model, x)
        threshold = choose_threshold(y, values)
        figures = metrics(y, values, threshold)
        mistakes = {}
        for row, label, value in zip(rows, y, values):
            if int(value >= threshold) != label:
                key = "FN" if label else "FP"
                mistakes.setdefault(key, {"photo": row["path"], "score": float(value)})
        review.append({"model": name, "threshold": threshold, "valid": figures,
                       "default_f2": metrics(y, values)["f2"], "examples": mistakes,
                       "countries": {country: metrics(y[subset], values[subset], threshold)
                                     for country, subset in regions.items()}})
    review.sort(key=lambda row: (-row["valid"]["recall"], -row["valid"]["precision"]))
    save_json(OUT / "threshold_review.json", review)
    for row in review:
        print(f"{row['model']:12} threshold={row['threshold']:.4f}  "
              f"F2 {row['default_f2']:.4f} -> {row['valid']['f2']:.4f}")


def select(name, reason):
    if (OUT / "selection.json").exists() or (OUT / "test_started.lock").exists():
        raise ValueError("이미 최종 후보를 확정했습니다.")
    if not reason.strip():
        raise ValueError("학생이 Valid 결과를 보고 선택 이유를 적어 주세요.")
    model = joblib.load(OUT / f"{name}.joblib")
    _, x, y = read_split("valid")
    values = score(model, x)
    threshold = choose_threshold(y, values)
    base = metrics(y, values, threshold)
    rng = np.random.default_rng(SEED)
    importance = {}
    for label, columns in (("brightness", slice(0, 64)), ("horizontal_edge", slice(64, 128)),
                           ("vertical_edge", slice(128, 192))):
        changed = []
        for _ in range(5):
            shuffled = x.copy()
            shuffled[:, columns] = x[rng.permutation(len(x)), columns]
            changed.append(base["f2"] - metrics(y, score(model, shuffled), threshold)["f2"])
        importance[label] = float(np.mean(changed))
    selection = {"model": name, "reason": reason, "primary_metric": "recall", "threshold": threshold,
                 "threshold_policy": "max_valid_f2_to_balance_precision_and_recall",
                 "valid_default": metrics(y, values), "valid_selected": base,
                 "feature_block_f2_drop": importance}
    cuts = np.unique(np.r_[np.linspace(0, 1, 101), threshold, .5])
    curve = [metrics(y, values, cut) for cut in cuts]
    selection["threshold_curve"] = [
        {"threshold": float(cut), **{metric: row[metric] for metric in ("precision", "recall", "f2")}}
        for cut, row in zip(cuts, curve)
    ]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for key in ("precision", "recall", "f2"):
        ax.plot(cuts, [row[key] for row in curve], label=key)
    ax.axvline(threshold, color="black", linestyle=":", label="Selected threshold")
    ax.legend()
    ax.set(xlabel="Threshold", ylabel="Valid score", ylim=(0, 1.04), title="Threshold comparison")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "valid_threshold.png", dpi=160)
    plt.close(fig)
    save_json(OUT / "selection.json", selection)
    log_record("Valid에서 최종 후보 선택", reason,
               f"{name}, 임계값 {threshold:.4f}, Recall={base['recall']:.3f}, Precision={base['precision']:.3f}")
    print(json.dumps(selection, ensure_ascii=False, indent=2))


TARGET_RECALL = .55
RECALL_TARGETS = (.5, .55, .6, .7, .8)


def precision_at_recall(labels, scores, target):
    """재현율이 target 이상인 임계값 중 정밀도가 가장 높은 지점."""
    precision, recall, cuts = precision_recall_curve(labels, scores)
    ok = recall[:-1] >= target
    if not ok.any():
        return None
    index = int(np.argmax(np.where(ok, precision[:-1], -1)))
    found = metrics(labels, scores, cuts[index])
    return {"threshold": float(cuts[index]), "recall": found["recall"], "precision": found["precision"],
            "tp": found["confusion"][1][1], "fp": found["confusion"][0][1]}


def brief(result):
    return {key: result[key] for key in ("recall", "precision", "f2")} | {
        "tp": result["confusion"][1][1], "fp": result["confusion"][0][1]}


def cv_scores(name, x, y, groups, depth=None):
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return cross_val_predict(classifier(name, depth), x, y, groups=groups, cv=folds,
                             method="predict_proba")[:, 1]


def bootstrap(labels, scores, thresholds, first, second, repeats=2000):
    rng = np.random.default_rng(SEED)
    diffs = {"recall": [], "precision": []}
    single = {first: [], second: []}
    for _ in range(repeats):
        idx = rng.integers(0, len(labels), len(labels))
        a = metrics(labels[idx], scores[first][idx], thresholds[first])
        b = metrics(labels[idx], scores[second][idx], thresholds[second])
        for key in diffs:
            diffs[key].append(a[key] - b[key])
        single[first].append(a["recall"])
        single[second].append(b["recall"])
    result = {"pair": [first, second], "repeats": repeats}
    for key, values in diffs.items():
        values = np.array(values)
        result[f"{key}_diff_ci"] = [float(v) for v in np.percentile(values, [2.5, 97.5])]
        result[f"{key}_first_better"] = float((values > 0).mean())
    result["recall_ci"] = {name: [float(v) for v in np.percentile(values, [2.5, 97.5])]
                           for name, values in single.items()}
    return result


def analyze():
    """4차시 보조 분석: 임계값 0.5에 좌우되지 않는 비교. Train·Valid만 사용한다."""
    from sklearn.metrics import average_precision_score
    from analysis_plots import plot_all

    selection = read_json(OUT / "selection.json")
    review = {row["model"]: row for row in read_json(OUT / "threshold_review.json")}
    train_rows, train_x, train_y = read_split("train")
    val_rows, val_x, val_y = read_split("valid")
    groups = np.array([f"{row['country']}_{row['group']}" for row in train_rows])

    scores, thresholds, models = {}, {}, {}
    for name in MODELS:
        values = score(joblib.load(OUT / f"{name}.joblib"), val_x)
        scores[name], thresholds[name] = values, review[name]["threshold"]
        precision, recall, _ = precision_recall_curve(val_y, values)
        oof = cv_scores(name, train_x, train_y, groups)
        cut = choose_threshold(train_y, oof)
        models[name] = {
            "ap": float(average_precision_score(val_y, values)),
            "default": brief(metrics(val_y, values)),
            "tuned": {"threshold": thresholds[name], **brief(review[name]["valid"])},
            "same_recall": {f"{t:.2f}": precision_at_recall(val_y, values, t) for t in RECALL_TARGETS},
            "cv_threshold": {"threshold": cut, "train_cv": brief(metrics(train_y, oof, cut)),
                             "valid": brief(metrics(val_y, values, cut))},
            "curve": {"recall": [round(float(v), 4) for v in recall],
                      "precision": [round(float(v), 4) for v in precision]},
        }

    depth = []
    for value in (2, 4, 8, 16, None):
        forest = classifier("forest", value).fit(train_x, train_y)
        fit_train, fit_valid = score(forest, train_x), score(forest, val_x)
        oof = cv_scores("forest", train_x, train_y, groups, value)
        cut, tuned = choose_threshold(train_y, oof), choose_threshold(val_y, fit_valid)
        depth.append({"depth": value if value else "unlimited",
                      "valid_ap": float(average_precision_score(val_y, fit_valid)),
                      "cv_threshold": cut, "valid_threshold": tuned,
                      "train_fit": brief(metrics(train_y, fit_train, cut)),
                      "train_cv": brief(metrics(train_y, oof, cut)),
                      "valid_at_cv": brief(metrics(val_y, fit_valid, cut)),
                      "valid_tuned": brief(metrics(val_y, fit_valid, tuned))})

    chosen = selection["model"]
    examples = review[chosen]["examples"]
    position = {row["path"]: i for i, row in enumerate(val_rows)}
    mistakes = []
    for kind in ("FN", "FP"):
        if kind in examples:
            index = position[examples[kind]["photo"]]
            mistakes.append({"kind": kind, "photo": examples[kind]["photo"],
                             "scores": {name: float(scores[name][index]) for name in MODELS},
                             "thresholds": thresholds})
    from result_history import analysis_signature
    analysis = {
        "inputs_signature": analysis_signature(ROOT),
        "forest_trees": classifier("forest").n_estimators,
        "valid_counts": {"total": int(len(val_y)), "pothole": int(val_y.sum())},
        "selected": chosen, "target_recall": TARGET_RECALL, "models": models, "depth": depth,
        "bootstrap": [bootstrap(val_y, scores, thresholds, chosen, other)
                      for other in MODELS if other not in (chosen, "logistic")],
        "mistakes": mistakes,
        "note": "선택은 selection.json의 F2 최대 임계값을 그대로 쓴다. 이 파일은 그 선택이 "
                "임계값 0.5나 우연에 좌우되었는지 확인하는 Valid 보조 분석이다.",
    }
    save_json(OUT / "valid_analysis.json", analysis)
    plot_all(analysis, FIGURES)
    for name, row in models.items():
        same = row["same_recall"][f"{TARGET_RECALL:.2f}"]
        print(f"{name:9} PR-AUC={row['ap']:.3f}  재현율≥{TARGET_RECALL} 정밀도={same['precision']:.3f}  "
              f"Train-CV 임계값 Valid R={row['cv_threshold']['valid']['recall']:.3f}")


def final_evaluation(confirmation):
    if confirmation != "최종 판정":
        raise ValueError("학생이 ‘최종 판정’이라고 확정한 후에만 실행할 수 있습니다.")
    selection = read_json(OUT / "selection.json")
    model = joblib.load(OUT / f"{selection['model']}.joblib")
    # 파일을 독점 생성해 같은 작업 폴더에서 Test를 중복 평가하지 않는다.
    with (OUT / "test_started.lock").open("x", encoding="utf-8") as lock:
        lock.write(datetime.now().astimezone().isoformat() + "\n")
    rows, x, y = read_split("test")
    scores = score(model, x)
    threshold = selection["threshold"]
    result = metrics(y, scores, threshold)
    mistakes = {}
    for row, true, value in zip(rows, y, scores):
        predicted = int(value >= threshold)
        if predicted != true:
            key = "FN" if true else "FP"
            mistakes.setdefault(key, {"photo": row["path"], "score": float(value)})
    save_json(OUT / "test.json", {"selection": selection, "test": result, "mistakes": mistakes})
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ConfusionMatrixDisplay(np.array(result["confusion"]), display_labels=["Crack", "Pothole"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Final Test confusion matrix")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "05_test_confusion.png", dpi=160)
    plt.close(fig)
    log_record("Test 최종 판정", "학생이 Valid에서 정한 후보와 임계값",
               f"Recall={result['recall']:.3f}, Precision={result['precision']:.3f}, F2={result['f2']:.3f}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def predict_photo(photo, location=None, confirmed_damage=None):
    selection = read_json(OUT / "selection.json")
    model = joblib.load(OUT / f"{selection['model']}.joblib")
    value = float(score(model, extract_features([photo]))[0])
    candidate = "pothole" if value >= selection["threshold"] else "crack"
    print(f"파손 유형 후보: {TYPES[candidate]} (포트홀 모델 점수 {value:.3f})")
    print("포트홀·균열만 구분하는 후보입니다. 유형과 위치는 사진을 보고 확인하세요.")
    if location and confirmed_damage:
        print(build_draft(photo, location, confirmed_damage))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_compare = commands.add_parser("compare")
    run_compare.add_argument("--plan", type=Path, default=ROOT / "experiment_plan.json")
    commands.add_parser("review")
    commands.add_parser("analyze")
    run_select = commands.add_parser("select")
    run_select.add_argument("--model", choices=MODELS, required=True)
    run_select.add_argument("--reason", required=True)
    run_final = commands.add_parser("final")
    run_final.add_argument("--confirm", required=True)
    run_predict = commands.add_parser("predict")
    run_predict.add_argument("--photo", required=True, type=Path)
    run_predict.add_argument("--location")
    run_predict.add_argument("--confirmed-damage", choices=TYPES)
    args = parser.parse_args()
    try:
        if args.command == "compare":
            compare(args.plan)
        elif args.command == "review":
            review_thresholds()
        elif args.command == "select":
            select(args.model, args.reason)
        elif args.command == "analyze":
            analyze()
        elif args.command == "final":
            final_evaluation(args.confirm)
        else:
            if (args.location is None) != (args.confirmed_damage is None):
                parser.error("신고 초안을 만들려면 위치와 확인한 유형을 함께 넣어 주세요.")
            predict_photo(args.photo, args.location, args.confirmed_damage)
    except FileExistsError:
        parser.error("이 작업 폴더에서 이미 Test 평가를 시작했습니다. results/test.json을 확인하세요.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
