"""Train·Valid 결과가 달라지면 그림과 수치를 버전별로 보존한다."""

from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from zoneinfo import ZoneInfo


SOURCES = {
    "train_manifest.json": "data/split/train.json",
    "validation.json": "results/validation.json",
    "threshold_review.json": "results/threshold_review.json",
    "selection.json": "results/selection.json",
    "valid_analysis.json": "results/valid_analysis.json",
}


# 보조 분석(valid_analysis.json)이 기대는 입력. 하나라도 바뀌면 보조 분석을 다시 계산한다.
ANALYSIS_INPUTS = (
    "data/split/train.json", "data/split/valid.json",
    "results/validation.json", "results/threshold_review.json", "results/selection.json",
    "results/logistic.joblib", "results/forest.joblib", "results/svm.joblib", "results/boosting.joblib",
    "features.py", "experiments.py",
)


def analysis_signature(root):
    digest = sha256()
    for name in ANALYSIS_INPUTS:
        digest.update(name.encode("utf-8") + b"\0" + (root / name).read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def analysis_is_current(root):
    path = root / "results" / "valid_analysis.json"
    if not path.is_file():
        return False
    saved = json.loads(path.read_text(encoding="utf-8")).get("inputs_signature")
    return saved == analysis_signature(root)


def ensure_analysis(root):
    """보조 분석이 없거나 입력이 바뀌었으면 Train·Valid로 다시 계산한다. Test는 읽지 않는다."""
    if not all((root / name).is_file() for name in ANALYSIS_INPUTS):
        return False
    if analysis_is_current(root):
        return False
    print("Train·Valid 결과가 바뀌어 보조 분석(같은 재현율 비교·부트스트랩·깊이별 PR-AUC)을 다시 계산합니다. "
          "1~2분 걸리며 Test는 읽지 않습니다.", flush=True)
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    env.setdefault("LOKY_MAX_CPU_COUNT", "2")
    subprocess.run([sys.executable, str(root / "experiments.py"), "analyze"], cwd=root, env=env, check=True)
    return True


def read_measurements(root):
    missing = [path for path in SOURCES.values() if not (root / path).is_file()]
    if missing:
        raise ValueError("저장된 결과가 없습니다: " + ", ".join(missing)
                         + ". 결과를 만들려면 run_project.py compare를 실행하세요"
                         + "(보조 분석만 없으면 experiments.py analyze).")
    return {name: json.loads((root / path).read_text(encoding="utf-8"))
            for name, path in SOURCES.items()}


def signature(measurements):
    payload = json.dumps(measurements, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()[:16]


def versions(history):
    if not history.is_dir():
        return []
    return sorted((path for path in history.iterdir() if (path / "index.html").is_file()
                   and not path.name.startswith(".")), reverse=True)


def analysis_charts(validation, selection, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = validation["overfitting"]
    depths = [str(row["depth"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (metric, suffix) in zip(axes, (("Pothole recall", "_recall"), ("F2", ""))):
        for part in ("train", "valid"):
            ax.plot(depths, [row[part + suffix] for row in rows], marker="o", label=part.capitalize())
        ax.set(ylim=(0, 1.04), xlabel="Random Forest max_depth", title=metric)
    axes[0].legend()
    fig.suptitle("Overfitting check (threshold 0.5)")
    fig.savefig(output / "04_overfitting.png", dpi=160)
    plt.close(fig)

    curve = selection.get("threshold_curve")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    if curve:
        for metric in ("precision", "recall", "f2"):
            ax.plot([p["threshold"] for p in curve], [p[metric] for p in curve], label=metric)
        ax.axvline(selection["threshold"], color="black", linestyle=":", label="Selected")
        ax.set(xlabel="Threshold", title="Valid threshold comparison")
    else:
        # 예전 결과는 두 지점의 실측값만 저장되어 있다.
        first, last = selection["valid_default"], selection["valid_selected"]
        for i, metric in enumerate(("recall", "precision", "f2")):
            ax.bar([i - .17, i + .17], [first[metric], last[metric]], width=.3,
                   color=["#355e9d", "#087b71"])
        ax.set_xticks(range(3), ["Recall", "Precision", "F2"])
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color="#355e9d", label="Default (0.5)"),
                           Patch(color="#087b71", label=f"Selected ({selection['threshold']:.4f})")])
        ax.set(title="Valid: two recorded thresholds")
    if curve:
        ax.legend()
    ax.set(ylabel="Valid score", ylim=(0, 1.04))
    fig.savefig(output / "valid_threshold.png", dpi=160)
    plt.close(fig)


def archive_result(root, render_archive):
    ensure_analysis(root)
    measurements = read_measurements(root)
    digest = signature(measurements)
    history = root / "results" / "versions"
    history.mkdir(parents=True, exist_ok=True)
    existing = next((path for path in versions(history) if path.name.endswith(f"-{digest}")), None)
    if existing is not None:
        return existing, False

    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d-%H%M%S-%f")
    destination = history / f"{stamp}-{digest}"
    stage = Path(mkdtemp(prefix=".building-", dir=history))
    try:
        figures = stage / "figures"
        figures.mkdir()
        for name, data in measurements.items():
            (stage / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        env = dict(os.environ)
        config = env.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
        os.environ.setdefault("MPLCONFIGDIR", config)
        subprocess.run([sys.executable, str(root / "visualize_sessions.py"), "--output-dir", str(figures)],
                       cwd=root, env=env, check=True)
        subprocess.run([sys.executable, str(root / "visualize_results.py"),
                        "--output", str(figures / "valid_results.png")], cwd=root, env=env, check=True)
        analysis_charts(measurements["validation.json"], measurements["selection.json"], figures)
        from analysis_plots import plot_all
        plot_all(measurements["valid_analysis.json"], figures)
        if signature(read_measurements(root)) != digest:
            raise ValueError("그래프를 만들던 중 결과가 바뀌었습니다. 결과 화면을 다시 실행하세요.")
        render_archive(stage, destination.name)
        existing = next((path for path in versions(history) if path.name.endswith(f"-{digest}")), None)
        if existing is not None:
            return existing, False
        stage.rename(destination)
        return destination, True
    finally:
        if stage.is_dir():
            shutil.rmtree(stage)
