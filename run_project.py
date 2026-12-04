"""Colab 없이 도로 파손 프로젝트를 실행한다."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "train.tar.gz"
ARCHIVE_SIZE = 1_472_626_254
ARCHIVE_URL = (
    "https://data.mendeley.com/public-files/datasets/5ty2wb6gvg/files/"
    "0c2a01c2-b01d-41b4-908e-67fe5bfe7f91/file_downloaded"
)
MODEL_REASON = (
    "포트홀이 드물어 재현율을 우선했다. 임계값을 조정한 Valid에서 "
    "부스팅과 재현율이 같고 정밀도가 더 높은 랜덤 포레스트를 선택했다."
)


def run(script, *args):
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
    env.setdefault("LOKY_MAX_CPU_COUNT", "2")
    subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, env=env, check=True)


def download_archive():
    if ARCHIVE.exists():
        if ARCHIVE.stat().st_size != ARCHIVE_SIZE:
            raise ValueError("기존 data/train.tar.gz가 공식 파일 크기와 다릅니다. 원본 파일을 확인하세요.")
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    partial = ARCHIVE.with_suffix(".gz.part")
    print("RDD2020 공식 학습 자료를 다운로드합니다(약 1.47GB).", flush=True)
    system_curl = Path("/usr/bin/curl")
    curl = str(system_curl) if sys.platform == "darwin" and system_curl.is_file() else shutil.which("curl")
    if curl:
        # macOS 시스템 curl은 Python과 다른 시스템 인증서 저장소를 사용할 수 있다.
        result = subprocess.run(
            [curl, "--fail", "--location", "--retry", "2", "--connect-timeout", "30",
             "--output", str(partial), ARCHIVE_URL],
            check=False,
        )
        if result.returncode in {51, 60, 77}:
            raise ValueError(
                "시스템 curl도 서버 인증서를 확인하지 못했습니다. "
                "브라우저에서 공식 RDD2020 학습 압축 파일을 받아 data/train.tar.gz에 두세요."
            )
        result.check_returncode()
    else:
        with urlopen(ARCHIVE_URL, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
    if partial.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("다운로드가 완료되지 않았습니다. 같은 명령을 다시 실행하세요.")
    partial.replace(ARCHIVE)


def prepare():
    if not all((ROOT / "data" / "split" / f"{part}.json").is_file() for part in ("train", "valid")):
        if (ROOT / "results" / "test_started.lock").exists():
            raise ValueError("최종 평가가 시작된 프로젝트입니다. 기존 평가 자료를 확인하세요.")
        download_archive()
        run("prepare.py")
    if not all((ROOT / "figures" / name).is_file()
               for name in ("01_train_classes.png", "02_train_edges.png")):
        run("eda.py")
    print("1·2차시: Train·Valid 분할과 탐색 그래프 준비 완료.", flush=True)


def compare():
    prepare()
    results = ROOT / "results"
    if not (results / "validation.json").is_file():
        run("experiments.py", "compare")
    if not (results / "threshold_review.json").is_file():
        run("experiments.py", "review")
    selection_path = results / "selection.json"
    if not selection_path.is_file():
        run("experiments.py", "select", "--model", "forest", "--reason", MODEL_REASON)
    from result_history import ensure_analysis
    ensure_analysis(ROOT)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    valid = selection["valid_selected"]
    print(f"3·4차시: {selection['model']}, 임계값 {selection['threshold']:.4f}, "
          f"Valid 재현율 {valid['recall']:.1%}, 정밀도 {valid['precision']:.1%}")
    print("최종 Test를 읽지 않았습니다. 결과: scoreboard.csv, results/, figures/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    view = commands.add_parser("show", help="저장된 1~4차시 결과를 브라우저에 표시(기본)")
    view.add_argument("--no-open", action="store_true", help="화면 파일만 생성하고 경로 출력")
    commands.add_parser("prepare", help="1·2차시 자료 준비와 탐색")
    commands.add_parser("compare", help="1~4차시 비교와 후보 확정")
    predict = commands.add_parser("predict", help="사진 후보 예측과 신고 초안 시연")
    predict.add_argument("--photo", type=Path, required=True)
    predict.add_argument("--location")
    predict.add_argument("--confirmed-damage", choices=("pothole", "crack", "unknown"))
    final = commands.add_parser("final", help="학생의 승인 후 Test를 한 번 평가")
    final.add_argument("--confirm", required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare()
        elif args.command == "predict":
            command = ["predict", "--photo", str(args.photo.resolve())]
            if (args.location is None) != (args.confirmed_damage is None):
                parser.error("신고 초안에는 위치와 확인한 유형이 모두 필요합니다.")
            if args.location is not None:
                command += ["--location", args.location, "--confirmed-damage", args.confirmed_damage]
            run("experiments.py", *command)
        elif args.command == "final":
            run("experiments.py", "final", "--confirm", args.confirm)
        elif args.command == "compare":
            compare()
        else:
            from show_results import show

            show(ROOT, open_browser=not getattr(args, "no_open", False))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"실행 오류: {error}\n")


if __name__ == "__main__":
    main()
