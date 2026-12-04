"""사용자가 확인한 내용만으로 복사할 신고 초안을 만든다."""

import argparse
from pathlib import Path


TYPES = {"pothole": "도로 파임(포트홀)", "crack": "도로 균열", "unknown": "노면 상태 확인 필요"}
REPORT_URL = "https://www.safetyreport.go.kr/"


def build_draft(photo, location, damage):
    location = location.strip()
    if not location:
        raise ValueError("발견 위치를 입력해 주세요.")
    if not photo.is_file():
        raise ValueError("첨부할 사진 파일을 찾을 수 없습니다.")
    return (
        f"제목: 도로 파손 현장 확인 요청 — {TYPES[damage]}\n"
        f"발견 위치: {location}\n"
        f"내용: 이 위치에서 {TYPES[damage]} 상태를 발견했습니다. "
        "사진을 참고해 현장 확인과 필요한 조치를 부탁드립니다.\n"
        f"첨부할 사진: {photo.name}\n"
        f"제출할 곳: 안전신문고 {REPORT_URL}\n"
        "제출 전 위치와 파손 유형을 확인하고 안전신문고에서 사진을 직접 첨부하세요."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", required=True, type=Path)
    parser.add_argument("--location", required=True)
    parser.add_argument("--damage", required=True, choices=TYPES)
    args = parser.parse_args()
    try:
        print(build_draft(args.photo, args.location, args.damage))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
