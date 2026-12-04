from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import tarfile
import xml.etree.ElementTree as ET

from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARCHIVE = DATA / "train.tar.gz"
SHA256 = "e06f74463b2d7410fa7e02f478818025be9b051087f80e0c51631abb32c0af55"
CLASSES = ["crack", "pothole"]
CRACK_CODES = {"D00", "D10", "D20"}
COUNTRIES = ("Czech", "Japan")
SPLITS = ("train", "valid", "test")


def read_sources():
    # 공식 train 아카이브에서 선택한 나라의 XML과 JPG만 골라 읽는다.
    annotations, image_hashes = {}, {}
    out = DATA / "images"
    out.mkdir(exist_ok=True)
    pattern = re.compile(r"(Czech|Japan)_\d+\.(jpg|xml)")
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile():
                continue
            match = pattern.fullmatch(path.name)
            if match is None or match[1] not in path.parts:
                continue
            with archive.extractfile(member) as source:
                content = source.read()
            if match[2] == "xml":
                root = ET.fromstring(content)
                annotations[path.stem] = {
                    item.text.strip().upper() for item in root.findall("./object/name") if item.text
                }
            else:
                image_hashes[path.stem] = sha256(content).hexdigest()
                (out / f"{path.stem}.jpg").write_bytes(content)
    return annotations, image_hashes


def make_rows(annotations, image_hashes):
    rows = {country: [] for country in COUNTRIES}
    excluded = {country: Counter() for country in COUNTRIES}
    seen = {}
    for key, codes in sorted(annotations.items()):
        country, serial = key.rsplit("_", 1)
        if key not in image_hashes:
            excluded[country]["no image"] += 1
            continue
        if codes == {"D40"}:
            label = "pothole"
        elif codes and codes <= CRACK_CODES:
            label = "crack"
        else:
            excluded[country]["empty, mixed or other code"] += 1
            continue
        digest = image_hashes[key]
        if digest in seen:
            if seen[digest] != label:
                raise ValueError("완전히 같은 이미지에 서로 다른 정답이 있습니다.")
            excluded[country]["exact duplicate"] += 1
            continue
        seen[digest] = label
        # 인접한 번호를 묶어 유사 장면이 여러 집합에 들어갈 가능성을 낮춘다.
        group = int(serial) // 50
        rows[country].append({
            "path": f"images/{key}.jpg", "label": label, "country": country, "group": group,
        })
    return rows, excluded


def split_country(rows):
    labels = [row["label"] for row in rows]
    groups = [row["group"] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [part for _, part in splitter.split(rows, labels, groups)]
    partitions = [sorted([*folds[0], *folds[1], *folds[2]]), folds[3], folds[4]]
    result = {name: [rows[index] for index in indexes] for name, indexes in zip(SPLITS, partitions)}
    group_sets = [{row["group"] for row in split} for split in result.values()]
    if sum(map(len, group_sets)) != len(set().union(*group_sets)):
        raise ValueError("같은 나라의 사진 그룹이 여러 집합에 들어갔습니다.")
    return result


def main():
    with ARCHIVE.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("공식 train.tar.gz의 SHA-256과 일치하지 않습니다.")
    annotations, hashes = read_sources()
    rows, excluded = make_rows(annotations, hashes)
    raw_counts = Counter(key.rsplit("_", 1)[0] for key in hashes)
    annotation_counts = Counter(key.rsplit("_", 1)[0] for key in annotations)
    combined = {name: [] for name in SPLITS}
    for country in COUNTRIES:
        labels = Counter(row["label"] for row in rows[country])
        print(f"{country} JPG {raw_counts[country]}장, XML {annotation_counts[country]}개")
        print(f"선택: {dict(labels)}, 제외: {dict(excluded[country])}")
        for name, split in split_country(rows[country]).items():
            combined[name].extend(split)
            print(f"{country} {name}: {len(split)}장")

    split_dir = DATA / "split"
    split_dir.mkdir(exist_ok=True)
    for name, split in combined.items():
        if {row["label"] for row in split} != set(CLASSES):
            raise ValueError(f"{name}에 두 파손 유형이 모두 필요합니다.")
        (split_dir / f"{name}.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(split)}장")
        if name == "train":
            print("Train 품목별:", dict(Counter(row["label"] for row in split)))


if __name__ == "__main__":
    main()
