"""Immutable master bindings and derived datasets for controlled experiments."""
import math
import os
import random
import shutil
from pathlib import Path
from uuid import uuid4

from .core import MODELS, StudioError, digest, image_load, png, read_json, write_json
from .comparison_metrics import product_key
from .datasets import parse_yolo, verify_dataset
from .inspection import Rules
from .store import now

DEFAULT_RATIOS = (0, 50, 100, 200)
CLASS_NAMES = {"bad": "DEFECTIVE", "good": "GOOD"}
MODES = {"A": "불량 전용 학습", "B": "양품·불량 혼합 학습", "C": "이중 AI 하이브리드", "all": "전체 비교 시험"}
AUGMENT = {"mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0, "close_mosaic": 0}


def comparison_root(catalog):
    return catalog.root / "비교 시험"


def master_rows(path, expected):
    path = Path(path)
    if digest(path / "manifest.json") != expected:
        raise StudioError("비교 기준 데이터셋의 해시가 변경되었습니다.")
    manifest = verify_dataset(path)
    if digest(path / "manifest.json") != expected:
        raise StudioError("비교 기준 데이터셋이 확인 중 변경되었습니다.")
    names = manifest["config"]["names"]
    if any(name.strip().casefold() in {"good", "양품"} for name in names):
        raise StudioError("비교 검출 모델의 클래스에는 결함만 등록해 주세요. 양품은 빈 상자로 확인합니다.")
    errors = []
    for row in manifest["samples"]:
        status = row.get("annotation_status")
        boxes = parse_yolo((path / row["label"]).read_text(encoding="utf-8"), len(names))
        if row["category"] == "good" and status == "verified_empty" and not boxes:
            continue
        if row["category"] == "bad" and status == "boxes" and boxes:
            continue
        errors.append(row["name"])
    if errors:
        raise StudioError("모든 양품은 상자 없음 확인이 필요하고 모든 불량에는 결함 상자가 필요합니다. "
                          "확인한 뒤 새 데이터셋 버전을 만들어 주세요.\n" + "\n".join(errors[:15]))
    for part in ("train", "val", "test"):
        samples = [row for row in manifest["samples"] if row["split"] == part]
        coverage = {row["category"] for row in samples}
        if part != "train":
            products = {}
            for row in samples:
                key = product_key(row)
                products[key] = "bad" if row["category"] == "bad" or products.get(key) == "bad" else "good"
            coverage = set(products.values())
        if coverage != {"good", "bad"}:
            names = {"train": "학습", "val": "검증", "test": "독립 시험"}
            raise StudioError(f"{names[part]} 분할에 양품과 불량이 모두 필요합니다.")
    return manifest


def sample_keys(row):
    keys = {f"원본:{row['sha']}", f"픽셀:{row['image_sha']}"}
    if row.get("source_sha"):
        keys.add("원본:" + row["source_sha"])
    keys.update(f"{field}:{row[field].strip().casefold()}" for field in ("product_id", "capture_group")
                if row.get(field, "").strip())
    return keys


def assert_unexposed(catalog, experiment, rows, *, seal=False):
    experiment = str(Path(experiment).resolve())
    keys = {key for row in rows for key in sample_keys(row)}
    with catalog.db() as db:
        if seal:
            db.execute("BEGIN IMMEDIATE")
        prior = {row["key"]: row["experiment"] for row in db.execute(
            "SELECT key,experiment FROM comparison_test_samples")}
        if any(key in prior and (not seal or prior[key] != experiment) for key in keys):
            raise StudioError("공개된 독립 시험 표본 또는 제품·촬영 그룹이 있습니다. 새 실험에는 독립 표본을 사용해 주세요.")
        if seal:
            test_keys = {key for row in rows if row["split"] == "test" for key in sample_keys(row)}
            db.executemany("INSERT OR IGNORE INTO comparison_test_samples VALUES (?,?)",
                           [(key, experiment) for key in test_keys])


def validated_config(config):
    for field in ("epochs", "batch", "imgsz", "cls_epochs", "cls_batch", "cls_imgsz"):
        if type(config.get(field)) is not int or config[field] < 1:
            raise StudioError("비교 학습의 에폭, 배치, 입력 크기를 확인해 주세요. 고정 배치를 사용합니다.")
    if (config["arch"] not in MODELS or config["imgsz"] < 128 or config["imgsz"] % 32
            or config["cls_imgsz"] < 32 or config["cls_imgsz"] % 32):
        raise StudioError("검출·분류 모델의 입력 크기는 32의 배수여야 합니다.")
    device = config.get("device")
    if (not isinstance(device, str) or not (device in {"auto", "cpu"} or device.isascii() and device.isdigit())
            or type(config.get("seed")) is not int):
        raise StudioError("학습 장치 또는 시드를 확인해 주세요.")
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise StudioError("학습률은 양수여야 합니다.")
    ratio = config.get("ratio")
    if type(ratio) is not int or not 0 <= ratio <= 500:
        raise StudioError("학습 양품 비율은 불량 수 대비 0~500%로 지정해 주세요.")
    Rules(roi=config.get("roi")).pixels(1000, 1000)
    return config


def prepare_experiment(catalog, config):
    config = validated_config(config)
    root = Path(config["master"]).resolve()
    expected = digest(root / "manifest.json")
    manifest = master_rows(root, expected)
    folder = comparison_root(catalog) / ("실험-" + uuid4().hex[:10])
    assert_unexposed(catalog, folder, manifest["samples"])
    folder.mkdir(parents=True)
    ratios = sorted({*DEFAULT_RATIOS, config["ratio"]})
    write_json(folder / "experiment.json", {**config, "master": str(root), "master_sha": expected,
                                             "version": manifest["version"], "created": now(), "ratios": ratios})
    return folder


def training_stages(mode, ratio, ratios):
    if mode not in MODES or ratio not in ratios:
        raise StudioError("이 실험에 등록된 학습 방식과 양품 비율을 선택해 주세요.")
    if mode == "C" and not ratio:
        raise StudioError("하이브리드에는 양품이 포함된 혼합 검출기를 선택해 주세요.")
    detector = f"B-{ratio}" if ratio else "A"
    return {"A": ["A"], "B": [detector], "C": ["C"],
            "all": ["A", *(f"B-{value}" for value in ratios if value), "C"]}[mode]


def stage_name(stage):
    if stage == "A":
        return "불량 전용 검출 (양품 0%)"
    if stage == "C":
        return "하이브리드 이미지 분류"
    return f"혼합 검출 (양품 {stage.split('-')[1]}%)"


def stage_order(stage):
    return 0 if stage == "A" else (1000 if stage == "C" else int(stage.split("-")[1]))


def record_path(experiment, stage):
    return Path(experiment) / stage / "model.json"


def model_records(experiment):
    records = {}
    for path in Path(experiment).glob("*/model.json"):
        record = read_json(path)
        records[path.parent.name] = record
    return records


def repeat_rows(rows, count):
    return [rows[i % len(rows)] for i in range(count)]


def half_up(numerator, denominator):
    return (2 * numerator + denominator) // (2 * denominator)


def detection_schedule(manifest, ratio, max_ratio, seed):
    defects = sorted((row for row in manifest["samples"] if row["split"] == "train" and row["category"] == "bad"),
                     key=lambda row: row["sha"])
    normal = sorted((row for row in manifest["samples"] if row["split"] == "train" and row["category"] == "good"),
                    key=lambda row: row["sha"])
    random.Random(seed).shuffle(normal)
    selected = half_up(len(defects) * ratio, 100)
    if ratio and not selected:
        raise StudioError(f"불량 표본 수가 적어 {ratio}% 조건에 양품 한 장도 배정할 수 없습니다.")
    if selected > len(normal):
        raise StudioError(f"양품 {ratio}%에는 확인된 학습 양품 {selected}장이 필요합니다. 현재 {len(normal)}장입니다.")
    normal = normal[:selected]
    total = len(defects) + half_up(len(defects) * max_ratio, 100)
    normal_slots = half_up(total * selected, len(defects) + selected)
    schedule = repeat_rows(defects, total - normal_slots) + repeat_rows(normal, normal_slots)
    random.Random(seed).shuffle(schedule)
    return schedule, {"defective_images": len(defects), "normal_images": selected, "epoch_images": total,
                      "epoch_defective": total - normal_slots, "epoch_normal": normal_slots}


def crop_image(image, roi):
    import cv2

    h, w = image.shape[:2]
    x1, y1, x2, y2 = Rules(roi=roi).pixels(w, h)
    if min(x2 - x1, y2 - y1) < 10:
        raise StudioError("분류 검사 영역은 가로·세로 10픽셀 이상이어야 합니다.")
    image = image[y1:y2, x1:x2]
    h, w = image.shape[:2]
    dh, dw = max(0, w - h), max(0, h - w)
    return cv2.copyMakeBorder(image, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def link_or_copy(source, dest):
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)


def derived_dataset(attempt, config, manifest, stage, check=None):
    root = Path(attempt) / "dataset"
    root.mkdir()
    master = Path(config["master"])
    entries = {}
    val = [row for row in manifest["samples"] if row["split"] == "val"]
    if stage == "C":
        train = [row for row in manifest["samples"] if row["split"] == "train"]
        counts = {"epoch_images": len(train)}
        for part, samples in (("train", train), ("val", val)):
            for row in samples:
                if check:
                    check()
                relative = f"{part}/{CLASS_NAMES[row['category']]}/{row['sha']}.png"
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(png(crop_image(image_load(master / row["image"]), config.get("roi"))))
                entries[relative] = digest(target)
        data = str(root)
    else:
        ratio = 0 if stage == "A" else int(stage.split("-")[1])
        train, counts = detection_schedule(manifest, ratio, max(config["ratios"]), config["seed"])
        copies = Path(attempt) / "source_copies"
        copies.mkdir()
        for part, samples in (("train", train), ("val", val)):
            for index, row in enumerate(samples):
                if check:
                    check()
                for kind, suffix in (("image", ".png"), ("label", ".txt")):
                    relative = f"{kind}s/{part}/{index:08d}-{row['sha'][:16]}{suffix}"
                    target = root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = copies / (row["sha"] + suffix)
                    if not source.exists():
                        shutil.copyfile(master / row[kind], source)
                    link_or_copy(source, target)
                    entries[relative] = row[kind + "_sha"]
        data = str(root / "data.yaml")
        write_json(data, {"path": root.as_posix(), "train": "images/train", "val": "images/val",
                          "names": manifest["config"]["names"]})
        entries["data.yaml"] = digest(data)
    write_json(Path(attempt) / "dataset.json", {"files": entries, "data": data, "counts": counts})
    return data, counts


def check_derived(attempt):
    root = Path(attempt) / "dataset"
    record = read_json(Path(attempt) / "dataset.json")
    files = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.suffix != ".cache"}
    if files != set(record["files"]):
        raise StudioError("실험 학습 데이터의 파일 목록이 변경되었습니다.")
    checked = {}
    expected_data = root / "data.yaml" if "data.yaml" in files else root
    if Path(record["data"]).resolve() != expected_data.resolve():
        raise StudioError("실험 학습 데이터의 경로가 변경되었습니다.")
    for relative, expected in record["files"].items():
        path = root / relative
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino) if stat.st_ino else str(path)
        if key not in checked:
            checked[key] = digest(path)
        if checked[key] != expected:
            raise StudioError("실험 학습 데이터의 파일 내용이 변경되었습니다.")
    return record["data"], record["counts"]
