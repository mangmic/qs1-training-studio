"""X-AnyLabeling sessions for cropped camera frames with original-coordinate storage."""
import hashlib
import os
import shutil
from pathlib import Path, PureWindowsPath

from .core import StudioError, atomic_write, digest, png, read_json, write_json
from .annotation_state import epochs
from .classes import is_mark
from .datasets import annotation_changes, parse_yolo, yolo_text
from .geometry import lift_box, yolo_pixels
from .label_review import apply_review, read_annotation
from .marking import MARK_CLASS
from .view_recipes import assigned_samples, assignments, load_sample, roi_field, save_roi_label, source_path


def prepare_roi_session(catalog, image_ids, domain, *, progress=None):
    rows = [row for row in assigned_samples(catalog, domain) if row["id"] in image_ids]
    if not rows:
        raise StudioError("선택한 이미지에 적용된 검사 영역이 없습니다.")
    all_bindings = list(assignments(catalog, image_ids))
    bindings = {(b["recipe"], b["image"], b["slot"], b["capture"]): b for b in all_bindings}
    state = [(row["sha"], row["category"], row["label"], row["mark_label"], row["mark_status"]) for row in rows]
    generations = epochs(catalog)
    reset_versions = sorted((image_id, generations[image_id]) for image_id in image_ids if image_id in generations)
    key = (domain, state, reset_versions) if reset_versions else (domain, state)
    signature = hashlib.sha256(repr(key).encode()).hexdigest()[:24]
    session = catalog.root / "라벨링 작업" / f"ROI-{signature}"
    files = session / "작업 이미지"
    files.mkdir(parents=True, exist_ok=True)
    manifest_path = session / "session.json"
    if manifest_path.exists():
        catalog.set("annotation_session", str(session))
        return session
    classes = catalog.annotation_classes()
    names = classes[:-1] if domain == "appearance" else [MARK_CLASS]
    column = "label" if domain == "appearance" else "mark_label"
    entries = []
    for index, row in enumerate(rows, 1):
        info = row["view_binding"]
        binding = bindings[(info["recipe"], row["id"], info["slot"], info["capture"])]
        filename = f"{index:06}-{row['sha'][:20]}.png"
        cache = catalog.root / "검사 영역 캐시" / (row["sha"] + ".png")
        receipt = cache.with_suffix(".sha256")
        cache_sha = receipt.read_text(encoding="ascii") if receipt.is_file() else None
        if not cache.is_file() or cache_sha != digest(cache):
            data = png(load_sample(catalog, row, domain))
            cache_sha = hashlib.sha256(data).hexdigest()
            atomic_write(cache, data)
            atomic_write(receipt, cache_sha.encode("ascii"))
        image = files / filename
        if image.exists() and digest(image) != cache_sha:
            atomic_write(image, cache.read_bytes())
        elif not image.exists():
            try:
                os.link(cache, image)
            except OSError:
                shutil.copyfile(cache, image)
        width, height = row["width"], row["height"]
        shapes = []
        if not row["label_error" if domain == "appearance" else "mark_error"]:
            for box in parse_yolo(row[column] or "", len(names)):
                a, b, c, d = yolo_pixels(box, width, height)
                shapes.append({"label": names[box[0]], "shape_type": "rectangle",
                               "points": [[a, b], [c, b], [c, d], [a, d]], "flags": {}})
        entry = {"row": row, "file": filename, "image_sha": cache_sha, "assignment": binding["id"],
                 "annotation_epoch": generations.get(row["id"], 0),
                 "base": binding["roi_labels"].get(domain, {}).get("label")}
        label = image.with_suffix(".json")
        if (shapes or row[column] == "") and not label.exists():
            write_json(label, {"version": "QS1", "imagePath": filename, "imageData": None,
                               "imageWidth": width, "imageHeight": height, "shapes": shapes})
            entry["seen"] = digest(label)
        entries.append(entry)
        if progress:
            progress(index, len(rows))
    write_json(manifest_path, {"classes": classes, "roi_kind": domain, "images": entries, "performance": {}})
    catalog.set("annotation_session", str(session))
    return session


def sync_roi_session(catalog, session, manifest):
    from .annotations import annotation_counts

    classes, domain = catalog.classes(), manifest["roi_kind"]
    old_classes = [name for name in manifest["classes"] if name != MARK_CLASS]
    if classes[:len(old_classes)] != old_classes:
        raise StudioError("작업 시작 이후 클래스 순서가 변경되었습니다. 새 라벨링 작업을 시작해 주세요.")
    column = "label" if domain == "appearance" else "mark_label"
    errors, reviews, updated, display = [], [], 0, []
    generations = epochs(catalog)
    for entry in manifest["images"]:
        row = entry["row"]
        display.append(row)
        generation = entry.get("annotation_epoch", 0)
        if generations.get(row["id"], 0) != generation:
            errors.append(f"{row['name']} · 초기화 또는 복원 이전 작업입니다. 새 라벨링 작업을 열어 주세요.")
            continue
        image = session / "작업 이미지" / entry["file"]
        label = image.with_suffix(".json")
        if not label.is_file():
            continue
        try:
            obj, checksum, _ = read_annotation(label)
            if checksum == entry.get("seen") and not entry.get("retry"):
                continue
            if (image.resolve().parent != session / "작업 이미지"
                    or PureWindowsPath(obj.get("imagePath", "")).name.casefold() != image.name.casefold()
                    or digest(image) != entry["image_sha"] or digest(source_path(catalog, row)) != row["source_sha"]):
                raise StudioError("작업 이미지와 라벨의 연결이 바뀌었습니다.")
            def review(index, shape, message):
                reviews.append({"path": str(label), "image": str(image), "row": row, "checksum": checksum,
                                "index": index, "shape": shape, "message": message})

            obj = apply_review(catalog, row, checksum, obj)
            labels, issues = annotation_changes(label, row, classes, obj=obj, review=review,
                                                 clear_appearance=domain == "appearance")
            issue = issues.get(column, "")
            if any(key != column for key in labels.keys() | issues.keys()):
                issue = "제품 ROI에서는 외관 라벨, 마킹 ROI에서는 laser_mark만 저장합니다."
            value = labels.get(column)
            relevant_shapes = any(isinstance(shape, dict) and
                                  is_mark(shape.get("label")) == (domain == "marking") for shape in obj["shapes"])
            removed = (not issue and not relevant_shapes and
                       bool(entry["base"] or (entry.get("seen") and row[column])))
            if not issue and not relevant_shapes and entry["base"] != "":
                value = None
            if value is not None:
                binding = row["view_binding"]
                class_count = len(classes) if domain == "appearance" else 1
                boxes = [lift_box(box, binding[roi_field(domain)], binding["size"])
                         for box in parse_yolo(value, class_count)]
                if issue and entry["base"]:
                    prior = parse_yolo(entry["base"], class_count)
                    boxes = list(dict.fromkeys([*prior, *boxes])) if domain == "appearance" else prior
                value = yolo_text(boxes)
            if digest(label) != checksum:
                raise StudioError("라벨 파일 저장이 끝난 뒤 다시 가져와 주세요.")
            if value is not None or issue or removed:
                save_roi_label(catalog, entry["assignment"], domain, value if value is not None or removed else entry["base"],
                               issue, expected=(entry["base"],), expected_epoch=generation)
                if value is not None or removed:
                    entry["base"] = value
                    row[column] = None if removed else labels[column]
                    if domain == "marking":
                        row["mark_status"] = "unknown" if removed else "present"
                    updated += 1
                row["label_error" if domain == "appearance" else "mark_error"] = issue
            if issue:
                errors.append(f"{row['name']} · {issue}")
            else:
                entry["seen"] = checksum
                entry.pop("retry", None)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"{row['name']} · {exc}")
            entry["retry"] = True
            try:
                save_roi_label(catalog, entry["assignment"], domain, entry["base"], str(exc),
                               expected=(entry["base"],), expected_epoch=generation)
            except StudioError:
                continue
            row["label_error" if domain == "appearance" else "mark_error"] = str(exc)
    write_json(session / "session.json", manifest)
    return {"updated": updated, "errors": errors, **annotation_counts(display),
            **({"reviews": reviews} if reviews else {})}
