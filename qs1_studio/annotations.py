"""Label files bound to a selected image session and verified image metadata."""
import hashlib
import json
import os
import re
import shutil
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from time import perf_counter
from uuid import uuid4

from .core import StudioError, atomic_write, digest, image_decode, png, read_json, write_json
from .annotation_state import current_epoch, epochs, record_source, reference, source_key
from .classes import is_mark
from .datasets import annotation_changes, apply_annotations, marking_regions, parse_yolo
from .label_review import apply_review, duplicate_proposals, read_annotation, review_key
from .marking import MARK_CLASS, configured_mark_policy, marking_annotation
from .store import now


def annotation_status(row):
    if row.get("label_error"):
        return "라벨 오류"
    if row["category"] == "good" and row["label"] == "":
        return "양품 확인 완료"
    if row["label"]:
        return "불량 라벨링 완료" if row["category"] == "bad" else "개체 라벨 저장"
    return "라벨링 필요"


def label_classes(row, classes):
    if not row["label"]:
        return []
    try:
        return sorted({classes[box[0]] for box in parse_yolo(row["label"], len(classes))})
    except StudioError:
        return []


def selection_key(rows):
    return hashlib.sha256("\n".join(sorted(f"{row['id']}:{row['sha']}" for row in rows)).encode()).hexdigest()


def file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def reuse_image(catalog, row, destination, entry, performance):
    original = catalog.original(row)
    source_stamp = file_stamp(original)
    if (entry and destination.is_file() and source_stamp == entry.get("source_stamp")
            and file_stamp(destination) == entry.get("image_stamp")):
        performance["unchanged"] += 1
        return entry["image_sha"], source_stamp
    cache = catalog.root / "라벨링 캐시" / (row["sha"] + destination.suffix)
    sidecar = cache.with_suffix(".json")
    try:
        saved = read_json(sidecar)
        valid = saved["source_stamp"] == source_stamp and saved["image_stamp"] == file_stamp(cache)
    except (OSError, ValueError, KeyError):
        valid = False
    if not valid:
        start = perf_counter()
        data = original.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha"] or file_stamp(original) != source_stamp:
            raise StudioError(f"원본 파일이 등록 이후 변경되었습니다. · {row['name']}")
        if destination.suffix != ".bmp":
            image = image_decode(data)
            height, width = image.shape[:2]
            if (width, height) != (row["width"], row["height"]):
                raise StudioError(f"등록 이미지 크기와 일치하지 않습니다. · {row['name']}")
            data = png(image)
        atomic_write(cache, data)
        saved = {"source_stamp": source_stamp, "image_stamp": file_stamp(cache),
                 "image_sha": hashlib.sha256(data).hexdigest()}
        write_json(sidecar, saved)
        performance["cache_new"] += 1
        performance["copy_bytes"] += len(data)
        performance["copy_s"] += perf_counter() - start
    start = perf_counter()
    temp = destination.with_suffix("." + uuid4().hex[:8] + ".tmp")
    try:
        try:
            os.link(cache, temp)
        except OSError:
            shutil.copyfile(cache, temp)
            performance["copy_bytes"] += saved["image_stamp"][0]
            performance["copied"] += 1
        else:
            performance["linked"] += 1
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    performance["copy_s"] += perf_counter() - start
    return saved["image_sha"], source_stamp


def prepare_session(catalog, rows, *, reuse=False, progress=None):
    if not rows:
        raise StudioError("라벨링할 이미지가 없습니다.")
    start = perf_counter()
    classes = catalog.annotation_classes()
    selection = selection_key(rows)
    generations = epochs(catalog)
    reset_versions = [(row["id"], generations[row["id"]]) for row in rows if row["id"] in generations]
    seed = "\n".join(classes) + "\n" + selection + (repr(sorted(reset_versions)) if reset_versions else "")
    key = hashlib.sha256(seed.encode()).hexdigest()[:24]
    directory = "선택-" + key if reuse else now()[:10] + "-" + uuid4().hex[:10]
    session = catalog.root / "라벨링 작업" / directory
    images = session / "작업 이미지"
    images.mkdir(parents=True, exist_ok=reuse)
    path = session / "session.json"
    previous = {item["id"]: item for item in read_json(path)["images"]} if reuse and path.is_file() else {}
    entries = []
    performance = dict(copy_s=0., copy_bytes=0, cache_new=0, copied=0, linked=0, unchanged=0)
    for index, row in enumerate(rows, start=1):
        name = re.sub(r"[^\w.-]+", "_", Path(row["name"]).stem)[:45].strip("._") or "이미지"
        suffix = ".bmp" if row["suffix"].casefold() == ".bmp" else ".png"
        filename = f"{row['id']:06d}-{row['sha'][:16]}-{name}{suffix}"
        dest = images / filename
        original = catalog.original(row)
        old = previous.get(row["id"])
        if old and old["file"] != filename:
            raise StudioError("저장된 라벨링 작업의 이미지 이름이 다릅니다.")
        image_sha, source_stamp = reuse_image(catalog, row, dest, old, performance)
        entry = {key: row[key] for key in ("id", "sha", "name", "width", "height", "category")}
        entry.update(file=filename, source_path=str(original.resolve()), image_sha=image_sha,
                     annotation_epoch=generations.get(row["id"], 0),
                     base=row["label"], mark_base=row["mark_label"],
                     mark_status=row["mark_status"], source_stamp=source_stamp, image_stamp=file_stamp(dest))
        label = dest.with_suffix(".json")
        if label.is_file():
            current = digest(label)
            if old and (current != old.get("seen") or all(
                    entry[key] == old.get(key) for key in ("base", "category", "mark_base", "mark_status"))):
                entries.append({**old, **{key: entry[key] for key in
                                           ("image_sha", "source_path", "source_stamp", "image_stamp")}})
                if progress:
                    progress(index, len(rows))
                continue
            if not old:  # A previous incomplete preparation may have left an external label.
                entries.append(entry)
                if progress:
                    progress(index, len(rows))
                continue
        boxes = []
        for key, count in (("label", len(classes) - 1), ("mark_label", 1)):
            try:
                parsed = parse_yolo(row[key] or "", count)
            except StudioError as exc:
                entry[f"{key}_seed_error"] = str(exc)
            else:
                boxes.extend((len(classes)-1 if key == "mark_label" else i, x, y, bw, bh)
                             for i, x, y, bw, bh in parsed)
        if boxes or row["label"] == "" or label.is_file():
            w, h = row["width"], row["height"]
            shapes = []
            for i, x, y, bw, bh in boxes:
                a, b, c, d = (x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h
                shapes.append({"label": classes[i], "points": [[a, b], [c, b], [c, d], [a, d]],
                               "shape_type": "rectangle", "flags": {}, "group_id": None})
            for field in ("geometry", "mark_geometry"):
                saved = json.loads(row.get(field, "[]"))
                if saved:
                    shapes = [shape for shape in shapes if is_mark(shape["label"]) != (field == "mark_geometry")]
                    shapes.extend({**item["shape"], "label": MARK_CLASS if field == "mark_geometry" else classes[item["index"]]}
                                  for item in saved)
            write_json(label, {"version": "QS1", "shapes": shapes, "flags": {}, "imagePath": filename,
                               "imageData": None, "imageWidth": w, "imageHeight": h})
            entry["seen"] = digest(label)
        entries.append(entry)
        if progress:
            progress(index, len(rows))
    performance.update(prepare_s=perf_counter() - start, reused=bool(previous))
    write_json(path, {"classes": classes, "images": entries, "selection": selection, "performance": performance})
    catalog.set("annotation_session", str(session))
    return session


def session_image_path(session, image_id):
    """Resolve the workspace file by catalog ID and verify its cached bytes."""
    session = Path(session).resolve()
    manifest = read_json(session / "session.json")
    entry = next((item for item in manifest.get("images", []) if item.get("id") == image_id), None)
    if entry is None:
        raise StudioError(f"선택 이미지 ID {image_id}가 라벨링 작업에 없습니다.")
    path = (session / "작업 이미지" / entry["file"]).resolve(strict=True)
    if digest(path) != entry.get("image_sha"):
        raise StudioError(f"선택 이미지 파일이 라벨링 작업 준비 이후 변경되었습니다. · {path}")
    return path


def compact_proposals(catalog, row, label, obj, checksum):
    duplicates = duplicate_proposals(obj["shapes"])
    if duplicates and not catalog.setting(review_key(row, checksum)):
        if digest(label) != checksum:
            raise StudioError("라벨 파일을 저장하는 중입니다. 저장이 끝난 뒤 다시 가져와 주세요.")
        write_json(label, {**obj, "shapes": [shape for index, shape in enumerate(obj["shapes"])
                                            if index not in duplicates]})
        return read_annotation(label)
    return None


def sync_session(catalog, session, *, compact=False):
    start = perf_counter()
    session = Path(session).resolve()
    if session.parent != catalog.root / "라벨링 작업":
        raise StudioError("Studio가 만든 라벨링 작업 폴더를 선택해 주세요.")
    manifest = read_json(session / "session.json")
    generations = epochs(catalog)
    if "roi_kind" in manifest:
        from .view_annotation import sync_roi_session

        return sync_roi_session(catalog, session, manifest)
    folders = session / "작업 이미지"
    catalog.annotation_classes()
    classes = catalog.classes()
    records = catalog.class_records()
    old_classes = [name for name in manifest["classes"] if name != MARK_CLASS]
    if any(name not in [entry["name"], *entry["aliases"]] for name, entry in zip(old_classes, records)) or len(old_classes) > len(records):
        raise StudioError("작업 시작 이후 클래스 순서가 변경되었습니다. 새 라벨링 작업을 시작해 주세요.")
    updated = 0
    errors, reviews = [], []
    registered = {row["id"]: row for row in catalog.images_by_id([entry["id"] for entry in manifest["images"]])}
    policy_for = lru_cache(maxsize=None)(lambda product: configured_mark_policy(catalog, product))
    regions = marking_regions(catalog)
    for entry in manifest["images"]:
        image = folders / entry["file"]
        label = image.with_suffix(".json")
        row = registered.get(entry["id"])
        generation = entry.get("annotation_epoch", 0)
        if generations.get(entry["id"], 0) != generation:
            errors.append(f"{entry['name']} · 초기화 또는 복원 이전 작업입니다. 새 라벨링 작업을 열어 주세요.")
            continue
        try:
            if not row or row["sha"] != entry["sha"] or image.resolve().parent != folders or not image.is_file():
                raise StudioError("작업 이미지가 없거나 원본 연결이 변경되었습니다.")
            if not label.is_file():
                continue
            obj, label_sha, raw = read_annotation(label)
            if label_sha == entry.get("seen") and not entry.get("retry"):
                continue
            if digest(image) != entry["image_sha"] or digest(catalog.original(row)) != row["sha"]:
                raise StudioError("작업 이미지 또는 원본 파일의 내용이 변경되었습니다.")
            if PureWindowsPath(obj.get("imagePath", "")).name.casefold() != image.name.casefold():
                raise StudioError("JSON의 이미지 파일명이 작업 이미지와 일치하지 않습니다.")
            if compact:
                normalized = compact_proposals(catalog, row, label, obj, label_sha)
                if normalized:
                    obj, label_sha, raw = normalized
            base = {**row, "category": entry["category"], "label": entry["base"],
                    "mark_status": entry.get("mark_status", row["mark_status"]),
                    "mark_label": entry.get("mark_base", row["mark_label"]), "annotation_epoch": generation}
            review = lambda index, shape, message: reviews.append(
                {"path": str(label), "image": str(image), "row": row, "checksum": label_sha,
                 "index": index, "shape": shape, "message": message})
            original = obj
            obj = apply_review(catalog, row, label_sha, original)
            geometries = {}
            labels, issues = annotation_changes(label, base, classes, obj=obj, review=review,
                                                 clear_appearance=not entry.get("mark_base") or bool(entry["base"]),
                                                 policy_for=policy_for, original=original, records=records,
                                                 geometries=geometries, mark_regions=regions.get(row["id"]))
            if (entry["base"] and not entry.get("label_seed_error") and not entry.get("seed_error")
                    and "label" not in issues
                    and not any(not isinstance(shape, dict) or not is_mark(shape.get("label")) for shape in obj["shapes"])):
                labels["label"] = None
                geometries["label"] = []
                if row["label"] == entry["base"]:
                    base["category"] = row["category"]
            if labels.get("label") == "" and base["label"] != "":
                labels["label"] = None
            if entry.get("mark_base") and not any(
                    isinstance(shape, dict) and is_mark(shape.get("label")) for shape in obj["shapes"]):
                labels["mark_label"] = None
                geometries["mark_label"] = []
                if row["mark_label"] == entry["mark_base"]:
                    base["mark_status"] = row["mark_status"]
            # A corrected document can remove its invalid last shape even if
            # that shape was never accepted into the cached label.
            for column, error in (("label", "label_error"), ("mark_label", "mark_error")):
                if column in issues or not row[error] or row[column]:
                    continue
                receipt = catalog.setting(source_key(row["id"], column), {}) or {}
                same_document = receipt.get("path") == str(label.resolve()) and receipt.get("epoch") == generation
                relevant = any(isinstance(shape, dict) and
                               is_mark(shape.get("label")) == (column == "mark_label") for shape in obj["shapes"])
                if not relevant and same_document:
                    labels[column] = row[column]  # None stays unverified; explicit empty verification is retained.
                    geometries[column] = []
                elif not relevant and column in labels and not labels[column]:
                    labels.pop(column)
                    geometries.pop(column, None)
            if digest(label) != label_sha:
                raise StudioError("라벨 파일을 저장하는 중입니다. 저장이 끝난 뒤 다시 가져와 주세요.")
            apply_annotations(catalog, base, labels, issues, geometries=geometries,
                              document=(label, label_sha, raw, "original"), expected_epoch=generation,
                              evidence=reference(label, base, workspace_image=image, workspace_sha=entry["image_sha"]))
            errors.extend(f"{entry['name']} · {issue}" for issue in issues.values())
            if "label" in labels:
                entry["base"] = labels["label"]
            if labels:
                saved, = catalog.images_by_id([row["id"]])
                entry.update(mark_base=saved["mark_label"], mark_status=saved["mark_status"], category=saved["category"])
            if not issues:
                entry["seen"] = label_sha
                entry.pop("retry", None)
            updated += bool(labels)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            errors.append(f"{entry['name']} · {exc}")
            entry["retry"] = True
            # An older session must not invalidate an updated catalog label.
            if row:
                with catalog.db() as db:
                    db.execute("BEGIN IMMEDIATE")
                    if current_epoch(db, row["id"]) == generation:
                        changed = db.execute("""UPDATE images SET label_error=? WHERE id=? AND sha=? AND category=? AND label IS ?""",
                                             (str(exc), entry["id"], entry["sha"], entry["category"], entry["base"])).rowcount
                        if changed:
                            record_source(db, row, "label", reference(label, {**row, "annotation_epoch": generation},
                                                                    workspace_image=image, workspace_sha=entry["image_sha"]))
    manifest["last_import"] = {"seconds": perf_counter() - start, "updated": updated, "errors": len(errors)}
    write_json(session / "session.json", manifest)
    from .review_status import ReviewPolicy

    policy = ReviewPolicy(catalog)
    counts = policy.counts((row, policy.assess(row)) for row in catalog.images_by_id(registered))
    return {"updated": updated, "errors": errors, **counts, **({"reviews": reviews} if reviews else {})}


def annotation_counts(rows):
    statuses = [annotation_status(row) for row in rows]
    return {"total": len(rows), "complete": statuses.count("불량 라벨링 완료") + statuses.count("개체 라벨 저장"),
            "normal": statuses.count("양품 확인 완료"), "pending": statuses.count("라벨링 필요"),
            "invalid": statuses.count("라벨 오류"),
            "mark_ready": sum(marking_annotation(row) in {"마킹 없음 확인", "마킹 라벨링 완료"} for row in rows)}
