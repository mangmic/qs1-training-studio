"""Annotation conversion and reproducible dataset snapshots."""
import csv
import hashlib
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from .annotation_geometry import detection_box, outline
from .classes import is_mark, legacy_record, resolve
from .core import StudioError, atomic_write, digest, png, read_json, write_json
from .geometry import pixels_yolo
from .label_review import apply_review, read_annotation, shape_box
from .marking import MARK_CLASS, case_keys, configured_mark_policy, mark_box_in_roi
from .store import now

SPLITS = ("train", "val", "test")


def parse_yolo(text, class_count):
    boxes = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            if len(parts) != 5 or not re.fullmatch(r"[0-9]+", parts[0]):
                raise ValueError
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            if not 0 <= class_id < class_count or not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)):
                raise ValueError
            if not w or not h or min(x - w / 2, y - h / 2) < -1e-7 or max(x + w / 2, y + h / 2) > 1 + 1e-7:
                raise ValueError
        except ValueError as exc:
            raise StudioError(f"{line_no}행: 클래스 ID 또는 정규화된 상자의 범위를 확인해 주세요.") from exc
        boxes.append((class_id, x, y, w, h))
    if len(set(boxes)) != len(boxes):
        raise StudioError("동일한 상자가 여러 번 등록되었습니다.")
    return boxes


def yolo_text(boxes):
    return "".join(f"{i} {x:.10f} {y:.10f} {w:.10f} {h:.10f}\n" for i, x, y, w, h in boxes)


def labelme(path, row, classes, *, obj=None):
    if obj is None:
        obj, _, _ = read_annotation(path)
    if obj.get("imageWidth") != row["width"] or obj.get("imageHeight") != row["height"]:
        raise StudioError("JSON의 이미지 크기가 등록 이미지와 일치하지 않습니다.")
    boxes = []
    for shape in obj["shapes"]:
        boxes.append(annotation_box(shape, row, classes))
    text = yolo_text(boxes)
    parse_yolo(text, len(classes))
    return text


def annotation_box(shape, row, classes):
    if not isinstance(shape, dict):
        raise StudioError("잘못된 라벨 좌표")
    label = shape.get("label")
    if label not in classes:
        raise StudioError(f"미등록 클래스: {label or '(이름 없음)'}")
    w, h = row["width"], row["height"]
    return pixels_yolo(classes.index(label), shape_box(shape, w, h), w, h)


def annotation_changes(path, row, classes, *, obj=None, text=None, clear_appearance=True, policy_for=None,
                       review=None, original=None, records=None, geometries=None, mark_regions=None):
    """Validate the two domains independently before applying any catalog changes."""
    from .label_review import duplicate_proposals, is_legacy_proposal

    labels = {}
    errors = {}
    records = records if records is not None else [legacy_record(i, name) for i, name in enumerate(classes)]
    geometries = geometries if geometries is not None else {}
    if obj is not None:
        if obj.get("imageWidth") != row["width"] or obj.get("imageHeight") != row["height"]:
            raise StudioError("JSON의 이미지 크기가 등록 이미지와 일치하지 않습니다.")
        domains = ([], [])
        duplicates = duplicate_proposals((original or obj)["shapes"])
        for index, shape in enumerate(obj["shapes"]):
            if index not in duplicates:
                domains[isinstance(shape, dict) and is_mark(shape.get("label"))].append((index, shape))
    else:
        domains = ([], [])
        for line in text.splitlines():
            if line.strip():
                tokens = line.split()
                marking_class = tokens[0].isascii() and tokens[0].isdigit() and int(tokens[0]) == len(classes)
                domains[marking_class].append((len(domains[marking_class]), line))
    for index, (domain, items) in enumerate(zip(("label", "mark_label"), domains)):
        if not items and ((index and row.get("mark_source") != "annotation")
                          or (not index and (domains[1] or not clear_appearance))):
            continue
        valid_classes = [*classes, MARK_CLASS] if index else classes
        boxes, problems = [], []
        geometries[domain] = []
        for shape_index, item in items:
            try:
                if obj is not None:
                    if not isinstance(item, dict):
                        raise StudioError("잘못된 라벨 좌표")
                    record = None if is_legacy_proposal(item) else resolve(item.get("label"), records)
                    if not record:
                        raise StudioError(f"미등록 클래스: {item.get('label') or '(이름 없음)'}")
                    raw = (original or obj)["shapes"][shape_index]
                    if item.get("shape_type") == "rotation":
                        raise StudioError("회전된 직사각형 라벨")
                    entry = {"id": f"{row['sha']}:{shape_index}", "class_id": record["id"], "name": record["name"],
                             "category": record["category"], "index": record["index"], "source": str(path),
                             "shape": raw, "status": "valid", "outline": outline(raw, row["width"], row["height"])}
                    if any(previous["class_id"] == entry["class_id"] and previous["outline"] == entry["outline"]
                           for previous in geometries[domain]):
                        raise StudioError("동일한 도형이 여러 번 등록되었습니다.")
                    parsed = [detection_box(entry, row["width"], row["height"])]
                    geometries[domain].append(entry)
                else:
                    parsed = parse_yolo(item, len(valid_classes))
                if any(box in boxes for box in parsed):
                    if obj is None:
                        raise StudioError("동일한 상자가 여러 번 등록되었습니다.")
                    continue
                boxes.extend(parsed)
            except StudioError as exc:
                problems.append(f"{shape_index + 1}번 · {exc}")
                if review is not None and isinstance(item, dict):
                    review(shape_index, item, str(exc))
        try:
            if index:
                if not boxes and problems:
                    errors[domain] = "\n".join(problems)
                    continue
                if not boxes:
                    labels[domain] = None
                    continue
                if len(boxes) != 1 or len(geometries[domain]) > 1:
                    raise StudioError("마킹 전체에 도형 하나를 지정해 주세요.")
                box = boxes[0]
                product = row.get("product", "")
                policy = policy_for(product) if policy_for else None
                if mark_regions is not None:
                    if not mark_regions:
                        raise StudioError("레이저 마킹 검사 대상이 아닌 촬영입니다.")
                    if not any(mark_box_in_roi(box, row, region) for region in mark_regions):
                        raise StudioError("레이저 마킹 도형이 설정된 마킹 검사 영역을 벗어났습니다.")
                elif policy and policy.enabled:
                    policy.validate(product)
                    if "wrong_position" not in case_keys(row) and not mark_box_in_roi(box, row, policy.roi):
                        raise StudioError("레이저 마킹 상자가 설정된 마킹 검사 영역을 벗어났습니다.")
                _, x, y, w, h = box
                labels[domain] = yolo_text([(0, x, y, w, h)])
            else:
                if boxes or not problems:
                    labels[domain] = yolo_text(boxes)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            problems.append(str(exc))
        if problems:
            errors[domain] = "\n".join(problems)
    if original is not None and "mark_label" in labels and "label" not in labels and "label" not in errors:
        mapped_to_mark = {
            f"{index + 1}번 · 미등록 클래스: {previous.get('label') or '(이름 없음)'}"
            for index, (previous, current) in enumerate(zip(original["shapes"], obj["shapes"]))
            if isinstance(previous, dict) and previous.get("label") not in classes
            and previous.get("label") != MARK_CLASS and current.get("label") == MARK_CLASS
        }
        prior_issues = set((row.get("label_error") or "").splitlines())
        if prior_issues and prior_issues <= mapped_to_mark:
            labels["label"] = row["label"]
    return labels, errors


def apply_annotations(catalog, row, labels, errors, *, geometries=None, document=None, explicit=None, strict=False,
                      expected_epoch=None, evidence=None):
    import json

    from .annotation_metadata import update_metadata
    from .annotation_state import current_epoch, record_source

    geometries = geometries or {}
    class_count = len(catalog.classes()) if "label" in labels and "label" in errors else 0
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        generation = current_epoch(db, row["id"])
        if expected_epoch is not None and generation != expected_epoch:
            raise StudioError("초기화 또는 복원 이전 작업입니다. 새 라벨링 작업을 열어 주세요.")
        current = db.execute("SELECT * FROM images WHERE id=? AND sha=? AND deleted=0",
                             (row["id"], row["sha"])).fetchone()
        if strict:
            fields = ("category", "category_source", "label", "geometry", "label_error", "mark_status",
                      "mark_source", "mark_label", "mark_geometry", "mark_error", "position", "product")
            if current is None or any(current[field] != row[field] for field in fields):
                raise StudioError("이미지 정보가 다른 작업에서 변경됐습니다. 최신 이미지로 다시 시작해 주세요.")
            explicit = explicit or {}
        domains = {
            "label": ("category", "label_error"),
            "mark_label": ("mark_status", "mark_error"),
        }
        for column, (status, error) in domains.items():
            if column not in labels and column not in errors:
                continue
            if (current is None or current[status] != row[status]
                    or (current[column] != row[column]
                        and (column not in labels or current[column] != labels[column]))):
                errors[column] = "다른 작업에서 상태 또는 라벨이 변경되었습니다. 최신 내용으로 다시 시작해 주세요."
                labels.pop(column, None)
                continue
            if evidence:
                record_source(db, row, column, {**evidence, "epoch": generation})
            if column in errors:
                db.execute(f"UPDATE images SET {error}=? WHERE id=?", (errors[column], row["id"]))
                if column not in labels:
                    continue
                if current[column]:
                    if column == "mark_label":
                        labels[column] = current[column]
                    else:
                        cached = parse_yolo(current[column], class_count)
                        current_boxes = parse_yolo(labels[column], class_count)
                        labels[column] = yolo_text(dict.fromkeys([*cached, *current_boxes]))
            if strict and status in explicit:
                desired = explicit[status]
                provenance = "category_source" if column == "label" else "mark_source"
                if current[status] != desired:
                    db.execute("INSERT INTO metadata_history(image,field,previous,current,source,created) VALUES(?,?,?,?,?,?)",
                               (row["id"], status, current[status], desired, "manual", now()))
                db.execute(f"UPDATE images SET {status}=?, {provenance}='manual' WHERE id=?",
                           (desired, row["id"]))
                if column == "mark_label" and desired == "absent":
                    db.execute("UPDATE images SET mark_text='' WHERE id=?", (row["id"],))
                current = db.execute("SELECT * FROM images WHERE id=?", (row["id"],)).fetchone()
            geometry_column = "geometry" if column == "label" else "mark_geometry"
            geometry = geometries.get(column)
            if column == "label" and not labels[column] and current["category"] != "good":
                labels[column] = None
            if column == "mark_label" and not labels[column] and current["mark_status"] == "absent":
                labels[column] = ""
            if geometry is not None and column in errors:
                previous = json.loads(current[geometry_column])
                def shape_key(item):
                    return item["class_id"], tuple(tuple(point) for point in item["outline"])

                keys = {shape_key(item) for item in geometry}
                geometry = [*geometry, *(item for item in previous if shape_key(item) not in keys)]
            # A correction in one domain cannot clear the other domain's conflict.
            state = db.execute("SELECT * FROM images WHERE id=?", (row["id"],)).fetchone()
            explicitly_unverified = strict and column == "mark_label" and explicit.get("mark_status") == "unknown"
            if column not in errors and not explicitly_unverified and (column in geometries or labels[column] is not None):
                inferred = geometry
                if inferred is None and column == "label":
                    inferred = [catalog.class_records()[box[0]] for box in parse_yolo(labels[column] or "", len(catalog.classes()))]
                if update_metadata(db, state, column, labels[column], inferred or []):
                    if strict:
                        raise StudioError("라벨과 확인된 품질 또는 마킹 상태가 충돌합니다.")
                    errors[column] = "정보 충돌 · 라벨과 사용자가 확인한 정보가 다릅니다. 라벨 기준 정보 자동 갱신에서 확인해 주세요."
            db.execute(f"UPDATE images SET {column}=?, {error}=? WHERE id=?",
                       (labels[column], errors.get(column, ""), row["id"]))
            if geometry is not None:
                db.execute(f"UPDATE images SET {geometry_column}=? WHERE id=?",
                           (json.dumps(geometry, ensure_ascii=False), row["id"]))
        if document is not None and current is not None:
            path, checksum, raw, scope = document
            db.execute("INSERT OR IGNORE INTO annotation_history VALUES(?,?,?,?,?,?,?)",
                       (row["id"], scope, checksum, str(path), now(), raw, json.dumps(errors, ensure_ascii=False)))


def import_labels(catalog, folder, kind):
    from .annotation_state import current_epoch, epochs, record_source, reference
    root = Path(folder)
    suffix = ".json" if kind == "json" else ".txt"
    files = defaultdict(list)
    archive = catalog.root / "라벨 검토"
    candidates = [root] if root.is_file() else root.rglob("*")
    for file in candidates:
        if (file.is_file() and file.suffix.lower() == suffix and file.stem.casefold() not in {"classes", "readme"}
                and not file.resolve().is_relative_to(archive)):
            files[file.stem.casefold()].append(file)
    classes = catalog.classes()
    records = catalog.class_records()
    annotation_classes = catalog.annotation_classes()
    if kind == "yolo" and (root / "classes.txt").exists():
        names = (root / "classes.txt").read_text(encoding="utf-8-sig").splitlines()
        if [name.strip() for name in names if name.strip()] not in (classes, annotation_classes):
            raise StudioError("classes.txt의 클래스 순서가 Studio의 목록과 일치하지 않습니다.")
    rows = catalog.images()
    generations = epochs(catalog)
    regions = marking_regions(catalog)
    policy_for = lru_cache(maxsize=None)(lambda product: configured_mark_policy(catalog, product))
    aliases = defaultdict(set)
    names = {}
    for row in rows:
        keys = {catalog.counterpart(row).stem.casefold(), Path(row["name"]).stem.casefold()}
        names[row["id"]] = keys
        for key in keys:
            aliases[key].add(row["id"])
    updated, errors, missing = 0, [], 0
    matched = set()
    reviews = []
    for row in rows:
        keys = names[row["id"]]
        matches = [path for key in sorted(keys) for path in files.get(key, [])]
        if not matches:
            missing += row["label"] is None and row["category"] != "good"
            continue
        try:
            matched.update(matches)
            if len(matches) != 1 or len(aliases[matches[0].stem.casefold()]) != 1:
                raise StudioError("파일 이름이 중복됩니다. Studio 라벨링 폴더의 이름을 사용해 주세요.")
            if not catalog.original(row).is_file():
                raise StudioError("등록된 원본 이미지 파일이 없습니다.")
            path = matches[0]
            if path.resolve().is_relative_to(catalog.root / "라벨링 작업"):
                raise StudioError("Studio 작업 폴더는 ‘라벨링 결과 가져오기’를 사용해 주세요.")
            geometries, document = {}, None
            if kind == "json":
                obj, checksum, raw = read_annotation(path)
                document = (path, checksum, raw, "original")
                image_name = PureWindowsPath(obj.get("imagePath", "")).stem.casefold()
                if image_name not in keys:
                    raise StudioError("JSON의 이미지 이름이 등록 이미지와 일치하지 않습니다.")
                review = lambda index, shape, message: reviews.append(
                    {"path": str(path), "image": str(catalog.original(row)), "row": row,
                     "checksum": checksum, "index": index, "shape": shape, "message": message})
                labels, issues = annotation_changes(path, row, classes, obj=apply_review(catalog, row, checksum, obj),
                                                    policy_for=policy_for, review=review, original=obj, records=records,
                                                    geometries=geometries, mark_regions=regions.get(row["id"]))
                if digest(path) != checksum:
                    raise StudioError("라벨 파일을 저장하는 중입니다. 저장이 끝난 뒤 다시 가져와 주세요.")
            else:
                labels, issues = annotation_changes(path, row, classes, text=path.read_text(encoding="utf-8-sig"),
                                                    policy_for=policy_for, records=records, mark_regions=regions.get(row["id"]))
            if labels.get("label") == "" and row["category"] == "unknown":
                labels.pop("label")
                issues["label"] = "빈 외관 라벨을 쓰려면 먼저 외관 상태를 등록해 주세요."
            elif labels.get("label") == "" and row["category"] == "good" and row["label"] != "":
                # Keep the appearance domain pending until normal verification.
                labels["label"] = None
            apply_annotations(catalog, row, labels, issues, geometries=geometries, document=document,
                              expected_epoch=generations.get(row["id"], 0), evidence=reference(path, row))
            updated += bool(labels)
            errors.extend(f"{row['name']} · {issue}" for issue in issues.values())
        except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            errors.append(f"{row['name']} · {exc}")
            if not any(path.resolve().is_relative_to(catalog.root / "라벨링 작업") for path in matches):
                with catalog.db() as db:
                    db.execute("BEGIN IMMEDIATE")
                    generation = generations.get(row["id"], 0)
                    if current_epoch(db, row["id"]) == generation:
                        db.execute("UPDATE images SET label_error=? WHERE id=? AND sha=?",
                                   (str(exc), row["id"], row["sha"]))
                        if len(matches) == 1:
                            record_source(db, row, "label", reference(matches[0], {**row, "annotation_epoch": generation}))
    for paths in files.values():
        for file in paths:
            if file not in matched:
                errors.append(f"{file.name} · 연결할 등록 이미지가 없습니다.")
    return {"updated": updated, "missing": missing, "errors": errors, **({"reviews": reviews} if reviews else {})}


def marking_regions(catalog):
    from .view_recipes import assignments

    regions = {}
    for binding in assignments(catalog):
        available = regions.setdefault(binding["image"], [])
        if binding["marking"]:
            available.append([value / binding["size"][axis % 2] for axis, value in enumerate(binding["mark_roi"])])
    return regions


def groups(rows, distance=4):
    """Join capture groups and near duplicates, including transitive matches."""
    parents = list(range(len(rows)))
    keys, buckets = {}, defaultdict(set)

    def find(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        parents[find(i)] = find(j)

    for i, row in enumerate(rows):
        for field in ("capture_group", "product_id", "split_group", "source_sha", "crop_sha"):
            key = row.get(field, "").strip().casefold()
            if key:
                union(i, keys.setdefault((field, key), i))
        value = int(row["phash"], 16)
        # One of distance+1 disjoint chunks must match when Hamming distance is small.
        seen = set()
        for part in range(distance + 1):
            start, end = 64 * part // (distance + 1), 64 * (part + 1) // (distance + 1)
            chunk = (value >> start) & ((1 << (end - start)) - 1)
            seen.update(buckets[part, chunk])
            buckets[part, chunk].add(value)
        for candidate in seen:
            if (candidate ^ value).bit_count() <= distance:
                union(i, keys[candidate])
        keys.setdefault(value, i)
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[find(i)].append(row)
    return list(result.values())


def split_rows(rows, ratios=(70, 20, 10), seed=42):
    if len(ratios) != 3 or min(ratios) < 0 or not ratios[0] or not ratios[1] or sum(ratios) != 100:
        raise StudioError("학습·검증 비율은 양수이며 세 비율의 합은 100이어야 합니다.")
    rows = sorted(rows, key=lambda row: row["sha"])
    buckets = groups(rows)
    active = [i for i, ratio in enumerate(ratios) if ratio]
    if len(buckets) < len(active):
        raise StudioError("독립적인 촬영 그룹이 부족합니다. 다른 제품을 더 등록하거나 분할 비율을 조정해 주세요.")
    random.Random(seed).shuffle(buckets)
    buckets.sort(key=len, reverse=True)
    result = [[] for _ in SPLITS]
    distributions = [Counter() for _ in SPLITS]

    def tags(row):
        values = {("category", row["category"]), *(("class", box[0]) for box in row.get("boxes", []))}
        if "expected_mark" in row:
            values.add(("mark_status", row["mark_status"]))
            values.update(("mark_case", tag) for tag in row["mark_cases"].split(",") if tag)
        return values

    total = Counter(tag for row in rows for tag in tags(row))
    for index, bucket in enumerate(buckets):
        empty = [i for i in active if not result[i]]
        candidates = empty if len(buckets) - index == len(empty) else active
        counts = Counter(tag for row in bucket for tag in tags(row))

        def cost(i):
            ratio = ratios[i] / 100
            target = max(1, len(rows) * ratio)
            before = len(result[i]) - target
            size_change = ((before + len(bucket)) ** 2 - before ** 2) / target
            label_change = 0
            for tag, count in counts.items():
                desired = max(1, total[tag] * ratio)
                deviation = distributions[i][tag] - desired
                label_change += ((deviation + count) ** 2 - deviation ** 2) / desired
            return size_change + 0.65 * label_change / max(1, len(counts)), i

        selected = min(candidates, key=cost)
        result[selected].extend(bucket)
        distributions[selected].update(counts)
    return dict(zip(SPLITS, result))


def dataset_readiness(rows, classes, *, comparison=False, task="detect", coarse=False, records=None,
                      catalog_records=None):
    from .review_status import COMPLETE, ERROR, appearance_review
    from .segmentation import geometry_summary, training_shapes

    ready, excluded = [], []
    class_records = records if records is not None else [legacy_record(i, name) for i, name in enumerate(classes)]
    # Subsets retain their original numeric indices until snapshot export.
    by_index = {entry["index"]: entry for entry in (catalog_records if catalog_records is not None else class_records)}
    full_records = [by_index.get(i, legacy_record(i, name)) for i, name in enumerate(classes)]
    tally = dict.fromkeys(("rectangle", "polygon", "rotation"), 0)
    active = {entry["index"] for entry in records if entry["active"]} if records is not None else set(range(len(classes)))
    for row in rows:
        reason = ""
        try:
            boxes = parse_yolo(row["label"] or "", len(classes))
            review = appearance_review(row, full_records, boxes=boxes)
            if review.state != COMPLETE:
                reason = review.reason
            if reason:
                roi_issue = review.state == ERROR and any(word in reason for word in ("ROI", "해상도", "촬영", "그리퍼 슬롯"))
                excluded.append({"id": row["id"], "name": row["name"], "reason": reason,
                                 "kind": "roi" if roi_issue else
                                 {"error": "invalid", "conflict": "invalid"}.get(review.state, "pending")})
                continue
            shapes = training_shapes(row, boxes)
            for shape, count in geometry_summary(shapes).items():
                tally[shape] += count
            if any(box[0] not in active for box in boxes):
                raise StudioError("비활성 클래스의 기존 라벨이 있습니다. 새 데이터셋에 넣으려면 클래스를 활성화해 주세요.")
            if task == "segment" and not coarse and any(shape[2] == "rectangle" for shape in shapes):
                raise StudioError("직사각형에서 만든 근사 마스크가 있습니다. 윤곽을 검토하거나 근사 포함을 선택해 주세요.")
            if comparison and row["category"] == "good" and boxes:
                reason = "혼합 비교용 양품에는 결함 상자가 없어야 합니다."
        except StudioError as exc:
            reason = f"라벨 오류 · {exc}"
        if reason:
            excluded.append({"id": row["id"], "name": row["name"], "reason": reason})
        else:
            ready.append({**row, "boxes": boxes, "training_shapes": shapes})
    return ready, {"total": len(rows), "ready": len(ready), "good": sum(row["category"] == "good" for row in rows),
                   "bad": sum(row["category"] == "bad" for row in rows),
                   "pending": sum(row["label"] is None or (row["category"] == "bad" and not row["label"]) for row in rows),
                   "excluded": excluded, "shapes": tally, "converted": tally["polygon"]+tally["rotation"] if task == "detect" else 0,
                   "coarse_masks": tally["rectangle"] if task == "segment" else 0}


def appearance_inputs(catalog, *, recipe_id=None, use_rois=False, crop=None, view_id=None,
                      region_task="appearance", selected_region=None, image_ids=None):
    from .fixed_roi import hook_class_id, recipe_samples, training_targets, validate_fixed
    from .view_recipes import assigned_samples, get_view_recipe

    records = catalog.class_records()
    if not recipe_id:
        # Only fixed recipes declare which views have hook ground truth.
        hook_id = hook_class_id(records)
        selected = [record for record in records if record["active"] and record["id"] != hook_id]
        if hook_id and not selected:
            raise StudioError("후크불량 학습에는 검사 방향을 설정한 ROI 레시피를 선택해 주세요.")
        return (assigned_samples(catalog, "appearance", image_ids=image_ids) if use_rois else
                (catalog.images() if image_ids is None else catalog.images_by_id(image_ids)),
                selected, [], None, use_rois)
    config = get_view_recipe(catalog, recipe_id)
    validate_fixed(config)
    crop = True if crop is None else crop
    if not crop and selected_region is not None:
        raise StudioError("개별 검사 영역 데이터셋에는 ROI 자르기를 사용해 주세요.")
    selected, view_ids, hook_index = training_targets(config, records, view_id=view_id, region_task=region_task,
                                                      selected_region=selected_region)
    scoped = bool(view_id or selected_region or region_task != "appearance")
    rows, issues = recipe_samples(catalog, recipe_id, config=config, view_ids=view_ids, region_task=region_task,
                                  selected_region=selected_region, crop=crop, scoped=scoped, hook_index=hook_index,
                                  image_ids=image_ids,
                                  target_indices={record["index"] for record in selected})
    return rows, selected, issues, config, crop


def appearance_plan(catalog, ratios=(70, 20, 10), seed=42, *, comparison=False, use_rois=False,
                    task="detect", coarse=False, recipe_id=None, crop=None, view_id=None,
                    region_task="appearance", selected_region=None, image_ids=None, scope="all"):
    from .training_scope import scoped_rows, annotation_revision, plan_summary
    from .view_recipes import load_sample, source_path

    if task not in {"detect", "segment"}:
        raise StudioError("검출 또는 영역 분할 데이터셋을 선택해 주세요.")
    classes = catalog.classes()
    originals, picked = scoped_rows(catalog, scope, image_ids)
    registered, selected, projection, recipe, use_rois = appearance_inputs(
        catalog, recipe_id=recipe_id, use_rois=use_rois, crop=crop, view_id=view_id,
        region_task=region_task, selected_region=selected_region, image_ids=picked.keys())
    represented = {row["id"] for row in registered}
    absent = [{"id": row["id"], "name": row["name"], "reason": "선택한 제품·방향·검사 ROI 범위에 해당하지 않습니다.",
               "kind": "roi"} for row in picked.values() if row["id"] not in represented]
    if not registered:
        if recipe_id:
            raise StudioError("선택한 제품과 검사 범위에 등록된 이미지가 없습니다.")
        if use_rois:
            raise StudioError("선택한 이미지에 적용된 ROI가 없습니다. 촬영 ID와 그리퍼 슬롯을 확인해 주세요.")
        raise StudioError("먼저 이미지를 등록해 주세요.")
    rows, preflight = dataset_readiness(registered, classes, comparison=comparison, task=task, coarse=coarse,
                                        records=selected, catalog_records=catalog.class_records())
    preflight["outside_scope"] = absent
    if scope in {"manual", "filtered"}:
        preflight["excluded"] += absent
    preflight["roi_projection"] = projection
    for row in rows:
        row["annotation_revision"] = annotation_revision(picked[row["id"]], "appearance")
        if digest(source_path(catalog, row)) != row.get("source_sha", row["sha"]):
            raise StudioError(f"원본 SHA-256이 변경되었습니다. · {row['name']}")
        if use_rois:
            row["crop_sha"] = hashlib.sha256(png(load_sample(catalog, row, "appearance"))).hexdigest()
    # Ineligible images can still link captures of the same product across two identifiers.
    if preflight["excluded"] or scope != "all":
        binding = {row["id"]: min(member["sha"] for member in group)
                   for group in groups(originals.values()) for row in group}
        for row in rows:
            row["split_group"] = binding[row["id"]]
    split, warnings = {}, []
    try:
        split = split_rows(rows, ratios, seed)
    except StudioError as exc:
        warnings.append(str(exc))
    if scope != "all":
        observed = {box[0] for row in rows for box in row["boxes"]}
        unused = [entry["name"] for entry in selected if entry["index"] not in observed]
        selected = [entry for entry in selected if entry["index"] in observed]
        if unused:
            warnings.append("선택 범위에 표본이 없어 학습에서 제외한 클래스 · " + ", ".join(unused))
        if not selected:
            warnings.append("학습할 유효한 불량 또는 검사 대상 라벨이 없습니다.")
    for part in ("train", "val"):
        present = {box[0] for row in split.get(part, []) for box in row["boxes"]}
        missing = [entry["name"] for entry in selected if entry["index"] not in present]
        if missing:
            name = {"train": "학습", "val": "검증"}[part]
            warnings.append(f"{name} 분할에 라벨이 없는 클래스: {', '.join(missing)}. "
                            "독립 표본을 추가하거나 시드·비율을 조정해 주세요.")
    plan_summary(preflight, originals, picked, rows, selected, split, warnings, scope)
    preflight["blocking"] |= not selected
    return preflight, split, selected, recipe, use_rois, rows


def build_dataset(catalog, ratios=(70, 20, 10), seed=42, *, allow_exclusions=False, comparison=False, use_rois=False,
                  task="detect", coarse=False, recipe_id=None, allow_roi_loss=False, crop=None, view_id=None,
                  region_task="appearance", selected_region=None, image_ids=None, scope="all",
                  strategy=None, expected_plan=None):
    from .view_recipes import load_sample, remember_recipe_use, source_path
    from .segmentation import segment_text
    from .training_scope import check_plan

    preflight, split, selected, recipe, use_rois, rows = appearance_plan(
        catalog, ratios, seed, comparison=comparison, use_rois=use_rois, task=task, coarse=coarse,
        recipe_id=recipe_id, crop=crop, view_id=view_id, region_task=region_task, selected_region=selected_region,
        image_ids=image_ids, scope=scope)
    check_plan(preflight, expected_plan, strict=scope == "all" and not allow_exclusions,
               allow_roi_loss=allow_roi_loss)
    indices = {entry["index"]: i for i, entry in enumerate(selected)}
    version = "ds-" + now()[:10] + "-" + uuid4().hex[:8]
    parent = catalog.root / "데이터셋"
    parent.mkdir(exist_ok=True)
    final = parent / version
    staging = parent / (version + ".tmp")
    counts = {part: len(items) for part, items in split.items()}
    config = {"path": final.as_posix(), "train": "images/train", "val": "images/val", "names": [entry["name"] for entry in selected]}
    if counts["test"]:
        config["test"] = "images/test"
    samples = []
    try:
        for part, items in split.items():
            for kind in ("images", "labels"):
                (staging / kind / part).mkdir(parents=True, exist_ok=True)
            for row in items:
                stem = row["sha"]
                image_rel, label_rel = f"images/{part}/{stem}.png", f"labels/{part}/{stem}.txt"
                atomic_write(staging / image_rel, png(load_sample(catalog, row, "appearance")))
                shapes = row["training_shapes"]
                if task == "segment":
                    value = segment_text((indices[index], [(max(0., min(1., x/row["width"])), max(0., min(1., y/row["height"])))
                                                           for x, y in points]) for index, points, _, _ in shapes)
                else:
                    value = yolo_text((indices[index], x, y, w, h) for index, x, y, w, h in row["boxes"])
                atomic_write(staging / label_rel, value.encode("utf-8"))
                sample = {key: row[key] for key in ("sha", "name", "phash", "category", "product", "position",
                                                   "capture_id", "gripper_slot",
                                                   "capture_group", "image_tag", "product_id", "defect_category",
                                                   "mark_status", "mark_text", "mark_cases", "mark_label", "mark_error")}
                sample["conversion"] = [{"id": identity, "shape": kind,
                    "projection": ("coarse-mask" if kind == "rectangle" else "outline") if task == "segment" else "box"}
                    for _, _, kind, identity in shapes]
                sample["annotation_revision"] = row["annotation_revision"]
                if "split_group" in row:
                    sample["split_group"] = row["split_group"]
                if "recipe_frame" in row:
                    sample["recipe_frame"] = row["recipe_frame"]
                if use_rois:
                    from .geometry import lift_box, project_box

                    sample.update(source_sha=row["source_sha"], view_binding=row["view_binding"],
                                  camera_path=str(source_path(catalog, row)),
                                  mark_view_label=row.get("mark_view_label"))
                    if row.get("mark_view_label"):
                        binding = row["view_binding"]
                        try:
                            camera_boxes = [lift_box(box, binding["mark_roi"], binding["size"])
                                            for box in parse_yolo(row["mark_view_label"], 1)]
                            sample["mark_label"] = yolo_text(project_box(box, binding["size"], binding["product_roi"])
                                                            for box in camera_boxes)
                        except StudioError:
                            sample["mark_label"] = None
                sample.update(split=part, image=image_rel, label=label_rel, image_id=row["id"], dataset_version=version,
                              quality_label={"good": "GOOD", "bad": "DEFECTIVE"}.get(row["category"]),
                              annotation_status="missing" if row["label"] is None else
                              ("boxes" if row["boxes"] else "verified_empty"),
                              image_sha=digest(staging / image_rel), label_sha=digest(staging / label_rel))
                samples.append(sample)
        write_json(staging / "data.yaml", config)
        write_json(staging / "manifest.json", {"version": version, "seed": seed, "ratios": list(ratios),
                                              "counts": counts, "config": config, "samples": samples,
                                              "preparation": preflight, "view_rois": use_rois, "task": task,
                                              "created": now(), "training_strategy": strategy or
                                              ("comparison" if comparison else "standard"),
                                              "inspection_task": "hook" if region_task.startswith("hook") else "appearance",
                                              "selected_image_ids": preflight["selected_image_ids"],
                                              **({"roi_recipe": {"id": recipe_id, **recipe},
                                                  "roi_scope": {"view": view_id, "task": region_task,
                                                                "region": selected_region, "crop": use_rois}}
                                                 if recipe_id else {}),
                                              "class_map": [{**entry, "yolo_id": i} for i, entry in enumerate(selected)]})
        if recipe_id:
            remember_recipe_use(catalog, recipe_id)
        staging.rename(final)
        catalog.add_dataset(version, final, counts, rows)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return final


def verify_dataset(root):
    from .segmentation import parse_segments

    root = Path(root).resolve()
    try:
        manifest = read_json(root / "manifest.json")
        config = read_json(root / "data.yaml")
        if manifest["config"] != config or Path(config["path"]).resolve() != root:
            raise StudioError("data.yaml이 변경되었거나 데이터셋 위치가 바뀌었습니다.")
        classes = config["names"]
        if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
            raise StudioError("클래스 목록이 올바르지 않습니다.")
        task = manifest.get("task", "detect")
        if task not in {"detect", "segment"}:
            raise StudioError("지원하지 않는 데이터셋 작업 유형입니다.")
        mapping = manifest.get("class_map")
        if mapping is not None and ([item["name"] for item in mapping] != classes
                or [item["yolo_id"] for item in mapping] != list(range(len(classes)))
                or len({item["id"] for item in mapping}) != len(classes)):
            raise StudioError("데이터셋 클래스 매핑이 변경되었습니다.")
        parse = parse_segments if task == "segment" else parse_yolo
        seen, actual = set(), set()
        counts = dict.fromkeys(SPLITS, 0)
        seen_content = {}
        for row in manifest["samples"]:
            part, stem = row["split"], row["sha"]
            if part not in SPLITS or not re.fullmatch(r"[0-9a-f]{64}", stem) or stem in seen:
                raise StudioError("데이터셋에 중복 이미지 또는 잘못된 분할이 있습니다.")
            seen.add(stem)
            counts[part] += 1
            for kind, suffix in (("image", "png"), ("label", "txt")):
                rel = f"{kind}s/{part}/{stem}.{suffix}"
                file = root / rel
                if row[kind] != rel or file.resolve() != file or digest(file) != row[kind + "_sha"]:
                    raise StudioError(f"변경되거나 누락된 파일: {row['name']} · {kind}")
                actual.add(file)
            if seen_content.setdefault(row["image_sha"], part) != part:
                raise StudioError("픽셀 데이터가 동일한 이미지가 여러 분할에 있습니다.")
            parse((root / row["label"]).read_text(encoding="utf-8"), len(classes))
        on_disk = {file for folder in ("images", "labels") for file in (root / folder).rglob("*")
                   if file.is_file() and file.suffix != ".cache"}
        if (counts != manifest["counts"] or not counts["train"] or not counts["val"] or on_disk != actual
                or config.get("train") != "images/train" or config.get("val") != "images/val"
                or config.get("test") != ("images/test" if counts["test"] else None)):
            raise StudioError("파일 목록과 데이터셋 분할이 일치하지 않습니다.")
        if any(len({row["split"] for row in group}) > 1 for group in groups(manifest["samples"])):
            raise StudioError("동일한 촬영 그룹 또는 유사 이미지가 여러 분할에 있습니다.")
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise StudioError(f"데이터셋 검증 실패 · {exc}") from exc
    return manifest


def read_results(path):
    if not Path(path).exists():
        return []
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                values = {key.strip(): float(value) for key, value in row.items() if key and value}
                rows.append({key: value for key, value in values.items() if math.isfinite(value)})
            except (ValueError, TypeError):
                continue
    return rows
