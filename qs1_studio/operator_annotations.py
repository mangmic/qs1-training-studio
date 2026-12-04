"""Operator saves use the same LabelMe formats, validators and catalog history as X-AnyLabeling."""
import json
from uuid import uuid4

from .annotation_geometry import box_points, detection_box
from .annotation_state import reference
from .classes import MARK_CLASS, is_mark
from .core import StudioError, digest, write_json
from .datasets import annotation_changes, apply_annotations, marking_regions, parse_yolo
from .marking import configured_mark_policy


def shapes_for(catalog, row):
    shapes = []
    classes = catalog.classes()
    for label, geometry, names in (("label", "geometry", classes), ("mark_label", "mark_geometry", [MARK_CLASS])):
        boxes = parse_yolo(row[label] or "", len(names))
        if not boxes:
            continue
        saved = json.loads(row[geometry] or "[]")
        represented = set()
        for item in saved:
            index = item["index"] if label == "label" else 0
            stored = detection_box({**item, "index": index}, row["width"], row["height"])
            matches = {i for i, box in enumerate(boxes) if box[0] == index and
                       all(abs(a-b) < 1e-7 for a, b in zip(box[1:], stored[1:]))}
            if matches:
                shapes.append({**item["shape"], "label": names[index]})
                represented.update(matches)
        for i, box in enumerate(boxes):
            if i not in represented:
                points = box_points(box, row["width"], row["height"])
                shapes.append({"label": names[box[0]], "shape_type": "rectangle",
                               "points": [list(points[0]), list(points[2])], "flags": {}, "group_id": None})
    return shapes


def save_operator(catalog, row, active_id, image_path, before, shapes, explicit):
    if active_id != row["id"] or image_path != catalog.original(row) or digest(image_path) != row["sha"]:
        raise StudioError("현재 이미지와 저장 대상이 일치하지 않습니다.")
    changes = {}
    normal = explicit.get("category") == "good"
    if normal:
        from .annotation_recheck import validate_normal_appearance

        with catalog.db() as db:
            current = db.execute("SELECT * FROM images WHERE id=? AND deleted=0", (active_id,)).fetchone()
            if current is None:
                raise StudioError("선택한 이미지가 변경되었습니다. 다시 선택해 주세요.")
            validate_normal_appearance(catalog, db, dict(current), edited_shapes=shapes)
    for marking, column, field, status in ((False, "label", "category", "good"),
                                            (True, "mark_label", "mark_status", "absent")):
        changed = [s for s in before if is_mark(s["label"]) == marking] != [
            s for s in shapes if is_mark(s["label"]) == marking]
        if changed or field in explicit:
            changes[column] = [s for s in shapes if is_mark(s["label"]) == marking]
            if row["mark_error" if marking else "label_error"] and (marking or not normal):
                raise StudioError("등록된 라벨 오류를 전문가 모드 또는 라벨 검토에서 먼저 해결해 주세요.")
            if marking and changes[column] and explicit.get(field) == status:
                raise StudioError("레이저 마킹 라벨이 있는 상태에서는 마킹 없음으로 확인할 수 없습니다.")
    if not changes:
        return row
    if explicit.get("mark_status") == "present" and not changes.get("mark_label"):
        raise StudioError("마킹 있음에는 마킹 전체를 표시한 도형이 필요합니다.")
    path = catalog.root / "라벨링 기록" / f"{row['id']:06d}-{row['sha'][:12]}-{uuid4().hex[:10]}.json"
    document = {"version": "QS1", "imagePath": row["name"], "imageData": None,
                "imageWidth": row["width"], "imageHeight": row["height"], "flags": {}, "shapes": shapes}
    labels, errors, geometries = {}, {}, {}
    regions = marking_regions(catalog).get(row["id"])
    for column, items in changes.items():
        if not items:
            verified_empty = (explicit.get("category") == "good" if column == "label"
                              else explicit.get("mark_status") == "absent")
            labels[column] = "" if verified_empty else None
            geometries[column] = []
            continue
        parsed, issues = annotation_changes(path, row, catalog.classes(), obj={**document, "shapes": items},
                                             clear_appearance=column == "label", records=catalog.class_records(),
                                             policy_for=lambda product: configured_mark_policy(catalog, product),
                                             geometries=geometries, mark_regions=regions)
        if column in issues:
            errors[column] = issues[column]
        elif column in parsed:
            labels[column] = parsed[column]
    if errors:
        raise StudioError("\n".join(errors.values()))
    # Store a new revision before updating SQLite. Original JSON remains an immutable source.
    write_json(path, document)
    raw = path.read_bytes()
    if json.loads(raw) != document:
        raise StudioError("저장한 라벨 파일을 확인할 수 없습니다.")
    apply_annotations(catalog, row, labels, {}, geometries=geometries, document=(path, digest(path), raw, "original"),
                      explicit=explicit, strict=True, evidence=reference(path, row))
    updated, = catalog.images_by_id([active_id])
    return updated
