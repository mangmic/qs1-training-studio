"""Revalidate active evidence without importing or changing classification and geometry."""
import json
from collections import Counter
from pathlib import Path, PureWindowsPath

from .annotation_reset import DOMAINS, known_sources, read_setting
from .annotation_state import current_epoch, reference as source_reference
from .classes import is_mark, resolve
from .core import StudioError, digest, read_json
from .datasets import annotation_changes, marking_regions, parse_yolo
from .geometry import lift_box
from .label_review import apply_review, is_legacy_proposal, read_annotation
from .marking import configured_mark_policy
from .review_status import CONFLICT, ERROR, ReviewPolicy, appearance_review, marking_review
from .view_recipes import roi_field

MISMATCH = "원본 JSON과 내부 라벨 정보가 일치하지 않습니다."


def workspace_row(catalog, path, row, reference):
    workspace = catalog.root / "라벨링 작업"
    if not path.is_relative_to(workspace):
        return None, row, catalog.counterpart(row).name
    if path.parent.name != "작업 이미지" or path.parent.parent.parent != workspace:
        raise StudioError("작업 라벨 참조가 올바르지 않습니다.")
    manifest = read_json(path.parent.parent / "session.json")
    roi = manifest.get("roi_kind")
    for entry in manifest["images"]:
        saved = entry["row"] if roi else entry
        image = path.parent / entry["file"]
        if image.with_suffix(".json") != path:
            continue
        if (saved["id"] != row["id"] or saved.get("source_sha", saved["sha"]) != row["sha"]
                or digest(image) != entry["image_sha"]
                or reference.get("workspace_sha", entry["image_sha"]) != entry["image_sha"]):
            raise StudioError("오래됐거나 다른 이미지의 작업 라벨 참조입니다.")
        return entry, {**row, "width": saved["width"], "height": saved["height"]}, image.name
    raise StudioError("선택 이미지가 작업 라벨 목록에 없습니다.")


def equivalent(actual, expected):
    def normalized(box):
        return (box[0], *(round(value, 8) for value in box[1:]))
    return Counter(map(normalized, actual)) == Counter(map(normalized, expected))


def shape_signature(items):
    def ring(points):
        sequence = tuple(tuple(round(value, 8) for value in point) for point in points)
        start = sequence.index(min(sequence))
        ordered = sequence[start:] + sequence[:start]
        return min(ordered, ordered[:1] + ordered[:0:-1])

    return Counter((item["class_id"], item["shape"].get("shape_type", "polygon"),
                    ring(item["outline"])) for item in items)


def check_reference(catalog, row, reference, column, records, all_regions, *, override=None, compare=True,
                    confirm_normal=False):
    if reference.get("sha") != row["sha"]:
        raise StudioError("오래됐거나 다른 이미지의 라벨 참조입니다.")
    path = Path(reference["path"]).resolve()
    if not path.is_file():
        raise StudioError(f"참조한 라벨 파일이 없습니다. · {path.name}")
    entry, dimensions, expected_name = workspace_row(catalog, path, row, reference)
    classes = [record["name"] for record in records]
    geometries = {}
    invalid = []
    if path.suffix.casefold() == ".txt":
        data_sha = digest(path)
        labels, issues = annotation_changes(path, row, classes, text=path.read_text(encoding="utf-8-sig"),
                                             records=records, mark_regions=all_regions.get(row["id"]))
    else:
        document, data_sha, _ = read_annotation(path)
        actual_name = PureWindowsPath(document.get("imagePath", "")).name
        allowed = {expected_name.casefold()} if entry else {expected_name.casefold(), row["name"].casefold()}
        # The external import path also supports an exact matching stem across BMP/PNG conversions.
        if actual_name.casefold() not in allowed and (entry or
                PureWindowsPath(actual_name).stem.casefold() not in {PureWindowsPath(name).stem for name in allowed}):
            raise StudioError("JSON의 이미지 이름이 등록 이미지와 일치하지 않습니다.")
        checked = apply_review(catalog, row, data_sha, document)
        def remember_invalid(index, shape, message):
            name = shape.get("label") or "(이름 없음)"
            if is_legacy_proposal(shape):
                invalid.append(f"승인되지 않은 외관 후보 · {name}")
            elif not is_mark(name):
                invalid.append(f"{name} · {message}")

        labels, issues = annotation_changes(path, dimensions, classes, obj=checked, original=document,
                                             records=records, geometries=geometries,
                                             review=remember_invalid if confirm_normal else None,
                                             policy_for=None if override else lambda product: configured_mark_policy(catalog, product),
                                             mark_regions=None if override else all_regions.get(row["id"]))
    if digest(path) != data_sha:
        raise StudioError("재검사 중 파일이 바뀌었습니다. 저장이 끝난 뒤 다시 시도해 주세요.")
    if column in issues:
        raise StudioError("\n".join(invalid) if invalid else issues[column])
    if confirm_normal:
        reject_defect_boxes(labels.get("label"), records)
    if not compare:
        return
    count = len(records) if column == "label" else 1
    boxes = parse_yolo(labels.get(column) or "", count)
    current = row[column] if override is None else override["label"]
    if override is not None:
        if not entry or entry.get("assignment") != override["assignment"]:
            raise StudioError("ROI 라벨의 슬롯 또는 촬영 연결이 일치하지 않습니다.")
        domain = override["domain"]
        binding = entry["row"]["view_binding"]
        boxes = [lift_box(box, binding[roi_field(domain)], binding["size"]) for box in boxes]
    if not equivalent(boxes, parse_yolo(current or "", count)):
        raise StudioError(MISMATCH)
    if override is None and path.suffix.casefold() != ".txt":
        saved = json.loads(row["geometry" if column == "label" else "mark_geometry"])
        if saved and shape_signature(saved) != shape_signature(geometries.get(column, [])):
            raise StudioError(MISMATCH + " 도형 좌표를 확인해 주세요.")


def reject_defect_boxes(label, records, geometry=()):
    by_index = {record["index"]: record for record in records}
    by_id = {record["id"]: record for record in records}
    names = {by_index[box[0]]["name"] for box in parse_yolo(label or "", len(records))
             if by_index[box[0]]["category"] == "defect"}
    for item in geometry:
        name = item.get("name") or item.get("shape", {}).get("label")
        record = by_id.get(item.get("class_id")) or resolve(name, records)
        if not record:
            raise StudioError(f"보존 라벨 클래스 확인 필요 · {name or '(이름 없음)'}")
        if record["category"] == "defect":
            names.add(record["name"])
    if names:
        raise StudioError(f"외관 결함 라벨이 있습니다 · {', '.join(sorted(names))}")


def validate_normal_appearance(catalog, db, row, *, edited_shapes=()):
    """Recheck current appearance evidence before changing quality or verification."""
    records = catalog.class_records()
    epoch = current_epoch(db, row["id"])
    source = known_sources(db, row)["label"]
    refs = (source["references"] if source and source.get("reset") else [source] if source else [])
    session = read_setting(db, "annotation_session")
    pending = None
    if session:
        folder = Path(session).resolve()
        manifest = folder / "session.json"
        if folder.parent == catalog.root / "라벨링 작업" and manifest.is_file():
            spec = read_json(manifest)
            if spec.get("roi_kind") != "marking":
                for entry in spec["images"]:
                    saved = entry.get("row", entry)
                    if saved["id"] != row["id"] or entry.get("annotation_epoch", 0) != epoch:
                        continue
                    image = folder / "작업 이미지" / entry["file"]
                    label = image.with_suffix(".json")
                    if label.is_file() and digest(label) != entry.get("seen"):
                        pending = source_reference(label, {**row, "annotation_epoch": epoch},
                                                   workspace_image=image, workspace_sha=entry["image_sha"])
                        break
    if source and source.get("epoch", epoch) != epoch:
        raise StudioError("오래된 외관 라벨 참조입니다. 라벨을 다시 가져와 주세요.")
    for ref in {ref["path"]: ref for ref in [*refs, *([pending] if pending else [])]}.values():
        if not (source and source.get("reset")) and ref.get("epoch", epoch) != epoch:
            raise StudioError("오래된 외관 라벨 참조입니다. 라벨을 다시 가져와 주세요.")
        check_reference(catalog, row, ref, "label", records, {}, compare=False, confirm_normal=True)
    if row["label_error"] and not (source and (source.get("verified_reset") or source.get("path") or refs)):
        raise StudioError(f"외관 라벨 오류를 다시 검토해 주세요 · {row['label_error']}")
    reject_defect_boxes(row["label"], records, json.loads(row["geometry"]))
    for shape in edited_shapes:
        label = shape.get("label")
        record = resolve(label, records)
        if not record or is_legacy_proposal(shape):
            raise StudioError(f"외관 라벨 검토가 필요합니다 · {label or '(이름 없음)'}")
        if record["category"] == "defect":
            raise StudioError(f"외관 결함 라벨이 있습니다 · {record['name']}")
    for roi in db.execute("""SELECT l.label,l.error FROM view_assignments a JOIN view_labels l ON l.assignment=a.id
                              WHERE a.active=1 AND a.image=? AND l.domain='appearance'""", (row["id"],)):
        reject_defect_boxes(roi["label"], records)
        if roi["error"]:
            raise StudioError(f"외관 ROI 라벨 검토가 필요합니다 · {roi['error']}")


def roi_references(catalog, rows):
    result = {}
    manifests = sorted((catalog.root / "라벨링 작업").glob("*/session.json"),
                       key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for manifest in manifests:
        try:
            spec = read_json(manifest)
            if not spec.get("roi_kind"):
                continue
            for entry in spec["images"]:
                row = entry["row"]
                if row["id"] not in rows:
                    continue
                image = manifest.parent / "작업 이미지" / entry["file"]
                path = image.with_suffix(".json")
                if path.is_file():
                    key = (entry["assignment"], spec["roi_kind"])
                    result.setdefault(key, {"path": str(path), "sha": row["source_sha"],
                                            "workspace_sha": entry["image_sha"]})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result


def recheck_annotations(catalog, image_ids=None):
    policy = ReviewPolicy(catalog)
    all_regions = marking_regions(catalog)
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        roi_errors = [dict(item) for item in db.execute("""SELECT a.image,a.id AS assignment,l.domain,l.label,l.error
            FROM view_assignments a JOIN view_labels l ON l.assignment=a.id
            JOIN images i ON i.id=a.image WHERE a.active=1 AND i.deleted=0 AND l.error<>''""")]
        roi_ids = {item["image"] for item in roi_errors}
        selected = None if image_ids is None else set(image_ids)
        rows = {}
        for saved in db.execute("SELECT * FROM images WHERE deleted=0 ORDER BY id"):
            row = dict(saved)
            if (selected is not None and row["id"] in selected) or (selected is None and (
                    row["id"] in roi_ids or row["label_error"] or row["mark_error"] or
                    any(review.state in {CONFLICT, ERROR} for review in policy.assess(row)))):
                rows[row["id"]] = row
        if selected is not None and rows.keys() != selected:
            raise StudioError("선택한 이미지 목록이 변경됐습니다.")
        resolved, errors = [], []
        roi_refs = roi_references(catalog, rows) if roi_ids & rows.keys() else {}
        for row in rows.values():
            sources = known_sources(db, row)
            for domain, fields in DOMAINS.items():
                column, _, error_field = fields[:3]
                title = "외관" if domain == "appearance" else "마킹"
                clean = {**row, error_field: ""}
                status = (appearance_review(clean, policy.records) if domain == "appearance"
                          else marking_review(clean, applicable=policy.marking_applicable(row)))
                try:
                    if digest(catalog.original(row)) != row["sha"]:
                        raise StudioError("원본 이미지 식별자가 변경되었습니다.")
                    if status.state in {CONFLICT, ERROR}:
                        raise StudioError(status.reason)
                    source = sources[column]
                    refs = source["references"] if source and source.get("reset") else ([source] if source else [])
                    reset_verified = (source and source.get("verified_reset") and row[column] is None
                                      and row[fields[1]] == "[]")
                    if not refs and row[error_field] and not reset_verified:
                        raise StudioError(f"확인할 원본 라벨 참조가 없습니다. 기존 오류 · {row[error_field]}")
                    for ref in refs:
                        check_reference(catalog, row, ref, column, policy.records, all_regions)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    # A mismatched or missing file can be a superseded cache even when SQLite was previously valid.
                    message = ("정보 충돌 · " if status.state == CONFLICT else "") + str(exc)
                    db.execute(f"UPDATE images SET {error_field}=? WHERE id=?", (message, row["id"]))
                    errors.append(f"{row['name']} · {title} · {exc}")
                    continue
                if row[error_field]:
                    latest = db.execute("SELECT metadata_conflicts FROM images WHERE id=?", (row["id"],)).fetchone()
                    conflicts = json.loads(latest[0])
                    conflicts.pop(column, None)
                    db.execute(f"UPDATE images SET {error_field}='',metadata_conflicts=? WHERE id=?",
                               (json.dumps(conflicts, ensure_ascii=False), row["id"]))
                    resolved.append(f"{row['name']} · {title} 오류 해제")
            for item in roi_errors:
                if item["image"] != row["id"]:
                    continue
                tag = f"{row['name']} · ROI {item['domain']} · 슬롯 연결 {item['assignment']}"
                try:
                    ref = roi_refs.get((item["assignment"], item["domain"]))
                    if not ref:
                        raise StudioError(f"확인할 ROI 작업 파일이 없습니다. 기존 오류 · {item['error']}")
                    check_reference(catalog, row, ref, "label" if item["domain"] == "appearance" else "mark_label",
                                    policy.records, all_regions, override=item)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    errors.append(f"{tag} · {exc}")
                    continue
                db.execute("UPDATE view_labels SET error='' WHERE assignment=? AND domain=?",
                           (item["assignment"], item["domain"]))
                resolved.append(f"{tag} · 오류 해제")
        return {"count": len(rows), "resolved": resolved, "errors": errors}
