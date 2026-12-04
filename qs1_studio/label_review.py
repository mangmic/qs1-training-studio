"""Inspect annotation shapes and retain explicit per-document corrections."""
import hashlib
import json
import math
from pathlib import Path

from .classes import resolve
from .core import StudioError, atomic_write
from .geometry import checked_box

LEGACY_MAPPINGS = {"검토_이물": "이물", "검토_납볼": "납볼", "검토_스크래치": "스크래치", "검토_찍힘": "찍힘"}
LEGACY_PROPOSALS = frozenset(LEGACY_MAPPINGS) | {"검토_damage", "검토_label", "검토_pass"}


def is_legacy_proposal(shape):
    return isinstance(shape, dict) and isinstance(shape.get("label"), str) and shape["label"] in LEGACY_PROPOSALS


def duplicate_proposals(shapes):
    """Find repeated detector proposals while preserving manual and edited shapes."""
    seen = set()
    duplicates = set()
    for index, shape in enumerate(shapes):
        if not is_legacy_proposal(shape) or shape.get("shape_type") != "rectangle":
            continue
        score = shape.get("score")
        if not isinstance(score, (float, int)) or not 0 <= score <= 1:
            continue
        key = json.dumps({key: value for key, value in shape.items() if key != "score"}, sort_keys=True)
        if key in seen:
            duplicates.add(index)
        seen.add(key)
    return duplicates


def read_annotation(path):
    try:
        data = Path(path).read_bytes()
        obj = json.loads(data)
        if not isinstance(obj, dict) or not isinstance(obj.get("shapes"), list):
            raise ValueError("shapes")
        return obj, hashlib.sha256(data).hexdigest(), data
    except (OSError, ValueError) as exc:
        raise StudioError("JSON 파일 읽기 실패") from exc


def shape_points(shape, width, height):
    try:
        points = [tuple(map(float, point)) for point in shape["points"]]
        if not points or any(len(point) != 2 or not all(map(math.isfinite, point)) for point in points):
            raise ValueError
    except (ValueError, TypeError, KeyError) as exc:
        raise StudioError("잘못된 라벨 좌표") from exc
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
        raise StudioError("이미지 영역을 벗어난 라벨")
    return points


def enclosure(points, width, height):
    xs, ys = zip(*points)
    return checked_box((min(xs), min(ys), max(xs), max(ys)), width, height)


def shape_box(shape, width, height, *, convert=False):
    kind = shape.get("shape_type", "polygon")
    if kind not in ("rectangle", "polygon", "rotation"):
        raise StudioError(f"지원하지 않는 라벨 형식: {kind}")
    points = shape_points(shape, width, height)
    if (kind == "rotation" and len(points) != 4 or kind == "rectangle" and len(points) not in (2, 4)
            or kind == "polygon" and len(set(points)) < 3 or kind != "polygon" and len(set(points)) != len(points)):
        raise StudioError("잘못된 라벨 좌표")
    bounds = enclosure(points, width, height)
    a, b, c, d = bounds
    corners = ((a, b), (c, b), (c, d), (a, d))
    axis_aligned = len(points) == 2 or all(any(abs(x-p) <= 1e-6 and abs(y-q) <= 1e-6 for x, y in points)
                                           for p, q in corners)
    if not convert:
        if kind == "polygon":
            raise StudioError("지원하지 않는 라벨 형식: polygon")
        if kind == "rotation" or not axis_aligned:
            raise StudioError("회전된 직사각형 라벨")
    return bounds


def review_key(row, checksum):
    return f"label_review:{row['sha']}:{checksum}"


def apply_review(catalog, row, checksum, obj):
    choices = catalog.setting(review_key(row, checksum), {})
    return {**obj, "shapes": [corrected(shape, choices.get(str(index), {}), row)
                             for index, shape in enumerate(obj["shapes"])]}


def corrected(shape, choice, row):
    if not choice:
        return shape
    shape = {**shape, "label": choice.get("label", shape.get("label"))}
    if choice.get("rectangle"):
        a, b, c, d = shape_box(shape, row["width"], row["height"], convert=True)
        shape.update(shape_type="rectangle", points=[[a, b], [c, d]])
        for key in ("direction", "rotation", "angle"):
            shape.pop(key, None)
    return shape


def mapped_legacy_class(shape, records):
    if not is_legacy_proposal(shape):
        return None
    record = resolve(LEGACY_MAPPINGS.get(shape["label"]), records)
    return record["name"] if record and record["active"] else None


def legacy_approvable(obj, row, records, decisions):
    """List mapped, valid rectangles in this image which still need approval."""
    options = {}
    duplicates = duplicate_proposals(obj["shapes"])
    for index, shape in enumerate(obj["shapes"]):
        label = mapped_legacy_class(shape, records)
        if not label or str(index) in decisions or index in duplicates:
            continue
        try:
            shape_box(shape, row["width"], row["height"])
        except StudioError:
            continue
        options[index] = label
    return options


def review_document(request):
    obj, checksum, data = read_annotation(request["path"])
    if checksum != request["checksum"]:
        raise StudioError("검토 중 라벨 파일이 변경되었습니다. 다시 가져와 주세요.")
    return obj, checksum, data


def save_review(catalog, request, label, *, rectangle=False, confirmed=False, bulk=False):
    if not confirmed:
        raise StudioError("미리보기를 확인한 뒤 라벨 수정을 승인해 주세요.")
    row = request["row"]
    obj, checksum, data = review_document(request)
    records = catalog.class_records()
    index = request["index"]
    if not 0 <= index < len(obj["shapes"]):
        raise StudioError("검토할 라벨 번호가 변경되었습니다. 다시 가져와 주세요.")
    shape = obj["shapes"][index]
    archive = catalog.root / "라벨 검토" / row["sha"] / f"{checksum}.json"
    key = review_key(row, checksum)
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        decisions = json.loads(saved[0]) if saved else {}
        if bulk:
            if not is_legacy_proposal(shape):
                raise StudioError("레거시 검토 후보가 있는 이미지에서 일괄 승인해 주세요.")
            choices = {str(number): {"label": name, "rectangle": False}
                       for number, name in legacy_approvable(obj, row, records, decisions).items()}
            if not choices:
                raise StudioError("이 이미지에 일괄 승인할 후보가 없습니다.")
        else:
            if is_legacy_proposal(shape):
                mapped = mapped_legacy_class(shape, records)
                if not label and not mapped:
                    raise StudioError("이 후보는 도형을 확인한 뒤 기존 클래스를 직접 선택해 주세요.")
                label = mapped or label
                rectangle = False
            if label not in catalog.annotation_classes() or label in LEGACY_PROPOSALS:
                raise StudioError(f"미등록 클래스: {label}")
            choice = {"label": label, "rectangle": rectangle}
            shape_box(corrected(shape, choice, row), row["width"], row["height"])
            choices = {str(index): choice}
        review_document(request)
        if not archive.exists():
            atomic_write(archive, data)
        decisions.update(choices)
        db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(decisions, ensure_ascii=False)))
    return len(choices)
