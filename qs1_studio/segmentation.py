"""YOLO instance-segmentation labels and geometry for task-specific snapshots."""
import json
import math

from .annotation_geometry import SHAPE_TYPES, area, box_points, clip_outline, polygon
from .core import StudioError


def parse_segments(text, class_count):
    segments = []
    for line_no, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            if len(fields) < 7 or len(fields) % 2 != 1 or not fields[0].isascii() or not fields[0].isdigit():
                raise ValueError
            index, values = int(fields[0]), list(map(float, fields[1:]))
            if index >= class_count or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError
            segments.append((index, polygon(list(zip(values[::2], values[1::2])))))
        except (ValueError, StudioError) as exc:
            raise StudioError(f"{line_no}행 · 영역 분할 클래스 또는 다각형 좌표를 확인해 주세요.") from exc
    return segments


def segment_text(segments):
    return "".join(f"{index} " + " ".join(f"{value:.10f}" for point in points for value in point) + "\n"
                   for index, points in segments)


def training_shapes(row, boxes):
    from .annotation_geometry import detection_box

    if "roi_training_shapes" in row:
        return row["roi_training_shapes"]
    binding = row.get("view_binding")
    width, height = row["width"], row["height"]
    camera_w, camera_h = binding["size"] if binding else (width, height)
    roi = binding["product_roi"] if binding else [0, 0, width, height]
    saved = json.loads(row.get("geometry", "[]"))
    results, matched = [], set()
    for item in saved:
        points = [tuple(point) for point in item["outline"]]
        clipped = clip_outline(points, roi)
        if len(clipped) < 3 or not area(clipped):
            continue  # The source-domain ROI review counts shapes outside every active slot.
        if not math.isclose(area(points), area(clipped), abs_tol=1e-7, rel_tol=1e-9):
            raise StudioError("ROI 경계에서 잘린 다각형입니다. 원본 라벨과 검사 영역을 확인해 주세요.")
        local = [(x-roi[0], y-roi[1]) for x, y in points]
        kind = item["shape"].get("shape_type", "polygon")
        box = detection_box({**item, "outline": local}, width, height)
        actual = next((b for b in boxes if b[0] == box[0] and all(abs(a-z)<1e-7 for a,z in zip(b[1:],box[1:]))), None)
        if actual:
            matched.add(actual)
            results.append((item["index"], local, kind, item["id"]))
    for box in boxes:
        if box not in matched:
            results.append((box[0], box_points(box, width, height), "rectangle", "legacy"))
    return results


def geometry_summary(shapes):
    counts = dict.fromkeys(SHAPE_TYPES, 0)
    for _, _, kind, _ in shapes:
        counts[kind] += 1
    return counts
