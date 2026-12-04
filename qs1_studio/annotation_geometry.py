"""Validate source outlines and project them without losing the source geometry."""
import math

from .core import StudioError
from .geometry import pixels_yolo
from .label_review import enclosure, shape_points

SHAPE_TYPES = {"rectangle": "직사각형", "polygon": "다각형", "rotation": "회전 직사각형"}


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def intersects(a, b, c, d):
    for axis in (0, 1):
        if max(a[axis], b[axis]) < min(c[axis], d[axis]) or max(c[axis], d[axis]) < min(a[axis], b[axis]):
            return False
    return cross(a, b, c)*cross(a, b, d) <= 0 and cross(c, d, a)*cross(c, d, b) <= 0


def area(points):
    return abs(sum(cross(points[0], a, b) for a, b in zip(points[1:], points[2:]))) / 2


def polygon(points):
    if len(points) < 3 or len(set(points)) != len(points):
        raise StudioError("다각형은 서로 다른 꼭짓점이 세 개 이상 필요합니다.")
    edges = list(zip(points, points[1:]+points[:1]))
    for i, (a, b) in enumerate(edges):
        for j in range(i+2, len(edges) - (i == 0)):
            if intersects(a, b, *edges[j]):
                raise StudioError("다각형 변이 교차합니다.")
    if area(points) <= 1e-8:
        raise StudioError("잘못된 라벨 좌표 · 도형의 면적이 0입니다.")
    return points


def outline(shape, width, height):
    if not isinstance(shape, dict):
        raise StudioError("잘못된 라벨 좌표")
    kind = shape.get("shape_type", "polygon")
    if kind not in SHAPE_TYPES:
        raise StudioError(f"지원하지 않는 라벨 형식: {kind}")
    points = shape_points(shape, width, height)
    if kind == "rectangle":
        a, b, c, d = enclosure(points, width, height)
        corners = [(a, b), (c, b), (c, d), (a, d)]
        if len(points) != 2 and (len(points) != 4 or set(points) != set(corners)):
            raise StudioError("잘못된 라벨 좌표 · 축 정렬 사각형의 꼭짓점을 확인해 주세요.")
        return corners
    if kind == "rotation":
        if len(points) != 4:
            raise StudioError("잘못된 라벨 좌표 · 회전 직사각형은 꼭짓점 네 개가 필요합니다.")
        for name in ("direction", "angle", "rotation"):
            if name in shape and (type(shape[name]) not in (int, float) or not math.isfinite(shape[name])):
                raise StudioError("잘못된 라벨 좌표 · 회전 값이 유효하지 않습니다.")
        vectors = [(b[0]-a[0], b[1]-a[1]) for a,b in zip(points, points[1:]+points[:1])]
        for a, b in zip(vectors, vectors[1:]+vectors[:1]):
            size = math.hypot(*a)*math.hypot(*b)
            if not size or abs(a[0]*b[0]+a[1]*b[1]) > .025*size:
                raise StudioError("잘못된 라벨 좌표 · 회전 직사각형의 변이 직각이 아닙니다.")
    return polygon(points)


def box_points(box, width, height):
    _, x, y, w, h = box
    l, t, r, b = (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height
    return [(l, t), (r, t), (r, b), (l, b)]


def detection_box(entry, width, height):
    return pixels_yolo(entry["index"], enclosure(entry["outline"], width, height), width, height)


def clip_outline(points, roi):
    """Clip polygon edges against the four ROI boundaries, including crossing edges."""
    output = list(points)
    for axis, bound, sign in ((0, roi[0], 1), (1, roi[1], 1), (0, roi[2], -1), (1, roi[3], -1)):
        if not output:
            break
        edges = zip(output[-1:]+output[:-1], output)
        output = []
        for a, b in edges:
            inside_a = sign*(a[axis]-bound) >= 0
            inside_b = sign*(b[axis]-bound) >= 0
            if inside_a != inside_b:
                fraction = (bound-a[axis])/(b[axis]-a[axis])
                other = 1-axis
                coordinate = a[other]+fraction*(b[other]-a[other])
                output.append((bound, coordinate) if axis == 0 else (coordinate, bound))
            if inside_b:
                output.append(tuple(b))
    return output
