"""Laser marking policy, shared ROI preprocessing and independent decisions."""
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from time import perf_counter

from .core import StudioError, png
from .inspection import Rules

MARK_CLASS = "laser_mark"
MARK_DISPLAY = "레이저 마킹"
MARK_ORIENTATIONS = {"vertical": "세로", "horizontal": "가로", "auto": "자동"}
MARK_STATUSES = {"present": "마킹 있음", "absent": "마킹 없음", "unknown": "마킹 미확인"}
CHALLENGES = {
    "low_contrast": "저대비 마킹", "partial": "부분 마킹", "reflection": "반사",
    "scratch": "마킹과 유사한 스크래치·표면 무늬", "wrong_position": "마킹 위치 불량",
}


def case_keys(row):
    return set(filter(None, (value.strip() for value in row.get("mark_cases", "").split(","))))


def marking_annotation(row, *, applicable=True):
    from .review_status import COMPLETE, marking_review

    review = marking_review(row, applicable=applicable and row.get("mark_expectation") != "not_required")
    if review.state == COMPLETE:
        return "마킹 없음 확인" if row["mark_status"] == "absent" else "마킹 라벨링 완료"
    return f"마킹 {review.caption}"


def expected_mark(row):
    status = row.get("mark_status", "unknown")
    if status == "absent" or "wrong_position" in case_keys(row):
        return False if status != "unknown" else None
    return True if status == "present" else None


def product_quality(row, *, marking_applicable=True):
    if row.get("presence_status") == "absent":
        return "NG"
    marking_applicable = marking_applicable and row.get("mark_expectation") != "not_required"
    if row.get("label_error") or (marking_applicable and row.get("mark_error")):
        return "검토 필요"
    mark = expected_mark(row) if marking_applicable else True
    if row["category"] == "bad" or mark is False:
        return "NG"
    return "OK" if row["category"] == "good" and mark is True else "미확인"


@dataclass(frozen=True)
class MarkPolicy:
    roi: tuple = (0., 0., 1., 1.)
    confidence: float = 0.25
    review_floor: float = 0.10
    uncertain: str = "REVIEW"
    valid_region: tuple | None = None
    enabled: bool = True
    ocr_path: str = ""
    ocr_texts: tuple = ()
    orientation: str = "vertical"

    @classmethod
    def from_config(cls, data, product="QS1", *, legacy=False):
        default = "horizontal" if legacy else "vertical" if product.strip().casefold() == "qs1" else "auto"
        return cls(**{"orientation": default, **data})

    def validate(self, product="QS1"):
        if not isinstance(product, str) or not product.strip():
            raise StudioError("제품 레시피 이름을 입력해 주세요.")
        if type(self.enabled) is not bool or (product.strip().upper() == "QS1" and not self.enabled):
            raise StudioError("QS1은 레이저 마킹 검사가 필수입니다.")
        if self.orientation not in MARK_ORIENTATIONS:
            raise StudioError("마킹 방향은 세로·가로·자동 중에서 선택해 주세요.")
        if not 0 <= self.review_floor <= self.confidence < 1 or self.confidence <= 0:
            raise StudioError("마킹 신뢰도와 불확실 구간 하한을 확인해 주세요.")
        if self.uncertain not in {"REVIEW", "NG"}:
            raise StudioError("불확실 마킹 처리 기준을 확인해 주세요.")
        if self.roi is None:
            raise StudioError("마킹 검사 영역을 지정해 주세요.")
        Rules(roi=self.roi).pixels(1000, 1000)
        if self.valid_region is not None:
            Rules(roi=self.valid_region).pixels(1000, 1000)
            x, y, right, bottom = self.valid_region
            left, top, max_x, max_y = self.roi
            if not (left <= x < right <= max_x and top <= y < bottom <= max_y):
                raise StudioError("마킹 허용 위치는 검사 영역 안에 있어야 합니다.")
        if (not isinstance(self.ocr_path, str) or not isinstance(self.ocr_texts, (list, tuple))
                or any(not isinstance(text, str) or not text.strip() for text in self.ocr_texts)
                or bool(self.ocr_texts) != bool(self.ocr_path)):
            raise StudioError("정확한 OCR을 사용하려면 실행 파일과 허용 문자열을 함께 지정해 주세요.")

    def config(self):
        data = asdict(self)
        data["roi"] = list(self.roi)
        data["valid_region"] = list(self.valid_region) if self.valid_region is not None else None
        data["ocr_texts"] = list(self.ocr_texts)
        return data


def mark_policy_key(product):
    return "marking_draft:policy:" + product.strip().casefold()


def configured_mark_policy(catalog, product):
    if not product.strip():
        return None
    draft = catalog.setting(mark_policy_key(product))
    if draft is not None:
        return MarkPolicy.from_config(draft, product)
    from .recipes import get_recipe, recipe_key

    active = catalog.setting(recipe_key(product))
    if active:
        return MarkPolicy.from_config(json.loads(get_recipe(catalog, active)["config"])["policy"], product)
    return None


def crop_mark(image, roi):
    if (getattr(image, "ndim", 0) != 3 or image.shape[2] != 3 or str(image.dtype) != "uint8"):
        raise StudioError("8비트 BGR 검사 이미지가 필요합니다.")
    height, width = image.shape[:2]
    bounds = Rules(roi=roi).pixels(width, height)
    x, y, right, bottom = bounds
    if min(right - x, bottom - y) < 10:
        raise StudioError("마킹 ROI의 가로·세로는 10픽셀 이상이어야 합니다.")
    return image[y:bottom, x:right], bounds


def normalized_box_inside(box, region):
    if region is None:
        return True
    x, y, right, bottom = box
    left, top, max_x, max_y = region
    epsilon = 1e-6
    return (left - epsilon <= x < right <= max_x + epsilon
            and top - epsilon <= y < bottom <= max_y + epsilon)


def mark_box_in_roi(box, row, roi):
    _, x, y, width, height = box
    w, h = row["width"], row["height"]
    left, top, right, bottom = Rules(roi=roi).pixels(w, h)
    bounds = (left/w, top/h, right/w, bottom/h)
    return normalized_box_inside((x-width/2, y-height/2, x+width/2, y+height/2), bounds)


def read_mark_text(image, executable, *, psm=7):
    result = subprocess.run([executable, "stdin", "stdout", "--psm", str(psm)], input=png(image),
                            capture_output=True, timeout=15, check=True, shell=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return result.stdout.decode("utf-8").strip()


def recognize_mark(image, policy, reader):
    import cv2

    h, w = image.shape[:2]
    vertical = policy.orientation == "vertical" or (policy.orientation == "auto" and h > w)
    variants = ((cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), 7),
                (cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), 7),
                (image, 6)) if vertical else ((image, 7),)
    first_read = ""
    for region, mode in variants:
        text = (read_mark_text(region, policy.ocr_path, psm=mode) if reader is read_mark_text
                else reader(region, policy.ocr_path))
        if mode == 6:
            text = "".join(text.split())
        first_read = first_read or text
        if text in policy.ocr_texts:
            return text, True
    return first_read, False


def inspect_mark(detector, image, policy, product="QS1", *, reader=read_mark_text):
    start = perf_counter()
    policy.validate(product)
    if not policy.enabled:
        return {"status": "OK", "enabled": False, "reasons": [], "detections": [], "ms": 0.0}
    if detector is None or list(detector.classes) != [MARK_CLASS]:
        raise StudioError("유효한 마킹 감지 모델이 없습니다.")
    crop, bounds = crop_mark(image, policy.roi)
    x, y, _, _ = bounds
    height, width = image.shape[:2]
    detections = detector(crop, policy.review_floor)
    if detections is None:
        raise StudioError("유효한 마킹 추론 결과가 없습니다.")
    found = []
    for hit in detections:
        a, b, c, d = hit.box
        if (hit.class_id != 0 or hit.name != MARK_CLASS or not math.isfinite(hit.score)
                or not 0 <= hit.score <= 1 or not 0 <= a < c <= crop.shape[1]
                or not 0 <= b < d <= crop.shape[0]):
            raise StudioError("마킹 추론 상자 또는 신뢰도가 유효하지 않습니다.")
        box = (a + x, b + y, c + x, d + y)
        normalized = tuple(value / size for value, size in zip(box, (width, height, width, height)))
        found.append({**asdict(hit), "name": MARK_DISPLAY, "box": box,
                      "valid": normalized_box_inside(normalized, policy.valid_region)})
    candidates = sorted((hit for hit in found if hit["score"] > policy.confidence and hit["valid"]),
                        key=lambda hit: hit["score"], reverse=True)
    text = ""
    if candidates:
        status, reasons = "OK", []
        if policy.ocr_path:
            a, b, c, d = candidates[0]["box"]
            text, matches = recognize_mark(image[math.floor(b):math.ceil(d), math.floor(a):math.ceil(c)], policy, reader)
            if not matches:
                status, reasons = "NG", ["레이저 마킹 문자 불일치"]
    elif any(hit["score"] > policy.confidence for hit in found):
        status, reasons = "NG", ["레이저 마킹 위치 불량"]
    elif found:
        status, reasons = policy.uncertain, ["레이저 마킹 판정 불확실"]
    else:
        status, reasons = "NG", ["레이저 마킹 누락"]
    valid_region = Rules(roi=policy.valid_region).pixels(width, height) if policy.valid_region is not None else None
    return {"status": status, "enabled": True, "reasons": reasons, "detections": found, "roi": list(bounds),
            "orientation": policy.orientation,
            "valid_region": list(valid_region) if valid_region else None,
            "candidate": bool(candidates), "confidence": max((hit["score"] for hit in found), default=None), "text": text,
            "ms": (perf_counter() - start) * 1000}


def inspection_part(run):
    try:
        return run()
    except Exception as exc:
        return {"status": "ERROR", "reasons": [str(exc)], "detections": [], "ms": None}


def final_inspection(appearance, marking):
    states = {appearance.get("status"), marking.get("status")}
    order = ("ERROR", "NG", "REVIEW", "OK")
    status = next((key for key in order if key in states), "ERROR") if states <= set(order) else "ERROR"
    reasons = list(appearance.get("reasons", []))
    if appearance.get("status") == "NG":
        reasons.insert(0, "외관 불량")
    reasons.extend(marking.get("reasons", []))
    measured = [part["ms"] for part in (appearance, marking) if part.get("ms") is not None]
    return {"status": status, "appearance": appearance, "marking": marking, "reasons": reasons,
            "detections": [*appearance.get("detections", []), *marking.get("detections", [])],
            "ms": sum(measured) if measured else None}
