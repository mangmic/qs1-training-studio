"""Read-only annotation review state shared by the gallery and dataset checks."""
from dataclasses import dataclass
import json

from .core import StudioError
from .capture_metadata import identity, image_location
from .dobot_commands import BACK, TOP

COMPLETE = "complete"
INCOMPLETE = "incomplete"
UNKNOWN = "unknown"
CONFLICT = "conflict"
ERROR = "error"
NOT_APPLICABLE = "not_applicable"
CAPTIONS = {COMPLETE: "완료", INCOMPLETE: "라벨링 필요", UNKNOWN: "검수 필요",
            CONFLICT: "분류 충돌", ERROR: "라벨 오류", NOT_APPLICABLE: "검사 대상 아님"}


@dataclass(frozen=True)
class Review:
    state: str
    count: int
    reason: str = ""

    @property
    def caption(self):
        return CAPTIONS[self.state]


def data_error(value):
    return value if value and not value.startswith("정보 충돌 ·") else ""

def saved_outlines(row, field):
    try:
        value = json.loads(row.get(field) or "[]")
    except (TypeError, ValueError):
        return []
    return [item for item in value if isinstance(item, dict) and item.get("outline")] if isinstance(value, list) else []


def appearance_review(row, records, *, boxes=None):
    from .datasets import parse_yolo

    if boxes is None:
        try:
            boxes = parse_yolo(row["label"] or "", len(records))
        except StudioError as exc:
            return Review(ERROR, 0, str(exc))
    count = len(boxes)
    defects = {entry["index"] for entry in records if entry["category"] == "defect"}
    has_defect = any(box[0] in defects for box in boxes)
    category = row["category"]
    if not count:
        outlines = saved_outlines(row, "geometry")
        if category == "good" and any(item.get("index") in defects for item in outlines):
            return Review(CONFLICT, len(outlines), "양품으로 분류됐지만 보존된 외관 결함 도형이 있습니다.")
    if category == "good" and has_defect:
        return Review(CONFLICT, count, "양품으로 분류됐지만 외관 결함 라벨이 있습니다.")
    error = data_error(row.get("label_error"))
    if error:
        return Review(ERROR, count, error)
    if category == "unknown":
        return Review(UNKNOWN, count, "외관 품질을 검수해 주세요." if count else "외관 라벨이 없고 품질이 미검수입니다.")
    if category == "bad":
        return Review(COMPLETE, count) if has_defect else Review(INCOMPLETE, count, "외관 결함 라벨이 필요합니다.")
    if row["label"] == "" or (count and row.get("category_source") == "manual"):
        return Review(COMPLETE, count)
    return Review(INCOMPLETE, count, "양품 확인이 필요합니다.")


def marking_review(row, *, applicable=True):
    from .datasets import parse_yolo

    try:
        count = len(parse_yolo(row["mark_label"] or "", 1))
    except StudioError as exc:
        return Review(ERROR if applicable else NOT_APPLICABLE, 0, str(exc) if applicable else "")
    status = row["mark_status"]
    if status == "absent" and not count:
        count = len(saved_outlines(row, "mark_geometry"))
    if status == "absent" and count:
        return Review(CONFLICT, count, "마킹 없음으로 확인됐지만 마킹 라벨이 있습니다.")
    if not applicable:
        return Review(NOT_APPLICABLE, count)
    error = data_error(row.get("mark_error"))
    if error:
        return Review(ERROR, count, error)
    if count > 1:
        return Review(ERROR, count, "레이저 마킹 라벨은 한 개여야 합니다.")
    if (status == "present" and count == 1) or status == "absent":
        return Review(COMPLETE, count)
    reason = "마킹 도형을 저장해 주세요." if status == "present" else "마킹 유무를 확인해 주세요."
    return Review(INCOMPLETE, count, reason)


def presence_review(row, *, applicable=False):
    if row.get("presence_status") in {"present", "absent"}:
        return Review(COMPLETE, 0)
    if applicable:
        return Review(INCOMPLETE, 0, "제품이 있는지 확인해 주세요.")
    return Review(NOT_APPLICABLE, 0)


def overall_status(appearance, marking, presence=None):
    reviews = [("외관 라벨링 필요", appearance), ("마킹 라벨링 필요", marking)]
    if presence is not None:
        reviews.append(("제품 유무 확인 필요", presence))
    states = {review.state for _, review in reviews}
    for state in (CONFLICT, ERROR, UNKNOWN):
        if state in states:
            return CAPTIONS[state]
    return " · ".join(reason for reason, review in reviews if review.state == INCOMPLETE) or "라벨링 완료"


class ReviewPolicy:
    """An unresolved view is never silently treated as exempt."""
    def __init__(self, catalog):
        from .view_recipes import assignments, get_view_recipe, view_recipes
        from .fixed_roi import SCHEMA

        self.catalog = catalog
        self.records = catalog.class_records()
        self.bindings = {}
        for binding in assignments(catalog):
            self.bindings.setdefault(binding["image"], []).append(binding)
        self.recipes = {}
        for version in view_recipes(catalog):
            if version["schema"] == SCHEMA and version["approved"]:
                config = get_view_recipe(catalog, version["id"])
                product = config["product"].strip().casefold()
                self.recipes.setdefault(product, {}).setdefault(config["family"], config)
        self.product_policies = {}

    def fixed_regions(self, row):
        from .fixed_roi import match_regions

        matches = []
        for config in self.recipes.get(identity(row["product"]), {}).values():
            try:
                regions = match_regions(config, row)
                if regions:
                    matches.append(regions)
            except StudioError:
                pass
        return matches[0] if len(matches) == 1 else []

    def marking_applicable(self, row, *, regions=None):
        from .marking import configured_mark_policy

        direction, capture, slot = image_location(row)
        if identity(capture) in TOP:
            return False
        expectation = row.get("mark_expectation", "auto")
        if expectation != "auto":
            return expectation == "required"
        regions = self.fixed_regions(row) if regions is None else regions
        if regions:
            return any(region["task"] == "marking" for region in regions)
        product = row["product"].strip().casefold()
        bindings = [entry for entry in self.bindings.get(row["id"], [])
                    if product == entry["product_model"].strip().casefold() and
                    (not capture or identity(capture) == identity(entry["capture"])) and
                    (not direction or not entry["view_direction"] or direction == entry["view_direction"]) and
                    (slot is None or slot == entry["slot"])]
        if bindings:
            return any(entry["marking"] for entry in bindings)
        if product not in self.product_policies:
            self.product_policies[product] = configured_mark_policy(self.catalog, row["product"])
        policy = self.product_policies[product]
        return policy is None or policy.enabled

    def assess(self, row):
        regions = self.fixed_regions(row)
        return (appearance_review(row, self.records), marking_review(row, applicable=self.marking_applicable(row, regions=regions)),
                presence_review(row, applicable=identity(image_location(row)[1]) in BACK or
                                any(region["task"] == "presence" for region in regions)))

    def counts(self, reviews):
        counts = dict(total=0, complete=0, normal=0, pending=0, invalid=0, mark_ready=0,
                      mark_not_applicable=0, presence_ready=0, presence_pending=0, overall_ready=0, conflicts=0, overall_invalid=0)
        for row, (appearance, marking, presence) in reviews:
            counts["total"] += 1
            if appearance.state == COMPLETE:
                counts["normal" if row["category"] == "good" else "complete"] += 1
            elif appearance.state == ERROR:
                counts["invalid"] += 1
            else:
                counts["pending"] += 1
            counts["mark_ready"] += marking.state == COMPLETE
            counts["mark_not_applicable"] += marking.state == NOT_APPLICABLE
            counts["presence_ready"] += presence.state == COMPLETE
            counts["presence_pending"] += presence.state == INCOMPLETE
            counts["overall_ready"] += overall_status(appearance, marking, presence) == "라벨링 완료"
            counts["conflicts"] += CONFLICT in (appearance.state, marking.state)
            counts["overall_invalid"] += ERROR in (appearance.state, marking.state)
        return counts
