"""Fusion decisions and product-level metrics for comparison reports."""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from .core import StudioError

POLICIES = {"detection": "검출 우선", "or": "보수적 OR", "review": "융합 및 검토"}
STATES = ("OK", "NG", "REVIEW", "ERROR")
PREDICTION_FLOOR = 0.001


@dataclass(frozen=True)
class Thresholds:
    detection: float = 0.25
    good_max: float = 0.35
    defective_min: float = 0.65
    review_margin: float = 0.05

    def __post_init__(self):
        if not (PREDICTION_FLOOR <= self.detection < 1 and 0 <= self.good_max < .5 < self.defective_min <= 1
                and 0 <= self.review_margin <= self.detection - PREDICTION_FLOOR + 1e-9):
            raise StudioError("검출·분류 기준값과 검토 구간을 확인해 주세요. 분류 기준은 0.5 양쪽에 있어야 합니다.")


def decision(score, thresholds, classification=None, policy=None, *, checks=True):
    def valid(value):
        return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1

    if not checks or not valid(score) or (policy is not None and (policy not in POLICIES or not valid(classification))):
        return {"raw": "ERROR", "status": "ERROR", "disagreement": False, "reason": "필수 검사 또는 추론에 실패했습니다."}
    detected = score >= thresholds.detection
    if policy is None:
        status = "NG" if detected else "OK"
        return {"raw": status, "status": status, "disagreement": False,
                "reason": "결함 상자가 기준을 넘었습니다." if detected else "필수 검사를 통과했습니다."}
    classified = classification >= .5
    raw = "NG" if detected or (classified and policy == "or") else "OK"
    confident_bad = classification >= thresholds.defective_min
    confident_good = classification <= thresholds.good_max
    disagreement = (detected and confident_good) or (not detected and confident_bad)
    if detected:
        status, reason = "NG", "검출기에서 결함을 찾았습니다."
    elif confident_bad:
        status = "NG" if policy == "or" else "REVIEW"
        reason = "검출 결과와 분류 결과가 일치하지 않습니다."
    elif not confident_good:
        status, reason = "REVIEW", "분류 점수가 검토 구간에 있습니다."
    elif policy == "review" and score >= thresholds.detection - thresholds.review_margin:
        status, reason = "REVIEW", "검출 점수가 검토 구간에 있습니다."
    else:
        status, reason = "OK", "필수 검사를 통과했습니다."
    return {"raw": raw, "status": status, "disagreement": disagreement, "reason": reason}


def product_key(row):
    # Capture groups are split boundaries. Only a supplied physical ID proves two frames share a product.
    explicit = row.get("product_id", "").strip().casefold()
    return ("제품", explicit) if explicit else ("이미지", row["sha"])


def combine(states):
    return next(status for status in ("ERROR", "NG", "REVIEW", "OK") if status in states)


def product_results(images):
    grouped = defaultdict(list)
    for row in images:
        grouped[product_key(row)].append(row)
    products = []
    for (kind, key), rows in grouped.items():
        measured = [row["ms"] for row in rows if row["ms"] is not None]
        products.append({"key": key, "identified": kind == "제품",
                         "category": "bad" if any(row["category"] == "bad" for row in rows) else "good",
                         "defect_types": sorted({name for row in rows for name in row["defect_types"]}),
                         "status": combine({row["status"] for row in rows}),
                         "raw": combine({row["raw"] for row in rows}),
                         "disagreement": any(row["disagreement"] for row in rows),
                         "image_ids": [row["sha"] for row in rows],
                         "ms": sum(measured) if len(measured) == len(rows) and all(
                             row["status"] != "ERROR" for row in rows) else None})
    return products


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def p95(values):
    if not values:
        return None
    values = sorted(values)
    return values[math.ceil(.95 * len(values)) - 1]


def metrics(products, field):
    handled = field == "status"
    matrix = {category: dict.fromkeys(STATES, 0) for category in ("good", "bad")}
    for row in products:
        matrix[row["category"]][row[field]] += 1
    rejected = ("NG", "REVIEW", "ERROR") if handled else ("NG",)
    tp = sum(matrix["bad"][status] for status in rejected)
    fp = sum(matrix["good"][status] for status in rejected)
    tn, fn = matrix["good"]["OK"], matrix["bad"]["OK"]
    valid = tp + fp + tn + fn
    by_defect = defaultdict(Counter)
    for row in products:
        if row["category"] == "bad" and (handled or row[field] in {"OK", "NG"}):
            for name in row["defect_types"]:
                by_defect[name]["total"] += 1
                by_defect[name]["caught"] += row[field] in rejected
    return {"matrix": matrix, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "coverage": rate(valid, len(products)),
            "escape_rate": rate(fn, tp + fn), "false_reject_rate": rate(fp, fp + tn),
            "recall": rate(tp, tp + fn), "precision": rate(tp, tp + fp),
            "review_rate": rate(sum(group["REVIEW"] for group in matrix.values()), len(products)),
            "error_rate": rate(sum(group["ERROR"] for group in matrix.values()), len(products)),
            "defects": {name: {**counts, "recall": rate(counts["caught"], counts["total"])}
                        for name, counts in sorted(by_defect.items())}}


def summarize(images):
    products = product_results(images)
    image_times = [row["ms"] for row in images if row["ms"] is not None and row["status"] != "ERROR"]
    product_times = [row["ms"] for row in products if row["ms"] is not None]
    return {"image_count": len(images), "units": len(products), "identified_products": sum(r["identified"] for r in products),
            "identified_good": sum(r["identified"] and r["category"] == "good" for r in products),
            "identified_bad": sum(r["identified"] and r["category"] == "bad" for r in products),
            "good": sum(r["category"] == "good" for r in products), "bad": sum(r["category"] == "bad" for r in products),
            "raw": metrics(products, "raw"), "handled": metrics(products, "status"),
            "image_mean_ms": mean(image_times) if image_times else None, "image_p95_ms": p95(image_times),
            "product_mean_ms": mean(product_times) if product_times else None, "product_p95_ms": p95(product_times),
            "latency_samples": len(product_times),
            "disagreement": sum(row["disagreement"] for row in products), "products": products}
