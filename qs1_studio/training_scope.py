"""Training scope and immutable snapshot evidence shared by inspection tasks."""
import hashlib
import json
from collections import Counter

from .core import StudioError

SCOPES = (("등록 이미지 전체", "all"), ("학습 준비 완료 이미지만", "ready"),
          ("직접 선택한 이미지만", "manual"), ("조건에 맞는 이미지 선택", "filtered"))


def scoped_rows(catalog, scope, image_ids):
    if scope not in {code for _, code in SCOPES}:
        raise StudioError("학습 범위를 선택해 주세요.")
    originals = {row["id"]: row for row in catalog.images()}
    if scope == "all" or (scope == "ready" and image_ids is None):
        return originals, originals
    requested = set(image_ids or ())
    if not requested or requested - originals.keys():
        raise StudioError("선택할 이미지가 없거나 등록 상태가 변경됐습니다. 선택 목록을 확인해 주세요.")
    return originals, {key: row for key, row in originals.items() if key in requested}


def signature(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def annotation_revision(row, domain):
    fields = (("mark_label", "mark_geometry", "mark_status", "mark_source", "mark_error", "mark_cases", "mark_text",
               "mark_expectation")
              if domain == "marking" else ("label", "geometry", "category", "category_source", "label_error"))
    return signature({key: row.get(key) for key in fields})


def exclusion_kind(reason):
    if any(word in reason for word in ("ROI", "해상도", "촬영 ID", "촬영 방향", "그리퍼 슬롯")):
        return "roi"
    if any(word in reason for word in ("라벨 오류", "클래스", "좌표", "상자 수", "태그")):
        return "invalid"
    if any(word in reason for word in ("라벨이 없", "양품 확인", "마킹 상태", "품질 분류")):
        return "pending"
    return "other"


def plan_summary(report, originals, picked, rows, classes, split, warnings, scope):
    valid_ids = {row["id"] for row in rows}
    selected_ids = valid_ids if scope == "ready" else picked.keys()
    for item in report["excluded"]:
        item.setdefault("kind", exclusion_kind(item["reason"]))
    counts = Counter(box[0] for row in rows for box in row["boxes"])
    class_samples = {entry["name"]: sum(any(box[0] == entry["index"] for box in row["boxes"]) for row in rows)
                     for entry in classes}
    for name, count in class_samples.items():
        if count < 3:
            warnings.append(f"{name} · 표본 {count}개 · 독립 표본 추가를 권장합니다.")
    report.update(scope=scope, registered_images=len(originals), selected_image_ids=sorted(selected_ids),
                  candidate_image_ids=sorted(picked), ready_images=len(valid_ids),
                  selected_names=[f"{i} · {picked[i]['name']}" for i in sorted(selected_ids)],
                  ready=len(rows), good=sum(row["category"] == "good" for row in rows),
                  bad=sum(row["category"] == "bad" for row in rows),
                  class_samples=class_samples,
                  class_annotations={entry["name"]: counts[entry["index"]] for entry in classes},
                  view_samples=dict(Counter((row.get("view_binding") or row.get("recipe_frame") or {}).get(
                      "view_name") or row["position"] or "미지정" for row in rows)),
                  split_counts={part: len(split.get(part, [])) for part in ("train", "val", "test")},
                  warnings=warnings)
    report["blocking"] = not rows or not split or any("분할에 라벨이 없는" in note for note in warnings)
    report["plan_id"] = signature([report, classes, {part: [(row["sha"], row["annotation_revision"], row["boxes"],
                                     row.get("view_binding")) for row in values] for part, values in split.items()}])


def check_plan(report, expected=None, *, strict=False, allow_roi_loss=False):
    if expected and expected != report["plan_id"]:
        raise StudioError("미리보기 이후 이미지 또는 라벨이 변경됐습니다. 데이터 준비 상태를 다시 확인해 주세요.")
    losses = [item for item in report.get("roi_projection", []) if item["type"] == "excluded"]
    if losses and not allow_roi_loss:
        raise StudioError(f"ROI 적용으로 제외되는 라벨 {len(losses)}건을 확인해 주세요.\n" +
                          "\n".join(f"{item['name']} · {item['id']} · {item['reason']}" for item in losses[:30]))
    errors = [f"{item['name']} · {item['reason']}" for item in report["excluded"]]
    if (strict and errors) or not report["ready"]:
        raise StudioError(f"데이터셋에서 확인이 필요한 이미지 {len(errors)}장\n" + "\n".join(errors[:30]))
    if report["blocking"]:
        raise StudioError("\n".join(report["warnings"]))
