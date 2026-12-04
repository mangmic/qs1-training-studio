"""Immutable training snapshots with full frames and identical marking ROI pixels."""
import hashlib
import shutil
from pathlib import Path
from uuid import uuid4

from .comparison_data import sample_keys
from .capture_metadata import identity, image_location
from .core import StudioError, atomic_write, digest, image_load, png, write_json
from .datasets import groups, parse_yolo, split_rows, verify_dataset, yolo_text
from .dobot_commands import SEQUENCE, TOP
from .marking import CHALLENGES, MARK_CLASS, MarkPolicy, case_keys, crop_mark, expected_mark, mark_box_in_roi
from .store import now


def crop_label(box, width, height, bounds):
    _, x, y, w, h = box
    left, top, right, bottom = bounds
    a, b = max(left, (x - w/2)*width), max(top, (y - h/2)*height)
    c, d = min(right, (x + w/2)*width), min(bottom, (y + h/2)*height)
    if a >= c or b >= d:
        return []
    cw, ch = right - left, bottom - top
    return [(0, ((a+c)/2-left)/cw, ((b+d)/2-top)/ch, (c-a)/cw, (d-b)/ch)]


def full_frame_rows(rows):
    return [{**row, "image_sha": row["frame_sha"]} for row in rows]


def marking_plan(catalog, product, policy, ratios=(70, 20, 10), seed=42, *, use_rois=False, recipe_id=None,
                 scope="ready", image_ids=None):
    from .fixed_roi import match_regions, recipe_samples
    from .review_status import COMPLETE, ReviewPolicy, marking_review
    from .training_scope import annotation_revision, plan_summary, scoped_rows

    originals, picked = scoped_rows(catalog, scope, image_ids)
    product_rows = {key: row for key, row in picked.items() if row["product"].strip().casefold() == product.strip().casefold()}
    from .view_recipes import assigned_samples, get_view_recipe, load_sample

    use_rois = use_rois or bool(recipe_id)
    review_policy = None if use_rois else ReviewPolicy(catalog)
    recipe, issues = get_view_recipe(catalog, recipe_id) if recipe_id else None, []
    no_mark_commands = TOP
    if recipe and recipe.get("sequence") == SEQUENCE:
        no_mark_commands = {entry["view"] for entry in recipe["captures"]
                            if not any(region["task"] == "marking" for region in entry["regions"])}
    outside = {}
    for key, row in product_rows.items():
        if row.get("mark_expectation") == "not_required":
            outside[key] = "마킹이 필요 없는 사양입니다."
            continue
        capture = identity(image_location(row)[1])
        if recipe and recipe.get("sequence") == SEQUENCE:
            try:
                regions = match_regions(recipe, row)
            except StudioError:
                continue
            capture = identity(regions[0]["capture"]) if regions else ""
        if capture in no_mark_commands:
            outside[key] = "이 명령은 마킹 검사 대상이 아닙니다."
    training_rows = {key: row for key, row in product_rows.items() if key not in outside}
    if recipe:
        if recipe["product"].strip().casefold() != product.strip().casefold():
            raise StudioError("마킹 학습 제품과 ROI 레시피 제품이 다릅니다.")
        registered, issues = recipe_samples(catalog, recipe_id, domain="marking", image_ids=training_rows.keys())
    else:
        registered = (assigned_samples(catalog, "marking", product=product, image_ids=training_rows.keys())
                      if use_rois else list(training_rows.values()))
    if use_rois:
        policy = MarkPolicy.from_config({**policy.config(), "roi": [0., 0., 1., 1.], "valid_region": None}, product)
    policy.validate(product)
    if not policy.enabled or not ratios[2]:
        raise StudioError("마킹 학습에는 활성 검사와 독립 시험 분할이 필요합니다.")
    selected = registered
    represented = {row["id"] for row in selected}
    excluded = [{"id": row["id"], "name": row["name"], "kind": "roi", "reason": "마킹 ROI가 없습니다."}
                for row in training_rows.values() if row["id"] not in represented]
    not_required = [{"id": key, "name": product_rows[key]["name"], "kind": "other", "reason": reason}
                    for key, reason in outside.items()]
    if scope in {"manual", "filtered"}:
        excluded.extend(not_required)
    excluded.extend({"id": row["id"], "name": row["name"], "kind": "other", "reason": "마킹 학습 제품이 다릅니다."}
                    for row in picked.values() if row["id"] not in product_rows and scope in {"manual", "filtered"})
    picked = picked if scope in {"manual", "filtered"} else product_rows
    binding = {row["id"]: min(member["sha"] for member in group)
               for group in groups([*originals.values(), *registered]) for row in group}
    with catalog.db() as db:
        exposed = {row["key"] for row in db.execute("SELECT key FROM comparison_test_samples")}
    released_groups = {binding[row["id"]] for row in [*originals.values(), *registered]
                       if (sample_keys({**row, "image_sha": ""}) & exposed)}
    lost = {item["image_id"] for item in issues if item["type"] == "excluded"}
    if scope != "all":
        for item in issues:
            if item["type"] == "excluded":
                item["type"] = "outside_scope"
    rows = []
    for row in selected:
        try:
            if binding[row["id"]] in released_groups:
                raise StudioError("이전에 공개된 독립 시험 이미지 또는 관련 촬영 그룹입니다.")
            if row["id"] in lost:
                raise StudioError("마킹 라벨 일부가 ROI 밖에 있습니다.")
            applicable = review_policy is None or review_policy.marking_applicable(row)
            review = marking_review(row, applicable=applicable)
            if review.state != COMPLETE:
                raise StudioError(review.reason or "마킹 검사 ROI 적용 대상이 아닙니다.")
            expected = expected_mark(row)
            mark_label = row["mark_label"] or ""
            boxes = parse_yolo(mark_label, 1)
            if len(boxes) != (1 if row["mark_status"] == "present" else 0):
                raise StudioError("마킹 상태와 상자 수가 일치하지 않습니다.")
            cases = case_keys(row)
            if not cases <= CHALLENGES.keys() or ("wrong_position" in cases and not boxes):
                raise StudioError("마킹 시험 사례 태그를 확인해 주세요.")
            frame = load_sample(catalog, row, "marking")
            height, width = frame.shape[:2]
            crop, bounds = crop_mark(frame, policy.roi)
            roi_boxes = []
            if boxes:
                if expected and not mark_box_in_roi(boxes[0], row, policy.roi):
                    raise StudioError("유효 마킹 전체가 마킹 검사 영역 안에 있어야 합니다.")
                roi_boxes = crop_label(boxes[0], width, height, bounds)
            pixels = png(crop)
            full = png(frame)
            if f"픽셀:{hashlib.sha256(full).hexdigest()}" in exposed:
                raise StudioError("이전에 공개된 독립 시험과 프레임 픽셀이 같습니다.")
            rows.append({**row, "boxes": roi_boxes, "expected_mark": expected, "mark_label": mark_label,
                         "applied_mark_roi": list(bounds),
                         "split_group": binding[row["id"]], "crop_sha": hashlib.sha256(pixels).hexdigest(),
                         "annotation_revision": annotation_revision(picked[row["id"]], "marking")})
        except (OSError, ValueError) as exc:
            excluded.append({"id": row["id"], "name": row["name"], "reason": str(exc),
                             **({"kind": "invalid"} if row["mark_error"] and not
                                any(word in row["mark_error"] for word in ("ROI", "해상도", "촬영")) else {})})
    # Keep duplicate ROI pixels together even when their full frames differ.
    by_sha = {row["sha"]: row for row in rows}
    linked = [{**row, "product_id": row["crop_sha"], "capture_group": row["split_group"]} for row in rows]
    for group in groups(linked):
        combined = min(row["sha"] for row in group)
        for row in group:
            by_sha[row["sha"]]["split_group_final"] = combined
    for row in rows:
        row["split_group"] = row.pop("split_group_final")
    warnings = []
    try:
        split = split_rows(rows, ratios, seed)
    except StudioError as exc:
        split = {}
        warnings.append(str(exc))
    incomplete = [part for part, items in split.items() if not any(row["expected_mark"] and row["boxes"] for row in items)
                  or not any(row["mark_status"] == "absent" for row in items)]
    warnings.extend(f"{part} 분할에 유효한 마킹 상자와 확인된 마킹 없음 표본이 모두 필요합니다." for part in incomplete)
    report = {"excluded": excluded, "roi_projection": issues, "outside_scope": not_required}
    classes = [{"id": MARK_CLASS, "index": 0, "name": "레이저 마킹"}]
    plan_summary(report, originals, picked, rows, classes, split, warnings, scope)
    report["good"] = sum(row["mark_status"] == "present" and row["expected_mark"] for row in rows)
    report["bad"] = len(rows) - report["good"]
    report["blocking"] |= bool(incomplete)
    return report, split, policy, recipe, use_rois


def build_mark_dataset(catalog, product, policy, ratios=(70, 20, 10), seed=42, *, use_rois=False, recipe_id=None,
                       scope=None, image_ids=None, expected_plan=None):
    from .training_scope import check_plan
    from .view_recipes import load_sample, remember_recipe_use, source_path

    report, split, policy, recipe, use_rois = marking_plan(
        catalog, product, policy, ratios, seed, use_rois=use_rois, recipe_id=recipe_id,
        scope=scope or "ready", image_ids=image_ids)
    check_plan(report, expected_plan, strict=scope == "all")
    parent = catalog.root / "마킹 데이터셋"
    parent.mkdir(exist_ok=True)
    version = "mark-" + now()[:10] + "-" + uuid4().hex[:8]
    final, staging = parent / version, parent / (version + ".tmp")
    staging.mkdir()
    try:
        samples = []
        counts = {part: len(items) for part, items in split.items()}
        for part, items in split.items():
            for folder in ("images", "labels", "frames"):
                (staging / folder / part).mkdir(parents=True)
            for row in items:
                stem = row["sha"]
                sample = {key: row[key] for key in ("sha", "name", "phash", "category", "product", "product_id",
                                                     "position", "capture_id", "gripper_slot",
                                                     "capture_group", "split_group", "mark_status", "mark_text",
                                                     "mark_cases", "mark_label", "expected_mark")}
                sample.update(split=part, frame=f"frames/{part}/{stem}.png", image=f"images/{part}/{stem}.png",
                              label=f"labels/{part}/{stem}.txt")
                if use_rois:
                    sample.update(source_sha=row["source_sha"], view_binding=row["view_binding"],
                                  camera_path=str(source_path(catalog, row)))
                frame = load_sample(catalog, row, "marking")
                crop, _ = crop_mark(frame, policy.roi)
                atomic_write(staging / sample["frame"], png(frame))
                atomic_write(staging / sample["image"], png(crop))
                sample.update(image_id=row["id"], annotation_revision=row["annotation_revision"],
                              applied_mark_roi=row["applied_mark_roi"])
                atomic_write(staging / sample["label"], yolo_text(row["boxes"]).encode())
                for key in ("frame", "image", "label"):
                    sample[f"{key}_sha"] = digest(staging / sample[key])
                samples.append(sample)
        config = {"path": final.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
                  "names": [MARK_CLASS]}
        write_json(staging / "data.yaml", config)
        write_json(staging / "manifest.json", {"kind": "marking", "version": version, "product": product,
                   "roi": list(policy.roi), "orientation": policy.orientation, "seed": seed,
                   "ratios": list(ratios), "counts": counts, "view_rois": use_rois,
                    "config": config, "samples": samples, "excluded": report["excluded"], "preparation": report,
                   "created": now(), "inspection_task": "marking", "training_strategy": "marking_detection",
                   "task": "detect", "class_map": [{"id": MARK_CLASS, "index": 0, "yolo_id": 0, "name": MARK_CLASS}],
                   "selected_image_ids": report["selected_image_ids"], "roi_projection": report["roi_projection"],
                   **({"roi_recipe": {"id": recipe_id, **recipe}} if recipe_id else {})})
        if recipe_id:
            remember_recipe_use(catalog, recipe_id)
        staging.rename(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return final


def verify_mark_dataset(root, *, frames=()):
    root = Path(root).resolve()
    manifest = verify_dataset(root)
    if manifest.get("kind") != "marking" or manifest["config"]["names"] != [MARK_CLASS]:
        raise StudioError("레이저 마킹 학습 데이터셋을 선택해 주세요.")
    policy_fields = {key: manifest[key] for key in ("roi", "orientation") if key in manifest}
    MarkPolicy.from_config(policy_fields, manifest["product"], legacy=True).validate(manifest["product"])
    for row in manifest["samples"]:
        if expected_mark(row) is not row["expected_mark"] or row["expected_mark"] is None:
            raise StudioError("마킹 데이터셋의 확인 상태가 잘못되었습니다.")
        if row["split"] not in frames:
            continue
        path = root / f"frames/{row['split']}/{row['sha']}.png"
        if path.resolve() != path or row["frame"] != path.relative_to(root).as_posix() or digest(path) != row["frame_sha"]:
            raise StudioError("마킹 시험 원본 프레임이 변경되었습니다.")
        frame = image_load(path)
        crop, bounds = crop_mark(frame, manifest["roi"])
        if hashlib.sha256(png(crop)).hexdigest() != row["image_sha"]:
            raise StudioError("마킹 학습 이미지와 검사 영역의 픽셀이 일치하지 않습니다.")
        height, width = frame.shape[:2]
        original = parse_yolo(row["mark_label"], 1)
        if len(original) != int(row["mark_status"] == "present"):
            raise StudioError("마킹의 원본 상자와 확인 상태가 일치하지 않습니다.")
        inside = crop_label(original[0], width, height, bounds) if original else []
        if digest(root / row["label"]) != hashlib.sha256(yolo_text(inside).encode()).hexdigest():
            raise StudioError("마킹 학습 상자와 원본 상자의 좌표가 일치하지 않습니다.")
    return manifest
