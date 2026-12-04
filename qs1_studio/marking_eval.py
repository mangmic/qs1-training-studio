"""Marking validation and one frozen independent test per model version."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .comparison_data import assert_unexposed, sample_keys
from .comparison_metrics import p95, rate, summarize
from .core import StudioError, digest, image_load, write_json
from .datasets import parse_yolo
from .geometry import crop_image
from .inspection import OnnxDetector, Rules, evidence, inspect
from .jobs import emit, model_source, stop_check
from .marking import CHALLENGES, MARK_CLASS, MarkPolicy, case_keys, final_inspection, inspect_mark, inspection_part
from .marking_data import full_frame_rows, verify_mark_dataset
from .store import Catalog, now

CASE_NAMES = {"good_present": "외관 양품·마킹 있음", "good_absent": "외관 양품·마킹 없음",
              "bad_present": "외관 불량·마킹 있음", "bad_absent": "외관 불량·마킹 없음",
              "text_variant": "서로 다른 유효 마킹 문자", **CHALLENGES}


def marking_export(model):
    export = json.loads(model["export"])
    params = json.loads(model["parameters"])
    if (model["kind"] != "marking" or not export.get("passed") or export.get("split") != "val"
            or export.get("model_sha") != model["sha"] or export.get("classes") != [MARK_CLASS]
            or export.get("manifest_sha") != params.get("manifest_sha")
            or digest(export["path"]) != export.get("sha")):
        raise StudioError("동일 마킹 모델의 검증 분할 ONNX 대조를 먼저 통과해 주세요.")
    return export, params


def marking_evidence(model):
    export, params = marking_export(model)
    report, validation = (json.loads(model[key]) for key in ("test", "validation"))
    if (not report.get("qualified") or report.get("split") != "test"
            or not validation.get("rule_parity") or validation.get("split") != "val"
            or report.get("spec") != validation.get("spec")
            or report["spec"]["model_sha"] != model["sha"] or report["spec"]["onnx_sha"] != export["sha"]
            or report["spec"]["manifest_sha"] != params["manifest_sha"]):
        raise StudioError("기준을 고정한 독립 마킹 시험을 통과해야 승인할 수 있습니다.")
    spec = report["spec"]
    MarkPolicy.from_config(spec["policy"], spec["product"], legacy=True).validate(spec["product"])
    return report, export


def appearance_context(catalog, model_id):
    model = catalog.model(model_id)
    if model["kind"] != "appearance" or not model["approved"]:
        raise StudioError("승인된 외관 모델을 선택해 주세요.")
    report, exported = evidence(model)
    if MARK_CLASS in exported["classes"]:
        raise StudioError("운영 외관 모델에서 레이저 마킹 클래스를 제외해 주세요.")
    rules = Rules(**report["rules"])
    rules.validate(exported["classes"])
    return rules, exported, json.loads(model["parameters"])


def bind_mark_test(catalog, model, validation, rows):
    frozen = json.dumps(validation["spec"], ensure_ascii=False, sort_keys=True)
    owner = "마킹:" + model["id"]
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT validation,export FROM models WHERE id=?", (model["id"],)).fetchone()
        prior = db.execute("SELECT settings FROM marking_freezes WHERE model=?", (model["id"],)).fetchone()
        if current is None or any(current[key] != model[key] for key in ("validation", "export")):
            raise StudioError("마킹 검증 또는 대조 기록이 변경되었습니다.")
        if prior and prior["settings"] != frozen:
            raise StudioError("이미 고정된 마킹 시험 기준을 변경할 수 없습니다.")
        exposures = dict(db.execute("SELECT key,experiment FROM comparison_test_samples").fetchall())
        if any(key in exposures and exposures[key] != owner for row in rows for key in sample_keys(row)):
            raise StudioError("다른 독립 시험에서 공개된 표본 또는 제품·촬영 그룹이 포함되어 있습니다.")
        db.execute("INSERT OR IGNORE INTO marking_freezes VALUES (?,?)", (model["id"], frozen))
        db.executemany("INSERT OR IGNORE INTO comparison_test_samples VALUES (?,?)",
                       [(key, owner) for row in rows if row["split"] == "test" for key in sample_keys(row)])


def overlaps(reference, candidates):
    from .datasets import groups

    expected = {key for row in reference for key in sample_keys(row)}
    if any(key in expected for row in candidates for key in sample_keys(row)):
        return True
    joined = [{**row, "domain": domain} for domain, rows in enumerate((reference, candidates)) for row in rows]
    return any(len({row["domain"] for row in group}) > 1 for group in groups(joined))


def summarize_marking(images):
    positives = [row for row in images if row["expected_mark"]]
    negatives = [row for row in images if not row["expected_mark"]]
    absent = [row for row in negatives if row["mark_status"] == "absent"]
    times = [row["ms"] for row in images if row["ms"] is not None]
    return {"count": len(images), "positive": len(positives), "negative": len(negatives),
            "detection_recall": rate(sum(row["localized"] for row in positives), len(positives)),
            "missing_escape_rate": rate(sum(row["status"] == "OK" for row in absent), len(absent)),
            "false_missing_reject_rate": rate(sum(row["status"] == "NG" for row in positives), len(positives)),
            "false_detection_rate": rate(sum(bool(row.get("candidate")) for row in negatives), len(negatives)),
            "review_rate": rate(sum(row["status"] == "REVIEW" for row in images), len(images)),
            "error_rate": rate(sum(row["status"] == "ERROR" for row in images), len(images)),
            "mean_ms": mean(times) if times else None, "p95_ms": p95(times)}


def mark_cases(images):
    alternatives = {row["mark_text"].strip() for row in images if row["expected_mark"] and row["mark_text"].strip()}
    cases = {key: Counter() for key in CASE_NAMES}
    for row in images:
        tags = case_keys(row)
        if row["category"] in {"good", "bad"} and "wrong_position" not in tags:
            tags.add(f"{row['category']}_{row['mark_status']}")
        if len(alternatives) >= 2 and row["expected_mark"] and row["mark_text"].strip():
            tags.add("text_variant")
        for tag in tags & cases.keys():
            cases[tag][row["status"]] += 1
    return {key: {"name": CASE_NAMES[key], "count": sum(value.values()), "statuses": dict(value)}
            for key, value in cases.items()}


def run_mark_evaluation(folder, plan):
    from .worker import TorchDetector, iou

    catalog = Catalog(plan["catalog"])
    model = catalog.model(plan["model_id"])
    export, params = marking_export(model)
    split = plan["split"]
    if split not in {"val", "test"} or model["approved"]:
        raise StudioError("미승인 마킹 모델의 검증 또는 독립 시험을 선택해 주세요.")
    dataset = Path(params["dataset"])
    if digest(dataset / "manifest.json") != params["manifest_sha"]:
        raise StudioError("마킹 모델의 학습 데이터셋이 변경되었습니다.")
    manifest = verify_mark_dataset(dataset)
    samples = full_frame_rows(manifest["samples"])
    rows = [row for row in manifest["samples"] if row["split"] == split]
    validation = json.loads(model["validation"])
    if split == "test":
        spec = validation.get("spec", {})
        if (validation.get("split") != "val" or not validation.get("rule_parity")
                or spec.get("model_sha") != model["sha"] or spec.get("onnx_sha") != export["sha"]
                or spec.get("manifest_sha") != params["manifest_sha"]):
            raise StudioError("현재 ONNX와 검증 기준으로 마킹 검증을 먼저 완료해 주세요.")
    else:
        assert_unexposed(catalog, folder, samples)
        spec = {"policy": MarkPolicy.from_config(plan["policy"], manifest["product"]).config(),
                "minimum_recall": plan["minimum_recall"],
                "appearance": plan.get("appearance"), "model_sha": model["sha"], "onnx_sha": export["sha"],
                "manifest_sha": params["manifest_sha"], "product": manifest["product"]}
        if not 0 < spec["minimum_recall"] <= 1:
            raise StudioError("최소 마킹 검출 재현율을 0보다 크고 1 이하로 입력해 주세요.")
    policy = MarkPolicy.from_config(spec["policy"], manifest["product"], legacy=split == "test")
    policy.validate(manifest["product"])
    if not policy.enabled or list(policy.roi) != manifest["roi"]:
        raise StudioError("학습에 사용한 마킹 검사 영역과 검증 영역이 일치해야 합니다.")
    appearance = None
    if spec.get("appearance"):
        rules, app_export, app_params = appearance_context(catalog, spec["appearance"])
        from .worker import manifest_for

        app_manifest = manifest_for(app_params["dataset"], app_params["manifest_sha"])
        if manifest.get("view_rois"):
            from .view_export import require_compatible_crop

            evaluated = {tuple(view["product_roi"] + view["size"]) + (view["view_name"],): view
                         for row in samples if (view := row["view_binding"]).get("appearance", True)}
            if not evaluated:
                raise StudioError("함께 검증할 제품 검사 ROI가 없습니다.")
            model = catalog.model(spec["appearance"])
            for view in evaluated.values():
                require_compatible_crop(model, view, "appearance")
        elif app_manifest.get("view_rois"):
            raise StudioError("촬영별 외관 모델과 함께 검증하려면 촬영별 마킹 데이터셋을 사용해 주세요.")
        if overlaps([row for row in app_manifest["samples"] if row["split"] in {"train", "val"}],
                    [row for row in samples if row["split"] == "test"]):
            raise StudioError("외관 모델 학습·검증과 마킹 독립 시험에 공통 표본이 있습니다.")
        if split == "test" and spec.get("appearance_sha") != app_export["sha"]:
            raise StudioError("검증에서 선택한 외관 ONNX가 변경되었습니다.")
        spec["appearance_sha"] = app_export["sha"]
        appearance = OnnxDetector(app_export["path"], app_export["classes"], app_export["imgsz"]), rules
    detector = OnnxDetector(export["path"], export["classes"], export["imgsz"])
    reference = TorchDetector(model_source(model), export["imgsz"]) if split == "val" else None
    if split == "test":
        existing = json.loads(model["test"])
        if existing.get("spec") == spec:
            return existing
        bind_mark_test(catalog, model, validation, samples)
    verify_mark_dataset(dataset, frames=(split,))
    images, final_rows, mismatches = [], [], []
    for index, row in enumerate(rows, 1):
        stop_check(folder)
        image_path = dataset / row["frame"]
        frame = image_load(image_path)
        result = inspection_part(lambda: inspect_mark(detector, frame, policy, manifest["product"]))
        if reference:
            other = inspection_part(lambda: inspect_mark(reference, frame, policy, manifest["product"]))
            if result["status"] != other["status"] or result["status"] == "ERROR":
                mismatches.append(row["name"])
        h, w = frame.shape[:2]
        truth = [{"name": "레이저 마킹", "box": [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]}
                 for _, x, y, bw, bh in parse_yolo(row["mark_label"], 1)]
        localized = bool(truth and any(hit["valid"] and hit["score"] > policy.confidence
                         and iou(truth[0]["box"], hit["box"]) >= .5 for hit in result["detections"]))
        item = {**row, **result, "path": str(image_path), "truth": truth, "localized": localized}
        view = row.get("view_binding")
        if appearance and (not view or view.get("appearance", True)):
            app = inspection_part(lambda: inspect(appearance[0], appearance_frame(row, frame), appearance[1]))
            item["final"] = combined = final_inspection(app, result)
            if row["category"] in {"good", "bad"}:
                final_rows.append({**combined, "sha": row["sha"], "product_id": row["product_id"],
                                   "category": "bad" if row["category"] == "bad" or not row["expected_mark"] else "good",
                                   "defect_types": [], "raw": combined["status"], "disagreement": False})
        images.append(item)
        emit(message=f"마킹 {'검증' if split == 'val' else '독립 시험'} {index}/{len(rows)}", epoch=index, epochs=len(rows))
    metrics, cases = summarize_marking(images), mark_cases(images)
    qualified = (split == "test" and all(case["count"] for case in cases.values())
                 and metrics["error_rate"] == 0 and metrics["false_detection_rate"] == 0
                 and metrics["missing_escape_rate"] == 0
                 and (metrics["detection_recall"] or 0) >= spec["minimum_recall"])
    report = {"split": split, "spec": spec, "metrics": metrics, "cases": cases, "images": images,
              "final": summarize(final_rows) if final_rows else None, "mismatches": mismatches,
              "rule_parity": not mismatches if reference else validation["rule_parity"],
              "qualified": qualified, "created": now()}
    if split == "val":
        report["training_metrics"] = validation.get("training_metrics", validation)
    write_json(folder / "마킹-평가.json", report)
    catalog.update_evidence(model["id"], "test" if split == "test" else "validation", report)
    return report


def appearance_frame(row, frame):
    view = row.get("view_binding")
    if not view:
        return frame
    path = Path(row["camera_path"])
    if digest(path) != row["source_sha"]:
        raise StudioError("외관 검사에 사용할 원본 이미지가 변경되었습니다.")
    return crop_image(image_load(path), view["product_roi"], view["size"])
