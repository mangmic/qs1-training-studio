"""Validation scoring, frozen independent testing and saved benchmark evidence."""
import gc
import json
import math
import platform
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from .comparison_data import CLASS_NAMES, assert_unexposed, crop_image, model_records, stage_name, stage_order
from .comparison_metrics import POLICIES, PREDICTION_FLOOR, Thresholds, decision, product_key, rate, summarize
from .comparison_train import experiment_data, verified_model
from .core import StudioError, digest, image_load, read_json, write_json
from .datasets import parse_yolo
from .inspection import OnnxDetector
from .jobs import emit, stop_check
from .marking import MarkPolicy, expected_mark, final_inspection, inspect_mark, inspection_part
from .marking_data import full_frame_rows, verify_mark_dataset
from .marking_eval import overlaps, summarize_marking
from .recipes import approved_mark
from .store import now


def variants(stages, hybrid_ratio):
    result = {stage: {"detector": stage, "policy": None} for stage in stages if stage != "C"}
    if "C" in stages:
        detector = f"B-{hybrid_ratio}" if hybrid_ratio else "A"
        if detector not in stages:
            raise StudioError("하이브리드에 사용할 혼합 검출기가 준비되지 않았습니다.")
        for policy in POLICIES:
            result[f"C-{policy}"] = {"detector": detector, "policy": policy}
    if not result:
        raise StudioError("완료된 검출기를 먼저 학습해 주세요.")
    return result


def variant_name(key):
    return f"이중 AI · {POLICIES[key[2:]]}" if key.startswith("C-") else stage_name(key)


def benchmark_spec(experiment, config, plan, torch):
    model_ids = sorted(model_records(experiment), key=stage_order)
    selected = variants(model_ids, plan["hybrid_ratio"])
    records = {stage: verified_model(experiment, stage, config) for stage in model_ids}
    budgets = {(row["initial_sha"], row["loader_images"], row["loader_batches"], row["epoch"],
                row["parameters"]["batch_used"], row["parameters"]["device_used"])
               for row in records.values() if row["task"] == "detect"}
    if len(budgets) != 1:
        raise StudioError("비교 검출기의 가중치 또는 실제 학습 예산이 일치하지 않습니다.")
    thresholds = Thresholds(**plan["thresholds"])
    device = plan["device"]
    if device not in {"cpu", "0"} or (device == "0" and not torch.cuda.is_available()):
        raise StudioError("사용 가능한 벤치마크 장치를 선택해 주세요.")
    if plan["primary"] not in selected:
        raise StudioError("검증에서 우선 확인할 전략을 선택해 주세요.")
    hardware = {"name": platform.processor() if device == "cpu" else torch.cuda.get_device_name(0),
                "system": platform.system(), "torch": str(torch.__version__)}
    return {"master_sha": config["master_sha"], "experiment_sha": config["experiment_sha"],
            "weights": {stage: row["best_sha"] for stage, row in records.items()},
            "variants": selected, "hardware": hardware,
            "thresholds": asdict(thresholds), "device": device, "hybrid_ratio": plan["hybrid_ratio"],
            "primary": plan["primary"]}


def predict_classifier(model, image, imgsz, device):
    result, = model.predict(image, imgsz=imgsz, device=device, verbose=False)
    names = result.names
    if set(names.values()) != set(CLASS_NAMES.values()) or result.probs is None:
        raise StudioError("분류기의 양품·불량 출력이 없거나 클래스가 다릅니다.")
    values = result.probs.data.detach().cpu().tolist()
    if len(values) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or abs(sum(values) - 1) > 1e-3:
        raise StudioError("분류기 점수가 유효하지 않습니다.")
    return values[next(i for i, name in names.items() if name == CLASS_NAMES["bad"])]


def score_model(job, experiment, config, record, spec, rows, split, torch):
    from ultralytics import YOLO

    from .worker import TorchDetector

    device = spec["device"]
    stage = record["stage"]
    classify = record["task"] == "classify"
    size = record["parameters"]["imgsz"]
    master = Path(config["master"])
    cache = experiment / "검증 점수" / f"{stage}-{device}.json"
    binding = {"weight": record["best_sha"], "master": spec["master_sha"], "device": device,
               "roi": config.get("roi") if classify else None, "size": size,
               "hardware": spec["hardware"]}
    if split == "val" and cache.is_file():
        cached = read_json(cache)
        if cached["binding"] == binding and set(cached["samples"]) == {row["sha"] for row in rows}:
            return cached["samples"]
    model = YOLO(record["best"], task="classify") if classify else TorchDetector(record["best"], size, device)
    if not classify and model.classes != config["classes"]:
        raise StudioError("검출 모델의 결함 클래스 순서가 기준 데이터셋과 다릅니다.")

    def predict(image):
        if classify:
            return predict_classifier(model, crop_image(image, config.get("roi")), size, device)
        return [asdict(value) for value in model(image, PREDICTION_FLOOR)]

    measurements, warmed = {}, False
    try:
        for index, row in enumerate(rows, 1):
            stop_check(job)
            sample = {"ms": None, "error": None, "value": None}
            try:
                image = image_load(master / row["image"])
                if not warmed:
                    predict(image)
                    warmed = True
                start = perf_counter()
                value = predict(image)
                if device != "cpu":
                    torch.cuda.synchronize()
                sample.update(ms=(perf_counter() - start) * 1000, value=value)
            except Exception as exc:
                sample["error"] = str(exc)
            measurements[row["sha"]] = sample
            if index == len(rows) or index % 10 == 1:
                emit(message=f"{stage_name(stage)} · {'검증' if split == 'val' else '독립 시험'} {index}/{len(rows)}")
    finally:
        del model
        gc.collect()
        if device != "cpu":
            torch.cuda.empty_cache()
    if split == "val":
        write_json(cache, {"binding": binding, "samples": measurements})
    return measurements


def truth_rows(master, manifest, split):
    names = manifest["config"]["names"]
    for row in manifest["samples"]:
        if row["split"] != split:
            continue
        source = master / row["image"]
        try:
            h, w = image_load(source).shape[:2]
        except (OSError, ValueError):
            h, w = 0, 0
        labels = parse_yolo((master / row["label"]).read_text(encoding="utf-8"), len(names))
        boxes = [{"class_id": i, "name": names[i],
                  "box": [(x-dx/2)*w, (y-dy/2)*h, (x+dx/2)*w, (y+dy/2)*h]} for i, x, y, dx, dy in labels]
        defect_types = {box["name"] for box in boxes}
        if row.get("defect_category") and row["category"] == "bad":
            defect_types.add(row["defect_category"])
        yield {**row, "path": str(source), "truth": boxes, "defect_types": sorted(defect_types)}


def shared_marking(catalog, manifest, model_id):
    report, exported = approved_mark(catalog, model_id)
    spec = report["spec"]
    model = catalog.model(model_id)
    data = Path(json.loads(model["parameters"])["dataset"])
    if digest(data / "manifest.json") != spec["manifest_sha"]:
        raise StudioError("승인된 마킹 학습 데이터셋의 해시가 다릅니다.")
    marking = verify_mark_dataset(data)
    evaluated = [row for row in manifest["samples"] if row["split"] in {"val", "test"}]
    view_mode = bool(manifest.get("view_rois"))
    if view_mode != bool(marking.get("view_rois")):
        raise StudioError("촬영별 ROI 데이터에는 같은 방식으로 학습한 마킹 모델을 선택해 주세요.")
    targets = [row for row in evaluated if row.get("view_binding", {}).get("marking", True)]
    label = "mark_view_label" if view_mode else "mark_label"
    if not targets:
        raise StudioError("비교 평가 분할에 마킹을 검사하는 촬영이 없습니다.")
    if any(expected_mark(row) is None or row.get("mark_error")
           or row.get("product", "").strip().casefold() != spec["product"].strip().casefold()
           or (row.get("mark_status") == "absent" and row.get(label) != "")
           or (row.get("mark_status") == "present" and not row.get(label)) for row in targets):
        raise StudioError("마킹을 결합하려면 같은 제품의 외관 검증·시험 이미지에 확인된 마킹 상태와 유효한 상자가 필요합니다.")
    if overlaps(evaluated, [row for row in full_frame_rows(marking["samples"]) if row["split"] in {"train", "val"}]):
        raise StudioError("공통 마킹 모델이 학습·검증에서 사용한 제품 또는 이미지가 비교 평가 세트에 있습니다.")
    result = {"id": model_id, "sha": exported["sha"], "policy": spec["policy"], "product": spec["product"],
              "manifest_sha": spec["manifest_sha"]}
    if view_mode:
        result["view_rois"] = True
    return result, exported


def score_shared_mark(job, binding, exported, rows):
    from .worker import iou
    from .geometry import crop_image

    detector = OnnxDetector(exported["path"], exported["classes"], exported["imgsz"])
    policy = MarkPolicy.from_config(binding["policy"], binding["product"], legacy=True)
    scored = {}
    for index, row in enumerate(rows, 1):
        stop_check(job)
        view = row.get("view_binding") if binding.get("view_rois") else None
        if view and not view["marking"]:
            scored[row["sha"]] = {"status": "NOT_APPLICABLE", "expected_mark": None, "detections": [],
                                  "ms": None, "reasons": [], "localized": False, "mark_status": "unknown"}
            continue

        def score():
            if view:
                if digest(row["camera_path"]) != row["source_sha"]:
                    raise StudioError("마킹 검사에 사용할 카메라 원본이 변경되었습니다.")
                frame = crop_image(image_load(row["camera_path"]), view["mark_roi"], view["size"])
            else:
                frame = image_load(row["path"])
            height, width = frame.shape[:2]
            result = inspect_mark(detector, frame, policy, binding["product"])
            label = row["mark_view_label"] if view else row["mark_label"]
            target = [(x-w/2, y-h/2, x+w/2, y+h/2) for _, x, y, w, h in parse_yolo(label or "", 1)]
            result["localized"] = bool(target and any(hit["valid"] and hit["score"] > policy.confidence and
                iou(tuple(coord*size for coord, size in zip(target[0], (width, height, width, height))),
                    hit["box"]) >= .5 for hit in result["detections"]))
            if view:
                dx = view["mark_roi"][0] - view["product_roi"][0]
                dy = view["mark_roi"][1] - view["product_roi"][1]
                for hit in result["detections"]:
                    a, b, c, d = hit["box"]
                    hit["box"] = (a+dx, b+dy, c+dx, d+dy)
                for key in ("roi", "valid_region"):
                    if result.get(key):
                        a, b, c, d = result[key]
                        result[key] = [a+dx, b+dy, c+dx, d+dy]
            return result

        scored[row["sha"]] = {"localized": False, **inspection_part(score), "expected_mark": expected_mark(row),
                              "mark_status": row["mark_status"]}
        emit(message=f"공통 마킹 모델 · {index}/{len(rows)}")
    return scored


def score_variant(rows, by_stage, variant, thresholds, *, detail=True, markings=None):
    from .worker import match

    policy = variant["policy"]
    output, object_counts = [], Counter()
    applicable = {product_key(row) for row in rows if markings is not None
                  and markings[row["sha"]]["status"] != "NOT_APPLICABLE"}
    for row in rows:
        detected = by_stage[variant["detector"]][row["sha"]]
        classified = by_stage["C"][row["sha"]] if policy else None
        boxes = detected["value"] or []
        score = max((box["score"] for box in boxes), default=0.)
        cls = classified["value"] if classified else None
        errors = [value["error"] for value in (detected, classified) if value and value["error"] is not None]
        result = decision(score, thresholds, cls, policy, checks=not errors)
        if errors:
            result["reason"] += " " + " · ".join(errors)
        picked = [box for box in boxes if box["score"] >= thresholds.detection]
        pairs, missing = match(picked, row["truth"]) if detail and not detected["error"] else ({}, [])
        if detail and not detected["error"]:
            object_counts.update(tp=len(pairs), fp=len(picked)-len(pairs), fn=len(missing), scored=1)
        times = [value["ms"] for value in (detected, classified) if value and value["ms"] is not None]
        item = {**{key: row[key] for key in ("sha", "path", "name", "category", "product_id", "defect_types", "truth")},
                       **result, "ms": sum(times) if times and not errors else None,
                       "detector_score": score if not detected["error"] else None, "classifier_score": cls,
                       "detections": [{**box, "kind": "tp" if i in pairs else "fp"} for i, box in enumerate(picked)],
                       "missed": missing}
        if markings is not None:
            marking = markings[row["sha"]]
            effective = marking
            if marking["status"] == "NOT_APPLICABLE":
                effective = {"status": "OK"} if product_key(row) in applicable else {
                    "status": "REVIEW", "reasons": ["이 제품의 필수 마킹 촬영이 비교 분할에 없습니다."]}
            final = final_inspection({"status": item["status"], "reasons": [item["reason"]], "ms": item["ms"]}, effective)
            item.update(appearance_status=item["status"], marking=marking, status=final["status"],
                        raw=final["status"],
                        reason=" · ".join(final["reasons"]), ms=final["ms"] if final["status"] != "ERROR" else None,
                        roi=marking.get("roi"), valid_region=marking.get("valid_region"))
            if marking["expected_mark"] is False:
                item["category"] = "bad"
                item["defect_types"] = [*item["defect_types"], "레이저 마킹 이상"]
            item["detections"].extend({**hit, "kind": "mark" if hit["valid"] else "mark_out"}
                                      for hit in marking["detections"])
        output.append(item)
    summary = summarize(output)
    if detail:
        summary["object_metrics"] = {**object_counts,
                                     "precision": rate(object_counts["tp"], object_counts["tp"] + object_counts["fp"]),
                                     "recall": rate(object_counts["tp"], object_counts["tp"] + object_counts["fn"])}
        summary["images"] = output
    else:
        summary.pop("products")
    return summary


def run_benchmark(job, plan, torch):
    experiment, catalog, config, manifest = experiment_data(plan["experiment"])
    config["classes"] = manifest["config"]["names"]
    freeze_path = experiment / "frozen.json"
    split = plan["split"]
    shared = None
    if split == "val":
        if freeze_path.exists():
            raise StudioError("독립 시험 설정을 고정한 실험에서는 검증 기준을 변경할 수 없습니다.")
        assert_unexposed(catalog, experiment, manifest["samples"])
        spec = benchmark_spec(experiment, config, plan, torch)
        if plan.get("mark_model"):
            spec["marking"], shared = shared_marking(catalog, manifest, plan["mark_model"])
        report_path = job / "비교-검증.json"
    elif split == "test":
        previous = Path(plan["validation"]).resolve()
        if not previous.is_relative_to(experiment / "evaluations"):
            raise StudioError("현재 실험에서 생성한 검증 보고서를 선택해 주세요.")
        prior = read_json(previous)
        spec = prior["spec"]
        frozen = {"spec": spec, "validation": str(previous), "validation_sha": digest(previous)}
        if (prior["split"] != "val" or prior["experiment"] != str(experiment) or "A" not in spec["weights"]
                or "C" not in spec["weights"] or not any(key.startswith("B-") for key in spec["weights"])
                or not spec["hybrid_ratio"]):
            raise StudioError("A, 양품을 포함한 B, C 검출·분류 조합의 검증을 완료해 주세요.")
        current = benchmark_spec(experiment, config, spec, torch)
        if spec.get("marking"):
            current["marking"], shared = shared_marking(catalog, manifest, spec["marking"]["id"])
        if current != spec:
            raise StudioError("검증 후 모델 또는 시험 설정이 변경되었습니다. 검증부터 다시 실행해 주세요.")
        if freeze_path.exists() and read_json(freeze_path) != frozen:
            raise StudioError("고정한 독립 시험에는 다른 검증 설정을 적용할 수 없습니다.")
        if not freeze_path.exists():
            write_json(freeze_path, frozen)
        assert_unexposed(catalog, experiment, manifest["samples"], seal=True)
        report_path = experiment / "비교-독립시험.json"
        if report_path.exists():
            return {"experiment": str(experiment), "report": str(report_path), "split": split}
    else:
        raise StudioError("검증 또는 독립 시험 분할을 선택해 주세요.")

    rows = list(truth_rows(Path(config["master"]), manifest, split))
    marks = score_shared_mark(job, spec["marking"], shared, rows) if shared else None
    by_stage = {}
    for stage in spec["weights"]:
        record = verified_model(experiment, stage, config)
        if record["best_sha"] != spec["weights"][stage]:
            raise StudioError("비교 모델이 검증 기록과 일치하지 않습니다.")
        by_stage[stage] = score_model(job, experiment, config, record, spec, rows, split, torch)
    thresholds = Thresholds(**spec["thresholds"])
    summaries = {key: score_variant(rows, by_stage, variant, thresholds, markings=marks)
                 for key, variant in spec["variants"].items()}
    sweep = []
    if split == "val":
        for value in sorted({max(PREDICTION_FLOOR + thresholds.review_margin, thresholds.detection - .1),
                             thresholds.detection, min(.99, thresholds.detection + .1)}):
            for key, variant in spec["variants"].items():
                summary = score_variant(rows, by_stage, variant, replace(thresholds, detection=value),
                                        detail=False, markings=marks)
                sweep.append({"variant": key, "detection": value,
                              **{metric: summary["handled"][metric]
                                 for metric in ("escape_rate", "false_reject_rate", "review_rate", "error_rate")}})
    write_json(report_path, {"experiment": str(experiment), "version": config["version"], "split": split,
                            "spec": spec, "results": summaries, "sweep": sweep, "created": now(),
                            "marking_metrics": summarize_marking([value for value in marks.values()
                                                                  if value["status"] != "NOT_APPLICABLE"]) if marks else None})
    return {"experiment": str(experiment), "report": str(report_path), "split": split}
