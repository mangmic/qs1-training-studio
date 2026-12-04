"""Export a versioned view recipe and the verified model artifacts it references."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .core import StudioError, atomic_write, digest, image_load, read_json, write_json
from .geometry import validate_roi
from .marking_eval import appearance_context
from .recipes import approved_mark
from .store import Catalog
from .view_recipes import VIEW_PREPROCESSING, get_view_recipe, roi_field, validate_view_recipe


def require_compatible_crop(model, entry, domain):
    params = json.loads(model["parameters"])
    source = params.get("dataset")
    manifest = None
    if source:
        path = Path(source) / "manifest.json"
        if digest(path) != params.get("manifest_sha"):
            raise StudioError("학습 데이터셋 버전이 변경되었습니다.")
        manifest = read_json(path)
    field = roi_field(domain)
    bounds = validate_roi(entry[field], entry["size"])
    if manifest and manifest.get("view_rois"):
        if any(row.get("view_binding", {}).get(field) == list(bounds) and row["view_binding"]["size"] == entry["size"]
               for row in manifest["samples"] if row["split"] == "train"):
            return
        # A different slot can use the same model when it presents the same kind of crop.
        training = [row["view_binding"][field] for row in manifest["samples"] if row["split"] == "train"
                    and row["view_binding"]["view_name"] == entry["view_name"]]
        if any((box[2]-box[0], box[3]-box[1]) == (bounds[2]-bounds[0], bounds[3]-bounds[1]) for box in training):
            return
    elif bounds == (0, 0, *entry["size"]):
        return
    raise StudioError("선택한 모델의 학습 데이터에서 이 검사 ROI와 호환되는 영역을 찾을 수 없습니다.")


def classifier_binding(config, catalog, entries, folder):
    from ultralytics import YOLO

    from .comparison_eval import predict_classifier
    from .comparison_data import crop_image
    from .comparison_train import experiment_data, verified_model
    from .jobs import stop_check
    from .view_inspection import OnnxClassifier

    hybrid = config.get("hybrid", {})
    if not hybrid.get("experiment"):
        raise StudioError("모드 C에는 고정 독립 시험을 마친 비교 실험을 선택해 주세요.")
    experiment, owner, experiment_config, manifest = experiment_data(hybrid["experiment"])
    if owner.root != catalog.root:
        raise StudioError("현재 Studio의 비교 실험을 선택해 주세요.")
    tested = read_json(experiment / "비교-독립시험.json")
    frozen = read_json(experiment / "frozen.json")
    spec = tested["spec"]
    strategy = hybrid["strategy"]
    variant = spec["variants"].get(strategy, {})
    if tested["split"] != "test" or spec != frozen["spec"] or not variant.get("policy"):
        raise StudioError("모드 C의 고정 독립 시험 기록이 없습니다.")
    if tested["results"][strategy]["handled"]["error_rate"] != 0:
        raise StudioError("오류가 있는 모드 C 시험 결과는 배포할 수 없습니다.")
    for entry in entries:
        if entry.get("mode") != "C":
            continue
        if (catalog.model(entry["appearance_model"])["sha"] != spec["weights"][variant["detector"]]
                or entry["appearance_conf"] != spec["thresholds"]["detection"]):
            raise StudioError("모드 C에는 고정 시험의 검출 모델과 판정 기준을 지정해 주세요.")
    record = verified_model(experiment, "C", experiment_config)
    if record["best_sha"] != spec["weights"]["C"]:
        raise StudioError("모드 C 분류 가중치가 변경되었습니다.")
    temporary_weights = folder / "classifier.pt"
    shutil.copyfile(record["best"], temporary_weights)
    reference = YOLO(str(temporary_weights), task="classify")
    size = record["parameters"]["imgsz"]
    exported = Path(reference.export(format="onnx", imgsz=size, batch=1, device="cpu",
                                     opset=17, dynamic=False, simplify=False))
    record = {"file": exported.name, "sha": digest(exported), "classes": list(reference.names.values()),
              "imgsz": size, "roi": experiment_config.get("roi"), "thresholds": spec["thresholds"],
              "policy": variant["policy"], "strategy": strategy, "test_sha": digest(experiment / "비교-독립시험.json")}
    runtime = OnnxClassifier(exported, record)
    samples = [row for row in manifest["samples"] if row["split"] == "val"]
    if not samples:
        raise StudioError("분류 ONNX 대조에는 검증 표본이 필요합니다.")
    for row in samples:
        stop_check(folder)
        frame = crop_image(image_load(Path(experiment_config["master"]) / row["image"]), record["roi"])
        expected = predict_classifier(reference, frame, size, "cpu")
        actual = runtime(frame)
        thresholds = (.5, spec["thresholds"]["good_max"], spec["thresholds"]["defective_min"])
        if abs(expected-actual) > .005 or any((expected >= t) != (actual >= t) for t in thresholds):
            raise StudioError("모드 C의 PyTorch와 ONNX 분류 점수 또는 판정이 다릅니다.")
    temporary_weights.unlink()
    return record


def export_view_recipe(catalog, recipe_id, destination):
    config = get_view_recipe(catalog, recipe_id)
    names = {item["id"]: item["name"] for item in config["views"]}
    entries = [{**row, "view_name": names[row["view"]]} for row in validate_view_recipe(config)]
    final = Path(destination).resolve() / recipe_id
    if final.exists():
        raise StudioError("이미 배포한 검사 레시피 버전입니다.")
    with TemporaryDirectory(dir=final.parent, prefix=".roi-") as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        models = {}
        for entry in entries:
            for domain in ("appearance", "marking"):
                if not entry[domain]:
                    continue
                identifier = entry.get(domain + "_model")
                if not identifier:
                    raise StudioError(f"{entry['capture']} · 승인된 검사 모델을 선택해 주세요.")
                model = catalog.model(identifier)
                expected_kind = "appearance" if domain == "appearance" else "marking"
                if model["kind"] != expected_kind or not model["approved"]:
                    raise StudioError("검사 유형과 일치하는 승인 모델을 선택해 주세요.")
                require_compatible_crop(model, entry, domain)
                if identifier in models:
                    continue
                if domain == "appearance":
                    rules, artifact, _ = appearance_context(catalog, identifier)
                    binding = {"rules": vars(rules)}
                else:
                    report, artifact = approved_mark(catalog, identifier)
                    if report["spec"]["product"].casefold() != config["product"].casefold():
                        raise StudioError("마킹 모델의 승인 제품과 검사 레시피 제품이 다릅니다.")
                    binding = {"policy": report["spec"]["policy"]}
                file = f"model-{len(models) + 1}.onnx"
                shutil.copyfile(artifact["path"], staging / file)
                if digest(staging / file) != artifact["sha"]:
                    raise StudioError("배포용 모델 복사 중 파일이 변경되었습니다.")
                models[identifier] = {**binding, "file": file, **{k: artifact[k] for k in ("sha", "classes", "imgsz")}}
        for entry in entries:
            if entry["marking"] and entry["mark_conf"] != models[entry["marking_model"]]["policy"]["confidence"]:
                raise StudioError("마킹 신뢰도는 해당 모델이 승인받은 기준과 일치해야 합니다.")
            if (entry["appearance"] and entry.get("mode") != "C"
                    and entry["appearance_conf"] != models[entry["appearance_model"]]["rules"]["confidence"]):
                raise StudioError("외관 신뢰도는 해당 모델이 승인받은 기준과 일치해야 합니다.")
            if entry.get("mode") == "C":
                model = models[entry["appearance_model"]]
                rules = model["rules"]
                if set(rules["reject"]) != set(model["classes"]) or rules["required"] or rules["roi"] not in (
                        None, [0., 0., 1., 1.]):
                    raise StudioError("모드 C에는 전체 제품 ROI와 모든 결함 클래스를 사용하는 승인 검출기가 필요합니다.")
        classifier = classifier_binding(config, catalog, entries, staging) if any(
            entry.get("mode") == "C" for entry in entries) else None
        portable = {key: config[key] for key in ("product", "views", "captures")}
        document = staging / "view-recipe.json"
        write_json(document, {"schema": 1, "id": recipe_id, "recipe": portable, "models": models,
                              "classifier": classifier, "preprocessing": config.get("preprocessing", VIEW_PREPROCESSING),
                              "decision": ["NG", "ERROR", "REVIEW", "INCOMPLETE", "OK"]})
        atomic_write(staging / "view-recipe.sha256", (digest(document) + "\n").encode("ascii"))
        staging.rename(final)
    return final


def export_job(plan):
    path = export_view_recipe(Catalog(plan["catalog"]), plan["recipe"], plan["target"])
    return {"bundle": str(path)}
