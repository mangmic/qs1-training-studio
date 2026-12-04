"""Versioned production recipes and portable paired ONNX bundles."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from .core import StudioError, atomic_write, digest, write_json
from .inspection import OnnxDetector, Rules
from .marking import MARK_CLASS, MarkPolicy
from .marking_eval import appearance_context, marking_evidence
from .store import now


def recipe_key(product):
    return "production_recipe:" + product.strip().casefold()


def approved_mark(catalog, model_id):
    model = catalog.model(model_id)
    if not model["approved"] or model["kind"] != "marking":
        raise StudioError("승인된 레이저 마킹 모델이 필요합니다.")
    return marking_evidence(model)


def recipe_config(catalog, product, appearance, marking, *, enabled):
    product = product.strip()
    policy = MarkPolicy.from_config({"enabled": enabled}, product)
    policy.validate(product)
    rules, app, app_parameters = appearance_context(catalog, appearance)
    if app_parameters.get("view_rois"):
        raise StudioError("촬영별 제품 ROI 모델은 촬영별 검사 레시피에 지정해 주세요.")
    mark = None
    if enabled:
        if not marking:
            raise StudioError("승인된 레이저 마킹 모델을 선택해 주세요.")
        report, mark = approved_mark(catalog, marking)
        if json.loads(catalog.model(marking)["parameters"]).get("view_rois"):
            raise StudioError("촬영별 마킹 ROI 모델은 촬영별 검사 레시피에 지정해 주세요.")
        spec = report["spec"]
        if spec["product"].strip().casefold() != product.casefold():
            raise StudioError("마킹 모델이 이 제품 및 검사 영역에서 승인되지 않았습니다.")
        policy = MarkPolicy.from_config(spec["policy"], product, legacy=True)
        policy.validate(product)
        if spec.get("appearance") and (spec["appearance"] != appearance or spec["appearance_sha"] != app["sha"]):
            raise StudioError("이 마킹 모델의 통합 시험에서 사용한 외관 모델을 선택해 주세요.")
    return {"product": product, "appearance": model_binding(appearance, app), "appearance_rules": vars(rules),
            "marking": model_binding(marking, mark) if mark else None, "policy": policy.config()}


def model_binding(identifier, exported):
    return {"id": identifier, **{key: exported[key] for key in ("sha", "imgsz", "classes")}}


def save_recipe(catalog, product, appearance, marking=None, *, enabled=True):
    config = recipe_config(catalog, product, appearance, marking, enabled=enabled)
    identifier = "recipe-" + uuid4().hex[:12]
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        model_ids = [appearance, marking] if enabled else [appearance]
        for model_id in model_ids:
            row = db.execute("SELECT approved FROM models WHERE id=?", (model_id,)).fetchone()
            if not row or not row["approved"]:
                raise StudioError("레시피 저장 중 모델이 변경되었습니다.")
        db.execute("INSERT INTO recipes VALUES (?,?,?,?,?,?)",
                   (identifier, config["product"].casefold(), now(), appearance, marking if enabled else None,
                    json.dumps(config, ensure_ascii=False)))
    return identifier


def recipes(catalog, product):
    with catalog.db() as db:
        return [dict(row) for row in db.execute("SELECT * FROM recipes WHERE product=? ORDER BY rowid DESC",
                                                (product.strip().casefold(),))]


def get_recipe(catalog, identifier):
    with catalog.db() as db:
        row = db.execute("SELECT * FROM recipes WHERE id=?", (identifier,)).fetchone()
    if not row:
        raise StudioError("승인된 운영 레시피를 찾을 수 없습니다.")
    return dict(row)


def check_recipe(catalog, identifier):
    row = get_recipe(catalog, identifier)
    config = json.loads(row["config"])
    config["policy"] = MarkPolicy.from_config(config["policy"], config["product"],
                                              legacy=config["policy"]["enabled"]).config()
    current = recipe_config(catalog, config["product"], row["appearance"], row["marking"],
                            enabled=config["policy"]["enabled"])
    if current != config:
        raise StudioError("운영 레시피의 모델 또는 판정 기준이 변경되었습니다.")
    return row, config


def activate_recipe(catalog, identifier):
    row, config = check_recipe(catalog, identifier)
    catalog.set(recipe_key(row["product"]), identifier)
    return config


def model_paths(catalog, config):
    _, appearance, _ = appearance_context(catalog, config["appearance"]["id"])
    marking = approved_mark(catalog, config["marking"]["id"])[1] if config["marking"] else None
    return Path(appearance["path"]), Path(marking["path"]) if marking else None


def load_pair(config, app_path, mark_path, product):
    if config["product"].casefold() != product.strip().casefold():
        raise StudioError("선택한 제품과 운영 레시피가 일치하지 않습니다.")
    policy = MarkPolicy.from_config(config["policy"], product, legacy=True)
    policy.validate(product)
    app_config, mark_config = config["appearance"], config["marking"]
    if policy.enabled != bool(mark_config) or (mark_config and mark_config["classes"] != [MARK_CLASS]):
        raise StudioError("운영 레시피의 필수 레이저 마킹 모델이 유효하지 않습니다.")
    if digest(app_path) != app_config["sha"] or (mark_config and digest(mark_path) != mark_config["sha"]):
        raise StudioError("운영 ONNX 모델의 파일 해시가 일치하지 않습니다.")
    rules = Rules(**config["appearance_rules"])
    rules.validate(app_config["classes"])
    app = OnnxDetector(app_path, app_config["classes"], app_config["imgsz"])
    marking = OnnxDetector(mark_path, mark_config["classes"], mark_config["imgsz"]) if mark_config else None
    return app, rules, marking, policy


def load_recipe(inspector):
    if inspector.bundle:
        if inspector.active:
            return inspector.active, *inspector.recipe_detectors
        recipe_file = inspector.bundle / "recipe.json"
        expected = (inspector.bundle / "recipe.sha256").read_text(encoding="ascii").strip()
        serialized = recipe_file.read_bytes()
        if hashlib.sha256(serialized).hexdigest() != expected:
            raise StudioError("배포 레시피의 판정 설정 해시가 일치하지 않습니다.")
        config = json.loads(serialized)
        identifier = config["id"]
        paths = inspector.bundle / "appearance.onnx", inspector.bundle / "marking.onnx"
    else:
        identifier = inspector.catalog.setting(recipe_key(inspector.product))
        if not identifier:
            raise StudioError(f"승인된 {inspector.product} 운영 레시피를 먼저 활성화해 주세요.")
        if identifier == inspector.active:
            return identifier, *inspector.recipe_detectors
        _, config = check_recipe(inspector.catalog, identifier)
        paths = model_paths(inspector.catalog, config)
    pair = load_pair(config, *paths, inspector.product)
    inspector.active, inspector.recipe_detectors = identifier, pair
    return identifier, *pair


def export_recipe(catalog, identifier, target):
    _, config = check_recipe(catalog, identifier)
    final = Path(target).resolve() / identifier
    if final.exists():
        raise StudioError("같은 운영 레시피 배포 폴더가 이미 있습니다.")
    paths = model_paths(catalog, config)
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".recipe-") as temp:
        output = Path(temp) / "models"
        output.mkdir()
        for role, source in zip(("appearance", "marking"), paths):
            if source is not None:
                destination = output / f"{role}.onnx"
                shutil.copyfile(source, destination)
                if digest(destination) != config[role]["sha"]:
                    raise StudioError("운영 레시피 모델을 복사하는 중 모델 파일이 변경되었습니다.")
        write_json(output / "recipe.json", {**config, "id": identifier})
        atomic_write(output / "recipe.sha256", (digest(output / "recipe.json") + "\n").encode("ascii"))
        output.rename(final)
    return final
