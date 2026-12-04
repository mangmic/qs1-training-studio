"""ONNX inference and explicit product rules for QS1 integration."""
import json
import logging
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter

from .core import StudioError, digest, image_load, read_json, write_json
from .store import Catalog


@dataclass(frozen=True)
class Detection:
    class_id: int
    name: str
    score: float
    box: tuple


def parse_detections(rows, classes, width, height, conf, scale=1, left=0, top=0):
    detections = []
    for x1, y1, x2, y2, score, class_id in rows:
        if not all(map(math.isfinite, (x1, y1, x2, y2, score, class_id))) or not 0 <= score <= 1:
            raise StudioError("추론 결과에 잘못된 수치가 있습니다.")
        if not float(class_id).is_integer() or not 0 <= class_id < len(classes) or x2 < x1 or y2 < y1:
            raise StudioError("추론 결과의 클래스 또는 상자가 잘못되었습니다.")
        if score <= conf:
            continue
        x1, x2 = [max(0., min(width, float((value - left) / scale))) for value in (x1, x2)]
        y1, y2 = [max(0., min(height, float((value - top) / scale))) for value in (y1, y2)]
        if x1 < x2 and y1 < y2:
            index = int(class_id)
            detections.append(Detection(index, classes[index], float(score), (x1, y1, x2, y2)))
    return detections


@dataclass
class Rules:
    reject: list[str] = field(default_factory=list)
    required: dict[str, int] = field(default_factory=dict)
    confidence: float = 0.25
    roi: list[float] | None = None

    def validate(self, classes):
        if not isinstance(self.reject, list) or not isinstance(self.required, dict):
            raise StudioError("불량 클래스 또는 필수 개체 설정 형식이 잘못되었습니다.")
        if not (self.reject or self.required) or set(self.reject) & set(self.required):
            raise StudioError("불량 클래스 또는 필수 개체를 지정해 주세요. 두 규칙의 클래스는 서로 달라야 합니다.")
        if (set(self.reject) | self.required.keys()) - set(classes):
            raise StudioError("모델에 없는 클래스가 검사 규칙에 있습니다.")
        if any(type(n) is not int or n < 1 for n in self.required.values()):
            raise StudioError("필수 개체 수는 1 이상의 정수여야 합니다.")
        if not 0 < self.confidence < 1:
            raise StudioError("신뢰도는 0과 1 사이여야 합니다.")
        self.pixels(1000, 1000)

    def pixels(self, width, height):
        if self.roi is None:
            return 0, 0, width, height
        if len(self.roi) != 4:
            raise StudioError("ROI 좌표 네 개를 입력해 주세요.")
        x1, y1, x2, y2 = self.roi
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise StudioError("ROI는 0~1 범위의 좌상단·우하단 좌표로 지정해 주세요.")
        return math.floor(x1 * width), math.floor(y1 * height), math.ceil(x2 * width), math.ceil(y2 * height)


def decide(detections, rules):
    if detections is None:
        return "ERROR", ["유효한 추론 결과가 없습니다."]
    if not (rules.required or rules.reject):
        return "ERROR", ["검사 규칙이 비어 있습니다."]
    counts = {}
    for detection in detections:
        if detection.score > rules.confidence:
            counts[detection.name] = counts.get(detection.name, 0) + 1
    reasons = [f"{name}: 불량 검출 {counts[name]}개" for name in rules.reject if counts.get(name)]
    reasons += [f"{name}: 필수 수량 {count}개 중 {counts.get(name, 0)}개"
                for name, count in rules.required.items() if counts.get(name, 0) < count]
    return ("NG" if reasons else "OK"), reasons


class OnnxDetector:
    def __init__(self, path, classes, imgsz):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        # The bytes overload supports Unicode paths across ONNX Runtime builds.
        self.session = ort.InferenceSession(Path(path).read_bytes(), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.classes = classes
        self.imgsz = imgsz
        model_input, = self.session.get_inputs()
        model_output, = self.session.get_outputs()
        if (model_input.shape != [1, 3, imgsz, imgsz] or model_input.type != "tensor(float)"
                or len(model_output.shape) != 3 or model_output.shape[0] != 1 or model_output.shape[2] != 6):
            raise StudioError("ONNX 모델 입출력 규격이 QS1 YOLO26 감지 모델과 다릅니다.")
        self.input_name = model_input.name

    def __call__(self, image, conf):
        import cv2
        import numpy as np

        height, width = image.shape[:2]
        gain = min(self.imgsz / width, self.imgsz / height)
        size = round(width * gain), round(height * gain)
        if min(size) < 1:
            raise StudioError("이미지의 종횡비가 모델 입력 범위를 벗어났습니다.")
        resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR) if size != (width, height) else image
        dx, dy = (self.imgsz - size[0]) / 2, (self.imgsz - size[1]) / 2
        left, top = round(dx - 0.1), round(dy - 0.1)
        tensor = cv2.copyMakeBorder(resized, top, round(dy + 0.1), left, round(dx + 0.1),
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(tensor[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        result, = self.session.run(None, {self.input_name: tensor})
        if result.ndim != 3 or result.shape[0] != 1 or result.shape[-1] != 6 or result.shape[1] == 0:
            raise StudioError("ONNX 추론 결과의 형태가 잘못되었습니다.")
        return parse_detections(result[0], self.classes, width, height, conf, gain, left, top)


def inspect(detector, image, rules, preview_conf=None):
    start = perf_counter()
    if image is None or image.ndim != 3 or image.shape[2] != 3 or str(image.dtype) != "uint8":
        raise StudioError("카메라 이미지가 없거나 8비트 BGR 형식이 아닙니다.")
    h, w = image.shape[:2]
    x1, y1, x2, y2 = rules.pixels(w, h)
    if min(x2 - x1, y2 - y1) < 10:
        raise StudioError("검사 ROI의 가로·세로는 10픽셀 이상이어야 합니다.")
    source = image[y1:y2, x1:x2]
    detected = detector(source, rules.confidence if preview_conf is None else preview_conf)
    if detected is None:
        raise StudioError("유효한 추론 결과가 없습니다.")
    found = []
    for item in detected:
        a, b, c, d = item.box
        found.append(Detection(item.class_id, item.name, item.score, (a + x1, b + y1, c + x1, d + y1)))
    status, reasons = decide(found, rules)
    return {"status": status, "reasons": reasons, "detections": [asdict(item) for item in found],
            "ms": (perf_counter() - start) * 1000, "roi": [x1, y1, x2, y2]}


def evidence(model):
    report = json.loads(model["test"])
    exported = json.loads(model["export"])
    if (not report.get("qualified") or not report.get("rule_parity") or not exported.get("passed")
            or report.get("model_sha") != model["sha"]
            or exported.get("model_sha") != model["sha"] or report.get("provider") != "onnx"
            or report.get("onnx_sha") != exported.get("sha")
            or report.get("manifest_sha") != exported.get("manifest_sha")):
        raise StudioError("동일 모델의 ONNX 대조 검증과 독립 시험 평가가 필요합니다.")
    if digest(exported["path"]) != exported["sha"]:
        raise StudioError("ONNX 파일의 해시가 저장된 기록과 다릅니다.")
    return report, exported


def approve(catalog, model_id):
    model = catalog.model(model_id)
    if model["kind"] == "marking":
        from .marking_eval import marking_evidence

        marking_evidence(model)
    else:
        evidence(model)
    with catalog.db() as db:
        db.execute("BEGIN IMMEDIATE")
        if model["kind"] == "marking":
            freeze = db.execute("SELECT settings FROM marking_freezes WHERE model=?", (model_id,)).fetchone()
            if not freeze or json.loads(freeze["settings"]) != json.loads(model["test"])["spec"]:
                raise StudioError("마킹 독립 시험 고정 기록을 확인할 수 없습니다.")
        changed = db.execute("""UPDATE models SET approved=1
            WHERE id=? AND sha=? AND test=? AND export=? AND validation=?""",
                             (model_id, model["sha"], model["test"], model["export"], model["validation"])).rowcount
        if changed != 1:
            raise StudioError("검증 기록이 변경되었습니다. 다시 확인해 주세요.")


def activate(catalog, model_id):
    model = catalog.model(model_id)
    if model["kind"] != "appearance" or not model["approved"]:
        raise StudioError("승인된 외관 모델만 외관 단독 모의 검사에 지정할 수 있습니다.")
    evidence(model)
    with catalog.db() as db:
        approved = db.execute("SELECT approved FROM models WHERE id=?", (model_id,)).fetchone()
        if not approved or not approved["approved"]:
            raise StudioError("승인 모델을 찾을 수 없습니다.")
        db.execute("INSERT OR REPLACE INTO settings VALUES ('production',?)", (json.dumps(model_id),))


def export_bundle(catalog, model_id, target):
    model = catalog.model(model_id)
    if model["kind"] != "appearance" or not model["approved"]:
        raise StudioError("승인한 모델만 배포 파일로 복사할 수 있습니다.")
    report, exported = evidence(model)
    target = Path(target).resolve()
    final = target / ("QS1-" + model_id)
    if final.exists():
        raise StudioError("같은 모델의 배포 폴더가 이미 있습니다.")
    with tempfile.TemporaryDirectory(prefix=".qs1-", dir=target) as temp:
        staging = Path(temp) / "model"
        staging.mkdir()
        path = staging / "model.onnx"
        shutil.copyfile(exported["path"], path)
        if digest(path) != exported["sha"]:
            raise StudioError("배포 모델을 복사하는 중 파일이 변경되었습니다.")
        write_json(staging / "inspection.json", {"model_id": model_id, "sha": exported["sha"],
                   "classes": exported["classes"], "imgsz": exported["imgsz"], "rules": report["rules"]})
        staging.rename(final)
    return final


class QS1Inspector:
    """Adapter for a pre-acquired image, with no hardware side effects."""

    def __init__(self, root, *, bundle=None, recipe="QS1"):
        self.catalog = Catalog(root)
        self.bundle = Path(bundle).resolve() if bundle else None
        self.product = recipe
        self.active = None
        self.detector = None
        self.rules = None
        self._model_lock = Lock()

    def run(self, image=None, *, camera_error=None, source=""):
        model_id = self.active
        if self.product is not None:
            from .marking import final_inspection, inspect_mark, inspection_part

            def load():
                if camera_error:
                    raise StudioError(f"카메라 오류 · {camera_error}")
                from .recipes import load_recipe

                with self._model_lock:
                    return load_recipe(self)

            try:
                model_id, app, rules, mark, policy = load()
            except Exception as exc:
                logging.exception("검사 레시피 실행 실패")
                error = {"status": "ERROR", "reasons": [str(exc)], "detections": [], "ms": None}
                result = final_inspection(error, {**error, "reasons": []})
            else:
                result = final_inspection(inspection_part(lambda: inspect(app, image, rules)),
                                          inspection_part(lambda: inspect_mark(mark, image, policy, self.product)))
        else:
            model_id, result = self.run_appearance(model_id, image, camera_error)
        result.update(source=str(source), model=model_id, recipe=model_id if self.product is not None else None)
        try:
            self.catalog.inspection(model_id, result["status"], result)
        except Exception as exc:
            logging.exception("검사 이력 저장 실패")
            result["status"] = "ERROR"
            result["reasons"].append(f"검사 이력 저장 실패 · {exc}")
        return result

    def run_appearance(self, model_id, image, camera_error):
        try:
            if camera_error:
                raise StudioError(f"카메라 오류 · {camera_error}")
            with self._model_lock:
                model_id = self.load_active()
                detector, rules = self.detector, self.rules
            result = inspect(detector, image, rules)
        except Exception as exc:
            logging.exception("검사 실행 실패")
            result = {"status": "ERROR", "reasons": [str(exc)], "detections": [], "ms": None}
        return model_id, result

    def load_active(self):
        if self.bundle:
            if self.active:
                return self.active
            config = read_json(self.bundle / "inspection.json")
            path = self.bundle / "model.onnx"
            if digest(path) != config["sha"]:
                raise StudioError("배포 ONNX 모델과 검사 설정의 해시가 일치하지 않습니다.")
            self.load_detector(config["model_id"], path, config, config["rules"])
            return self.active
        model_id = self.catalog.setting("production")
        if not model_id:
            raise StudioError("운영 모델이 설정되지 않았습니다.")
        if model_id != self.active:
            model = self.catalog.model(model_id)
            if not model["approved"]:
                raise StudioError("운영 모델 승인이 없습니다.")
            report, exported = evidence(model)
            self.load_detector(model_id, exported["path"], exported, report["rules"])
        return self.active

    def load_detector(self, model_id, path, config, rule_config):
        rules = Rules(**rule_config)
        rules.validate(config["classes"])
        detector = OnnxDetector(path, config["classes"], config["imgsz"])
        self.active, self.detector, self.rules = model_id, detector, rules

    def simulate(self, path):
        try:
            image = image_load(path)
        except (ValueError, OSError) as exc:
            return self.run(camera_error=str(exc), source=str(path))
        return self.run(image, source=str(path))
