"""Camera-frame inference and slot-isolated aggregation for portable ROI recipes."""
from collections import defaultdict
import math
from pathlib import Path

from .comparison_data import crop_image as classification_crop
from .comparison_metrics import PREDICTION_FLOOR, Thresholds, decision
from .core import StudioError, digest, read_json
from .geometry import crop_image
from .inspection import OnnxDetector, Rules, inspect
from .marking import MarkPolicy, inspect_mark, inspection_part
from .view_recipes import VIEW_PREPROCESSING, validate_view_recipe


def aggregate(config, results, products):
    rows = validate_view_recipe(config)
    grouped = defaultdict(list)
    for result in results:
        grouped[result["slot"], result["capture"]].append(result)
    output = {}
    ids = [value.strip().casefold() for value in products.values() if value and value.strip()]
    if len(ids) != len(set(ids)):
        raise StudioError("제품 슬롯에 같은 실제 제품 ID를 중복 지정할 수 없습니다.")
    for slot in sorted({entry["slot"] for entry in rows}):
        checks, states, reasons = [], [], []
        identity = products.get(slot) or ""
        if not identity.strip():
            states.append("INCOMPLETE")
            reasons.append("실제 제품 ID 미확인")
        for entry in (item for item in rows if item["slot"] == slot):
            key = slot, entry["capture"]
            found = grouped[key]
            if not found:
                if entry["required"]:
                    states.append("INCOMPLETE")
                    reasons.append(f"{entry['capture']} · 필수 촬영 누락")
                continue
            if len(found) != 1 or found[0].get("product_id") != identity:
                states.append("ERROR")
                reasons.append(f"{entry['capture']} · 제품 ID 불일치 또는 중복 촬영")
                continue
            result = found[0]
            checks.append(result)
            for domain in ("appearance", "marking"):
                if not entry[domain]:
                    continue
                check = result.get(domain, {})
                state = check.get("status", "INCOMPLETE")
                if state not in {"OK", "NG", "REVIEW", "ERROR", "INCOMPLETE"}:
                    state = "INCOMPLETE"
                states.append(state)
                if state != "OK":
                    reasons.extend(f"{entry['capture']} · {reason}" for reason in
                                   (check.get("reasons") or ["필수 검사 결과 미확인"]))
        priority = ("NG", "ERROR", "REVIEW", "INCOMPLETE")
        status = next((state for state in priority if state in states), "OK")
        if status == "OK":
            reasons.append("모든 필수 검사를 완료하고 통과했습니다.")
        output[slot] = {"slot": slot, "product_id": identity, "status": status, "checks": checks, "reasons": reasons}
    return output


class OnnxClassifier:
    def __init__(self, path, config):
        import onnxruntime as ort

        self.size, self.classes = config["imgsz"], config["classes"]
        self.session = ort.InferenceSession(Path(path).read_bytes(), providers=["CPUExecutionProvider"])
        tensor, = self.session.get_inputs()
        if tensor.shape != [1, 3, self.size, self.size] or set(self.classes) != {"DEFECTIVE", "GOOD"}:
            raise StudioError("분류 ONNX의 클래스 또는 입력 크기가 일치하지 않습니다.")
        self.input_name = tensor.name

    def __call__(self, image):
        import numpy as np
        from PIL import Image

        rgb = Image.fromarray(image[:, :, ::-1]).resize((self.size, self.size), Image.Resampling.BILINEAR)
        value = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None] / 255.
        output, = self.session.run(None, {self.input_name: np.ascontiguousarray(value)})
        if output.shape != (1, 2):
            raise StudioError("분류 ONNX의 출력 크기가 일치하지 않습니다.")
        scores = output[0].tolist()
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in scores) or abs(sum(scores) - 1.) > .001:
            raise StudioError("분류 ONNX의 점수가 유효하지 않습니다.")
        return scores[self.classes.index("DEFECTIVE")]


def checked_member(bundle, model):
    name = model["file"]
    if Path(name).name != name or Path(name).suffix.casefold() != ".onnx":
        raise StudioError("배포 모델 파일 이름을 확인해 주세요.")
    path = bundle / name
    if path.resolve().parent != bundle or digest(path) != model["sha"]:
        raise StudioError("배포 모델 파일 해시가 일치하지 않습니다.")
    return path


class ViewInspector:
    def __init__(self, bundle):
        self.bundle = Path(bundle).resolve()
        document = self.bundle / "view-recipe.json"
        expected = (self.bundle / "view-recipe.sha256").read_text(encoding="ascii").strip()
        if digest(document) != expected:
            raise StudioError("배포 검사 레시피가 변경되었습니다.")
        manifest = read_json(document)
        if manifest["schema"] != 1 or manifest.get("preprocessing") != VIEW_PREPROCESSING:
            raise StudioError("지원하지 않는 검사 레시피 버전입니다.")
        self.config = manifest["recipe"]
        self.entries = validate_view_recipe(self.config)
        self.version = manifest["id"]
        self.models = manifest["models"]
        self.detectors = {model_id: OnnxDetector(checked_member(self.bundle, binding),
                                                 binding["classes"], binding["imgsz"])
                          for model_id, binding in self.models.items()}
        self.hybrid = manifest.get("classifier")
        self.classifier = (OnnxClassifier(checked_member(self.bundle, self.hybrid), self.hybrid)
                           if self.hybrid else None)
        for entry in self.entries:
            for domain in ("appearance", "marking"):
                if entry[domain] and entry.get(domain + "_model") not in self.models:
                    raise StudioError("필수 검사 모델이 빠져 있습니다.")
            if entry.get("mode") == "C" and not self.classifier:
                raise StudioError("모드 C 분류 모델이 빠져 있습니다.")

    def view(self, capture, frame, products):
        rows = [row for row in self.entries if row["capture"] == capture]
        if not rows:
            raise StudioError("등록된 촬영을 찾을 수 없습니다.")
        return [{"capture": capture, "slot": row["slot"], "view": row["view"], "recipe": self.version,
                 "product_id": products.get(row["slot"], ""),
                 **{domain: self.run_domain(frame, row, domain) for domain in ("appearance", "marking")}}
                for row in rows]

    def run_domain(self, frame, row, domain):
        if not row[domain]:
            return {"status": "NOT_APPLICABLE", "reasons": [], "detections": []}

        def run():
            model_id = row[domain + "_model"]
            model = self.models[model_id]
            detector = self.detectors[model_id]
            region = row["product_roi" if domain == "appearance" else "mark_roi"]
            local = crop_image(frame, region, row["size"])
            if domain == "marking":
                policy = MarkPolicy.from_config({**model["policy"], "confidence": row["mark_conf"],
                                               "review_floor": min(model["policy"]["review_floor"], row["mark_conf"])},
                                              self.config["product"], legacy=True)
                result = inspect_mark(detector, local, policy, self.config["product"])
            else:
                rules = Rules(**{**model["rules"], "confidence": row["appearance_conf"]})
                hybrid = row.get("mode") == "C"
                result = inspect(detector, local, rules, PREDICTION_FLOOR if hybrid else None)
                if hybrid:
                    score = self.classifier(classification_crop(local, self.hybrid.get("roi")))
                    maximum = max((hit["score"] for hit in result["detections"]), default=0.)
                    fusion = decision(maximum, Thresholds(**self.hybrid["thresholds"]), score, self.hybrid["policy"])
                    result.update(status=fusion["status"], reasons=[fusion["reason"]], classifier_score=score)
            x, y = region[:2]
            for detection in result["detections"]:
                a, b, c, d = detection["box"]
                detection["box"] = [a+x, b+y, c+x, d+y]
            for key in ("roi", "valid_region"):
                if result.get(key):
                    a, b, c, d = result[key]
                    result[key] = [a+x, b+y, c+x, d+y]
            return {**result, "model_id": model_id, "camera_roi": region}

        return inspection_part(run)

    def inspect(self, captures, products):
        return aggregate(self.config, [row for key, frame in captures.items() for row in self.view(key, frame, products)],
                         products)
