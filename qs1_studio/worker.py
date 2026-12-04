"""Isolated training, evaluation and export entry point."""
import logging
import math
import os
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import monotonic, perf_counter

from .core import MODELS, StudioError, atomic_write, digest, image_load, read_json, write_json
from .datasets import parse_yolo, read_results, verify_dataset
from .inspection import OnnxDetector, Rules, inspect, parse_detections
from .jobs import Stopped, emit, stop_check
from .store import now

def manifest_for(path, expected):
    if not path or not expected:
        raise StudioError("학습에 사용한 데이터셋 버전이 필요합니다.")
    path = Path(path)
    if digest(path / "manifest.json") != expected:
        raise StudioError("데이터셋 버전의 해시가 변경되었습니다.")
    result = verify_dataset(path)
    if digest(path / "manifest.json") != expected:
        raise StudioError("검증 중 데이터셋 버전이 변경되었습니다.")
    return result


def dependencies():
    import torch
    from ultralytics import settings
    import matplotlib
    from matplotlib import font_manager

    settings.update({"sync": False, "hub": False, "wandb": False, "clearml": False,
                     "mlflow": False, "comet": False, "neptune": False, "raytune": False,
                     "tensorboard": False})
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    malgun = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    if malgun.is_file():
        font_manager.fontManager.addfont(malgun)
        matplotlib.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    return torch


def checkpoint(source, destination):
    temp = destination.with_suffix(".tmp")
    try:
        shutil.copyfile(source, temp)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def clean_metric(value):
    if isinstance(value, dict):
        return {key: clean_metric(item) for key, item in value.items()}
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def train(folder, plan, resume, torch):
    options = plan["options"]
    dataset = Path(options["dataset"])
    manifest = manifest_for(dataset, options["manifest_sha"])
    task = manifest.get("task", "detect")
    if task not in {"detect", "segment"}:
        raise StudioError("지원하지 않는 YOLO26 학습 작업입니다.")
    if options.get("task", task) != task:
        raise StudioError("학습 작업 유형과 데이터셋 형식이 일치하지 않습니다.")
    options = {**options, "weights": options.get("weights") or str(
        Path(options.get("weights_dir", folder.parent / "가중치")) /
        f"{options['arch']}{'-seg' if task == 'segment' else ''}.pt")}
    if manifest.get("view_rois"):
        options = {**options, "view_rois": True}
    if manifest.get("kind", "appearance") != options.get("kind", "appearance"):
        raise StudioError("학습 모드와 데이터셋 유형이 일치하지 않습니다.")
    if manifest.get("kind") == "marking":
        from .comparison_data import assert_unexposed
        from .marking_data import full_frame_rows, verify_mark_dataset
        from .store import Catalog

        verify_mark_dataset(dataset, frames=("train", "val"))
        assert_unexposed(Catalog(options["catalog"]), folder, full_frame_rows(manifest["samples"]))
        options = {**options, "augmentation": {"mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0,
                                               "degrees": 0.0, "fliplr": 0.0, "flipud": 0.0}}
    return fit_model(folder, options, resume, torch, str(dataset / "data.yaml"), manifest["version"], task=task)


def fit_model(folder, options, resume, torch, data, version, *, task="detect", stage=None, control_folder=None):
    from ultralytics import YOLO

    arch = options["arch"]
    if arch not in MODELS:
        raise StudioError("지원하는 YOLO26 검출 모델을 선택해 주세요.")
    device = options["device"]
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    if device != "cpu" and not torch.cuda.is_available():
        raise StudioError("CUDA를 사용할 수 없습니다. CPU를 선택하거나 NVIDIA 드라이버를 확인해 주세요.")
    if device == "cpu":
        emit(message="CPU에서 학습을 실행합니다. GPU보다 오래 걸릴 수 있습니다.")
    optimizer = options.get("optimizer", "AdamW")
    if optimizer not in {"AdamW", "SGD", "auto"}:
        raise StudioError("지원하는 옵티마이저를 선택해 주세요.")
    batch, size = options["batch"], options["imgsz"]
    min_size = 128 if task == "detect" else 32
    if not (batch == -1 or batch >= 1) or size < min_size or size % 32 or options["epochs"] < 1:
        raise StudioError("배치 크기, 에폭 또는 입력 크기를 확인해 주세요.")
    if batch == -1 and device == "cpu":
        batch = 4
    control_folder = control_folder or folder
    stop_check(control_folder)
    local_weights = Path(options["weights"]) if options.get("weights") else None
    if local_weights and not local_weights.is_file():
        raise StudioError("지정한 초기 가중치 파일을 찾을 수 없습니다.")
    recovery = folder / "recovery.pt"
    weights_dir = Path(os.environ.get("QS1_WEIGHTS_DIR", folder.parent / "가중치"))
    weights_dir.mkdir(parents=True, exist_ok=True)
    filename = arch + ("-cls" if task == "classify" else "") + ".pt"
    source = str(recovery) if resume else str(local_weights or weights_dir / filename)
    if resume and not recovery.is_file():
        raise StudioError("복구할 체크포인트가 없습니다.")
    model = YOLO(source, task=task)
    if (model.task != task or not str(model.model.yaml.get("yaml_file", "")).startswith("yolo26")
            or (task == "detect" and not getattr(model.model, "end2end", False))):
        raise StudioError("선택한 가중치의 YOLO26 모델 작업 유형이 학습 설정과 다릅니다.")
    if model.model.yaml.get("scale") and model.model.yaml["scale"] != arch[-1]:
        raise StudioError("선택한 모델 크기와 가중치의 모델 크기가 일치하지 않습니다.")
    if resume:
        ckpt = model.ckpt
        if not ckpt or ckpt.get("epoch", -1) < 0 or not ckpt.get("optimizer"):
            raise StudioError("옵티마이저 상태를 포함하지 않은 체크포인트입니다.")
        if Path(ckpt["train_args"]["data"]).resolve() != Path(data).resolve():
            raise StudioError("체크포인트의 데이터셋이 학습 계획과 다릅니다.")
        artifacts = Path(ckpt["train_args"]["save_dir"]).resolve()
        if artifacts.parent != folder:
            raise StudioError("체크포인트가 원래 학습 출력 폴더에 있지 않습니다.")
        history = artifacts / "results.csv"
        if history.is_file():
            lines = history.read_text(encoding="utf-8").splitlines()
            if lines:
                retained = [line for line in lines[1:]
                            if line.partition(",")[0].strip().isdigit()
                            and int(line.partition(",")[0]) <= ckpt["epoch"] + 1]
                atomic_write(history, ("\n".join([lines[0], *retained]) + "\n").encode("utf-8"))
        if (folder / "best-epoch.pt").is_file():
            checkpoint(folder / "best-epoch.pt", artifacts / "weights" / "best.pt")
    started = monotonic()

    def on_batch(trainer):
        stop_check(control_folder)

    def on_save(trainer):
        checkpoint(trainer.last, recovery)
        if trainer.best.exists():
            checkpoint(trainer.best, folder / "best-epoch.pt")
        if stage is not None:
            write_json(folder / "recovery.json", {"epoch": trainer.epoch + 1, "epochs": trainer.epochs})
        elapsed = monotonic() - started
        observed = trainer.epoch + 1 - trainer.start_epoch
        remaining = (max(0, trainer.epochs - trainer.epoch - 1) * elapsed / observed) if observed > 0 else None
        emit(epoch=trainer.epoch + 1, epochs=trainer.epochs, seconds=elapsed, remaining_seconds=remaining,
             losses=read_results(trainer.csv)[-1], stage=stage, device_used=device)
        stop_check(control_folder)

    model.add_callback("on_train_batch_end", on_batch)
    model.add_callback("on_model_save", on_save)
    model.add_callback("on_pretrain_routine_start", on_batch)
    model.add_callback("on_train_start", lambda trainer: emit(device_used=device, stage=stage))
    if resume:
        model.train(resume=True, device=device, batch=batch, workers=0)
    else:
        model.train(data=data, epochs=options["epochs"], batch=batch, imgsz=size,
                    lr0=options["lr"], warmup_bias_lr=0.0, optimizer=optimizer, device=device, patience=options["patience"],
                    seed=options["seed"], deterministic=True, project=str(folder), name="artifacts",
                    exist_ok=False, save=True, plots=True, workers=0, amp=False, cache=False,
                    **options.get("augmentation", {}))
    stop_check(control_folder)
    run = Path(model.trainer.save_dir)
    best, last = run / "weights/best.pt", run / "weights/last.pt"
    history = read_results(run / "results.csv")
    if not best.is_file() or not history or not model.metrics:
        raise StudioError("학습 가중치 또는 실제 검증 결과가 생성되지 않았습니다.")
    loss_keys = (("train/box_loss", "train/cls_loss", "val/box_loss", "val/cls_loss") if task == "detect"
                 else ("train/box_loss", "train/seg_loss", "val/box_loss", "val/seg_loss")
                 if task == "segment" else ("train/loss", "val/loss"))
    if not all(key in history[-1] for key in loss_keys):
        raise StudioError("마지막 에폭에서 유한한 손실 값이 생성되지 않았습니다. 학습률과 데이터를 확인해 주세요.")
    if task == "detect":
        metrics = metric_report(model.metrics)
        check = ("precision", "recall", "map50", "map")
    elif task == "segment":
        metrics = {"box": metric_report(model.metrics),
                   "mask": {"precision": clean_metric(model.metrics.seg.mp),
                            "recall": clean_metric(model.metrics.seg.mr),
                            "map50": clean_metric(model.metrics.seg.map50),
                            "map": clean_metric(model.metrics.seg.map)},
                   "speed": clean_metric(model.metrics.speed)}
        check = tuple(f"{domain}_{name}" for domain in ("box", "mask")
                      for name in ("precision", "recall", "map50", "map"))
        metrics = {**metrics, **{f"{domain}_{name}": metrics[domain][name]
                                  for domain in ("box", "mask")
                                  for name in ("precision", "recall", "map50", "map")}}
    else:
        metrics = {"top1": clean_metric(model.metrics.top1), "speed": clean_metric(model.metrics.speed)}
        check = ("top1",)
    if not all(metrics[key] is not None for key in check):
        raise StudioError("최종 검증 지표에 유효하지 않은 수치가 있습니다.")
    return {"best": str(best), "best_sha": digest(best),
            "last": str(last) if last.exists() else None, "artifacts": str(run),
            "metrics": metrics, "name": options.get("name") or arch, "arch": arch, "version": version,
            "parameters": {**options, "device_used": device, "batch_used": model.trainer.batch_size},
            "loader_images": len(model.trainer.train_loader.dataset), "loader_batches": len(model.trainer.train_loader),
            "epoch": int(history[-1]["epoch"]), "epochs": options["epochs"]}


def metric_report(metrics):
    return {"precision": clean_metric(metrics.box.mp), "recall": clean_metric(metrics.box.mr),
            "map50": clean_metric(metrics.box.map50), "map": clean_metric(metrics.box.map),
            "speed": clean_metric(metrics.speed),
            "classes": [clean_metric(row) for row in metrics.summary()]}


class TorchDetector:
    def __init__(self, path, imgsz, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(str(path), task="detect")
        if self.model.task != "detect":
            raise StudioError("개체 감지 모델만 지원합니다.")
        self.classes = [self.model.names[i] for i in range(len(self.model.names))]
        self.imgsz = imgsz
        self.device = device

    def __call__(self, image, conf):
        prediction, = self.model.predict(image, imgsz=self.imgsz, conf=conf, device=self.device,
                                         rect=False, verbose=False)
        if prediction.boxes is None:
            raise StudioError("모델이 감지 상자를 반환하지 않았습니다.")
        return parse_detections(prediction.boxes.data.cpu().numpy(), self.classes, image.shape[1],
                                image.shape[0], conf)


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0


def match(predictions, targets, overlap=0.5):
    remaining = set(range(len(targets)))
    pairs = {}
    for i in sorted(range(len(predictions)), key=lambda i: (-predictions[i]["score"], i)):
        prediction = predictions[i]
        candidates = [(iou(prediction["box"], targets[j]["box"]), j) for j in remaining
                      if prediction["class_id"] == targets[j]["class_id"]]
        if candidates:
            score, j = max(candidates)
            if score >= overlap:
                pairs[i] = j, score
                remaining.remove(j)
    return pairs, sorted(remaining)


def compare_detections(reference, actual):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    # A detector may emit overlapping boxes of the same class. Find a one-to-one
    # correspondence that considers both geometry and confidence.
    if not reference or not actual:
        return {"matched": 0, "max_confidence_error": None, "passed": not (reference or actual)}
    a = np.array([row["box"] for row in reference], dtype=np.float64)
    b = np.array([row["box"] for row in actual], dtype=np.float64)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    area = np.maximum(0, hi - lo).prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - area
    overlap = np.divide(area, union, out=np.zeros_like(area), where=union > 0)
    a_scores = np.array([row["score"] for row in reference])
    b_scores = np.array([row["score"] for row in actual])
    difference = np.abs(a_scores[:, None] - b_scores[None, :])
    same_class = (np.array([row["class_id"] for row in reference])[:, None] ==
                  np.array([row["class_id"] for row in actual])[None, :])
    compatible = same_class & (overlap >= 0.97) & (difference <= 0.005)
    cost = np.where(compatible, difference + (1 - overlap) * 0.005, 100.)
    i, j = linear_sum_assignment(cost)
    matched = compatible[i, j]
    return {"matched": int(matched.sum()), "max_confidence_error": float(difference[i, j][matched].max())
            if matched.any() else None, "passed": len(reference) == len(actual) == int(matched.sum())}


def product_metrics(images):
    products = defaultdict(list)
    for i, row in enumerate(images):
        group = row["group"].strip().casefold()
        key = ("group", group) if group else ("image", i)
        products[key].append(row)
    good = bad = false_reject = escape = correct = unknown = errors = 0
    for rows in products.values():
        labels = {row["category"] for row in rows}
        if labels == {"good"}:
            good += 1
        elif labels == {"bad"}:
            bad += 1
        else:
            unknown += 1
        states = {row["status"] for row in rows}
        if "ERROR" in states:
            errors += 1
            continue
        failed = "NG" in states
        false_reject += labels == {"good"} and failed
        escape += labels == {"bad"} and not failed
        correct += (labels == {"bad"} and failed) or (labels == {"good"} and not failed)
    times = [row["ms"] for row in images if row["ms"] is not None]
    return {"total": len(products), "good": good, "bad": bad, "correct": correct, "false_reject": false_reject,
            "escape": escape, "unknown": unknown, "errors": errors,
            "false_reject_rate": false_reject / good if good and not errors else None,
            "escape_rate": escape / bad if bad and not errors else None,
            "average_ms": sum(times) / len(times) if times else None}


def verified_source(model):
    path = Path(model["path"])
    if digest(path) != model["sha"]:
        raise StudioError("PyTorch 모델 파일의 해시가 변경되었습니다.")
    return path


def evaluate(folder, plan):
    record = plan["model"]
    if record.get("kind") == "marking":
        raise StudioError("레이저 마킹 모델은 마킹 검증에서 평가해 주세요.")
    source = verified_source(record)
    provider = plan.get("provider", "torch")
    if provider == "onnx":
        exported = record["export"]
        if not exported.get("passed") or digest(exported["path"]) != exported["sha"]:
            raise StudioError("대조 검증을 통과한 ONNX 파일이 필요합니다.")
        classes = exported["classes"]
        detector = OnnxDetector(exported["path"], classes, record["imgsz"])
    else:
        detector = TorchDetector(source, record["imgsz"])
        classes = detector.classes
    rules = Rules(**plan["rules"])
    rules.validate(classes)
    heldout = not plan.get("files")
    if heldout:
        manifest = manifest_for(record["dataset"], record["manifest_sha"])
        if manifest["config"]["names"] != classes:
            raise StudioError("모델과 시험 데이터셋의 클래스 순서가 다릅니다.")
        root = Path(record["dataset"])
        samples = [row for row in manifest["samples"] if row["split"] == "test"]
    else:
        root = Path()
        samples = [{"image": file, "name": Path(file).name, "category": "unknown", "capture_group": ""}
                   for file in plan["files"]]
    if not samples:
        raise StudioError("시험 이미지가 없습니다.")
    reference = TorchDetector(source, record["imgsz"]) if heldout and provider == "onnx" else None
    images = []
    preview_conf = min(0.01, rules.confidence / 2)
    for index, row in enumerate(samples, 1):
        stop_check(folder)
        file = root / row["image"]
        entry = {"path": str(file), "name": row["name"], "category": row["category"],
                 "group": row["capture_group"], "truth": [], "labels_available": heldout}
        try:
            image = image_load(file)
            height, width = image.shape[:2]
            if heldout:
                labels = parse_yolo((root / row["label"]).read_text(encoding="utf-8"), len(classes))
                entry["truth"] = [{"class_id": i, "name": classes[i],
                                   "box": [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]}
                                  for i, x, y, w, h in labels]
            entry.update(inspect(detector, image, rules, preview_conf))
            detected = [box for box in entry["detections"] if box["score"] > rules.confidence]
            pairs, missed = match(detected, entry["truth"]) if heldout else ({}, [])
            entry["missed"] = missed
            for i, box in enumerate(detected):
                box["kind"] = ("tp" if i in pairs else "fp") if heldout else "unverified"
            for box in entry["detections"]:
                box.setdefault("kind", "low")
            if reference is not None:
                expected = inspect(reference, image, rules)
                parity = compare_detections(expected["detections"], detected)
                entry["parity_passed"] = parity["passed"] and expected["status"] == entry["status"]
        except Exception as exc:
            logging.exception("시험 이미지 처리 실패 · %s", file)
            entry.update(status="ERROR", reasons=[str(exc)], detections=[], ms=None, missed=[])
        images.append(entry)
        emit(message=f"시험 이미지 {index}/{len(samples)} · {entry['status']}", epoch=index, epochs=len(samples))
    summary = product_metrics(images)
    rule_parity = None if reference is None else all(row.get("parity_passed") for row in images)
    qualified = (heldout and not summary["unknown"] and not summary["errors"] and bool(summary["good"] and summary["bad"])
                 and rule_parity is not False)
    test_metrics = None
    if heldout and not summary["errors"] and plan.get("object_metrics"):
        # Ultralytics evaluates the original PyTorch weights on the independent split.
        from ultralytics import YOLO

        stop_check(folder)
        model = YOLO(str(source), task="detect")
        test_metrics = metric_report(model.val(data=str(root / "data.yaml"), split="test", device="cpu",
                                               imgsz=record["imgsz"], workers=0, plots=True,
                                               project=str(folder), name="test_metrics"))
    report = {"summary": summary, "images": images, "qualified": qualified, "heldout": heldout,
              "object_metrics": test_metrics, "rules": asdict(rules), "classes": classes,
              "provider": provider, "model_sha": record["sha"], "manifest_sha": record["manifest_sha"],
              "onnx_sha": record["export"].get("sha") if provider == "onnx" else None,
              "rule_parity": rule_parity}
    write_json(folder / "검증.json", report)
    return {"report": str(folder / "검증.json"), **{k: v for k, v in report.items() if k != "images"}}


def export_onnx(folder, plan):
    from ultralytics import YOLO

    record = plan["model"]
    source = verified_source(record)
    manifest = manifest_for(record["dataset"], record["manifest_sha"])
    root = Path(record["dataset"])
    marking = record.get("kind") == "marking"
    if marking != (manifest.get("kind") == "marking"):
        raise StudioError("모델과 데이터셋의 검사 유형이 다릅니다.")
    split = "val" if marking else "test"
    samples = [row for row in manifest["samples"] if row["split"] == split]
    if not samples:
        raise StudioError("ONNX 대조에 사용할 검증 이미지가 필요합니다.")
    stop_check(folder)
    local = folder / "model.pt"
    shutil.copyfile(source, local)
    torch_detector = TorchDetector(local, record["imgsz"])
    model = YOLO(str(local), task="detect")
    if not model.model.end2end:
        raise StudioError("YOLO26 NMS-free 검출 가중치만 내보낼 수 있습니다.")
    onnx = Path(model.export(format="onnx", imgsz=record["imgsz"], batch=1, device="cpu", opset=17,
                             nms=False, simplify=False, dynamic=False, half=False))
    del model
    classes = torch_detector.classes
    if classes != manifest["config"]["names"]:
        raise StudioError("모델과 시험 데이터셋의 클래스 순서가 다릅니다.")
    onnx_detector = OnnxDetector(onnx, classes, record["imgsz"])
    comparisons = []
    for i, row in enumerate(samples, 1):
        stop_check(folder)
        image = image_load(root / row["image"])
        start = perf_counter()
        reference = [asdict(d) for d in torch_detector(image, 0.0001)]
        torch_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        actual = [asdict(d) for d in onnx_detector(image, 0.0001)]
        onnx_ms = (perf_counter() - start) * 1000
        comparisons.append({"name": row["name"], "reference": len(reference), "onnx": len(actual),
                            "torch_ms": torch_ms, "onnx_ms": onnx_ms, **compare_detections(reference, actual)})
        emit(message=f"ONNX 대조 {i}/{len(samples)}", epoch=i, epochs=len(samples))
    passed = all(row["passed"] for row in comparisons) and any(row["reference"] for row in comparisons)
    result = {"path": str(onnx), "sha": digest(onnx), "model_sha": record["sha"], "classes": classes,
              "imgsz": record["imgsz"], "passed": passed, "count": len(comparisons), "comparisons": comparisons,
              "manifest_sha": record["manifest_sha"], "split": split}
    write_json(folder / "ONNX-대조.json", result)
    local.unlink()
    return result


def import_model(folder, plan):
    path = folder / "가져온 모델.pt"
    shutil.copyfile(plan["source"], path)
    model = TorchDetector(path, 640)
    if not getattr(model.model.model, "end2end", False) or not model.model.model.yaml.get("yaml_file", "").startswith("yolo26"):
        raise StudioError("YOLO26 검출 모델만 등록할 수 있습니다.")
    metadata = model.model.model.yaml
    arch = "yolo26" + metadata.get("scale", "")
    return {"path": str(path), "name": Path(plan["source"]).stem, "arch": arch}


def system_info():
    import platform
    import torch
    import ultralytics
    import onnxruntime as ort

    cuda = torch.cuda.is_available()
    devices = []
    if cuda:
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            devices.append({"name": torch.cuda.get_device_name(i), "free": free // 2**20, "total": total // 2**20})
    return {"os": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "cuda": cuda, "cuda_version": torch.version.cuda,
            "devices": devices, "providers": ort.get_available_providers()}


def execute(folder, resume=False):
    folder = Path(folder).resolve()
    started = now()
    try:
        plan = read_json(folder / "plan.json")
        mode = plan["mode"]
        stop_check(folder)
        if mode == "info":
            values = system_info()
        else:
            torch = dependencies()
            stop_check(folder)
            if mode == "train":
                values = train(folder, plan, resume, torch)
            elif mode == "compare_train":
                from .comparison_train import train_comparison

                values = train_comparison(folder, plan, torch)
            elif mode == "compare_eval":
                from .comparison_eval import run_benchmark

                values = run_benchmark(folder, plan, torch)
            elif mode == "mark_evaluate":
                from .marking_eval import run_mark_evaluation

                values = run_mark_evaluation(folder, plan)
            elif mode == "view_export":
                from .view_export import export_job

                values = export_job(plan)
            else:
                values = {"evaluate": evaluate, "export": export_onnx, "import": import_model}[mode](folder, plan)
        stop_check(folder)
        result, code = {"state": "completed", **values}, 0
    except Stopped:
        result, code = {"state": "stopped", "message": "작업을 중지했습니다."}, 2
    except Exception as exc:
        logging.exception("작업 실행 실패")
        message = str(exc)
        if "out of memory" in message.lower():
            message = "메모리가 부족합니다. 배치 또는 이미지 크기를 줄여 주세요."
        elif isinstance(exc, ImportError):
            message = f"필수 패키지를 불러올 수 없습니다. 실행 환경을 확인해 주세요. · {exc}"
        else:
            message = f"작업 실패 · {exc}"
        result, code = {"state": "failed", "message": message}, 1
    write_json(folder / "result.json", {**result, "started": started, "finished": now()})
    emit(state=result["state"], message=result.get("message", "작업이 완료되었습니다."))
    return code


if __name__ == "__main__":
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(sys.argv[1]).resolve().parent / ".matplotlib"))
    sys.exit(execute(sys.argv[1], "--resume" in sys.argv[2:]))
