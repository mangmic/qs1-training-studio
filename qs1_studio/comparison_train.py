"""Train comparison stages in order and keep their checkpoints outside the production registry."""
import gc
import os
from pathlib import Path
from uuid import uuid4

from .comparison_data import (AUGMENT, assert_unexposed, check_derived, derived_dataset, detection_schedule,
                              master_rows, model_records, record_path, stage_name, training_stages)
from .core import StudioError, digest, read_json, write_json
from .jobs import emit, stop_check
from .store import Catalog


def experiment_data(path):
    experiment = Path(path).resolve()
    catalog = Catalog(experiment.parent.parent)
    if experiment.parent != catalog.root / "비교 시험":
        raise StudioError("비교 실험의 저장 위치가 올바르지 않습니다.")
    config = read_json(experiment / "experiment.json")
    config["experiment_sha"] = digest(experiment / "experiment.json")
    manifest = master_rows(config["master"], config["master_sha"])
    return experiment, catalog, config, manifest


def initialization(experiment, config, stage):
    from ultralytics.utils.downloads import attempt_download_asset

    from .worker import checkpoint

    classify = stage == "C"
    key = "classifier" if classify else "detector"
    folder = experiment / "initial"
    folder.mkdir(exist_ok=True)
    local = folder / f"{key}.pt"
    registration = folder / f"{key}.json"
    if registration.exists():
        if digest(local) != read_json(registration)["sha"]:
            raise StudioError("비교 초기 가중치가 변경되었습니다.")
        return local
    source = config.get("cls_weights" if classify else "weights")
    if not source:
        name = config["arch"] + ("-cls" if classify else "") + ".pt"
        cache = Path(os.environ.get("QS1_WEIGHTS_DIR", experiment.parent / "가중치"))
        cache.mkdir(parents=True, exist_ok=True)
        source = attempt_download_asset(cache / name)
    if not Path(source).is_file():
        raise StudioError(f"초기 가중치를 구할 수 없습니다. · {source}")
    checkpoint(Path(source), local)
    write_json(registration, {"sha": digest(local)})
    return local


def train_comparison(job, plan, torch):
    from .worker import fit_model

    experiment, catalog, config, manifest = experiment_data(plan["experiment"])
    if (experiment / "frozen.json").exists():
        raise StudioError("독립 시험 설정을 고정한 실험은 학습을 변경할 수 없습니다.")
    assert_unexposed(catalog, experiment, manifest["samples"])
    mode, ratio = plan["selection"], plan["ratio"]
    stages = training_stages(mode, ratio, config["ratios"])
    detector = f"B-{ratio}" if ratio else "A"
    records = model_records(experiment)
    for stage in records:
        verified_model(experiment, stage, config)
    if mode == "C" and detector not in records:
        raise StudioError("하이브리드가 사용할 혼합 검출기 또는 0% 기준 검출기를 먼저 학습해 주세요.")
    for stage in stages:
        if stage != "C" and stage not in records:
            stage_ratio = 0 if stage == "A" else int(stage.split("-")[1])
            detection_schedule(manifest, stage_ratio, max(config["ratios"]), config["seed"])
    if config["device"] == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = config["device"]
    device_file = experiment / "training-device.json"
    if device_file.exists() and read_json(device_file)["device"] != device:
        raise StudioError("이 실험을 시작한 학습 장치에서 이어서 실행해 주세요.")
    write_json(device_file, {"device": device})
    for stage in stages:
        stop_check(job)
        if stage in records:
            emit(stage=stage, stage_state="완료", message=f"{stage_name(stage)} · 저장된 모델 사용")
            continue
        task = "classify" if stage == "C" else "detect"
        cls = task == "classify"
        weight = initialization(experiment, config, stage)
        folder = record_path(experiment, stage).parent
        folder.mkdir(exist_ok=True)
        attempts = sorted(folder.glob("attempt-*"), key=lambda path: path.stat().st_mtime, reverse=True)
        attempt = None
        for path in attempts:
            marker = path / "recovery.json"
            if (path / "recovery.pt").is_file() and marker.is_file():
                progress = read_json(marker)
                if progress["epoch"] < progress["epochs"]:
                    attempt = path
                    break
        resumed = attempt is not None
        if not resumed:
            attempt = folder / ("attempt-" + uuid4().hex[:10])
            attempt.mkdir()
        opts = {"arch": config["arch"], "weights": str(weight), "epochs": config["cls_epochs" if cls else "epochs"],
                "batch": config["cls_batch" if cls else "batch"], "imgsz": config["cls_imgsz" if cls else "imgsz"],
                "lr": config["lr"], "device": device, "patience": 0, "seed": config["seed"],
                "optimizer": config.get("optimizer", "AdamW"),
                "augmentation": {"scale": 0.0, "fliplr": 0.0, "flipud": 0.0, "auto_augment": None, "erasing": 0.0}
                if cls else {**AUGMENT, **config.get("augmentation", {})}}
        emit(stage=stage, stage_state="학습 중", message=f"{stage_name(stage)} · {'체크포인트에서 재개' if resumed else '준비 중'}")
        try:
            data, counts = (check_derived(attempt) if resumed else
                            derived_dataset(attempt, config, manifest, stage, check=lambda: stop_check(job)))
            if opts["batch"] > counts["epoch_images"]:
                raise StudioError(f"고정 배치가 한 에폭의 이미지 수 {counts['epoch_images']}보다 큽니다.")
            fitted = fit_model(attempt, opts, resumed, torch, data, config["version"], task=task, stage=stage,
                               control_folder=job)
            if (fitted["loader_images"] != counts["epoch_images"] or fitted["parameters"]["batch_used"] != opts["batch"]
                    or fitted["epoch"] != opts["epochs"]):
                raise StudioError("실제 학습 예산이 계획과 다릅니다. 데이터와 고정 배치 크기를 확인해 주세요.")
            fitted.update(task=task, stage=stage, counts=counts, initial_sha=digest(weight),
                          master_sha=config["master_sha"], experiment_sha=config["experiment_sha"])
            write_json(record_path(experiment, stage), fitted)
        finally:
            gc.collect()
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        emit(stage=stage, stage_state="완료", message=f"{stage_name(stage)} · 학습 완료")
    return {"experiment": str(experiment), "stages": stages}


def verified_model(experiment, stage, config):
    row = read_json(record_path(experiment, stage))
    path = Path(row["best"]).resolve()
    if (row["stage"] != stage or row["master_sha"] != config["master_sha"]
            or row["experiment_sha"] != config["experiment_sha"]
            or not path.is_relative_to(Path(experiment) / stage) or digest(path) != row["best_sha"]):
        raise StudioError("비교 모델의 초기 기록 또는 모델 파일이 변경되었습니다.")
    return row
