"""Job plans and persisted worker results."""
import json
from pathlib import Path

from .core import StudioError, digest, read_json, write_json
from .store import now


class Stopped(Exception):
    pass


def emit(**event):
    print("@QS1@" + json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def stop_check(folder):
    if (folder / "stop").exists():
        raise Stopped


def plan_job(folder, mode, **params):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    plan = {"mode": mode, "created": now(), **params}
    write_json(folder / "plan.json", plan)
    return folder


def job_result(folder):
    path = Path(folder) / "result.json"
    return read_json(path) if path.exists() else None


def recoverable(root):
    root = Path(root)
    if not root.exists():
        return []
    jobs = []
    for file in root.glob("*/plan.json"):
        plan = read_json(file)
        result = job_result(file.parent)
        if plan["mode"] == "train" and (file.parent / "recovery.pt").is_file():
            if not result or result["state"] in {"stopped", "failed"}:
                jobs.append((file.parent, plan))
    return sorted(jobs, key=lambda item: item[1]["created"], reverse=True)


def result_model(catalog, folder):
    info = job_result(folder)
    if not info or info["state"] != "completed" or "best" not in info:
        raise StudioError("학습 및 검증을 완료한 모델만 저장할 수 있습니다.")
    if info.get("best_sha") and digest(info["best"]) != info["best_sha"]:
        raise StudioError("학습 결과의 best.pt 파일이 변경되었습니다.")
    return catalog.register_model(info["best"], info["name"], info["arch"], info["version"], folder,
                                  info["parameters"], info["metrics"],
                                  kind=info["parameters"].get("kind", "appearance"))


def model_source(model):
    path = Path(model["path"])
    if digest(path) != model["sha"]:
        raise StudioError("등록된 PyTorch 모델 파일이 변경되었습니다.")
    return path


def plan_model(catalog, model_id):
    model = catalog.model(model_id)
    params = json.loads(model["parameters"])
    return {"path": str(model_source(model)), "sha": model["sha"], "id": model_id, "arch": model["arch"],
            "dataset": params.get("dataset"), "manifest_sha": params.get("manifest_sha"),
            "imgsz": params.get("imgsz", 640), "export": json.loads(model["export"]),
            "kind": model["kind"]}
