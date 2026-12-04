"""Run one real local YOLO26 epoch from a partially completed isolated catalog."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from qs1_studio.core import digest, read_json
from qs1_studio.datasets import build_dataset, verify_dataset
from qs1_studio.jobs import plan_job
from qs1_studio.store import Catalog
from tests.smoke_pipeline import run, synthetic


def main():
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    catalog = Catalog(root / "스튜디오")
    synthetic(catalog, root)
    for i in range(12):
        path = root / f"미완료 {i}.bmp"
        frame = np.random.default_rng(303+i).integers(0, 255, (128, 160, 3), dtype=np.uint8)
        path.write_bytes(cv2.imencode(".bmp", frame)[1].tobytes())
        assert catalog.import_image(path, "unknown", "합성", "정면")
    pending = [row for row in catalog.images() if row["category"] == "unknown"]
    catalog.set_label_errors({pending[0]["id"]: "잘못된 라벨 좌표"})
    dataset = build_dataset(catalog, scope="ready")
    manifest = verify_dataset(dataset)
    assert len(manifest["selected_image_ids"]) == 60
    assert len(manifest["preparation"]["excluded"]) == 12
    assert all(row["annotation_revision"] for row in manifest["samples"])
    old = digest(dataset / "manifest.json")
    catalog.patch_images([pending[1]["id"]], {"category": "good"})
    catalog.verify_background([pending[1]["id"]])
    assert digest(dataset / "manifest.json") == old
    weights = Path(sys.argv[2]).resolve(strict=True)
    job = plan_job(root / "학습", "train", options={
        "arch": "yolo26n", "name": "부분 데이터셋 검증", "dataset": str(dataset), "manifest_sha": old,
        "weights": str(weights), "epochs": 1, "batch": 8, "imgsz": 128, "lr": .001,
        "device": "cpu", "patience": 0, "seed": 42})
    result = run(job)
    assert Path(result["best"]).is_file()
    print(json.dumps({"registered": 72, "selected": 60, "excluded": 12, "counts": manifest["counts"],
                      "device": result["parameters"]["device_used"], "epochs": 1, "weights": result["best"],
                      "dataset": str(dataset), "worker_log": str(job / "worker.log")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
