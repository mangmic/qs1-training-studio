"""Exercise the comparison pipeline with synthetic images on the local Windows PC."""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from qs1_studio.comparison_data import model_records, prepare_experiment
from qs1_studio.core import png, read_json
from qs1_studio.datasets import build_dataset, yolo_text
from qs1_studio.jobs import job_result, plan_job
from qs1_studio.store import Catalog


def fixtures(catalog, root, count=100):
    root.mkdir()
    catalog.set_classes(["표면 결함"])
    rng = np.random.default_rng(2611)
    for i in range(count):
        image = rng.integers(25, 110, (128, 160, 3), dtype=np.uint8)
        for radius in range(5, 23):
            x, y = map(int, rng.integers((0, 0), (160, 128)))
            color = tuple(map(int, rng.integers(20, 160, 3)))
            cv2.circle(image, (x, y), radius, color, -1)
        bad = i % 4 == 0
        x, y = map(int, rng.integers((30, 28), (94, 70)))
        path = root / f"제품-{i:03}.png"
        if bad:
            cv2.rectangle(image, (x, y), (x + 34, y + 28), (222, 245, 255), -1)
        path.write_bytes(png(image))
        assert catalog.import_image(path, "bad" if bad else "good", "합성", "정면", f"촬영-{i}",
                                    product_id=f"제품-{i}", defect_category="표면 결함" if bad else "")
        row = catalog.images(search=path.name)[0]
        if bad:
            catalog.set_labels({row["id"]: yolo_text([(0, (x+17)/160, (y+14)/128, 34/160, 28/128)])})
        else:
            catalog.verify_background([row["id"]])
    return build_dataset(catalog)


def run(job, root):
    config = root / "ultralytics" / "Ultralytics"
    config.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "YOLO_CONFIG_DIR": str(config.parent)}
    with (job / "worker.log").open("wb") as log:
        process = subprocess.run([sys.executable, "-u", "-m", "qs1_studio.worker", str(job)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env, timeout=900)
    result = job_result(job)
    assert process.returncode == 0 and result["state"] == "completed", (job, result)
    return result


def main():
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True)
    catalog = Catalog(root / "자료")
    master = fixtures(catalog, root / "이미지")
    device = sys.argv[4] if len(sys.argv) > 4 else "0"
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    experiment = prepare_experiment(catalog, {"master": str(master), "arch": "yolo26n", "device": device,
                  "weights": str(Path(sys.argv[2]).resolve()), "cls_weights": str(Path(sys.argv[3]).resolve()),
                  "epochs": epochs, "imgsz": 224, "batch": 8, "cls_epochs": 5, "cls_imgsz": 128, "cls_batch": 8,
                  "ratio": 100, "seed": 42, "roi": [.1, .1, .9, .9], "lr": .001})
    run(plan_job(root / "학습", "compare_train", experiment=str(experiment), selection="all", ratio=100), root)
    models = model_records(experiment)
    detection = [row for row in models.values() if row["task"] == "detect"]
    assert len(detection) == 4 and len({row["initial_sha"] for row in detection}) == 1
    assert len({row["counts"]["epoch_images"] for row in detection}) == 1
    val = run(plan_job(experiment / "evaluations" / "검증", "compare_eval", experiment=str(experiment),
                       split="val", thresholds={"detection": .25}, device="cpu",
                       hybrid_ratio=100, primary="B-100"), root)["report"]
    test = run(plan_job(experiment / "evaluations" / "시험", "compare_eval", experiment=str(experiment),
                        split="test", validation=val), root)["report"]
    result = read_json(test)
    assert len(result["results"]) == 7
    assert len({tuple(row["sha"] for row in report["images"]) for report in result["results"].values()}) == 1
    assert result["spec"]["variants"]["C-or"]["detector"] == "B-100"
    assert not catalog.models() and catalog.setting("production") is None
    print(json.dumps({"experiment": str(experiment), "validation": val, "test": test,
                      "results": {key: report["handled"]["matrix"] for key, report in result["results"].items()}},
                     ensure_ascii=True))


if __name__ == "__main__":
    main()
