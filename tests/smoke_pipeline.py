"""Train and validate a real YOLO26 model on synthetic local test images."""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from qs1_studio.core import digest, png, read_json
from qs1_studio.datasets import build_dataset, import_labels
from qs1_studio.jobs import job_result, plan_job, plan_model, result_model
from qs1_studio.inspection import QS1Inspector, activate, approve, export_bundle
from qs1_studio.store import Catalog


def run(folder):
    with (folder / "worker.log").open("ab") as log:
        subprocess.run([sys.executable, "-u", "-m", "qs1_studio.worker", str(folder)], check=True,
                       stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return job_result(folder)


def synthetic(catalog, root):
    samples, labels = root / "합성 이미지", root / "정답 라벨"
    samples.mkdir()
    labels.mkdir()
    rng = np.random.default_rng(2611)
    catalog.set_classes(["표면불량"])
    for i in range(60):
        image = rng.integers(25, 115, (128, 160, 3), dtype=np.uint8)
        for j in range(14):
            x, y = map(int, rng.integers((0, 0), (160, 128)))
            color = tuple(map(int, rng.integers(20, 165, 3)))
            cv2.circle(image, (x, y), 6 + j, color, -1)
        x, y = map(int, rng.integers((20, 20), (99, 73)))
        bad = i % 3 != 0
        file = samples / f"제품_{i:03}.png"
        if bad:
            cv2.rectangle(image, (x, y), (x + 34, y + 28), (225, 240, 254), -1)
            (labels / (file.stem + ".txt")).write_text(f"0 {(x+17)/160} {(y+14)/128} {34/160} {28/128}\n")
        file.write_bytes(png(image))
        assert catalog.import_image(file, "bad" if bad else "good", "합성", "정면", f"제품-{i}")
    catalog.verify_background([row["id"] for row in catalog.images("good")])
    report = import_labels(catalog, labels, "yolo")
    assert report == {"updated": 40, "missing": 0, "errors": []}, report
    return build_dataset(catalog)


def main():
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    catalog = Catalog(root / "한글 Studio")
    weights = str(Path(sys.argv[2]).resolve())
    device = sys.argv[3] if len(sys.argv) > 3 else "auto"
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    dataset = synthetic(catalog, root)
    training = plan_job(root / "학습", "train", options={"arch": "yolo26n", "name": "합성 데이터 스모크",
                        "dataset": str(dataset), "manifest_sha": digest(dataset / "manifest.json"), "weights": weights,
                        "epochs": epochs, "batch": 8, "imgsz": 224, "lr": 0.001, "device": device,
                        "patience": 0, "seed": 42})
    trained = run(training)
    model_id = result_model(catalog, training)
    export = run(plan_job(root / "내보내기", "export", model=plan_model(catalog, model_id)))
    assert export["passed"], export
    catalog.update_evidence(model_id, "export", export)
    tested = run(plan_job(root / "검증", "evaluate", model=plan_model(catalog, model_id),
                          provider="onnx", files=[], object_metrics=True,
                          rules={"reject": ["표면불량"], "confidence": 0.05}))
    assert tested["qualified"] and tested["summary"]["total"] >= 2, tested
    catalog.update_evidence(model_id, "test", tested)
    approve(catalog, model_id)
    assert catalog.setting("production") is None
    activate(catalog, model_id)
    bundle = export_bundle(catalog, model_id, root)
    samples = read_json(tested["report"])["images"]
    for inspector in (QS1Inspector(catalog.root, recipe=None),
                      QS1Inspector(root / "배포 검사 이력", bundle=bundle, recipe=None)):
        assert all(inspector.simulate(row["path"])["status"] == row["status"] for row in samples)
        assert inspector.run(camera_error="시뮬레이션")["status"] == "ERROR"
    print(json.dumps({"training": trained["metrics"], "device": trained["parameters"]["device_used"],
                      "weights": trained["best"], "onnx_matches": export["count"], "test": tested["summary"]},
                     ensure_ascii=True))


if __name__ == "__main__":
    main()
