"""Run the real marking training, ONNX export and validation in an isolated workspace."""
import argparse
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from qs1_studio.core import StudioError, atomic_write, digest, png
from qs1_studio.datasets import import_labels
from qs1_studio.inspection import approve
from qs1_studio.jobs import job_result, plan_job, plan_model, result_model
from qs1_studio.marking import CHALLENGES, MarkPolicy, mark_policy_key
from qs1_studio.marking_data import build_mark_dataset
from qs1_studio.store import Catalog
from qs1_studio.worker import execute


def smoke(root, weights, device, epochs):
    root = Path(mkdtemp(prefix="마킹-", dir=root))
    catalog = Catalog(root / "시험 Studio")
    inputs = root / "입력"
    policy = MarkPolicy(roi=(.25, .10, .75, .95), valid_region=(.28, .12, .70, .62),
                        confidence=.01, review_floor=.001)
    catalog.set(mark_policy_key("QS1"), policy.config())
    for index in range(80):
        rng = np.random.default_rng(index)
        coarse = rng.integers(60, 150, (10, 12), dtype=np.uint8)
        frame = cv2.cvtColor(cv2.resize(coarse, (256, 192)), cv2.COLOR_GRAY2BGR)
        present = index % 2 == 0
        text = f"P01{28 + (index // 2) % 3}" if present else ""
        case = ["", *list(CHALLENGES)[:-1]][(index // 2) % 5]
        if not present and case in {"low_contrast", "partial"}:
            case = ""
        wrong = present and index % 10 == 0
        x, y = (164, 105) if wrong else (75, 100)
        visible = text[:3] if case == "partial" and not wrong else text
        if case == "reflection":
            cv2.ellipse(frame, (x+29, y-10), (34, 12), -16, 0, 360, (204, 210, 218), -1)
        if case == "scratch":
            for dx in (0, 8, 14, 22, 34, 49):
                cv2.line(frame, (x+dx, y+1), (x+dx+5, y-12), (63, 64, 67), 1, cv2.LINE_AA)
        if present:
            cv2.rectangle(frame, (x-3, y-22), (x+72, y+4), (185, 185, 185), -1)
            ink = (172, 172, 172) if case == "low_contrast" and not wrong else (33, 33, 33)
            cv2.putText(frame, visible, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .52, ink, 1, cv2.LINE_AA)
            if case == "reflection":
                glare = frame.copy()
                cv2.ellipse(glare, (x+35, y-9), (15, 8), -16, 0, 360, (230, 232, 236), -1)
                cv2.addWeighted(glare, .45, frame, .55, 0, frame)
        if (index // 2) % 2:
            cv2.circle(frame, (100, 155), 8, (37, 39, 42), -1)
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        source = inputs / f"샘플-{index:03}.png"
        atomic_write(source, png(frame))
        catalog.import_image(source, ["good", "bad"][(index // 2) % 2], "QS1", product_id=f"시편-{index}",
                             mark_status="present" if present else "absent", mark_text=text,
                             mark_cases="wrong_position" if wrong else case)
        if present:
            # TXT uses combined annotation class IDs. Appearance class 0 stays outside this dataset.
            width = cv2.getTextSize(visible, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)[0][0]
            atomic_write(inputs / f"{source.stem}.txt",
                         f"1 {1-(y-6)/192} {(x+width/2)/256} {20/192} {(width+4)/256}\n".encode())
    summary = import_labels(catalog, inputs, "yolo")
    assert summary["updated"] == 40 and not summary["errors"], summary
    dataset = build_mark_dataset(catalog, "QS1", policy, (60, 20, 20))
    training = root / "학습"
    plan_job(training, "train", options={"arch": "yolo26n", "weights": str(weights.resolve()), "kind": "marking",
             "catalog": str(catalog.root), "dataset": str(dataset), "manifest_sha": digest(dataset / "manifest.json"),
             "epochs": epochs, "batch": 8, "imgsz": 256, "lr": .001, "device": device, "patience": 0, "seed": 42})
    assert execute(training) == 0, job_result(training)
    model_id = result_model(catalog, training)
    export = root / "내보내기"
    plan_job(export, "export", model=plan_model(catalog, model_id))
    assert execute(export) == 0, job_result(export)
    catalog.update_evidence(model_id, "export", job_result(export))
    validation = root / "검증"
    plan_job(validation, "mark_evaluate", catalog=str(catalog.root), model_id=model_id, split="val",
             policy=policy.config(), minimum_recall=.95)
    assert execute(validation) == 0, job_result(validation)
    test = root / "독립 시험"
    plan_job(test, "mark_evaluate", catalog=str(catalog.root), model_id=model_id, split="test")
    assert execute(test) == 0, job_result(test)
    result = job_result(test)
    if not result["qualified"]:
        try:
            approve(catalog, model_id)
        except StudioError:
            pass
        else:
            raise AssertionError("독립 시험 기준을 통과하지 못한 모델이 승인되었습니다.")
    print(root, model_id, result["metrics"], "승인 기준 충족", result["qualified"],
          {k: v["count"] for k, v in result["cases"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--weights", required=True, type=Path)
    cli.add_argument("--device", default="auto")
    cli.add_argument("--epochs", default=1, type=int)
    args = cli.parse_args()
    smoke(args.root, args.weights, args.device, args.epochs)
