"""Windows integration test against an existing X-AnyLabeling executable."""
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import psutil

from qs1_studio.annotations import prepare_session, sync_session
from qs1_studio.annotator import child_environment, launch
from qs1_studio.core import digest, read_json
from qs1_studio.store import Catalog
from tests.smoke_pipeline import synthetic


def main():
    root, executable = map(lambda value: Path(value).resolve(), sys.argv[1:3])
    root.mkdir(parents=True, exist_ok=False)
    catalog = Catalog(root / "Studio 자료")
    catalog.set_classes(["표면불량"])
    for name, level, quality in (("결함 제품.bmp", 60, "bad"), ("정상 제품.bmp", 100, "good")):
        image = np.full((150, 190, 3), level, dtype=np.uint8)
        cv2.rectangle(image, (32, 30), (130, 102), (220, 184, 145), -1)
        if quality == "bad":
            strip = np.full((18, 56, 3), level, dtype=np.uint8)
            cv2.putText(strip, "P0128", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (220, 220, 220), 1)
            image[42:98, 148:166] = cv2.rotate(strip, cv2.ROTATE_90_CLOCKWISE)
        file = root / name
        file.write_bytes(cv2.imencode(".bmp", image)[1].tobytes())
        assert catalog.import_image(file, quality, "검증 제품")
    rows = catalog.images()
    assert len(rows) == 2
    catalog.verify_background([row["id"] for row in rows if row["category"] == "good"])
    session = prepare_session(catalog, catalog.images())
    work = session / "작업 이미지"
    started = launch(catalog, executable, work)
    try:
        deadline = monotonic() + 28
        while monotonic() < deadline:
            event, message = started.poll()
            if event == "exit":
                raise RuntimeError(message)
            if event in {"window", "image"} and started.first_image:
                assert ".bmp" in message and ("[1/2]" in message or "[2/2]" in message), message
                print(f"Window and selected images: {message}", flush=True)
                break
            sleep(.3)
        else:
            raise RuntimeError("No annotation window observed.")
    finally:
        children = started.process.children(recursive=True)
        for proc in [*children, started.process]:
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                continue
        psutil.wait_procs([*children, started.process], timeout=8)
        started.poll()

    entry = next(item for item in read_json(session / "session.json")["images"] if item["category"] == "bad")
    labels, results = root / "변환 입력", root / "변환 결과"
    labels.mkdir()
    results.mkdir()
    (labels / Path(entry["file"]).with_suffix(".txt")).write_text(
        "0 .43 .44 .52 .48\n1 .8263157895 .4666666667 .0947368421 .3733333333\n", encoding="utf-8")
    classes = root / "Studio 자료" / "X-AnyLabeling" / "classes.txt"
    name = Path(entry["file"]).with_suffix(".json")
    run = subprocess.run([str(executable), "convert", "--task", "yolo2xlabel", "--mode", "detect",
                          "--images", str(work), "--labels", str(labels), "--classes", str(classes),
                          "--output", str(results)], cwd=executable.parent, env=child_environment(),
                         capture_output=True, timeout=40)
    logs = run.stdout + run.stderr
    (root / "converter.log").write_bytes(logs)
    if run.returncode and b"UnicodeEncodeError" not in logs:
        raise RuntimeError(f"Conversion exited {run.returncode}")
    source = results / name
    assert source.is_file() and {item["label"] for item in read_json(source)["shapes"]} == {"표면불량", "laser_mark"}
    shutil.copyfile(source, work / name)
    report = sync_session(catalog, session)
    assert report == {"updated": 1, "errors": [], "total": 2, "complete": 1, "normal": 1,
                      "pending": 0, "invalid": 0, "mark_ready": 1}, report
    for row in catalog.images():
        assert digest(catalog.original(row)) == row["sha"]
    dataset = synthetic(catalog, root)
    frozen = read_json(dataset / "manifest.json")
    assert sum(frozen["counts"].values()) == 62
    assert any(row["name"] == "결함 제품.bmp" and row["annotation_status"] == "boxes" for row in frozen["samples"])
    assert frozen["config"]["names"] == ["표면불량"]
    print(f"X-AnyLabeling JSON synchronized; verified BMPs included in dataset {dataset}.", flush=True)


if __name__ == "__main__":
    main()
