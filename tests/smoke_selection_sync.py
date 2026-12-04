"""End-to-end image selection/switch smoke test against X-AnyLabeling on Windows."""
import json
import os
import sys
import time
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import psutil

from qs1_studio.annotator import launch
from qs1_studio.annotations import prepare_session, session_image_path, sync_session
from qs1_studio.core import digest, read_json
from qs1_studio.store import Catalog


def main():
    root, executable = map(lambda value: Path(value).resolve(), sys.argv[1:3])
    root.mkdir(parents=True, exist_ok=False)
    catalog = Catalog(root / "Studio 자료")
    catalog.set_classes(["납볼", "스크래치"])
    source = root / "원본 이미지"
    source.mkdir()
    cases = [("A", "동일.bmp", 45), ("B", "동일.bmp", 105), ("한글 폴더", "검사 이미지.bmp", 160)]
    for index, (folder, filename, brightness) in enumerate(cases):
        directory = source / folder
        directory.mkdir(exist_ok=True)
        image = np.full((180, 260, 3), brightness, dtype=np.uint8)
        cv2.rectangle(image, (30, 24), (215, 150), (210, 190, 155), -1)
        path = directory / filename
        path.write_bytes(cv2.imencode(".bmp", image)[1].tobytes())
        assert catalog.import_image(path, "bad", "선택 검증", product_id=f"선택-{index}")
    rows = catalog.images()
    assert len(rows) == 3
    catalog.set_labels({rows[0]["id"]: "0 0.46 0.48 0.70 0.60\n"})
    rows = catalog.images()
    original_sha = {row["id"]: digest(catalog.original(row)) for row in rows}
    session = prepare_session(catalog, rows, reuse=True)
    files = {row["id"]: session_image_path(session, row["id"]) for row in rows}
    first_json = files[rows[0]["id"]].with_suffix(".json")
    second_json = files[rows[1]["id"]].with_suffix(".json")
    chosen_session = prepare_session(catalog, [rows[2]], reuse=True)
    chosen_path = session_image_path(chosen_session, rows[2]["id"])
    assert chosen_path.parent != files[rows[2]["id"]].parent
    assert first_json.is_file() and read_json(first_json)["shapes"]
    assert not second_json.exists()

    process = launch(catalog, executable, session / "작업 이미지", active_image=files[rows[0]["id"]],
                     active_image_id=rows[0]["id"], source_image_path=catalog.original(rows[0]))
    try:
        deadline = monotonic() + 45
        while monotonic() < deadline:
            event, message = process.poll()
            if event == "exit":
                raise RuntimeError(message)
            if process.metadata.get("active_image_verified"):
                break
            sleep(.2)
        else:
            raise RuntimeError(f"Selected image did not become active: {process.metadata}")
        assert process.metadata["active_image_id"] == rows[0]["id"]
        assert Path(process.metadata["active_image_path"]) == files[rows[0]["id"]]
        # Optional gate lets an operator inspect the isolated X-AnyLabeling
        # window before the automated persistent-session switch sequence.
        resume_file = os.environ.get("QS1_SMOKE_RESUME_FILE")
        if resume_file:
            deadline = monotonic() + 180
            while not Path(resume_file).exists() and monotonic() < deadline:
                sleep(.1)
            if not Path(resume_file).exists():
                raise TimeoutError("GUI smoke resume signal was not received")
        opened = []
        old = session
        for row, target_session, path in ((rows[2], chosen_session, chosen_path),
                                          (rows[1], session, files[rows[1]["id"]]),
                                          (rows[0], session, files[rows[0]["id"]])):
            title = process.open_image(path, image_id=row["id"], source_path=catalog.original(row),
                                       before_switch=lambda: sync_session(catalog, old))
            opened.append({"id": row["id"], "path": str(path), "title": title,
                           "pid": process.process.pid, "verified": process.metadata["active_image_verified"]})
            assert process.metadata["active_image_id"] == row["id"]
            assert Path(process.metadata["active_image_path"]) == path
            assert path.name in title
            old = target_session
        assert process.process.poll() is None, "X-AnyLabeling restarted during switching"
        assert not second_json.exists(), "Switching an untouched image created an empty annotation"
        assert read_json(first_json)["shapes"]
        assert all(digest(catalog.original(row)) == original_sha[row["id"]] for row in rows)
        report = {"result": "PASS", "switches": opened, "same_pid": process.process.pid,
                  "annotated_json_preserved": True, "untouched_json_absent": True,
                  "original_images_unchanged": True, "cross_session": True}
        (root / "GUI 검증 결과.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
    finally:
        children = process.process.children(recursive=True)
        for child in [*children, process.process]:
            try:
                child.terminate()
            except psutil.Error:
                pass
        psutil.wait_procs([*children, process.process], timeout=8)


if __name__ == "__main__":
    main()
