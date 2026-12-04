"""Verify a Windows gallery page switch against the active X-AnyLabeling window."""

import json
import os
import sys
from pathlib import Path
from time import monotonic, sleep

import psutil
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qs1_studio.annotations import session_image_path
from qs1_studio.annotator import AnnotationProcess
from qs1_studio.core import digest, read_json
from tests.test_gallery_selection import click_image, close_gallery, make_gallery, open_gallery


def main():
    root, executable = (Path(value).resolve() for value in sys.argv[1:3])
    root.mkdir(parents=True, exist_ok=False)
    catalog = make_gallery(root)
    catalog.set("annotator", str(executable))
    catalog.set_labels({1: "0 0.25 0.25 0.2 0.2\n"})
    originals = {row["id"]: (catalog.original(row), row["sha"]) for row in catalog.images()}
    app = QApplication([])
    assert app.platformName() == "windows"
    window = open_gallery(catalog)
    window.annotation_path.setText(str(executable))
    window.annotation_mode.setCurrentIndex(window.annotation_mode.findData("expert"))
    errors = []
    window.show_error = errors.append
    button = window.gallery_controls["label"]

    def open_selected(image_id):
        click_image(window, image_id)
        assert window.selected_ids == {image_id}
        QTest.mouseClick(button, Qt.LeftButton)
        deadline = monotonic() + 60
        while monotonic() < deadline and not errors:
            process = window.annotation_process
            if process is not None and not window.annotator_launching:
                meta = process.metadata
                if meta.get("active_image_verified") and meta.get("active_image_id") == image_id:
                    session = window.active_annotation_session
                    selected = session_image_path(session, image_id)
                    assert Path(meta["source_image_path"]) == originals[image_id][0]
                    assert Path(meta["active_image_path"]) == selected
                    assert selected.name in meta["window"]
                    assert [entry["id"] for entry in read_json(session / "session.json")["images"]] == [image_id]
                    return {"id": image_id, "file": str(selected), "title": meta["window"],
                            "pid": process.process.pid}
            app.processEvents()
            sleep(.05)
        raise AssertionError(f"X-AnyLabeling 활성 이미지 확인 실패: {image_id}, {errors}, {window.annotation_feedback.text()}")

    try:
        first = open_selected(1)
        annotation = Path(first["file"]).with_suffix(".json")
        initial_json = digest(annotation)
        assert read_json(annotation)["shapes"]
        window.raise_()
        window.activateWindow()
        AnnotationProcess._activate_window(int(window.winId()), {os.getpid()})
        QTest.qWaitForWindowActive(window)
        assert window.forward.isVisible() and window.forward.isEnabled()
        QTest.mouseClick(window.forward, Qt.LeftButton)
        app.processEvents()
        assert window.image_page == 1 and not window.selected_ids, (window.image_page, window.selected_ids,
                                                                      window.isActiveWindow())
        second = open_selected(41)
        assert first["pid"] == second["pid"]
        assert not Path(second["file"]).with_suffix(".json").exists()
        assert digest(annotation) == initial_json
        assert all(digest(path) == sha for path, sha in originals.values())
        result = {"platform": app.platformName(), "images": len(originals), "active_images": [first, second],
                  "prior_annotation_unchanged": True, "originals_unchanged": True}
        (root / "검증 결과.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))
    finally:
        window.annotation_monitor.stop()
        if window.annotation_process is not None and not window.annotation_process.metadata.get("attached"):
            process = window.annotation_process.process
            try:
                owned = process.children(recursive=True) + [process]
            except psutil.NoSuchProcess:
                owned = []
            for child in owned:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(owned, timeout=8)
        close_gallery(window)


if __name__ == "__main__":
    main()
