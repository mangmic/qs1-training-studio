"""Verify native Windows collection switching with the installed X-AnyLabeling 4.1.1."""
import os
import shutil
import sys
from pathlib import Path
from time import monotonic

import psutil
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from qs1_studio.annotator import AnnotationProcess
from qs1_studio.core import digest, read_json, write_json
from qs1_studio.datasets import dataset_readiness
from qs1_studio.label_review import is_legacy_proposal
from qs1_studio.store import Catalog
from tests.test_fixed_roi import picture
from tests.test_gallery_selection import click_gallery_menu, click_image, close_gallery, open_gallery


def main():
    root, executable, samples = (Path(value).resolve() for value in sys.argv[1:4])
    collections_only = "--collections-only" in sys.argv[4:]
    root.mkdir(parents=True, exist_ok=collections_only)
    catalog = Catalog(root / "카탈로그")
    catalog.set("annotator", str(executable))
    if not catalog.images():
        catalog.set_classes(["납볼", "스크래치", "이물", "찍힘"])
        copies = root / "격리 입력"
        copies.mkdir()
        actual = sorted(samples.glob("*.bmp"))[:5]
        assert len(actual) == 5
        for index in range(1, 85):
            stem = "시편" if index <= 60 else "등록"
            path = copies / f"{index:03}-{stem}.bmp"
            if index <= 5:
                shutil.copyfile(actual[index - 1], path)
            else:
                path.write_bytes(picture(6000 + index))
            assert catalog.import_image(path, "bad", "다중 선택 검증")
        catalog.set_labels({1: "0 0.4 0.5 0.05 0.05\n"})
    originals = {row["id"]: (catalog.original(row), row["sha"]) for row in catalog.images()}
    assert len(originals) == 84
    print(f"Registered {len(originals)} images", flush=True)
    app = QApplication([])
    assert app.platformName() == "windows"
    window = open_gallery(catalog)
    window.showMaximized()
    window.annotation_path.setText(str(executable))
    window.annotation_mode.setCurrentIndex(window.annotation_mode.findData("expert"))
    errors, reports, cases = [], [], []
    window.show_error = errors.append
    window.show_report = lambda *report: reports.append(report)

    def wait(predicate, title, timeout=360):
        deadline = monotonic() + timeout
        while monotonic() < deadline and not errors:
            if predicate():
                return
            QTest.qWait(40)
        raise AssertionError(f"{title} · {errors} · {window.annotation_feedback.text()}")

    def bring_studio():
        window.raise_()
        window.activateWindow()
        AnnotationProcess._activate_window(int(window.winId()), {os.getpid()})
        QTest.qWaitForWindowActive(window)

    def annotate(ids, active):
        assert window.selected_ids == ids, (window.selected_ids, ids)
        assert window.active_gallery_id(ids) == active, window.active_gallery_id(ids)
        first_id = min(ids)
        print(f"Opening {len(ids)} images, QS1 active={active}, expected first={first_id}", flush=True)
        QTest.mouseClick(window.gallery_controls["label"], Qt.LeftButton)
        wait(lambda: not window.annotator_launching and window.annotation_process
             and window.annotation_process.metadata.get("active_image_id") == first_id,
             f"{len(ids)}장 X-AnyLabeling 열기")
        meta = window.annotation_process.metadata
        session = window.active_annotation_session
        entries = read_json(session / "session.json")["images"]
        expected = {str(session / "작업 이미지" / entry["file"]) for entry in entries}
        assert meta["image_collection_verified"] and meta["active_image_verified"]
        assert ids == {entry["id"] for entry in entries}
        assert meta["image_count"] == len(meta["image_paths"]) == len(ids)
        assert set(meta["image_paths"]) == expected
        assert meta["source_image_path"] == str(originals[first_id][0])
        assert meta["active_image_path"] in expected
        cases.append(dict(ids=sorted(ids), qs1_active=active, active=first_id, title=meta["window"], pid=meta["pid"],
                          paths=meta["image_paths"], workspace=read_json(session / "session.json")["performance"]))
        write_json(root / "선택 단계.json", cases)
        print(meta["window"], flush=True)
        return session, meta

    try:
        click_image(window, 3)
        annotate({3}, 3)
        bring_studio()
        click_image(window, 5)
        click_image(window, 1, Qt.ShiftModifier)
        batch, meta = annotate(set(range(1, 6)), 1)
        paths = [Path(path).with_suffix(".json") for path in meta["image_paths"]]
        original_manual = read_json(paths[0])["shapes"]
        batch_report = {}
        if not collections_only:
            write_json(root / "GUI 준비.json", dict(pid=meta["pid"], files=[str(path) for path in paths],
                                                   log=str(window.annotation_process.log), manual=original_manual))
            wait(lambda: (root / "계속").exists(), "Windows 일괄 모델 검증", timeout=600)
            raw = [read_json(path)["shapes"] for path in paths]
            assert raw[0][:len(original_manual)] == original_manual
            proposals = [sum(map(is_legacy_proposal, shapes)) for shapes in raw]
            assert sum(proposals) > 0
            assert window.annotation_process.metadata.get("preserve_existing_annotations"), "교체 기본값 확인 실패"

        bring_studio()
        click_image(window, 1)
        click_image(window, 36, Qt.ShiftModifier)
        annotate(set(range(1, 37)), 36)
        if not collections_only:
            normalized = [read_json(path)["shapes"] for path in paths]
            deduped = [sum(map(is_legacy_proposal, shapes)) for shapes in normalized]
            assert normalized[0][:len(original_manual)] == original_manual
            assert sum(deduped) < sum(proposals), (deduped, proposals)
            assert all(after * 2 == before for before, after in zip(proposals, deduped)), (deduped, proposals)
            rows = {row["id"]: row for row in catalog.images()}
            affected = [rows[i] for i, count in enumerate(deduped, 1) if count]
            assert all("미등록 클래스" in row["label_error"] for row in affected)
            assert not dataset_readiness(affected, catalog.classes())[0]
            assert rows[1]["label"]
            assert rows[2]["label"], "일괄 실행 후 수동 라벨이 가져와지지 않았습니다."
            saved_manual = read_json(paths[1])["shapes"]
            assert any(shape["label"] == "납볼" for shape in saved_manual), saved_manual
            batch_report = dict(raw_proposals=proposals, deduped_proposals=deduped,
                                manual_label_saved_and_imported=rows[2]["label"],
                                excluded_unreviewed=len(affected), batch_session=str(batch))
            write_json(root / "일괄 검증.json", batch_report)

        bring_studio()
        window.search.setText("시편")
        click_gallery_menu(window.more_button, "select_all")
        active = window.active_gallery_id(window.selected_ids)
        annotate(set(range(1, 61)), active)
        bring_studio()
        window.search.clear()
        click_gallery_menu(window.more_button, "select_all")
        active = window.active_gallery_id(window.selected_ids)
        annotate(set(range(1, 85)), active)
        assert len({case["pid"] for case in cases}) == 1
        assert all(digest(path) == sha for path, sha in originals.values())
        write_json(root / "검증.json", dict(cases=cases, registered=84, unchanged_originals=True, **batch_report))
        print([(len(case["ids"]), case["active"], case["title"]) for case in cases])
    finally:
        window.annotation_monitor.stop()
        process = window.annotation_process
        if process is not None and not process.metadata.get("attached"):
            processes = process.process.children(recursive=True) + [process.process]
            for child in processes:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(processes, timeout=8)
        close_gallery(window)


if __name__ == "__main__":
    main()
