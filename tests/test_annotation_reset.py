"""Isolated regression and Windows GUI coverage for recoverable annotation reset."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog

from qs1_studio.annotation_recheck import recheck_annotations
from qs1_studio.annotation_reset import available_restores, recover_operations, reset_annotations, restore_annotations
from qs1_studio.annotations import prepare_session, session_image_path, sync_session
from qs1_studio.core import StudioError, digest, read_json, write_json
from qs1_studio.datasets import appearance_plan, import_labels
from qs1_studio.store import Catalog
from qs1_studio.ui import STYLE, StudioWindow
from qs1_studio.ui_data import ANNOTATION_STATE
from qs1_studio.view_annotation import prepare_roi_session
from qs1_studio.view_recipes import assignments, assign_capture, save_roi_label, save_view_recipe
from tests.test_fixed_roi import picture
from tests.test_gallery_selection import click_gallery_menu, close_gallery
from tests.test_view_pipeline import capture, recipe

APPEARANCE = {"label": "찍힘", "shape_type": "polygon", "points": [[24, 27], [56, 31], [42, 66]]}
MARK = {"label": "레이저 마킹", "shape_type": "rectangle", "points": [[111, 24], [123, 79]]}


class AnnotationResetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="QS1 라벨 초기화 ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.catalog = Catalog(self.root / "자료")
        self.catalog.set_classes(["찍힘"])

    def image(self, i, category="bad", shapes=None):
        path = self.root / f"검사 시편 {i}.bmp"
        path.write_bytes(picture(1805+i))
        self.assertTrue(self.catalog.import_image(path, category, "QS1", "정면", f"그룹 {i}", product_id=f"제품 {i}"))
        row = self.catalog.images()[-1]
        if shapes is not None:
            self.document(path, shapes)
            import_labels(self.catalog, path.with_suffix(".json"), "json")
        return path, row["id"]

    def document(self, image, shapes, *, dimensions=(200, 140)):
        target = image.with_suffix(".json")
        write_json(target, {"imagePath": image.name, "imageWidth": dimensions[0],
                            "imageHeight": dimensions[1], "shapes": shapes})
        return target

    def row(self, image_id):
        return self.catalog.images_by_id([image_id])[0]

    def test_saved_empty_workspace_corrects_original_stale_classification_bug(self):
        _, image_id = self.image(0, shapes=[APPEARANCE, MARK])
        session = prepare_session(self.catalog, [self.row(image_id)], reuse=True)
        image = session_image_path(session, image_id)
        self.catalog.patch_images([image_id], {"category": "good"})
        self.catalog.set_label_errors({image_id: "빈 라벨은 양품을 확인한 뒤 저장할 수 있습니다. 기존 라벨을 보존했습니다."})
        self.document(image, [MARK])
        report = sync_session(self.catalog, session)
        self.assertFalse(report["errors"])
        row = self.row(image_id)
        self.assertEqual((row["category"], row["label"], row["geometry"], row["label_error"], row["mark_status"]),
                         ("good", None, "[]", "", "present"))
        self.assertTrue(row["mark_label"])
        self.assertEqual(appearance_plan(self.catalog, scope="ready")[0]["ready_images"], 0)
        self.catalog.verify_background([image_id])
        self.assertEqual(appearance_plan(self.catalog, scope="ready")[0]["ready_images"], 1)

    def test_independent_modes_backup_restore_and_stale_sessions(self):
        source, i = self.image(0, "good", [APPEARANCE, MARK])
        _, j = self.image(1, shapes=[APPEARANCE, MARK])
        _, unaffected = self.image(2, shapes=[APPEARANCE, MARK])
        previous, other = self.row(i), self.row(unaffected)
        source_hash, raw_hash = digest(source), digest(source.with_suffix(".json"))
        session = prepare_session(self.catalog, [previous, self.row(j), other], reuse=True)
        target_image = session_image_path(session, i)
        target = target_image.with_suffix(".json")
        original_work = target.read_bytes()
        untouched = digest(session_image_path(session, unaffected).with_suffix(".json"))

        report = reset_annotations(self.catalog, [i], ("appearance",))
        payload = read_json(report["backup"] / "backup.json")
        self.assertEqual([entry["image_id"] for entry in payload["images"]], [i])
        self.assertEqual([shape["label"] for shape in read_json(target)["shapes"]], ["laser_mark"])
        reset = self.row(i)
        self.assertIsNone(reset["label"])
        self.assertEqual((reset["category"], reset["mark_label"], reset["mark_geometry"]),
                         ("good", previous["mark_label"], previous["mark_geometry"]))
        self.assertEqual(self.row(unaffected), other)
        self.assertEqual(digest(session_image_path(session, unaffected).with_suffix(".json")), untouched)
        self.assertEqual(sync_session(self.catalog, session)["updated"], 0)
        self.assertIn("이전 작업", sync_session(self.catalog, session)["errors"][0])
        self.assertNotEqual(prepare_session(self.catalog, [self.row(i), self.row(j), other], reuse=True), session)
        self.assertFalse(recheck_annotations(self.catalog, [i])["errors"])
        self.assertEqual(self.row(i)["label_error"], "")

        restore_annotations(self.catalog, report["backup"])
        self.assertEqual(target.read_bytes(), original_work)
        self.assertEqual(self.row(i), previous)
        self.assertFalse(available_restores(self.catalog))
        self.assertEqual(sync_session(self.catalog, session)["updated"], 0)
        self.assertEqual(digest(source), source_hash)
        self.assertEqual(digest(source.with_suffix(".json")), raw_hash)

        report = reset_annotations(self.catalog, [j], ("marking",))
        self.assertEqual(self.row(j)["mark_status"], "unknown")
        self.assertIsNone(self.row(j)["mark_label"])
        self.assertTrue(self.row(j)["label"])
        self.assertEqual([shape["label"] for shape in read_json(session_image_path(session, j).with_suffix(".json"))["shapes"]],
                         ["찍힘"])
        next_report = reset_annotations(self.catalog, [i, j], ("appearance", "marking"))
        self.assertEqual(next_report["count"], 2)
        for image_id in (i, j):
            fresh = Catalog(self.catalog.root).images_by_id([image_id])[0]
            self.assertEqual((fresh["label"], fresh["mark_label"], fresh["mark_status"]), (None, None, "unknown"))
        self.assertEqual(self.row(unaffected), other)
        with self.assertRaisesRegex(StudioError, "새 검수 또는 라벨 작업"):
            restore_annotations(self.catalog, report["backup"])

    def test_recheck_clears_only_valid_documents_and_reports_exact_issues(self):
        source, i = self.image(0, shapes=[APPEARANCE, MARK])
        actual = self.row(i)["geometry"]
        target = source.with_suffix(".json")
        original = target.read_bytes()
        target.write_bytes(b"{")
        self.assertIn("JSON 파일 읽기 실패", import_labels(self.catalog, target, "json")["errors"][0])
        self.assertIn("JSON 파일 읽기 실패", "\n".join(recheck_annotations(self.catalog, [i])["errors"]))
        self.assertTrue(self.row(i)["label_error"])
        self.document(source, [{**APPEARANCE, "label": "미등록"}, MARK])
        self.assertIn("미등록 클래스: 미등록", "\n".join(recheck_annotations(self.catalog)["errors"]))
        self.document(source, [{**APPEARANCE, "points": [[2, 3], [210, 3], [56, 66]]}, MARK])
        self.assertIn("이미지 영역을 벗어난", "\n".join(recheck_annotations(self.catalog, [i])["errors"]))
        self.document(source, [{**APPEARANCE, "points": [[20, 20], [80, 80], [20, 80], [80, 20]]}, MARK])
        self.assertIn("다각형 변이 교차", "\n".join(recheck_annotations(self.catalog, [i])["errors"]))
        self.document(source, [MARK])
        self.assertIn("원본 JSON과 내부 라벨 정보가 일치하지", "\n".join(recheck_annotations(self.catalog, [i])["errors"]))
        self.document(source, [APPEARANCE, MARK], dimensions=(160, 100))
        self.assertIn("이미지 크기", "\n".join(recheck_annotations(self.catalog, [i])["errors"]))
        wrong = read_json(self.document(source, [APPEARANCE, MARK]))
        write_json(target, {**wrong, "imagePath": "다른 시편.bmp"})
        self.assertIn("이미지 이름", "\n".join(recheck_annotations(self.catalog, [i])["errors"]))
        record = self.catalog.class_records()[0]
        self.catalog.update_class(record["id"], name="표면 찍힘")
        target.write_bytes(original)
        report = recheck_annotations(self.catalog)
        self.assertFalse(report["errors"])
        self.assertTrue(report["resolved"])
        self.assertEqual(self.row(i)["label_error"], "")
        self.assertEqual(self.row(i)["geometry"], actual)

    def test_unresolved_error_remains_and_interrupted_changes_roll_back(self):
        _, i = self.image(0, shapes=[APPEARANCE, MARK])
        session = prepare_session(self.catalog, [self.row(i)])
        path = session_image_path(session, i).with_suffix(".json")
        original = path.read_bytes()
        prior = self.row(i)
        with patch("qs1_studio.annotation_reset.apply_rows", side_effect=RuntimeError("DB 기록 실패")):
            with self.assertRaisesRegex(RuntimeError, "DB 기록 실패"):
                reset_annotations(self.catalog, [i], ("appearance",))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.row(i), prior)
        with patch("qs1_studio.annotation_reset.apply_rows", side_effect=SystemExit("중단")):
            with self.assertRaises(SystemExit):
                reset_annotations(self.catalog, [i], ("appearance",))
        self.assertNotEqual(path.read_bytes(), original)
        recover_operations(Catalog(self.catalog.root))
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.row(i), prior)
        path.write_bytes(b"{")
        self.assertTrue(sync_session(self.catalog, session)["errors"])
        result = reset_annotations(self.catalog, [i], ("appearance",))
        self.assertEqual(path.read_bytes(), b"{")
        self.assertTrue(result["notes"])
        self.assertIn("JSON 파일 읽기 실패", self.row(i)["label_error"])
        self.assertTrue(recheck_annotations(self.catalog, [i])["errors"])

    def test_roi_records_and_old_roi_sessions(self):
        _, i = self.image(0)
        config = recipe(capture("정면", 1, "front", (200, 140), (0, 0, 200, 140), (100, 5, 155, 100)))
        recipe_id = save_view_recipe(self.catalog, config)
        assign_capture(self.catalog, [self.row(i)], recipe_id, "정면")
        binding, = assignments(self.catalog, {i})
        save_roi_label(self.catalog, binding["id"], "appearance", "0 .2 .3 .2 .2")
        save_roi_label(self.catalog, binding["id"], "quality", "bad")
        save_roi_label(self.catalog, binding["id"], "marking", "0 .6 .4 .05 .2")
        session = prepare_roi_session(self.catalog, {i}, "appearance")
        reset_annotations(self.catalog, [i], ("appearance",))
        changed, = assignments(self.catalog, {i})
        self.assertEqual(set(changed["roi_labels"]), {"marking", "quality"})
        self.assertEqual(changed["id"], binding["id"])
        self.assertIn("이전 작업", sync_session(self.catalog, session)["errors"][0])
        self.assertNotEqual(prepare_roi_session(self.catalog, {i}, "appearance"), session)

    def test_windows_cancel_reset_restore_and_preview(self):
        app = QApplication.instance() or QApplication([])
        _, i = self.image(0, shapes=[APPEARANCE, MARK])
        with patch.object(StudioWindow, "poll_gpu"):
            window = StudioWindow(self.catalog.root)
        self.addCleanup(close_gallery, window)
        window.setStyleSheet(STYLE)
        window.show()
        window.nav.setCurrentRow(1)
        window.gallery.setCurrentItem(window.gallery.item(0))
        reports, errors = [], []
        window.show_report = lambda *args: reports.append(args)
        window.show_error = lambda error: errors.append(str(error))
        QTest.qWait(100)

        def choose(accept=True):
            active = app.activeModalWidget()
            if isinstance(active, QInputDialog):
                if accept:
                    active.accept()
                else:
                    QTest.keyClick(active, Qt.Key_Escape)

        def wait(predicate):
            for _ in range(120):
                if predicate():
                    return
                QTest.qWait(25)
            self.fail(f"작업 지연 · {reports} · {errors}")

        wait(lambda: len(window.selected_preview.boxes) == 2)
        QTimer.singleShot(75, lambda: choose(False))
        click_gallery_menu(window.more_button, "reset")
        self.assertFalse(available_restores(self.catalog))
        self.assertTrue(self.row(i)["label"])
        window.annotator_launching = True
        QTimer.singleShot(75, choose)
        with patch("qs1_studio.ui_data.confirm", return_value=True), self.assertLogs(level="ERROR"):
            click_gallery_menu(window.more_button, "reset")
        self.assertIn("편집 내용을 저장", errors.pop())
        self.assertFalse(available_restores(self.catalog))
        window.annotator_launching = False
        QTimer.singleShot(75, choose)
        with patch("qs1_studio.ui_data.confirm", return_value=True):
            click_gallery_menu(window.more_button, "reset")
        wait(lambda: len(reports) == 1 and len(window.selected_preview.boxes) == 1)
        self.assertIn("외관 라벨링 필요", window.gallery.item(0).data(ANNOTATION_STATE))
        if screenshot := os.environ.get("QS1_RESET_SCREENSHOT"):
            self.assertTrue(window.grab().save(screenshot))
        QTimer.singleShot(75, choose)
        click_gallery_menu(window.more_button, "recheck")
        wait(lambda: len(reports) == 2)
        QTimer.singleShot(75, choose)
        with patch("qs1_studio.ui_data.confirm", return_value=True):
            click_gallery_menu(window.more_button, "restore")
        wait(lambda: len(reports) == 3 and len(window.selected_preview.boxes) == 2)
        self.assertFalse(errors)
        window.close()
        print(f"Qt GUI platform: {app.platformName()}")
