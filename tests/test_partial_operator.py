import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

from qs1_studio.core import StudioError, digest
from qs1_studio.datasets import appearance_plan, build_dataset, verify_dataset
from qs1_studio.marking_data import marking_plan
from qs1_studio.marking import MarkPolicy
from qs1_studio.operator_annotations import save_operator, shapes_for
from qs1_studio.store import Catalog
from qs1_studio.ui import STYLE, StudioWindow
from qs1_studio.ui_operator import OperatorDialog
from qs1_studio.ui_training_scope import TrainingImages
from tests.test_fixed_roi import picture


class PartialTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="QS1 부분 한글 ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.catalog = Catalog(self.root / "자료")
        self.catalog.set_classes(["납볼", "스크래치", "미등록표본"])

    def image(self, i, category="unknown"):
        path = self.root / f"한글 사진 {i:02}.bmp"
        path.write_bytes(picture(801+i))
        self.assertTrue(self.catalog.import_image(path, category, "합성", "정면", f"그룹 {i//2}"))
        row = next(row for row in self.catalog.images() if row["name"] == path.name)
        return path, row["id"]

    def test_partial_strict_scopes_and_snapshot(self):
        positives = [self.image(i, "bad")[1] for i in range(12)]
        good = self.image(12, "good")[1]
        missing_good = self.image(13, "good")[1]
        invalid = self.image(14, "good")[1]
        unknown = self.image(15)[1]
        self.catalog.verify_background([good])
        self.catalog.set_labels({i: "0 .3 .3 .2 .2\n1 .6 .6 .2 .2\n" for i in positives})
        self.catalog.set_labels({unknown: "0 .5 .5 .3 .3\n"})
        self.catalog.set_label_errors({invalid: "잘못된 라벨 좌표"})
        report = appearance_plan(self.catalog, (50, 50, 0), scope="ready")[0]
        self.assertEqual(report["ready_images"], 13)
        self.assertEqual({item["id"]: item["kind"] for item in report["excluded"]},
                         {invalid: "invalid", missing_good: "pending", unknown: "pending"})
        self.assertTrue(any("미등록표본" in text for text in report["warnings"]))
        with self.assertRaises(StudioError):
            build_dataset(self.catalog, (50, 50, 0), scope="all")
        dataset = build_dataset(self.catalog, (50, 50, 0), scope="filtered", image_ids=positives)
        manifest = verify_dataset(dataset)
        self.assertEqual(manifest["selected_image_ids"], positives)
        self.assertEqual(manifest["config"]["names"], ["납볼", "스크래치"])
        self.assertEqual(len(manifest["samples"]), len(positives))
        groups = {}
        for sample in manifest["samples"]:
            self.assertEqual(groups.setdefault(sample["capture_group"], sample["split"]), sample["split"])
            self.assertTrue(sample["annotation_revision"])
        prior = digest(dataset / "manifest.json")
        self.catalog.verify_background([missing_good])
        self.assertEqual(digest(dataset / "manifest.json"), prior)
        with self.assertRaisesRegex(StudioError, "미리보기 이후"):
            build_dataset(self.catalog, (50, 50, 0), scope="ready", expected_plan=report["plan_id"])

    def test_marking_readiness_does_not_require_appearance(self):
        candidate_ids = [self.image(i)[1] for i in range(14)]
        self.catalog.patch_images(candidate_ids[:12:2], {"mark_status": "present"})
        self.catalog.patch_images(candidate_ids[1:12:2], {"mark_status": "absent"})
        with self.catalog.db() as db:
            db.executemany("UPDATE images SET mark_label=? WHERE id=?",
                           [("0 .4 .5 .08 .33\n", i) for i in candidate_ids[:12:2]])
        report, split, *_ = marking_plan(self.catalog, "합성", MarkPolicy(), (40, 30, 30), scope="ready")
        self.assertEqual(report["ready_images"], 12)
        self.assertEqual(set(report["selected_image_ids"]), set(candidate_ids[:12]))
        self.assertFalse(report["blocking"])
        self.assertTrue(all(all(row["label"] is None for row in samples) for samples in split.values()))

    def test_operator_uses_exact_identity_and_keeps_original_documents(self):
        path, image_id = self.image(1, "good")
        from qs1_studio.core import write_json, read_json
        from qs1_studio.datasets import import_labels
        from qs1_studio.annotations import prepare_session, session_image_path

        source = path.with_suffix(".json")
        shape = {"label": "스크래치", "shape_type": "polygon", "points": [[20, 30], [60, 30], [40, 55]]}
        write_json(source, {"imagePath": path.name, "imageWidth": 200, "imageHeight": 140, "shapes": [shape]})
        self.catalog.patch_images([image_id], {"category": "unknown"})
        self.assertFalse(import_labels(self.catalog, source, "json")["errors"])
        old_hash = digest(source)
        row, = self.catalog.images_by_id([image_id])
        before = shapes_for(self.catalog, row)
        with self.assertRaisesRegex(StudioError, "저장 대상"):
            save_operator(self.catalog, row, image_id+1, self.catalog.original(row), before, [], {})
        updated = save_operator(self.catalog, row, image_id, self.catalog.original(row), before, before,
                                {"mark_status": "absent"})
        self.assertEqual(updated["category"], "bad")
        self.assertEqual(updated["geometry"], row["geometry"])
        self.assertEqual(updated["mark_status"], "absent")
        with self.assertRaisesRegex(StudioError, "다른 작업"):
            save_operator(self.catalog, row, image_id, self.catalog.original(row), before, [], {})
        self.assertEqual(digest(source), old_hash)
        session = prepare_session(self.catalog, [updated])
        reopened = read_json(session_image_path(session, image_id).with_suffix(".json"))
        self.assertEqual(reopened["shapes"][0]["points"], shape["points"])
        self.assertEqual(reopened["shapes"][0]["shape_type"], "polygon")

    def test_windows_selection_and_annotation_workflow(self):
        app = QApplication.instance() or QApplication([])
        paths_ids = [self.image(i) for i in range(4)]
        ids = [pair[1] for pair in paths_ids]
        with patch.object(StudioWindow, "poll_gpu"):
            studio = StudioWindow(self.catalog.root)
        self.addCleanup(studio.deleteLater)
        self.addCleanup(studio.close)
        studio.setStyleSheet(STYLE)
        studio.show()
        QTest.qWait(100)
        self.assertEqual(studio.train_scope.mode.currentData(), "ready")
        self.assertEqual(studio.annotation_mode.currentData(), "simple")
        studio.thumbnail_items[ids[0]].setSelected(True)
        studio.thumbnail_items[ids[2]].setSelected(True)

        def accept_from_gallery():
            active = app.activeModalWidget()
            if isinstance(active, TrainingImages):
                active.accept()

        QTimer.singleShot(100, accept_from_gallery)
        studio.send_training_selection()
        self.assertEqual(studio.train_scope.options(), {"scope": "manual", "image_ids": frozenset({ids[0], ids[2]})})
        pick = TrainingImages(studio, self.catalog, [ids[0]])
        self.addCleanup(pick.deleteLater)
        pick.page_size = 2
        pick.show()
        pick.page(1)
        pick.items[ids[2]].setCheckState(Qt.Checked)
        pick.search.setText("사진 01")
        pick.filter()
        pick.select_filtered()
        self.assertEqual(pick.selected, {ids[0], ids[1], ids[2]})
        pick.close()
        self.assertEqual(len(pick.selected), 3)
        dialog = OperatorDialog(studio, ids, ids[0])
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        QTest.qWait(120)
        canvas = dialog.canvas
        canvas.fit_image()
        target = canvas.viewport()

        def click(name):
            button = next(button for button in dialog.findChildren(QPushButton) if button.text() == name and button.isVisible())
            QTest.mouseClick(button, Qt.LeftButton)

        def point(x, y):
            return canvas.mapFromScene(QPointF(x, y))

        click("납볼")
        self.assertEqual(dialog.tool, "rectangle")
        QTest.mousePress(target, Qt.LeftButton, Qt.NoModifier, point(15, 20))
        QTest.mouseMove(target, point(48, 64))
        QTest.mouseRelease(target, Qt.LeftButton, Qt.NoModifier, point(48, 64))
        click("스크래치")
        self.assertEqual(dialog.tool, "polygon")
        for xy in ((80, 25), (115, 35), (90, 74)):
            QTest.mouseClick(target, Qt.LeftButton, Qt.NoModifier, point(*xy))
        QTest.mouseClick(target, Qt.RightButton, Qt.NoModifier, point(90, 74))
        self.assertEqual([shape["shape_type"] for shape in dialog.shapes], ["rectangle", "polygon"])
        click("선택 및 수정")
        QTest.mousePress(target, Qt.LeftButton, Qt.NoModifier, point(28, 40))
        QTest.mouseMove(target, point(33, 44))
        QTest.mouseRelease(target, Qt.LeftButton, Qt.NoModifier, point(33, 44))
        self.assertGreater(dialog.shapes[0]["points"][0][0], 18)
        click("실행 취소")
        self.assertLess(dialog.shapes[0]["points"][0][0], 17)
        click("다시 실행")
        self.assertGreater(dialog.shapes[0]["points"][0][0], 18)
        screenshot = os.environ.get("QS1_PARTIAL_GUI_SCREENSHOT")
        if screenshot:
            self.assertTrue(dialog.grab().save(screenshot))
        with patch("qs1_studio.ui_operator.save_operator", side_effect=OSError("저장 실패")), patch.object(dialog, "warn"):
            click("저장 후 다음 이미지")
        self.assertEqual(dialog.row["id"], ids[0])
        self.assertTrue(dialog.dirty())
        with patch.object(QMessageBox, "exec", return_value=0):
            click("다음 이미지")
        self.assertEqual(dialog.row["id"], ids[0])
        click("저장 후 다음 이미지")
        self.assertEqual(dialog.row["id"], ids[1])
        first, = self.catalog.images_by_id([ids[0]])
        self.assertEqual(first["category"], "bad")
        self.assertIsNone(first["mark_label"])
        click("양품 확인")
        click("마킹 없음")
        second, = self.catalog.images_by_id([ids[1]])
        self.assertEqual((second["category"], second["label"], second["mark_status"], second["mark_label"]),
                         ("good", "", "absent", ""))
        click("전문가 모드")
        self.assertEqual(dialog.expert_id, ids[1])
        self.assertEqual(digest(paths_ids[0][0]), first["sha"])
        studio.close()
        print(f"Qt GUI platform: {app.platformName()}")


if __name__ == "__main__":
    unittest.main()
