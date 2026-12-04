"""Review state, task readiness, and training controls on isolated Windows fixtures."""
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialogButtonBox, QMessageBox, QPushButton

from qs1_studio.annotations import prepare_session, session_image_path, sync_session
from qs1_studio.core import StudioError, digest, read_json, write_json
from qs1_studio.datasets import appearance_plan, dataset_readiness, import_labels
from qs1_studio.marking import MarkPolicy, product_quality
from qs1_studio.marking_data import marking_plan
from qs1_studio.label_review import save_review
from qs1_studio.operator_annotations import save_operator, shapes_for
from qs1_studio.review_status import (COMPLETE, CONFLICT, ERROR, INCOMPLETE, NOT_APPLICABLE, UNKNOWN,
                                      ReviewPolicy, overall_status)
from qs1_studio.store import Catalog
from qs1_studio.ui import STYLE, StudioWindow
from qs1_studio.ui_data import ANNOTATION_STATE, ROW
from qs1_studio.ui_label_review import LabelReviewDialog
from qs1_studio.ui_training_scope import TrainingImages
from qs1_studio.view_recipes import get_view_recipe, save_view_recipe
from tests.test_fixed_roi import fixture_recipe, picture
from tests.test_gallery_selection import click_gallery_menu, click_image, close_gallery, open_gallery

MARK = {"label": "레이저 마킹", "shape_type": "rectangle", "points": [[24, 28], [42, 81]]}
DEFECT = {"label": "납볼", "shape_type": "rectangle", "points": [[20, 22], [45, 60]]}


class AnnotationReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="QS1 작업 검수 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = Catalog(self.root / "자료")
        self.catalog.set_classes(["납볼", "후크불량"])

    def image(self, index, category="unknown", position="정면"):
        path = self.root / f"한글 이미지 {index}.bmp"
        path.write_bytes(picture(1710 + index))
        self.assertTrue(self.catalog.import_image(path, category, "QS1", position))
        return path, self.catalog.images()[-1]["id"]

    def row(self, image_id):
        return self.catalog.images_by_id([image_id])[0]

    def write_shapes(self, image, shapes):
        label = image.with_suffix(".json")
        write_json(label, {"imagePath": image.name, "imageWidth": 200, "imageHeight": 140, "shapes": shapes})
        return label

    def test_legacy_candidate_gui_approval_is_scoped_and_preserves_geometry(self):
        app = QApplication.instance() or QApplication([])
        self.catalog.set_classes([*self.catalog.classes(), "스크래치"])
        image, image_id = self.image(11, "bad")
        other, other_id = self.image(12, "bad")
        proposal = {"label": "검토_납볼", "shape_type": "rectangle", "points": [[12, 22], [32, 45]], "score": .5}
        scratch = {**proposal, "label": "검토_스크래치", "points": [[60, 30], [92, 65]]}
        ambiguous = [{**proposal, "label": f"검토_{name}"} for name in ("damage", "label", "pass")]
        source = self.write_shapes(image, [proposal, scratch, *ambiguous])
        other_source = self.write_shapes(other, [proposal])
        hashes = [digest(source), digest(other_source)]
        request = import_labels(self.catalog, source, "json")["reviews"][0]
        import_labels(self.catalog, other_source, "json")
        registry = self.catalog.class_records()

        dialog = LabelReviewDialog(None, self.catalog, request)
        self.assertEqual(dialog.classes.currentData(), "납볼")
        QTest.mouseClick(next(button for button in dialog.findChildren(QPushButton)
                              if button.text() == "이 후보 승인"), Qt.LeftButton)
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)
        report = import_labels(self.catalog, source, "json")
        self.assertIn("검토_스크래치", report["errors"][0])
        self.assertIn("검토_damage", report["errors"][0])
        request = next(item for item in report["reviews"] if item["shape"]["label"] == "검토_damage")

        dialog = LabelReviewDialog(None, self.catalog, request)
        self.assertIsNone(dialog.classes.currentData())
        button = next(button for button in dialog.findChildren(QPushButton) if "현재 이미지 매핑 후보 1건" in button.text())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            QTest.mouseClick(button, Qt.LeftButton)
        self.assertEqual(dialog.result(), dialog.DialogCode.Rejected)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            QTest.mouseClick(button, Qt.LeftButton)
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)
        report = import_labels(self.catalog, source, "json")
        self.assertEqual([item["shape"]["label"] for item in report["reviews"]],
                         ["검토_damage", "검토_label", "검토_pass"])
        row = self.row(image_id)
        geometry = json.loads(row["geometry"])
        self.assertEqual([item["shape"]["points"] for item in geometry], [proposal["points"], scratch["points"]])
        self.assertEqual([item["class_id"] for item in geometry], [registry[0]["id"], registry[2]["id"]])
        self.assertEqual(dataset_readiness(self.catalog.images(), self.catalog.classes())[0], [])
        self.assertIn("검토_납볼", self.row(other_id)["label_error"])
        self.assertEqual(hashes, [digest(source), digest(other_source)])
        self.assertEqual(self.catalog.class_records(), registry)
        self.assertEqual(read_json(source)["shapes"], [proposal, scratch, *ambiguous])
        with self.assertRaisesRegex(StudioError, "직접 선택"):
            save_review(self.catalog, report["reviews"][0], None, confirmed=True)
        for pending, name in zip(report["reviews"], ("후크불량", "laser_mark", "스크래치")):
            save_review(self.catalog, pending, name, confirmed=True)
        self.assertFalse(import_labels(self.catalog, source, "json")["errors"])
        ready, _ = dataset_readiness(self.catalog.images(), self.catalog.classes())
        self.assertEqual([item["id"] for item in ready], [image_id])
        self.assertEqual(json.loads(self.row(image_id)["mark_geometry"])[0]["shape"]["points"], ambiguous[1]["points"])
        self.assertEqual(digest(source), hashes[0])

    def test_normal_confirmation_preserves_target_marking_and_presence_and_rechecks_source(self):
        image, image_id = self.image(13, "good")
        self.catalog.set_classes([*self.catalog.classes(), "제품 있음"])
        self.catalog.update_class(self.catalog.class_records()[-1]["id"], name="제품 있음", category="target")
        target = {**DEFECT, "label": "제품 있음"}
        source = self.write_shapes(image, [target, MARK])
        self.assertFalse(import_labels(self.catalog, source, "json")["errors"])
        self.catalog.patch_images([image_id], {"presence_status": "present"})
        before = self.row(image_id)
        sha = digest(source)
        self.catalog.set_label_errors({image_id: "이전 외관 오류"})
        app = QApplication.instance() or QApplication([])
        window = open_gallery(self.catalog)
        try:
            click_image(window, image_id)
            self.assertEqual(window.image_reviews[image_id][0].state, ERROR)
            with patch("qs1_studio.ui_data.confirm", return_value=True):
                QTest.mouseClick(window.gallery_controls["verify_good"], Qt.LeftButton)
            self.assertEqual(window.image_reviews[image_id][0].state, COMPLETE)
        finally:
            close_gallery(window)
        after = self.row(image_id)
        self.assertEqual(after["label_error"], "")
        self.assertEqual(after["category_source"], "manual")
        self.assertEqual(ReviewPolicy(self.catalog).assess(after)[0].state, COMPLETE)
        for field in ("label", "mark_label", "geometry", "mark_geometry", "presence_status", "mark_status"):
            self.assertEqual(after[field], before[field], field)
        self.assertEqual(digest(source), sha)

        self.write_shapes(image, [{**DEFECT, "label": "검토_납볼"}, MARK])
        with self.assertRaisesRegex(StudioError, "검토_납볼"):
            self.catalog.verify_background([image_id])
        self.write_shapes(image, [DEFECT, MARK])
        with self.assertRaisesRegex(StudioError, "외관 결함 라벨.*납볼"):
            self.catalog.patch_images([image_id], {"category": "good"}, verify_normal=True)

    def test_normal_confirmation_checks_unsynced_workspace_and_operator_target_shapes(self):
        _, image_id = self.image(14, "good")
        session = prepare_session(self.catalog, [self.row(image_id)])
        frame = session_image_path(session, image_id)
        work = self.write_shapes(frame, [{**DEFECT, "label": "검토_pass"}])
        with self.assertRaisesRegex(StudioError, "검토_pass"):
            self.catalog.verify_background([image_id])
        self.write_shapes(frame, [MARK])
        self.catalog.set_label_errors({image_id: "근거가 없는 기존 오류"})
        with self.assertRaisesRegex(StudioError, "근거가 없는 기존 오류"):
            self.catalog.verify_background([image_id])
        self.catalog.set_label_errors({image_id: ""})
        self.catalog.set_classes([*self.catalog.classes(), "제품 있음"])
        self.catalog.update_class(self.catalog.class_records()[-1]["id"], name="제품 있음", category="target")
        row = self.row(image_id)
        shapes = [{**DEFECT, "label": "제품 있음"}]
        updated = save_operator(self.catalog, row, image_id, self.catalog.original(row), [], shapes, {"category": "good"})
        self.assertEqual(updated["category"], "good")
        self.assertIn("제품 있음", updated["geometry"])
        self.assertIsNone(updated["mark_label"])
        self.assertTrue(work.is_file())
        before = shapes_for(self.catalog, updated)
        with self.assertRaisesRegex(StudioError, "외관 결함 라벨.*납볼"):
            save_operator(self.catalog, updated, image_id, self.catalog.original(row), before,
                          [*before, DEFECT], {"category": "good"})

    def test_independent_states_match_appearance_and_marking_readiness(self):
        mark_image, mark = self.image(0, "good")
        mark_source = self.write_shapes(mark_image, [MARK])
        hashes = {p: digest(p) for p in (mark_image, mark_source)}
        self.catalog.verify_background([mark])
        unverified_path, unverified = self.image(1, "good")
        self.write_shapes(unverified_path, [])
        _, absent = self.image(2, "good")
        self.catalog.verify_background([absent])
        self.catalog.patch_images([absent], {"mark_status": "absent"})
        _, bad = self.image(3, "bad")
        self.catalog.set_labels({bad: "0 .5 .5 .2 .2"})
        _, incomplete = self.image(4, "bad")
        self.catalog.patch_images([incomplete], {"mark_status": "present"})
        _, unknown = self.image(5)
        _, conflicted = self.image(6, "good")
        self.catalog.set_labels({conflicted: "0 .5 .5 .2 .2"})
        _, invalid = self.image(7)
        self.catalog.set_label_errors({invalid: "JSON 파일 읽기 실패"})
        _, mark_only = self.image(8)
        self.catalog.patch_images([mark_only], {"mark_status": "absent"})
        self.assertFalse(import_labels(self.catalog, mark_source, "json")["errors"])
        self.assertFalse(import_labels(self.catalog, unverified_path.with_suffix(".json"), "json")["errors"])
        policy = ReviewPolicy(self.catalog)
        expected = {mark: (COMPLETE, COMPLETE), unverified: (INCOMPLETE, INCOMPLETE), absent: (COMPLETE, COMPLETE),
                    bad: (COMPLETE, INCOMPLETE), incomplete: (INCOMPLETE, INCOMPLETE), unknown: (UNKNOWN, INCOMPLETE),
                    conflicted: (CONFLICT, INCOMPLETE), invalid: (ERROR, INCOMPLETE), mark_only: (UNKNOWN, COMPLETE)}
        for number, states in expected.items():
            self.assertEqual(tuple(r.state for r in policy.assess(self.row(number))), (*states, NOT_APPLICABLE), number)
        self.assertEqual(overall_status(*policy.assess(self.row(absent))), "라벨링 완료")
        self.assertEqual(product_quality(self.row(absent)), "NG")
        ready, _ = dataset_readiness(self.catalog.images(), self.catalog.classes())
        self.assertEqual({row["id"] for row in ready}, {mark, absent, bad})
        report = marking_plan(self.catalog, "QS1", MarkPolicy(), scope="ready")[0]
        self.assertEqual(set(report["selected_image_ids"]), {mark, absent, mark_only})
        self.catalog.patch_images([mark], {"mark_status": "absent"})
        self.assertEqual(policy.assess(self.row(mark))[1].state, CONFLICT)
        self.assertTrue(self.row(mark)["mark_label"])
        with self.catalog.db() as db:
            db.execute("UPDATE images SET mark_label='' WHERE id=?", (mark,))
        self.assertEqual(policy.assess(self.row(mark))[1].state, CONFLICT)
        self.assertEqual({p: digest(p) for p in hashes}, hashes)

    def test_external_annotation_deletion_and_view_changes_are_recalculated(self):
        _, image_id = self.image(0, "good", "CAP-0")
        self.catalog.verify_background([image_id])
        config = fixture_recipe(self.catalog)
        config["approved"] = True
        save_view_recipe(self.catalog, config)
        session = prepare_session(self.catalog, [self.row(image_id)])
        target = session_image_path(session, image_id)
        self.write_shapes(target, [MARK])
        imported = sync_session(self.catalog, session)
        self.assertEqual((imported["mark_ready"], imported["presence_pending"], imported["overall_ready"]), (1, 1, 0))
        self.assertEqual(overall_status(*ReviewPolicy(self.catalog).assess(self.row(image_id))), "제품 유무 확인 필요")
        self.catalog.patch_images([image_id], {"presence_status": "present"})
        self.assertEqual(self.catalog.annotation_totals()["overall_ready"], 1)
        self.catalog.patch_images([image_id], {"mark_status": "present"})
        self.write_shapes(target, [])
        self.assertFalse(sync_session(self.catalog, session)["errors"])
        row = self.row(image_id)
        self.assertIsNone(row["mark_label"])
        self.assertEqual(row["label"], "")
        self.assertEqual(row["mark_geometry"], "[]")
        self.assertEqual(row["mark_status"], "present")
        self.assertEqual(ReviewPolicy(self.catalog).assess(row)[1].state, INCOMPLETE)
        self.catalog.patch_images([image_id], {"position": "CAP-1"})
        reopened = Catalog(self.catalog.root)
        row, = reopened.images()
        self.assertEqual(ReviewPolicy(reopened).assess(row)[1].state, NOT_APPLICABLE)
        self.assertEqual(reopened.annotation_totals()["overall_ready"], 1)

    def test_selected_training_and_product_verdict_use_independent_inspection_states(self):
        _, appearance = self.image(10, "bad")
        self.catalog.set_labels({appearance: "0 .5 .5 .2 .2"})
        _, missing_mark = self.image(11, "good", "상면")
        _, normal_unmarked = self.image(12, "good", "상면")
        self.catalog.verify_background([missing_mark, normal_unmarked])
        self.catalog.patch_images([missing_mark], {"mark_status": "absent", "mark_expectation": "required"})
        self.catalog.patch_images([normal_unmarked], {"mark_status": "absent", "mark_expectation": "not_required"})
        _, marking_only = self.image(13, "bad")
        self.catalog.patch_images([marking_only], {"mark_status": "absent", "presence_status": "present"})
        self.catalog.set_label_errors({appearance: "", marking_only: "외관 JSON 파일 읽기 실패"})
        with self.catalog.db() as db:
            db.execute("UPDATE images SET mark_label=NULL WHERE id=?", (marking_only,))

        policy = ReviewPolicy(self.catalog)
        self.assertEqual(product_quality(self.row(missing_mark)), "NG")
        self.assertEqual(product_quality(self.row(normal_unmarked)), "OK")
        self.assertEqual(tuple(item.state for item in policy.assess(self.row(missing_mark))),
                         (COMPLETE, COMPLETE, NOT_APPLICABLE))
        self.assertEqual(tuple(item.state for item in policy.assess(self.row(normal_unmarked))),
                         (COMPLETE, NOT_APPLICABLE, NOT_APPLICABLE))
        self.assertEqual(tuple(item.state for item in policy.assess(self.row(marking_only))), (ERROR, COMPLETE, COMPLETE))

        report = appearance_plan(self.catalog, scope="manual", image_ids={appearance, marking_only})[0]
        self.assertEqual(report["ready_images"], 1)
        self.assertEqual([entry["id"] for entry in report["excluded"]], [marking_only])
        report = marking_plan(self.catalog, "QS1", MarkPolicy(), scope="manual",
                              image_ids={missing_mark, normal_unmarked, marking_only})[0]
        self.assertEqual(report["ready_images"], 2)
        self.assertEqual([(entry["id"], entry["reason"]) for entry in report["excluded"]],
                         [(normal_unmarked, "마킹이 필요 없는 사양입니다.")])
        report = marking_plan(self.catalog, "QS1", MarkPolicy(), scope="all")[0]
        self.assertEqual([entry["id"] for entry in report["outside_scope"]], [normal_unmarked])
        self.assertNotIn(normal_unmarked, {entry["id"] for entry in report["excluded"]})
        self.catalog.patch_images([normal_unmarked], {"presence_status": "absent"})
        self.assertEqual(product_quality(self.row(normal_unmarked)), "NG")
        self.assertEqual(tuple(item.state for item in policy.assess(self.row(normal_unmarked))),
                         (COMPLETE, NOT_APPLICABLE, COMPLETE))

    def test_existing_database_is_backed_up_and_legacy_fields_are_preserved(self):
        image, image_id = self.image(20, "bad", "상면")
        source = self.write_shapes(image, [DEFECT])
        self.assertFalse(import_labels(self.catalog, source, "json")["errors"])
        recipe = save_view_recipe(self.catalog, fixture_recipe(self.catalog))
        previous_recipe = get_view_recipe(self.catalog, recipe)
        records = self.catalog.class_records()
        before = self.row(image_id)
        source_sha = digest(source)
        with self.catalog.db() as db:
            db.execute("ALTER TABLE images DROP COLUMN mark_expectation")
            db.execute("ALTER TABLE images DROP COLUMN presence_status")

        reopened = Catalog(self.catalog.root)
        backup, = (self.catalog.root / "백업").glob("studio-*.sqlite3")
        with closing(sqlite3.connect(backup)) as db:
            fields = {field[1] for field in db.execute("PRAGMA table_info(images)")}
            self.assertTrue({"mark_expectation", "presence_status"}.isdisjoint(fields))
            self.assertEqual(db.execute("SELECT label, geometry FROM images WHERE id=?", (image_id,)).fetchone(),
                             (before["label"], before["geometry"]))
        self.assertEqual(reopened.images_by_id([image_id]), [before])
        self.assertEqual(reopened.class_records(), records)
        self.assertEqual(get_view_recipe(reopened, recipe), previous_recipe)
        self.assertEqual(digest(source), source_sha)

    def test_windows_top_metadata_save_reselection_and_restart(self):
        app = QApplication.instance() or QApplication([])
        image, incomplete = self.image(30, "bad")
        marked_image, labeled = self.image(31, "bad")
        json_path = self.write_shapes(marked_image, [MARK, DEFECT])
        self.assertFalse(import_labels(self.catalog, json_path, "json")["errors"])
        before = self.row(labeled)
        original_hashes = {path: digest(path) for path in (image, marked_image, json_path)}
        errors = []

        def open_window():
            with patch.object(StudioWindow, "poll_gpu"):
                window = StudioWindow(self.catalog.root)
            window.setStyleSheet(STYLE)
            window.show_error = errors.append
            window.nav.setCurrentRow(1)
            window.show()
            QTest.qWait(80)
            self.addCleanup(close_gallery, window)
            return window

        def select(window, image_id):
            click_image(window, image_id)
            self.assertEqual(window.selected_ids, {image_id})

        def save(window, values):
            used = []

            def fill():
                dialog = app.activeModalWidget()
                controls = dialog.findChild(QDialogButtonBox)
                try:
                    for name, data in values.items():
                        control = dialog.findChild(QComboBox, name)
                        control.setCurrentIndex(control.findData(data))
                        used.append(control.currentData())
                    QTest.mouseClick(controls.button(QDialogButtonBox.Save), Qt.LeftButton)
                finally:
                    if dialog.isVisible():
                        dialog.reject()

            QTimer.singleShot(60, fill)
            QTest.mouseClick(window.gallery_controls["edit"], Qt.LeftButton)
            self.assertEqual(used, list(values.values()))
            self.assertEqual(window.statusBar().currentMessage(), "이미지 정보를 저장했습니다.")
            self.assertFalse(errors)

        window = open_window()
        select(window, incomplete)
        save(window, {"position": "상면", "mark_status": "absent", "mark_expectation": "not_required",
                      "presence_status": "present"})
        self.assertEqual(window.thumbnail_items[incomplete].data(ANNOTATION_STATE), "외관 라벨링 필요")
        self.assertIsNone(self.row(incomplete)["label"])
        select(window, labeled)
        save(window, {"position": "상면", "mark_status": "absent", "mark_expectation": "not_required"})
        after = self.row(labeled)
        for field in ("category_source", "label", "geometry", "mark_label", "mark_geometry"):
            self.assertEqual(after[field], before[field], field)
        self.assertEqual(window.thumbnail_items[labeled].data(ANNOTATION_STATE), "분류 충돌")
        select(window, incomplete)
        window.train_purpose.setCurrentIndex(window.train_purpose.findData("marking"))
        visible = []

        def accept_training():
            dialog = app.activeModalWidget()
            if isinstance(dialog, TrainingImages):
                visible.append(dialog.reviews[incomplete])
                dialog.accept()

        QTimer.singleShot(60, accept_training)
        window.send_training_selection()
        self.assertEqual(visible, ["마킹 검사 대상 아님"])
        self.assertEqual(window.mark_scope.options()["image_ids"], frozenset({incomplete}))
        self.assertIsNone(window.train_scope.options()["image_ids"])
        self.assertTrue(window.close())
        restarted = open_window()
        select(restarted, incomplete)
        row = restarted.thumbnail_items[incomplete].data(ROW)
        self.assertEqual((row["position"], row["mark_status"], row["mark_expectation"], row["presence_status"]),
                         ("상면", "absent", "not_required", "present"))
        self.assertEqual(restarted.selection_fields["제품 유무 검수 상태"].text(), "완료")
        self.assertEqual(restarted.selection_fields["전체 작업 상태"].text(), "외관 라벨링 필요")
        self.assertEqual({path: digest(path) for path in original_hashes}, original_hashes)
        print(f"Qt GUI platform: {app.platformName()} · metadata reselected and reopened")

    def test_windows_gallery_updates_and_training_modes(self):
        app = QApplication.instance() or QApplication([])
        source, image_id = self.image(0)
        config = fixture_recipe(self.catalog)
        config["approved"] = True
        capture = next(row for row in config["captures"] if row["view"] == "하면")
        capture["regions"].append({"id": "hook-test", "task": "hook_left", "name": "좌측", "roi": [10, 10, 95, 130]})
        recipe_id = save_view_recipe(self.catalog, config)
        with patch.object(StudioWindow, "poll_gpu"), patch.object(StudioWindow, "start_hardware_check"):
            window = StudioWindow(self.catalog.root)
            self.addCleanup(close_gallery, window)
            window.setStyleSheet(STYLE)
            window.show()
            window.nav.setCurrentRow(1)
            QTest.qWait(100)
            window.gallery.setCurrentItem(window.gallery.item(0))
            with patch("qs1_studio.ui_data.confirm", return_value=True):
                click_gallery_menu(window.more_button, "good")
            self.assertEqual(self.row(image_id)["label"], "")
            self.assertEqual(window.gallery.item(0).data(ANNOTATION_STATE), "마킹 라벨링 필요 · 제품 유무 확인 필요")
            session = prepare_session(self.catalog, [self.row(image_id)])
            self.write_shapes(session_image_path(session, image_id), [MARK])
            self.assertFalse(sync_session(self.catalog, session)["errors"])
            self.catalog.patch_images([image_id], {"presence_status": "present"})
            window.images_changed()
            window.gallery.setCurrentItem(window.gallery.item(0))
            self.assertEqual(window.gallery.item(0).data(ANNOTATION_STATE), "라벨링 완료")
            self.assertEqual(window.selection_fields["외관 라벨 수"].text(), "0")
            self.assertEqual(window.selection_fields["마킹 라벨 수"].text(), "1")
            self.assertEqual(window.selection_fields["학습 가능 여부"].text(), "외관 가능 · 마킹 가능")
            self.assertIn("작업 완료 1장", window.annotation_summary.text())
            if screenshot := os.environ.get("QS1_REVIEW_SCREENSHOT"):
                self.assertTrue(window.grab().save(screenshot))
            window.work_filter.setCurrentIndex(window.work_filter.findData("라벨링 완료"))
            self.assertEqual(window.gallery.count(), 1)
            window.nav.setCurrentRow(3)
            self.assertEqual(window.train_ui_mode.currentData(), "simple")
            self.assertFalse(window.train_tabs.isTabVisible(1))
            self.assertEqual(window.size.value(), 1024)
            window.train_preset.setCurrentIndex(window.train_preset.findData("quick"))
            self.assertEqual((window.epochs.value(), window.size.value()), (30, 640))
            window.train_purpose.setCurrentIndex(window.train_purpose.findData("hook"))
            window.train_roi_recipe.setCurrentIndex(window.train_roi_recipe.findData(recipe_id))
            self.assertEqual(window.train_roi_view.currentData(), "하면")
            self.assertEqual(window.train_roi_region.currentData(), ("hooks", None))
            window.validate_appearance_scope(window.roi_dataset_options())
            window.train_preset.setCurrentIndex(window.train_preset.findData("precise"))
            self.assertEqual((window.train_arch.currentData(), window.epochs.value(), window.size.value()),
                             ("yolo26s", 200, 320))
            window.epochs.setValue(39)
            window.train_ui_mode.setCurrentIndex(window.train_ui_mode.findData("expert"))
            self.assertTrue(window.train_tabs.isTabVisible(1))
            self.assertEqual(window.epochs.value(), 39)
            window.train_purpose.setCurrentIndex(window.train_purpose.findData("marking"))
            self.assertTrue(window.mark_training_controls.isVisible())
            self.assertFalse(window.train_data.isVisible())
            snapshot = self.root / "검증 스냅샷"
            write_json(snapshot / "manifest.json", {"task": "detect"})
            window.training_hardware = {"cuda": False, "devices": []}
            options = window.training_options(str(snapshot))
            self.assertEqual(options["device"], "cpu")
            self.assertIn("승인하면 CPU로 학습", window.resolved_training_text(options))
            self.assertEqual(digest(source), self.row(image_id)["sha"])
            window.close()
        print(f"Qt GUI platform: {app.platformName()}")
